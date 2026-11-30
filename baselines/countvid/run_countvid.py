"""CountVid (Amini-Naieni & Zisserman, AAAI 2026, arXiv 2506.15368) as a directional
line-crossing counter, one clip at a time. Runs inside the CountVid repo (cwd) in the
`countvid` env; see hpc_setup.sh.

FIDELITY. CountVid's own functions are used unchanged: count_in_videos.py is loaded
as a module up to its argument parsing (so nothing in __main__ runs) and its
count / get_indep_masks / temporal_filter_fast / get_new_objs / VideoFrames drive the
three stages exactly as its main loop does, with CONF_THRESH = 0.23, SAM 2.1
hiera-large, CountGD-Box, and the temporal filter (w = 3) its TAO/Penguins wrappers
use. Frames are sampled at ~3 fps (stride = round(native_fps / 3)), as its benchmark
wrappers do via --downsample_factor.

TWO ADAPTATIONS, both forced by the task:
 1. CHUNKING. Stage 3 re-propagates SAM 2 from every frame with a new object to the
    END of the video and keeps every mask in RAM: quadratic on a 10-min clip. Stages
    2+3 therefore run on overlapping chunks (--chunk sampled frames, --overlap on each
    side); a crossing is counted only by the chunk whose CORE contains its crossing
    frame, so boundary crossings are counted once. Stage 1 (per-frame CountGD + SAM 2
    image masks) is per-frame anyway and runs once over the clip.
 2. DIRECTION. CountVid outputs the number of unique objects. We count a track as a
    crossing when its first and last mask centroids lie on opposite sides of the
    vertical midline (the CFC / count_from_tracks rule); its direction is start ->
    end side, mapped to up/dn with the clip's upstream_is_left (annotation-CSV
    convention). The crossing frame is the first sample after the last side change.

THRESHOLD TUNING (--thresholds). With visual exemplars CountGD fires on the sonar
speckle at CountVid's fixed 0.23 (hundreds of boxes per frame, all 900 queries on
LeftFar/RightFar). The detector therefore runs ONCE per clip, keeping every box above
the lowest threshold, and stages 1b-3 re-run per threshold; a threshold whose mean
boxes/frame exceeds --max-boxes-per-frame is recorded as "flooded" and not tracked.
tune_threshold.py picks each training set's threshold on its calibration sample.

Output per clip: <out>/<variant>[_t<thr>]/clips/<stem>.json (counts, per-track summaries in
native frame indices, timings). Resumable; --task-id/--n-tasks shard the worklist.
"""
from __future__ import annotations

import argparse
import csv
import functools
import json
import os
import shutil
import sys
import time
import traceback
import types
from pathlib import Path

import cv2
import numpy as np



def thr_tag(thr: float) -> str:
    """Threshold dir tag, == baselines/common.thr_tag (duplicated: this file runs standalone
    inside the CountVid repo on the cluster): '0.97' for two-decimal values, '0.995' beyond."""
    return f"{thr:.2f}" if abs(thr * 100 - round(thr * 100)) < 1e-6 else f"{thr:.3f}"

def load_countvid_core(repo: Path) -> types.ModuleType:
    """count_in_videos.py up to (not including) its argument parsing, as a module."""
    src = (repo / "count_in_videos.py").read_text()
    cut = src.index("# Parse commandline arguments.")
    mod = types.ModuleType("countvid_core")
    mod.__file__ = str(repo / "count_in_videos.py")
    sys.modules["countvid_core"] = mod     # functions pickle by reference for its Pool
    exec(compile(src[:cut], mod.__file__, "exec"), mod.__dict__)
    # get_new_objs does reduce(set_or, masks) with no initial value; a frame where no
    # tracked object has an entry would raise. Same result otherwise.
    mod.reduce = lambda f, xs: functools.reduce(f, xs, set())
    # its temporal filter opens multiprocessing.Pool() = one worker per NODE cpu;
    # size it to the cpus slurm gave us instead
    import multiprocessing as _mp
    n = len(os.sched_getaffinity(0))
    mod.multiprocessing = types.SimpleNamespace(Pool=lambda *a, **k: _mp.get_context("fork").Pool(n))
    return mod


def extract_frames(mp4: Path, stride: int, out_dir: Path) -> tuple[list[int], int, int, int]:
    """Every stride-th frame -> out_dir/%05d.jpg (0-based sample index).
    Returns (native frame index per sample, n_native, W, H)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(mp4))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {mp4}")
    idx, n, W, H = [], 0, 0, 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if n % stride == 0:
            cv2.imwrite(str(out_dir / f"{len(idx):05d}.jpg"), fr, [cv2.IMWRITE_JPEG_QUALITY, 95])
            idx.append(n)
            H, W = fr.shape[:2]
        n += 1
    cap.release()
    if not idx:
        raise RuntimeError(f"no frames in {mp4}")
    return idx, n, W, H


def countgd_all(core, frames_dir: Path, names: list[str], args, floor: float):
    """CountGD-Box on every sampled frame (count_in_videos.py Stage 1, first half).
    Keeps every box scoring above `floor` with its score, so any threshold >= floor
    can be applied afterwards without re-running the detector."""
    from torch.utils.data import DataLoader
    from PIL import Image
    data = core.VideoFrames(root=str(frames_dir), sorted_frame_names=names,
                            transform=core.transform, use_exemplars=core.args.use_exemplars)
    loader = DataLoader(data, batch_size=args.img_batch_size, shuffle=False, drop_last=False)
    W, H = Image.open(frames_dir / names[0]).size
    out = {}
    for bidx, (inp, ex_img, ex, label) in enumerate(loader):
        o = core.count(inp, ex_img, ex, label, core.args.input_text, device="cuda")
        logits = o["pred_logits"].sigmoid().max(dim=-1).values
        boxes = o["pred_boxes"]
        for j in range(inp.shape[0]):
            keep = logits[j] > floor
            b = boxes[j, keep, :]
            bw, bh = W * b[:, 2], H * b[:, 3]
            x0, y0 = W * b[:, 0] - bw / 2, H * b[:, 1] - bh / 2
            out[bidx * args.img_batch_size + j] = (torch_stack([x0, y0, x0 + bw, y0 + bh]).cpu(),
                                                    logits[j, keep].cpu().numpy())
    return out


def sam_masks(core, frames_dir: Path, names: list[str], dets: dict, thr: float, args):
    """Boxes above `thr` -> SAM 2 image masks (count_in_videos.py Stage 1, second half,
    same get_indep_masks call and mask_ids layout)."""
    from PIL import Image
    boxes = {f: bx[sc > thr] for f, (bx, sc) in dets.items()}
    masks = {}
    fids = sorted(boxes)
    for i in range(0, len(fids), args.img_batch_size):
        batch = fids[i:i + args.img_batch_size]
        prompts = [boxes[f] if len(boxes[f]) else None for f in batch]
        if all(p is None for p in prompts):
            for f in batch:
                masks[f] = {"mask_ids": {}, "box_prompts": boxes[f]}
            continue
        imgs = [np.array(Image.open(frames_dir / names[f]).convert("RGB")) for f in batch]
        sm = core.get_indep_masks(core.sam2_image_predictor, imgs, prompts)
        for j, f in enumerate(batch):
            masks[f] = {"mask_ids": {k + 1: np.nonzero(sm[j][k].squeeze())
                                     for k in range(len(boxes[f]))},
                        "box_prompts": boxes[f]}
    return boxes, masks


def torch_stack(cols):
    import torch
    return torch.stack(cols, dim=1)


def stage3(core, predictor, state, boxes, masks, args) -> dict:
    """count_in_videos.py Stage 3 on one chunk (local frame indices)."""
    T: dict = {}
    N = len(masks)
    first = next((j for j in range(N) if len(boxes[j]) > 0), None)
    if first is None:
        return T
    i = first
    nb = int(np.ceil(len(boxes[i]) / args.obj_batch_size))
    for b in range(nb):
        predictor.reset_state(state)
        for k in range(b * args.obj_batch_size, min((b + 1) * args.obj_batch_size, len(boxes[i]))):
            predictor.add_new_points_or_box(inference_state=state, frame_idx=i, obj_id=k + 1,
                                            box=boxes[i][k])
        for f, ids, logits in predictor.propagate_in_video(state):
            for n, oid in enumerate(ids):
                T.setdefault(oid, {})[f] = np.nonzero((logits[n] > 0.0).cpu().numpy().squeeze())
    while i < N - 1:
        new = core.get_new_objs(i + 1, masks[i + 1], T, core.args)
        if new:
            nb = int(np.ceil(len(new) / args.obj_batch_size))
            for b in range(nb):
                predictor.reset_state(state)
                last = max(T.keys()) if T else 0
                chunk = new[b * args.obj_batch_size:(b + 1) * args.obj_batch_size]
                for k, box in enumerate(chunk):
                    predictor.add_new_points_or_box(inference_state=state, frame_idx=i + 1,
                                                    obj_id=last + k + 1, box=box)
                for f, ids, logits in predictor.propagate_in_video(state):
                    for n, oid in enumerate(ids):
                        T.setdefault(oid, {})[f] = np.nonzero((logits[n] > 0.0).cpu().numpy().squeeze())
        i += 1
    return T


def track_summaries(T: dict, W: int) -> list[dict]:
    out = []
    for oid, fr in T.items():
        pts = [(f, float(np.mean(m[1])), float(np.mean(m[0])), int(len(m[0])))
               for f, m in sorted(fr.items()) if len(m[0]) > 0]
        if not pts:
            continue
        side = [p[1] >= W / 2 for p in pts]
        cross = None
        if side[0] != side[-1]:
            last_change = max(k for k in range(1, len(side)) if side[k] != side[k - 1])
            cross = {"frame": pts[last_change][0], "dir": "right" if not side[0] else "left"}
        out.append({"id": int(oid), "f0": pts[0][0], "f1": pts[-1][0], "x0": pts[0][1],
                    "x1": pts[-1][1], "y0": pts[0][2], "y1": pts[-1][2],
                    "n": len(pts), "area": float(np.median([p[3] for p in pts])),
                    "cross": cross})
    return out


def prepare_clip(core, row: dict, args, work: Path) -> dict:
    t0 = time.time()
    fps = float(row["frame_rate"])
    stride = max(1, int(round(fps / args.target_fps)))
    all_dir = work / "all"
    shutil.rmtree(work, ignore_errors=True)
    native, n_native, W, H = extract_frames(
        Path(args.mp4_root) / row["camera"] / f"{row['stem']}.mp4", stride, all_dir)
    names = [f"{k:05d}.jpg" for k in range(len(native))]
    core.args.video_dir = str(all_dir)
    dets = countgd_all(core, all_dir, names, args, floor=min(args.thresholds))
    return {"work": work, "all_dir": all_dir, "names": names, "native": native,
            "n_native": n_native, "W": W, "H": H, "fps": fps, "stride": stride,
            "dets": dets, "t_countgd_s": time.time() - t0}


def dump_dets(prep: dict, path: Path, floor: float) -> None:
    """Stage-1 CountGD boxes (pixel xyxy on the sampled frames, every score > floor) as one
    npz, so SAM 2 or any other tracker (baselines/countvid/track_dets.py: ByteTrack) can run
    from them later without re-detecting. `sample` indexes the sampled frame; `native` maps a
    sample to its native frame index; boxes are float16 (W, H <= 2048 px), scores float32."""
    fi, bx, sc = [], [], []
    for k in sorted(prep["dets"]):
        b, s = prep["dets"][k]
        if len(s):
            fi.append(np.full(len(s), k, np.int32))
            bx.append(np.asarray(b, np.float32))
            sc.append(np.asarray(s, np.float32))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(
        tmp,
        sample=np.concatenate(fi) if fi else np.zeros(0, np.int32),
        boxes=(np.concatenate(bx) if bx else np.zeros((0, 4), np.float32)).astype(np.float16),
        scores=np.concatenate(sc) if sc else np.zeros(0, np.float32),
        native=np.asarray(prep["native"], np.int32),
        W=prep["W"], H=prep["H"], fps=prep["fps"], stride=prep["stride"],
        n_native=prep["n_native"], floor=floor)
    tmp.rename(path)


def count_at(core, row: dict, prep: dict, thr: float, args) -> dict:
    """Stages 1b-3 at detection threshold `thr`, chunked; midline crossings -> up/dn."""
    import torch
    t0 = time.time()
    names, native, W, work, all_dir = (prep[k] for k in ("names", "native", "W", "work", "all_dir"))
    N = len(names)
    per_frame = np.array([int((sc > thr).sum()) for _, sc in prep["dets"].values()])
    base = {"stem": row["stem"], "camera": row["camera"], "variant": args.variant,
            "conf_thresh": thr, "frame_rate": prep["fps"], "stride": prep["stride"],
            "n_native": prep["n_native"], "n_sampled": N, "W": W, "H": prep["H"],
            "boxes_per_frame": {"mean": float(per_frame.mean()), "p95": float(np.percentile(per_frame, 95)),
                                "max": int(per_frame.max())},
            "settings": {k: getattr(args, k) for k in
                         ("target_fps", "chunk", "overlap", "temporal_filter", "w",
                          "input_text", "sam_cfg", "max_boxes_per_frame")}}
    if per_frame.mean() > args.max_boxes_per_frame:
        # CountGD fires on the sonar speckle at this threshold; stage 3 would start a
        # SAM 2 track per box and never finish. No count is produced.
        return {**base, "status": "flooded", "pred_up": None, "pred_dn": None,
                "t_total_s": time.time() - t0}
    boxes, masks = sam_masks(core, all_dir, names, prep["dets"], thr, args)
    core_len = args.chunk - 2 * args.overlap
    tracks, left, right = [], 0, 0
    for c0 in range(0, N, core_len):
        c1 = min(N, c0 + core_len)                        # core [c0, c1)
        a, b = max(0, c0 - args.overlap), min(N, c1 + args.overlap)
        loc = list(range(a, b))
        if not any(len(boxes[g]) for g in loc):
            continue
        cdir = work / f"chunk_{c0:05d}"
        shutil.rmtree(cdir, ignore_errors=True)
        cdir.mkdir()
        for k, g in enumerate(loc):
            os.symlink(all_dir / names[g], cdir / f"{k:05d}.jpg")
        cb = {k: boxes[g] for k, g in enumerate(loc)}
        cm = {k: masks[g] for k, g in enumerate(loc)}
        state = core.predictor.init_state(video_path=str(cdir))
        core.inference_state = state
        core.args.video_dir = str(cdir)
        if args.temporal_filter:
            core.w = args.w
            core.sam_pred_masks = cm
            cm, cb = core.temporal_filter_fast(core.predictor, cm, cb, core.args, w=args.w)
        T = stage3(core, core.predictor, state, cb, cm, args)
        for tr in track_summaries(T, W):
            g0 = loc[tr["f0"]]; g1 = loc[tr["f1"]]
            tr.update(f0=native[g0], f1=native[g1], chunk=c0)
            if tr["cross"] is not None:
                gc = loc[tr["cross"]["frame"]]
                in_core = c0 <= gc < c1
                tr["cross"].update(frame=native[gc], counted=in_core)
                if in_core:
                    if tr["cross"]["dir"] == "left":
                        left += 1
                    else:
                        right += 1
            tracks.append(tr)
        core.predictor.reset_state(state)
        del state, T
        torch.cuda.empty_cache()
        shutil.rmtree(cdir)
    up_left = row["upstream_is_left"] in ("1", 1, True)
    up, dn = (left, right) if up_left else (right, left)
    return {**base, "status": "ok", "leftward": left, "rightward": right,
            "upstream_is_left": up_left, "pred_up": up, "pred_dn": dn,
            "n_detections": int(sum(len(v) for v in boxes.values())), "n_tracks": len(tracks),
            "tracks": tracks, "t_countgd_s": prep["t_countgd_s"],
            "t_total_s": prep["t_countgd_s"] + time.time() - t0}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", required=True, choices=["cve", "adfg", "text"])
    ap.add_argument("--worklist", required=True)
    ap.add_argument("--exemplar-root", required=True)
    ap.add_argument("--mp4-root", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--countvid-root", default=".")
    ap.add_argument("--task-id", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--n-tasks", type=int, default=1)
    ap.add_argument("--roles", default="", help="comma list; only rows with one of these roles")
    ap.add_argument("--cameras", default="", help="comma list; only rows from these cameras (per-camera thresholds)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--target-fps", type=float, default=3.0)
    ap.add_argument("--chunk", type=int, default=180, help="sampled frames per chunk (60 s at 3 fps)")
    ap.add_argument("--overlap", type=int, default=30, help="sampled frames of context on each side")
    ap.add_argument("--no-temporal-filter", dest="temporal_filter", action="store_false")
    ap.add_argument("--w", type=int, default=3)
    ap.add_argument("--input-text", default=None, help='default: "" with exemplars, "white blob" for text')
    ap.add_argument("--thresholds", default=None,
                    help="comma list of CountGD confidence thresholds, one output dir each "
                         "(<variant>_t<thr>); default: CountVid's own CONF_THRESH 0.23 -> <variant>/")
    ap.add_argument("--max-boxes-per-frame", type=float, default=30.0,
                    help="mean boxes/frame above which a threshold is 'flooded' and not tracked")
    ap.add_argument("--out-tag", default=None, help="output dir name override (single threshold only)")
    ap.add_argument("--no-dump-dets", dest="dump_dets", action="store_false",
                    help="do not save stage-1 CountGD boxes to <out_root>/<variant>_dets/<stem>.npz "
                         "(saved by default; floor = min(--thresholds))")
    ap.add_argument("--dets-only", action="store_true",
                    help="stage 1 only: save the detections and skip SAM 2 / counting; the "
                         "worklist is filtered to rows without a dets file")
    ap.add_argument("--img-batch-size", type=int, default=10)
    ap.add_argument("--obj-batch-size", type=int, default=30)
    ap.add_argument("--sam-ckpt", default="checkpoints/sam2.1_hiera_large.pt")
    ap.add_argument("--sam-cfg", default="configs/sam2.1/sam2.1_hiera_l.yaml")
    ap.add_argument("--countgd-ckpt", default="checkpoints/countgd_box.pth")
    args = ap.parse_args()
    if args.input_text is None:
        args.input_text = "white blob" if args.variant == "text" else ""

    repo = Path(args.countvid_root).resolve()
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    with open(args.worklist) as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    if args.roles:
        want = set(args.roles.split(","))
        rows = [r for r in rows if want & set(r["roles"].split(","))]
    if args.cameras:
        cams = set(args.cameras.split(","))
        rows = [r for r in rows if r["camera"] in cams]
    rows = [r for k, r in enumerate(rows) if k % args.n_tasks == args.task_id]
    if args.thresholds:
        args.thresholds = [float(t) for t in args.thresholds.split(",")]
        out_dirs = {t: Path(args.out_root) / f"{args.variant}_t{thr_tag(t)}" / "clips" for t in args.thresholds}
    else:
        args.thresholds = [0.23]                           # count_in_videos.CONF_THRESH
        out_dirs = {0.23: Path(args.out_root) / (args.out_tag or args.variant) / "clips"}
    for d in out_dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    dets_dir = Path(args.out_root) / f"{args.variant}_dets"
    if args.dets_only:
        todo = [r for r in rows if not (dets_dir / f"{r['stem']}.npz").exists()]
    else:
        todo = [r for r in rows if not all((d / f"{r['stem']}.json").exists() for d in out_dirs.values())]
    if args.limit:
        todo = todo[:args.limit]
    print(f"task {args.task_id}/{args.n_tasks}: {len(rows)} rows, {len(todo)} to run", flush=True)
    if not todo:
        return 0

    core = load_countvid_core(repo)
    cam_needed = {r["camera"] for r in todo}
    base = ["--sam_checkpoint", args.sam_ckpt, "--sam_model_cfg", args.sam_cfg,
            "--pretrain_model_path", args.countgd_ckpt, "--input_text", args.input_text,
            "--video_dir", "unused", "--temp_dir", "unused"]
    if args.variant != "text":
        base += ["--use_exemplars"]
    import torch
    from sam2.build_sam import build_sam2, build_sam2_video_predictor
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    cv_args = core.get_args_parser().parse_args(base)
    model, transform = core.build_model_and_transforms(cv_args)
    core.model, core.transform, core.args = model.to("cuda"), transform, cv_args
    if args.dets_only:                      # stage 1 needs CountGD only
        core.sam2_image_predictor = core.predictor = None
    else:
        core.sam2_image_predictor = SAM2ImagePredictor(build_sam2(args.sam_cfg, args.sam_ckpt))
        core.predictor = build_sam2_video_predictor(args.sam_cfg, args.sam_ckpt, device="cuda")
    print("models loaded", flush=True)

    work_root = Path(os.environ.get("TMPDIR", "/tmp")) / f"countvid_{os.getpid()}"
    n_fail = 0
    for k, row in enumerate(todo, 1):
        if args.variant != "text":
            ed = Path(args.exemplar_root) / args.variant / row["camera"]
            cv_args.exemplar_file = str(ed / "exemplars.json")
            cv_args.exemplar_image_file = str(ed / "exemplar_image.png")
        try:
            prep = prepare_clip(core, row, args, work_root / row["stem"])
            if args.dump_dets:
                dp = dets_dir / f"{row['stem']}.npz"
                if not dp.exists():
                    dump_dets(prep, dp, min(args.thresholds))
                    print(f"[{k}/{len(todo)}] {row['stem']} dets -> {dp.name} "
                          f"({prep['t_countgd_s']:.0f}s)", flush=True)
            for thr, od in ([] if args.dets_only else out_dirs.items()):
                if (od / f"{row['stem']}.json").exists():
                    continue
                res = count_at(core, row, prep, thr, args)
                tmp = od / f".{row['stem']}.json.tmp"
                tmp.write_text(json.dumps(res))
                tmp.rename(od / f"{row['stem']}.json")
                bpf = res["boxes_per_frame"]["mean"]
                msg = (f"up {res['pred_up']} dn {res['pred_dn']} tracks {res['n_tracks']}"
                       if res["status"] == "ok" else "FLOODED")
                print(f"[{k}/{len(todo)}] {row['stem']} t={thr_tag(thr)} {msg} boxes/frame {bpf:.1f} "
                      f"{res['t_total_s']:.0f}s", flush=True)
            shutil.rmtree(prep["work"], ignore_errors=True)
        except Exception:
            n_fail += 1
            print(f"[{k}/{len(todo)}] {row['stem']} FAILED\n{traceback.format_exc()}", flush=True)
            torch.cuda.empty_cache()
    print(f"done, {n_fail} failures", flush=True)
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
