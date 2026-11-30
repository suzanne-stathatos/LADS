"""SAM 3 + the CFC22 LoRA fine-tune (cfc_denoiser / TRACE experiments) as a per-frame DETECTOR on
LADS clips, writing CountGD-format dets (baselines/countvid/run_countvid.py dump_dets schema) so
baselines/countvid/track_dets.py --variant sam3 runs the paper's ByteTrack + crossing rule on them.

Model: cfc_denoiser's predict.py helpers, unchanged -- build_sam3_video_model (base weights from the
HF cache), inject_lora_into_model with predict.py's target patterns (rank 8, alpha 16),
load_lora_checkpoint(best_lora.pt), SAM3Detector.inference (the detector head on single frames:
backbone -> prompt encoder -> encoder -> decoder; no memory / propagation). Frames are preprocessed
exactly as predict.py's load_clip_frames "square" mode: PIL -> Resize((S, S)) -> ToTensor, S = 1008.
INPUT. The LoRA was fine-tuned on CFC22's "cfc++" frames: the CFC 3-channel composite
[raw, background-subtracted, L1 frame difference] (setup/make_kymographs.compute_bs_u8 /
compute_l1_of_bs_u8, the same JPEG round-trips as setup/build_cfc26order_frames.py), stacked in
cv2's BGR slots in that order by CFC22's make_3_ch_images.py (CFC26 reversed it; --channel-order).
Raw grayscale mp4 frames are the wrong input (pilot: ~0 detections). The composite is built in
memory per clip from every native frame, then the sampled frames go through PIL as RGB exactly as
the training loader read the jpgs. Boxes come back cxcywh normalised to the (square) input; they are
mapped to pixel xyxy on the original frame, which is what the dets schema holds.

Sampling matches the CountGD pass: every stride-th native frame, stride = round(fps / target_fps).

  cd $LADS_HOME/cfc_denoiser && PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 \\
  python baselines/sam3_lora/detect_sam3.py \\
      --roles calib_cve574,test --out-root $LADS_SCRATCH/sam3_local
Output: <out_root>/sam3_dets/<stem>.npz ; resumable; --task-id / --n-tasks shard the worklist.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import LADS_DATA, LADS_HOME, LADS_REPO, LADS_SCRATCH

import argparse
import csv
import os
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import torch

CFC = Path(f"{LADS_HOME}/cfc_denoiser")
LAD = Path(f"{LADS_REPO}")
TARGET_PATTERNS = ["out_proj", "q_proj", "k_proj", "v_proj", "self_attn", "cross_attn", "attn",
                   "linear1", "linear2", "lin1", "lin2", "mlp", "fc1", "fc2", "c_fc", "c_proj"]


def load_worklist(path: Path, roles: set[str], task_id: int, n_tasks: int) -> list[dict]:
    rows = []
    with path.open() as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if roles and not (roles & set(r["roles"].split(","))):
                continue
            rows.append(r)
    return rows[task_id::n_tasks]


def build_detector(checkpoint: str, device: str):
    sys.path.insert(0, str(CFC))
    os.chdir(CFC)                                   # predict.py resolves sam3/ relative to itself
    import predict as P
    from sam3.model_builder import build_sam3_video_model
    model = build_sam3_video_model(checkpoint_path=None, load_from_HF=True, device=device)
    lora = P.inject_lora_into_model(model, rank=8, alpha=16, dropout=0.0, target_modules=TARGET_PATTERNS)
    meta = P.load_lora_checkpoint(model, lora, checkpoint)
    model.eval().to(device)
    return P.SAM3Detector(model, device=device), meta


def _jpeg_roundtrip(img_u8: np.ndarray, quality: int = 95) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", img_u8, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)


def build_composite(mp4: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(raw, bs, l1) uint8 (T, H, W) with the disk pipeline's JPEG quantisation at every stage."""
    # by file path: predict.py puts the SAM 3 repo root (which has a setup.py) ahead on sys.path,
    # and LAD/setup has no __init__.py, so `from setup...` resolved to that setup.py (2026-10-28)
    import importlib.util
    spec = importlib.util.spec_from_file_location("lad_make_kymographs", LAD / "setup" / "make_kymographs.py")
    mk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mk)
    compute_bs_u8, compute_l1_of_bs_u8, load_grayscale_frames = mk.compute_bs_u8, mk.compute_l1_of_bs_u8, mk.load_grayscale_frames
    raw = load_grayscale_frames(mp4)
    for i in range(raw.shape[0]):
        raw[i] = _jpeg_roundtrip(raw[i], 95)
    bs = compute_bs_u8(raw)
    for i in range(bs.shape[0]):
        bs[i] = _jpeg_roundtrip(bs[i], 95)
    l1 = compute_l1_of_bs_u8(bs)
    for i in range(l1.shape[0]):
        l1[i] = _jpeg_roundtrip(l1[i], 95)
    return raw, bs, l1


def composite_frame(raw: np.ndarray, bs: np.ndarray, l1: np.ndarray, i: int, order: str) -> np.ndarray:
    """One 3-channel jpg as the training loader would read it: RGB uint8 (H, W, 3)."""
    bgr = np.stack([raw[i], bs[i], l1[i]] if order == "cfc22" else [l1[i], bs[i], raw[i]], axis=2)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])   # the on-disk jpg
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def to_input(frames_rgb: list[np.ndarray], size: int) -> torch.Tensor:
    from PIL import Image
    import torchvision.transforms as T
    tf = T.Compose([T.Resize((size, size)), T.ToTensor()])       # == predict.load_clip_frames "square"
    return torch.stack([tf(Image.fromarray(f)) for f in frames_rgb])


def run_clip(det, row: dict, args, out_path: Path) -> dict:
    t0 = time.time()
    fps = float(row["frame_rate"])
    stride = max(1, int(round(fps / args.target_fps)))
    mp4 = Path(args.mp4_root) / row["camera"] / f"{row['stem']}.mp4"
    raw, bs, l1 = build_composite(mp4)
    n_native, H, W = raw.shape
    t_pre = time.time() - t0
    native = list(range(0, n_native, stride))
    sample_idx, boxes, scores = [], [], []
    for c0 in range(0, len(native), args.chunk):
        idx = native[c0:c0 + args.chunk]
        x = to_input([composite_frame(raw, bs, l1, i, args.channel_order) for i in idx], args.image_size)
        res = det.inference(x, args.text_prompt, conf_threshold=args.floor)
        for (b, s), k in zip(res, range(c0, c0 + len(idx))):
            if len(s) == 0:
                continue
            b = b.detach().float().cpu().numpy(); s = s.detach().float().cpu().numpy()
            if args.box_format == "cxcywh":
                cx, cy, w, h = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
                xyxy = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
            else:
                xyxy = b
            xyxy = xyxy * np.array([W, H, W, H], np.float32)           # normalised -> original pixels
            sample_idx.append(np.full(len(s), k, np.int32)); boxes.append(xyxy.astype(np.float32)); scores.append(s)
    del raw, bs, l1
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.stem + ".tmp.npz")
    np.savez_compressed(
        tmp,
        sample=np.concatenate(sample_idx) if sample_idx else np.zeros(0, np.int32),
        boxes=(np.concatenate(boxes) if boxes else np.zeros((0, 4), np.float32)).astype(np.float16),
        scores=np.concatenate(scores) if scores else np.zeros(0, np.float32),
        native=np.asarray(native, np.int32), W=W, H=H, fps=fps, stride=stride,
        n_native=n_native, floor=args.floor, detector="sam3-lora", text_prompt=args.text_prompt,
        image_size=args.image_size, channel_order=args.channel_order)
    tmp.rename(out_path)
    nb = int(sum(len(s) for s in scores))
    return {"n_sampled": len(native), "n_boxes": nb, "boxes_per_frame": nb / max(len(native), 1),
            "t_pre": t_pre, "seconds": time.time() - t0}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worklist", default=str(LAD / "baselines/countvid/worklists/sam3.tsv"))
    ap.add_argument("--roles", default="", help="comma list; only rows with one of these roles")
    ap.add_argument("--task-id", type=int, default=0)
    ap.add_argument("--n-tasks", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--checkpoint", default=f"{LADS_SCRATCH}/code/sam3_lora/best_lora.pt")
    ap.add_argument("--text-prompt", default=None, help="default: the checkpoint's, else 'sonarfish'")
    ap.add_argument("--image-size", type=int, default=1008)
    ap.add_argument("--target-fps", type=float, default=3.0)
    ap.add_argument("--floor", type=float, default=0.05, help="keep boxes scoring above this")
    ap.add_argument("--chunk", type=int, default=32, help="sampled frames per preprocessing chunk")
    ap.add_argument("--box-format", choices=("cxcywh", "xyxy"), default="cxcywh")
    ap.add_argument("--channel-order", choices=("cfc22", "cfc26"), default="cfc22",
                    help="cfc22: [raw, bg-sub, L1] in BGR slots (make_3_ch_images.py, what the LoRA trained on); cfc26: reversed")
    ap.add_argument("--mp4-root", default=f"{LADS_DATA}/mp4")
    ap.add_argument("--out-root", default=f"{LADS_SCRATCH}/sam3_local")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    roles = {r for r in args.roles.split(",") if r}
    rows = load_worklist(Path(args.worklist), roles, args.task_id, args.n_tasks)
    out_dir = Path(args.out_root) / "sam3_dets"
    todo = [r for r in rows if not (out_dir / f"{r['stem']}.npz").exists()]
    if args.limit:
        todo = todo[:args.limit]
    print(f"task {args.task_id}/{args.n_tasks}: {len(rows)} rows, {len(todo)} to run", flush=True)
    if not todo:
        return 0
    det, meta = build_detector(args.checkpoint, args.device)
    if args.text_prompt is None:
        args.text_prompt = meta.get("text_prompt", "sonarfish") if isinstance(meta, dict) else "sonarfish"
    print(f"model loaded; prompt '{args.text_prompt}'; checkpoint epoch {meta.get('epoch') if isinstance(meta, dict) else '?'}", flush=True)
    n_fail = 0
    for i, row in enumerate(todo, 1):
        try:
            r = run_clip(det, row, args, out_dir / f"{row['stem']}.npz")
            print(f"[{i}/{len(todo)}] {row['stem']} frames {r['n_sampled']} boxes/frame {r['boxes_per_frame']:.1f} "
                  f"{r['seconds']:.0f}s (composite {r['t_pre']:.0f}s)", flush=True)
        except Exception:
            n_fail += 1
            print(f"[{i}/{len(todo)}] {row['stem']} FAILED\n{traceback.format_exc()}", flush=True)
            torch.cuda.empty_cache()
    print(f"done, {n_fail} failures", flush=True)
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
