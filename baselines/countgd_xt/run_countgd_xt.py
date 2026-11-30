"""CountGD on the xt space-time image: open-world counting of fish streaks, no training.

CountGD (the detector CountVid and the CountGD + ByteTrack baseline run on video frames)
is run on --tile-column tiles of the bayes xt image (rows = beam pixel x, columns = ARIS
frames), where a fish is a streak rather than a moving blob. Each tile is counted twice,
once with the "up" exemplar set and once with the "dn" set (make_exemplars_xt.py), and
every box above --floor is kept with its score, its exemplar set and the sign of the
streak's slope inside it (PCA of the bright pixels: positive = beam x grows with time =
rightward in the frame). count_xt.py turns these into per-threshold counts:

    xtdir    boxes of the up set are upstream fish, boxes of the dn set downstream fish
    xtslope  the union of both sets (NMS), direction from the slope sign + upstream_is_left

Tiles overlap by --overlap columns; count_xt.py keeps a box only in the tile whose
exclusive region holds its centre, so nothing is counted twice. Exemplar images are
tiles too, so CountGD's 800-px resize treats them and the inputs alike.

Output: results/baselines/countgd_xt/xt_dets/<stem>.npz (boxes xyxy in xt pixels,
scores, set, tile, slope, T, H). Resumable per clip. Run in the countvid env from the
CountVid repo root (checkpoints are relative to it), e.g.

    cd $LADS_SCRATCH/code/CountVid && CUDA_VISIBLE_DEVICES=0 PYTHONNOUSERSITE=1 \
      ~/miniconda3/envs/countvid/bin/python ~/LAD/baselines/countgd_xt/run_countgd_xt.py --roles calib,test
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
import time
import types
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "countvid"))
import common as C  # noqa: E402
import run_countvid as R  # noqa: E402

HERE = Path(__file__).resolve().parent
WORKLIST = HERE.parent / "countvid" / "worklists" / "cve.tsv"
EXEMPLARS = HERE / "exemplars"
OUT_DIR = C.RESULTS_DIR / "countgd_xt" / "xt_dets"
SETS = ("up", "dn")


def slope_sign(gray: np.ndarray, box: np.ndarray, thresh: float = 40.0) -> int:
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(gray.shape[1], max(x1, x0 + 1)), min(gray.shape[0], max(y1, y0 + 1))
    ys, xs = np.nonzero(gray[y0:y1, x0:x1] > thresh)
    if len(ys) < 5:
        return 0
    cov = float(np.cov(ys.astype(np.float64), xs.astype(np.float64))[0, 1])
    return 1 if cov > 0 else (-1 if cov < 0 else 0)


def tile_starts(T: int, tile: int, overlap: int) -> list[int]:
    step = tile - overlap
    starts = list(range(0, max(T - overlap, 1), step))
    return starts or [0]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roles", default="calib,test")
    ap.add_argument("--stems", default="", help="comma list; only these stems")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tile", type=int, default=800, help="tile width (columns = frames)")
    ap.add_argument("--overlap", type=int, default=80)
    ap.add_argument("--floor", type=float, default=0.23, help="keep boxes scoring above this (CountGD's default)")
    ap.add_argument("--img-batch-size", type=int, default=4)
    ap.add_argument("--countvid-root", default=".")
    ap.add_argument("--countgd-ckpt", default="checkpoints/countgd_box.pth")
    ap.add_argument("--sam-ckpt", default="checkpoints/sam2.1_hiera_large.pt")
    ap.add_argument("--sam-cfg", default="configs/sam2.1/sam2.1_hiera_l.yaml")
    ap.add_argument("--exemplar-root", type=Path, default=EXEMPLARS)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    C.require_mount()
    roles = {r for r in args.roles.split(",") if r}
    only = {s for s in args.stems.split(",") if s}
    with WORKLIST.open() as fh:
        rows = [r for r in csv.DictReader(fh, delimiter="\t")
                if (not roles or roles & set(r["roles"].split(","))) and (not only or r["stem"] in only)]
    todo = [r for r in rows if not (args.out_dir / f"{r['stem']}.npz").exists()]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(rows)} clips, {len(todo)} to run -> {args.out_dir}", flush=True)
    if not todo:
        return 0
    for cam in sorted({r["camera"] for r in todo}):
        for s in SETS:
            if not (args.exemplar_root / s / cam / "exemplars.json").exists():
                raise SystemExit(f"no {s} exemplars for {cam}: run make_exemplars_xt.py")

    repo = Path(args.countvid_root).resolve()
    sys.path.insert(0, str(repo))          # count_in_videos.py imports util/, models/ from the repo root
    core = R.load_countvid_core(repo)
    base = ["--sam_checkpoint", args.sam_ckpt, "--sam_model_cfg", args.sam_cfg,
            "--pretrain_model_path", args.countgd_ckpt, "--input_text", "",
            "--video_dir", "unused", "--temp_dir", "unused", "--use_exemplars"]
    cv_args = core.get_args_parser().parse_args(base)
    model, transform = core.build_model_and_transforms(cv_args)
    core.model, core.transform, core.args = model.to("cuda"), transform, cv_args
    core.sam2_image_predictor = core.predictor = None
    ns = types.SimpleNamespace(img_batch_size=args.img_batch_size)
    print("CountGD loaded", flush=True)

    scratch = Path(os.environ.get("TMPDIR", "/tmp")) / f"countgd_xt_{os.getpid()}"
    n_fail = 0
    for k, row in enumerate(todo, 1):
        t0 = time.time()
        try:
            rec = {"camera": row["camera"], "stem": row["stem"]}
            p = C.KYMO_ROOT / rec["camera"] / f"{rec['stem']}_xt.png"
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError(f"cannot read {p}")
            H, T = bgr.shape[:2]
            gray = bgr.max(axis=2)
            starts = tile_starts(T, args.tile, args.overlap)
            tdir = scratch / row["stem"]
            if tdir.exists():
                shutil.rmtree(tdir)
            tdir.mkdir(parents=True)
            names = []
            for i, s in enumerate(starts):
                tile = np.zeros((H, args.tile, 3), np.uint8)
                seg = bgr[:, s:s + args.tile]
                tile[:, :seg.shape[1]] = seg
                name = f"{i:04d}.jpg"
                cv2.imwrite(str(tdir / name), tile, [cv2.IMWRITE_JPEG_QUALITY, 95])
                names.append(name)
            boxes, scores, sets, tiles = [], [], [], []
            for si, s_name in enumerate(SETS):
                ed = args.exemplar_root / s_name / row["camera"]
                cv_args.exemplar_file = str(ed / "exemplars.json")
                cv_args.exemplar_image_file = str(ed / "exemplar_image.png")
                dets = R.countgd_all(core, tdir, names, ns, args.floor)
                for i, (b, sc) in dets.items():
                    if len(sc) == 0:
                        continue
                    b = np.asarray(b, np.float32).reshape(-1, 4)
                    b[:, [0, 2]] += starts[i]
                    boxes.append(b)
                    scores.append(np.asarray(sc, np.float32))
                    sets.append(np.full(len(sc), si, np.int8))
                    tiles.append(np.full(len(sc), i, np.int16))
            shutil.rmtree(tdir, ignore_errors=True)
            B = np.concatenate(boxes) if boxes else np.zeros((0, 4), np.float32)
            S = np.concatenate(scores) if scores else np.zeros(0, np.float32)
            slopes = np.array([slope_sign(gray, b) for b in B], np.int8)
            args.out_dir.mkdir(parents=True, exist_ok=True)
            out = args.out_dir / f"{row['stem']}.npz"
            tmp = out.with_name(out.stem + ".tmp.npz")
            np.savez_compressed(tmp, boxes=B, scores=S,
                                set=np.concatenate(sets) if sets else np.zeros(0, np.int8),
                                tile=np.concatenate(tiles) if tiles else np.zeros(0, np.int16),
                                slope=slopes, T=T, H=H, tile_w=args.tile, overlap=args.overlap,
                                starts=np.asarray(starts, np.int32), floor=args.floor,
                                fps=float(row["frame_rate"]))
            tmp.rename(out)
            n_up = int(((S >= 0.5) & (np.concatenate(sets) == 0)).sum()) if sets else 0
            n_dn = int(((S >= 0.5) & (np.concatenate(sets) == 1)).sum()) if sets else 0
            print(f"[{k}/{len(todo)}] {row['stem']} T={T} tiles={len(starts)} boxes>{args.floor}: {len(S)} "
                  f"(>=0.5: up-set {n_up}, dn-set {n_dn}) {time.time() - t0:.0f}s", flush=True)
        except Exception as e:  # noqa: BLE001
            n_fail += 1
            import traceback
            print(f"[{k}/{len(todo)}] {row['stem']} FAIL {traceback.format_exc(limit=3)}", flush=True)
    shutil.rmtree(scratch, ignore_errors=True)
    print(f"done, {n_fail} failures", flush=True)
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
