"""Stage-0 VLM probe, part A: extract frozen DINOv2 per-frame features for
every cfc26_id clip, on the SAME time base as the density counter.

Motivation: before any architecture work that concatenates a video-encoder
representation into the counter (fusion/head), we need to know whether such a
representation carries information ours lacks — especially crossing-time
localization and multiplicity at load >= 2, where the counter saturates. Part
B (scripts/vlm_probe_eval.py) fits linear/ridge probes on these features vs
the same probes on our own xt stages; if DINOv2 wins nowhere, integration is
dead on arrival and we stop there.

Frames: $CFC26_DATA/frames/3_channel/<bucket>/<stem>/<stem>_%06d.png,
CFC26 channel order [L1, bg-sub, raw] fed to the encoder as-is (this is an
information probe, not a deployment path). Native ARIS frame k*step is taken
for model-frame k with step = max(1, round(native_fps / target_fps)) — the
trainer's exact subsample rule — so feature row k aligns with kymograph
column k for target_fps=5.0 checkpoints.

Output: <out-root>/<stem>.npy, float16 (T', 1536) = [CLS | mean patch] per
frame, plus <stem>.json with {eff_fps, step, n_frames}. Existing outputs are
skipped, so the script is resumable and can be re-run after interruption.

Usage:
  python scripts/vlm_probe_extract.py [--batch 128] [--limit N]
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[1]))
from paths import CFC26_DATA

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

_ROOT = Path(__file__).resolve().parent.parent
for _p in (_ROOT / "scripts", _ROOT / "models", _ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from cfc26_records import build_cfc26_clip_records  # noqa: E402

CFC26 = Path(f"{CFC26_DATA}")
FRAMES = CFC26 / "frames/3_channel"
OUT_DEFAULT = CFC26 / "dinov2_vitb14_seq"
TARGET_FPS = 5.0
SIZE = 224
IMNET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMNET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def stem_to_frame_dir() -> dict[str, Path]:
    idx = {}
    for bucket in FRAMES.iterdir():
        if bucket.is_dir():
            for d in bucket.iterdir():
                if d.is_dir():
                    idx[d.name] = d
    return idx


def load_frame(path: Path) -> np.ndarray:
    im = Image.open(path).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
    x = np.asarray(im, dtype=np.float32) / 255.0
    return (x - IMNET_MEAN) / IMNET_STD


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--limit", type=int, default=0,
                    help="stop after N clips (smoke test)")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    a.out_root.mkdir(parents=True, exist_ok=True)

    split = json.loads((_ROOT / "data/splits/cfc26kenai_id.json").read_text())
    stems = sorted({e["video_file"][:-5]
                    for k in ("train", "val", "test") for e in split[k]})
    recs = {r["stem"]: r for r in build_cfc26_clip_records(
        wanted_stems=set(stems), crossings_csv=CFC26 / "crossings.csv",
        metadata_root=CFC26 / "metadata_jsons",
        kymo_root=CFC26 / "kymographs_lad_layout")}
    frame_dirs = stem_to_frame_dir()

    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14",
                           verbose=False).to(device).half().eval()

    done = skipped = missing = 0
    for si, stem in enumerate(stems):
        out_npy = a.out_root / f"{stem}.npy"
        if out_npy.exists():
            skipped += 1
            continue
        if stem not in frame_dirs or stem not in recs:
            print(f"!! no frames/record for {stem}", flush=True)
            missing += 1
            continue
        fdir = frame_dirs[stem]
        native = float(recs[stem]["frame_rate"])
        step = max(1, int(round(native / TARGET_FPS)))
        n_native = len(list(fdir.glob("*.png")))
        keep = list(range(0, n_native, step))

        feats = []
        with torch.no_grad():
            for b0 in range(0, len(keep), a.batch):
                idxs = keep[b0:b0 + a.batch]
                imgs = np.stack([
                    load_frame(fdir / f"{stem}_{i:06d}.png") for i in idxs])
                x = torch.from_numpy(imgs).permute(0, 3, 1, 2).half().to(device)
                out = model.forward_features(x)
                cls = out["x_norm_clstoken"]                    # (B, 768)
                patch = out["x_norm_patchtokens"].mean(dim=1)   # (B, 768)
                feats.append(torch.cat([cls, patch], dim=1).float().cpu())
        arr = torch.cat(feats).numpy().astype(np.float16)        # (T', 1536)
        np.save(out_npy, arr)
        (a.out_root / f"{stem}.json").write_text(json.dumps({
            "eff_fps": native / step, "step": step,
            "n_native": n_native, "n_frames": int(arr.shape[0]),
        }))
        done += 1
        if done % 25 == 0 or si == len(stems) - 1:
            print(f"{done} extracted / {skipped} skipped / {missing} missing "
                  f"({si + 1}/{len(stems)} seen)", flush=True)
        if a.limit and done >= a.limit:
            print(f"--limit {a.limit} reached", flush=True)
            break
    print(f"DONE: {done} extracted, {skipped} skipped, {missing} missing",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
