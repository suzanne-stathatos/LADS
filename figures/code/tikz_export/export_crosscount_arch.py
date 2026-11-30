"""Export the image and curve inputs of fig:crosscount (figures/tikz/crosscount_arch.tex), the CrossCount
architecture diagram. Until 2026-11-13 the figure was a Google-Slides export (figures/CrossCount2.pdf).

The clip is the one the slide used, CH_2021-06-19_030004 (Channel, v3 TEST, CVe 6 up / 3 down, see
fig_updown_example.py). Nothing is recomputed here, the inputs are that script's outputs:

  <paper repo>/figures/updown_example/<stem>_{xt,yt}.png        native space-time images (one column per frame)
  figures/paper/updown_example/<stem>_<arm>_seed<s>.npz   per-frame model output (CVe-574 count arm, prior init)

Written to <paper repo>/figures/tikz/data/:
  crosscount_arch_xt.png, crosscount_arch_yt.png   the images shrunk to WIDTH_PX columns. Columns are MAX-pooled
                                                   (a mean would wash out the one-frame-wide streaks), rows kept.
  crosscount_arch_density.dat                      t_min, up, dn = the head's per-frame output as it is (0..1).
                                                   Runs of near-zero frames are thinned to their end points.
  crosscount_arch_meta.json                        clip, arm, seed, predicted and CVe counts

Run:
  python figures/code/tikz_export/export_crosscount_arch.py
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[3]))
from paths import LADS_PAPER, LADS_REPO

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(f"{LADS_PAPER}")
IMG_DIR = REPO / "figures" / "updown_example"
NPZ_DIR = Path(f"{LADS_REPO}/figures/paper/updown_example")
OUT_DEFAULT = REPO / "figures" / "tikz" / "data"
STEM = "crosscount_arch"
CLIP = "CH_2021-06-19_030004"
ARM = "cve574_count_prior"
SEED = 1                 # the seed fig_updown_example.py draws
WIDTH_PX = 1576          # 4728 native columns / 3
FLOOR = 2e-3             # per-frame output below this is drawn as part of the flat baseline


def shrink(path: Path, width: int) -> Image.Image:
    a = np.asarray(Image.open(path).convert("RGB"))
    k = int(round(a.shape[1] / width))
    w = (a.shape[1] // k) * k
    return Image.fromarray(a[:, :w].reshape(a.shape[0], w // k, k, 3).max(axis=2))


def thin(t: np.ndarray, *ys: np.ndarray) -> np.ndarray:
    """Keep a frame if any series is above FLOOR there or at a neighbour, plus the two clip ends."""
    hot = np.zeros(len(t), bool)
    for y in ys:
        hot |= y > FLOOR
    keep = hot | np.roll(hot, 1) | np.roll(hot, -1)
    keep[[0, -1]] = True
    return np.flatnonzero(keep)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=OUT_DEFAULT)
    args = ap.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    for kind in ("xt", "yt"):
        im = shrink(IMG_DIR / f"{CLIP}_{kind}.png", WIDTH_PX)
        im.save(out / f"{STEM}_{kind}.png", optimize=True)
        print(kind, im.size)

    d = np.load(NPZ_DIR / f"{CLIP}_{ARM}_seed{SEED}.npz")
    t, up, dn, fps = d["t_s"], d["pred_up"].astype(float), d["pred_dn"].astype(float), float(d["fps"])
    idx = thin(t, up, dn)
    with (out / f"{STEM}_density.dat").open("w") as fh:
        fh.write("t_min up dn\n")
        for i in idx:
            fh.write(f"{t[i] / 60:.5f} {up[i]:.4f} {dn[i]:.4f}\n")
    meta = {"clip": CLIP, "arm": ARM, "seed": SEED, "fps_model": fps, "duration_min": float(t[-1] / 60),
            "pred_up": float(up.sum() / fps), "pred_dn": float(dn.sum() / fps),
            "cve_up": int(len(d["clicks_up"])), "cve_dn": int(len(d["clicks_dn"])),
            "rows_written": int(len(idx)), "rows_total": int(len(t))}
    (out / f"{STEM}_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(meta)


if __name__ == "__main__":
    main()
