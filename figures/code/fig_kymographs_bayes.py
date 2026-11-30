"""Main-text fig:kymographs_bayes -- the xt and yt bayes kymographs of one LADS clip, stacked.

Matplotlib rebuild (2026-10-22) of the Google Slides export that used to be figures/kymographs_bayes.pdf.
The slide's embedded rasters were matched against every kymograph on disk: they are the full
Channel clip CH_2021-06-16_090009 (xt r = 0.998 on a 256x12 downsample; no other clip above 0.43).

Source: $LADS_DATA/kymographs/Channel/CH_2021-06-16_090009_{xt,yt}.png
        (3-channel bayes posteriors; rows = pixel x / pixel y, columns = ARIS frame; 4721 frames).
Style: matplotlib defaults only (rcParams untouched except pdf.fonttype = 42).

Usage: python figures/code/fig_kymographs_bayes.py [--out-dir DIR]
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import LADS_DATA, LADS_REPO

import argparse
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

matplotlib.rcParams["pdf.fonttype"] = 42

KYMO_DIR = Path(f"{LADS_DATA}/kymographs/Channel")
STEM = "CH_2021-06-16_090009"
OUT_DIR = Path(f"{LADS_REPO}/figures/paper")
FIG_W_IN = 3.4           # drawn near \columnwidth (3.25 in) so default 10 pt text prints at ~10 pt


def load(view: str) -> np.ndarray:
    return np.asarray(Image.open(KYMO_DIR / f"{STEM}_{view}.png").convert("RGB"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    xt, yt = load("xt"), load("yt")
    assert xt.shape[1] == yt.shape[1], (xt.shape, yt.shape)
    n = xt.shape[1]

    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(FIG_W_IN, 2.1),
                             gridspec_kw={"height_ratios": [xt.shape[0], yt.shape[0]]})
    for ax, img, name in zip(axes, (xt, yt), ("xt", "yt")):
        ax.imshow(img, aspect="auto", interpolation="antialiased", extent=(0, n, img.shape[0], 0))
        ax.set_ylabel(name)
        ax.set_yticks([])
    axes[-1].set_xlabel("time (frames)")
    fig.tight_layout()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(args.out_dir / f"kymographs_bayes.{ext}", bbox_inches="tight", dpi=300)
    print("wrote", args.out_dir / "kymographs_bayes.pdf", f"({n} frames)")


if __name__ == "__main__":
    main()
