"""How the two training sets are made up, by the count each clip trains on.

This is the picture behind every argument about label imbalance on this corpus, and the one the
mass sampler is aimed at. Both training sets look almost the same by CLIP: about four clips in ten
hold no fish and three quarters hold five or fewer. They look nothing alike by FISH: the handful of
clips with 100 or more carry most of the fish in the set. A uniform epoch therefore spends its
gradient on the clips that carry almost none of the signal.

  columns   the two training sets: CVe-574 (574 clips, labels = the annotator's clicks) and ADFG-11k
            (10,568 clips, labels = CVe where the clip has it, else the F-cap extrapolation, i.e.
            label_source cve_else_fcap, what adfg11k_count_ttf trains on)
  rows      the same set counted two ways: its CLIPS, then its FISH
Reading down a column is the point: the clip pie and the fish pie of one set disagree almost
completely. Colour runs cool to warm with the count, so a blue pie is a set of near-empty clips and
a red one is a set where the fish are concentrated.

The count is the clip's own TRAINING LABEL, not its tier, so the buckets say what the model is asked
to predict. That is why the empty bucket here (4,399 clips of ADFG-11k) is not the 4,515 quoted
elsewhere: 4,515 is the 'empty' TIER, the clips with no expert marks at all, while this
counts clips whose training label is exactly zero. Both are correct and they measure different
things.

Buckets are arms.DENSITY_BINS, the same ones the v3 result figures use.

Inputs   data/splits/tier_cve.json, data/splits/tier_full.json
         the season CSV, for the per-clip F-cap extrapolation
Outputs  figures/paper/trainset-counts.pdf / .png
         paper/data/fig_trainset_counts.json

Run:
  python figures/code/fig_trainset_counts.py
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import LADS_REPO

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402  (paper_style selects the Agg backend)
from matplotlib.patches import Patch  # noqa: E402

from paper_style import COL_WIDTH_IN, CSV_PATH, DATA_DIR, save  # noqa: E402  (paths + print-scale check only)

plt.rcdefaults()                       # matplotlib defaults for text and style (2026-10-12); the RAMP palette stays
plt.rcParams["pdf.fonttype"] = 42

STEM = "trainset-counts"
NUMBERS_OUT = Path(DATA_DIR) / "fig_trainset_counts.json"
ROOT = Path(f"{LADS_REPO}")

# (lo, hi, label); the v3 result figures' DENSITY_BINS, written as closed integer ranges.
BUCKETS = [(0, 0, "0"), (1, 5, "1–5"), (6, 25, "6–25"), (26, 100, "26–100"),
           (101, 10 ** 9, "100+")]
# Cool to warm (ColorBrewer RdYlBu, reversed): empty clips blue, the densest red. The ramp is
# ordered, so the wedges read as a scale, and the hue shift says which end of it a wedge sits at.
RAMP = ["#2c7bb6", "#abd9e9", "#ffffbf", "#fdae61", "#d7191c"]


def _ink(hex_color: str) -> str:
    """Black or white label, whichever has more contrast on this wedge."""
    r, g, b = (int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5))
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in (r, g, b)]
    return "black" if (0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]) > 0.32 else "white"
SETS = [("CVe-574", "data/splits/tier_cve.json", "cve"),
        ("ADFG-11k", "data/splits/tier_full.json", "cve_else_fcap")]


def extrapolated() -> dict[str, float]:
    """Per-clip F-cap-extrapolated total, the label a clip without an CVe count trains on."""
    csv.field_size_limit(10 ** 8)
    out = {}
    with open(CSV_PATH) as fh:
        for r in csv.DictReader(fh):
            vf = (r.get("video_file") or "").strip()
            if not vf:
                continue

            def f(k):
                try:
                    return float((r.get(k) or 0) or 0)
                except ValueError:
                    return 0.0
            out[vf] = (f("extrapolated_expert_upstream_count_per_clip")
                       + f("extrapolated_expert_downstream_count_per_clip"))
    return out


def bucket_of(n: float) -> str:
    for lo, hi, lab in BUCKETS:
        if lo <= n <= hi:
            return lab
    return BUCKETS[-1][2]


def compose(path: str, source: str, ex: dict[str, float]) -> dict:
    train = json.loads((ROOT / path).read_text())["train"]
    clips = {lab: 0 for _, _, lab in BUCKETS}
    fish = {lab: 0.0 for _, _, lab in BUCKETS}
    for r in train:
        n = (r["cve_up"] + r["cve_dn"]) if (source == "cve" or r["has_cve"]) \
            else ex.get(r["video_file"], 0.0)
        b = bucket_of(n)
        clips[b] += 1
        fish[b] += n
    return dict(n_clips=len(train), n_fish=round(sum(fish.values())),
                clips=[clips[lab] for _, _, lab in BUCKETS],
                fish=[round(fish[lab]) for _, _, lab in BUCKETS])


def draw_pie(ax, values, title):
    v = np.array(values, dtype=float)
    share = 100 * v / v.sum()
    wedges, _ = ax.pie(v, colors=RAMP, startangle=90, counterclock=False,
                       wedgeprops=dict(linewidth=0.6, edgecolor="white"))
    last_out = None
    for i, (w, s) in enumerate(zip(wedges, share)):
        if s < 0.35:
            continue
        deg = (w.theta1 + w.theta2) / 2
        ang = np.deg2rad(deg)
        inside = s >= 7
        if inside:
            r = 0.62
        else:
            # two slivers side by side put their labels on top of each other; step the second out
            r = 1.3 if (last_out is not None and abs(deg - last_out) < 22) else 1.16
            last_out = deg
        ax.text(r * np.cos(ang), r * np.sin(ang), f"{s:.0f}%",
                ha="center", va="center", color=_ink(RAMP[i]) if inside else "black")
    # outside labels sit past the wedge edge: give the axes room so they clear the title (same limits on every pie)
    ax.set_xlim(-1.42, 1.42)
    ax.set_ylim(-1.42, 1.42)
    ax.set_title(title)
    ax.set_aspect("equal")


def main() -> int:
    ex = extrapolated()
    data = {name: compose(path, src, ex) for name, path, src in SETS}

    # 2x2 grid: columns are the two training sets, rows are the two ways of counting one set.
    # Sized for a single column, tall enough that the pies are limited by the column width rather
    # than by the row height; too short and the figure carries white margins LaTeX scales up.
    fig, axes = plt.subplots(2, 2, figsize=(3.6, 4.9), layout="constrained")
    letters = [["a", "b"], ["c", "d"]]
    for col, (name, _, _) in enumerate(SETS):
        d = data[name]
        draw_pie(axes[0, col], d["clips"], f"({letters[0][col]}) {name}\n{d['n_clips']:,} clips")
        draw_pie(axes[1, col], d["fish"], f"({letters[1][col]}) {name}\n{d['n_fish']:,} fish")
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    handles = [Patch(facecolor=c, edgecolor="white", linewidth=0.6, label=lab)
               for c, (_, _, lab) in zip(RAMP, BUCKETS)]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, title="fish in the clip")

    scale = save(fig, STEM, COL_WIDTH_IN)
    plt.close(fig)
    data["print_scale"] = round(float(scale), 3)
    data["note"] = ("counts are each clip's own training label; the empty bucket is therefore not the "
                    "'empty' tier (4,515 clips of ADFG-11k have no expert marks at all)")
    NUMBERS_OUT.write_text(json.dumps(data, indent=2))
    print(f"wrote {NUMBERS_OUT}\n")
    for name, _, _ in SETS:
        d = data[name]
        print(f"{name}: {d['n_clips']:,} clips, {d['n_fish']:,} fish")
        for (_, _, lab), c, f in zip(BUCKETS, d["clips"], d["fish"]):
            print(f"   {lab:>7}  {c:>6,} clips ({100 * c / d['n_clips']:5.1f}%)   "
                  f"{f:>9,} fish ({100 * f / d['n_fish']:5.1f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
