"""A worked example of the Kolmogorov-Smirnov uniformity test on two CVe clips (supplement, fig:ks-example).

Companion to fig_uniformity.py, which histograms the per-clip p-values. This figure shows what one of those
p-values measures. For each of two clips it draws the crossing times as ticks along the bottom, the empirical
CDF staircase of t/T, the diagonal that uniform arrivals would follow, and the largest vertical gap D between
them. Panel (a) is a clip whose fish bunch (small p, rejects); panel (b) a clip whose fish are spread out
(large p, does not reject). Both have between N_RANGE fish so the steps can be counted by eye.

The jittered times and p-values are exactly the ones fig_uniformity.py / analysis_temporal.py compute: same
seed, same order of random draws. In that script every jitter draw happens before any Monte Carlo draw, so
stopping after the jitter loop reproduces its p-values. check() asserts the pooled rejection rate and the
clip count against paper/data/fig_uniformity.json.

Inputs   latex/fish_stats/  (load_clips / load_events)
         paper/data/fig_uniformity.json  (to check against)
Outputs  figures/paper/ks-example.pdf / .png
         paper/data/fig_ks_example.json

Run (seconds):
  python figures/code/fig_ks_example.py
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import LADS_REPO

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

FS = Path(f"{LADS_REPO}/latex/fish_stats")
# fish_stats has its own paper_style.py, so this directory must come first on the path or that one shadows it
sys.path.insert(0, str(FS))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402  (paper_style selects the Agg backend)
from scipy import stats  # noqa: E402

from fish_stats_common import load_clips, load_events  # noqa: E402
from paper_style import COL_WIDTH_IN, DATA_DIR, MODEL_COLORS, SERIES, save  # noqa: E402

plt.rcdefaults()                       # matplotlib defaults for text and style
plt.rcParams["pdf.fonttype"] = 42      # embed TrueType so the PDF text stays searchable

STEM = "ks-example"
NUMBERS_OUT = Path(DATA_DIR) / "fig_ks_example.json"
REF = Path(DATA_DIR) / "fig_uniformity.json"

SEED = 20260915          # analysis_temporal.py / fig_uniformity.py
MIN_N = 5                # fig_uniformity.py
ALPHA = 0.05
N_RANGE = (8, 15)        # example clips hold this many fish: enough steps to show a shape, few enough to count
P_KEEP_TARGET = 0.6      # the non-rejecting example is the clip in N_RANGE whose p is closest to this

C_DATA = SERIES["cve"]           # the CVe clicks (brown, as everywhere else)
C_NULL = MODEL_COLORS["null"]    # uniform arrivals, the null hypothesis (grey)
C_GAP = "black"                  # the statistic D
LEGEND_H = 0.28                  # share of the figure height kept below the panels: x label + two-row legend


def jittered_times() -> dict:
    """fig_uniformity.run()'s first loop: frame -> jittered seconds, same seed and draw order."""
    rng = np.random.default_rng(SEED)
    clips = load_clips().set_index("clip")
    events = load_events()
    out = {}
    for clip, g in events.groupby("clip", observed=True):
        fps, T = float(g["fps"].iloc[0]), float(g["T_s"].iloc[0])
        order = np.argsort(g["t_frame"].to_numpy(), kind="stable")
        fr = g["t_frame"].to_numpy().astype(int)[order]
        t_jit = np.clip(np.sort(fr / fps + rng.uniform(0, 1.0 / fps, size=len(fr))), 0, T)
        out[clip] = dict(u=t_jit / T, T=T, n=len(fr), camera=str(clips.loc[clip, "camera"]))
    return out


def ks(u: np.ndarray) -> tuple[float, tuple[float, float, float], float]:
    """D, the segment (x, y_low, y_high) where it is attained, and p, for u against Uniform(0, 1)."""
    u = np.sort(u)
    n = len(u)
    i = np.arange(1, n + 1)
    d_plus = i / n - u             # staircase above the diagonal, just after each jump
    d_minus = u - (i - 1) / n      # diagonal above the staircase, just before each jump
    if d_plus.max() >= d_minus.max():
        k = int(d_plus.argmax())
        D, seg = float(d_plus[k]), (float(u[k]), float(u[k]), (k + 1) / n)
    else:
        k = int(d_minus.argmax())
        D, seg = float(d_minus[k]), (float(u[k]), k / n, float(u[k]))
    p = float(stats.kstest(u, "uniform").pvalue)
    assert abs(D - float(stats.kstest(u, "uniform").statistic)) < 1e-12
    return D, seg, p


def check(df: pd.DataFrame) -> None:
    ref = json.loads(REF.read_text())
    assert len(df) == ref["n_clips"], (len(df), ref["n_clips"])
    got = round(100 * float((df.p < ALPHA).mean()), 1)
    assert abs(got - ref["ks_reject_pct"]) < 0.11, (got, ref["ks_reject_pct"])
    assert abs(float(df.p.median()) - ref["ks_median_p"]) < 1e-3, (float(df.p.median()), ref["ks_median_p"])


def fmt_p(p: float) -> str:
    return "$p < 0.001$" if p < 0.001 else f"$p = {p:.2f}$"


def panel(ax, u: np.ndarray, D: float, seg: tuple, p: float, letter: str) -> None:
    u = np.sort(u)
    n = len(u)
    x = np.r_[0.0, u, 1.0]
    y = np.r_[0.0, np.arange(1, n + 1) / n, 1.0]
    ax.plot([0, 1], [0, 1], ls="--", color=C_NULL, lw=1.2, label="uniform arrivals", zorder=2)
    ax.step(x, y, where="post", color=C_DATA, lw=1.6, label="fraction crossed", zorder=3)
    ax.plot(u, np.zeros(n), ls="none", marker="|", color=C_DATA, ms=8, mew=1.3, clip_on=False,
            label="crossing times", zorder=4)
    xs, y0, y1 = seg
    ax.plot([xs, xs], [y0, y1], color=C_GAP, lw=2.2, solid_capstyle="butt", label="largest gap $D$", zorder=5)
    above = y1 > xs + 1e-12 and abs(y0 - xs) < 1e-12      # staircase above the diagonal at the gap
    ax.annotate(f"$D = {D:.2f}$", (xs, 0.5 * (y0 + y1)), xytext=(5 if above else -5, 0),
                textcoords="offset points", ha="left" if above else "right", va="center", zorder=6)
    ax.text(0.97, 0.04, f"$n = {n}$ fish", ha="right", va="bottom", transform=ax.transAxes) if above or D < 0.3 \
        else ax.text(0.04, 0.96, f"$n = {n}$ fish", ha="left", va="top", transform=ax.transAxes)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])      # short labels: the panels' edge ticks sit close together
    ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.set_title(f"({letter}) {fmt_p(p)}")


def main() -> int:
    times = jittered_times()
    rows = []
    for clip, v in times.items():
        if v["n"] < MIN_N:
            continue
        D, seg, p = ks(v["u"])
        rows.append(dict(clip=clip, camera=v["camera"], n=v["n"], D=D, seg=seg, p=p))
    df = pd.DataFrame(rows)
    check(df)

    cand = df[df.n.between(*N_RANGE)]
    a = cand.loc[cand.p.idxmin()]                              # bunched: rejects
    b = cand.loc[(cand.p - P_KEEP_TARGET).abs().idxmin()]      # spread out: does not reject

    fig, axes = plt.subplots(1, 2, figsize=(COL_WIDTH_IN, 2.7), layout="constrained", sharey=True)
    fig.get_layout_engine().set(rect=(0, LEGEND_H, 1, 1 - LEGEND_H))   # bottom strip stays free for the legend
    for ax, row, letter in zip(axes, (a, b), "ab"):
        panel(ax, times[row["clip"]]["u"], row["D"], row["seg"], row["p"], letter)
    axes[0].set_ylabel("fraction of fish crossed")
    handles, labels = axes[0].get_legend_handles_labels()
    order = ["crossing times", "fraction crossed", "uniform arrivals", "largest gap $D$"]
    hl = dict(zip(labels, handles))
    fig.legend([hl[k] for k in order], order, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2,
               frameon=False, handlelength=1.6, columnspacing=1.2, borderaxespad=0.2)
    # One x label for both panels, centred between them and placed just under their tick labels. supxlabel
    # anchors at the figure bottom whatever the layout rect says, so it would land on top of the legend.
    fig.canvas.draw()                                   # run the layout so the panels' positions are final
    x_mid = 0.5 * (axes[0].get_position().x0 + axes[1].get_position().x1)
    fig.text(x_mid, LEGEND_H - 0.01, "fraction of clip elapsed", ha="center", va="top",
             fontsize=plt.rcParams["axes.labelsize"])
    scale = save(fig, STEM, COL_WIDTH_IN)
    plt.close(fig)

    nums = {"min_n": MIN_N, "n_range": list(N_RANGE), "p_keep_target": P_KEEP_TARGET,
            "print_scale": round(float(scale), 3)}
    for key, row in (("a_rejects", a), ("b_keeps", b)):
        nums[key] = dict(clip=str(row["clip"]), camera=row["camera"], n=int(row["n"]), D=round(float(row["D"]), 4),
                         p=float(f"{row['p']:.3g}"), gap_at_fraction=round(float(row["seg"][0]), 4))
    NUMBERS_OUT.write_text(json.dumps(nums, indent=2))
    print(f"wrote {NUMBERS_OUT}")
    print(json.dumps(nums, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
