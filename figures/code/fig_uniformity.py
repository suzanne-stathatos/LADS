"""Evidence that arrival times within a clip are not uniform: the per-clip Kolmogorov-Smirnov results.

The main text reports the pooled number from this test, and this figure is where it comes from. Over the 587
CVe-annotated clips in which the annotator clicked at least five fish, the one-sample KS test against a
uniform distribution rejects on 41 % of clips at p < 0.05, where an actually-uniform process would reject on
5 %.

The single column-width panel is the distribution of the per-clip p-values. Under uniform arrivals these
would themselves be uniform on [0, 1], i.e. flat at the dashed level, with a twentieth of the mass below
0.05. The observed distribution piles up at zero instead.

Since 2026-10-11 that is the whole figure: the former panel (b), the rejection rate by fish count for the
jittered-times test beside a tie-aware Monte Carlo variant, was cut from the supplement. The Monte Carlo
p-values are still computed because check() verifies both pooled fractions against the results that
analysis_temporal.py stored, and the pooled MC rate is still written to the JSON, but nothing draws it.

This recomputes the test rather than reading a summary: it repeats the procedure of
latex/fish_stats/analysis_temporal.py with the same seed and the same random draw order, and asserts that
the pooled fractions match the ones stored in that script's results file.

Inputs   latex/fish_stats/  (load_clips / load_events, and results_temporal.json to check)
Outputs  figures/paper/uniformity-ks.pdf / .png
         paper/data/fig_uniformity.json

Run (~1 min, the Monte Carlo dominates):
  python figures/code/fig_uniformity.py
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
from paper_style import COL_WIDTH_IN, DATA_DIR, save  # noqa: E402  (output path + print-scale check only)

plt.rcdefaults()                       # matplotlib defaults for text and style (2026-10-12)
plt.rcParams["pdf.fonttype"] = 42      # embed TrueType so the PDF text stays searchable

STEM = "uniformity-ks"
NUMBERS_OUT = Path(DATA_DIR) / "fig_uniformity.json"

SEED = 20260915          # analysis_temporal.py
N_KS_MC = 400            # analysis_temporal.py
MIN_N = 5
ALPHA = 0.05



def ks_uniform_D(u: np.ndarray) -> float:
    u = np.sort(u)
    i = np.arange(1, len(u) + 1)
    return float(max((i / len(u) - u).max(), (u - (i - 1) / len(u)).max()))


def run() -> pd.DataFrame:
    """Repeat analysis_temporal.py's uniformity loop, same seed and same order of random draws."""
    rng = np.random.default_rng(SEED)
    clips = load_clips().set_index("clip")
    events = load_events()
    per_clip = {}
    for clip, g in events.groupby("clip", observed=True):
        fps, T = float(g["fps"].iloc[0]), float(g["T_s"].iloc[0])
        order = np.argsort(g["t_frame"].to_numpy(), kind="stable")
        fr = g["t_frame"].to_numpy().astype(int)[order]
        t_jit = np.clip(np.sort(fr / fps + rng.uniform(0, 1.0 / fps, size=len(fr))), 0, T)
        per_clip[clip] = dict(frames=fr, t=t_jit, T=T, n=len(fr),
                              nf=int(clips.loc[clip, "num_frames"]), camera=str(clips.loc[clip, "camera"]))
    rows = []
    for clip, v in per_clip.items():
        n = v["n"]
        if n < MIN_N:
            continue
        p_ks = float(stats.kstest(v["t"] / v["T"], "uniform").pvalue)
        u_raw = v["frames"] / v["nf"]
        D_raw = ks_uniform_D(u_raw)
        sims = np.sort(rng.integers(0, v["nf"], size=(N_KS_MC, n)) / v["nf"], axis=1)
        i = np.arange(1, n + 1)
        D_null = np.maximum((i / n - sims).max(1), (sims - (i - 1) / n).max(1))
        p_mc = float((np.sum(D_null >= D_raw) + 1) / (N_KS_MC + 1))
        rows.append(dict(clip=clip, camera=v["camera"], n=n, p_ks=p_ks, p_mc=p_mc))
    return pd.DataFrame(rows)


def check(u: pd.DataFrame) -> dict:
    """The recomputation has to land on the numbers analysis_temporal.py stored."""
    ref = json.loads((FS / "data" / "results_temporal.json").read_text())["a_uniformity"]
    got = dict(n=len(u), ks=float((u.p_ks < ALPHA).mean()), mc=float((u.p_mc < ALPHA).mean()))
    assert got["n"] == ref["n_clips"], (got["n"], ref["n_clips"])
    for key, stored in (("ks", "ks_jitter"), ("mc", "ks_tie_aware_mc")):
        assert abs(got[key] - ref[stored]["frac_p_lt_05"]) < 5e-3, (key, got[key], ref[stored]["frac_p_lt_05"])
    return ref


def panel_hist(ax, u: pd.DataFrame) -> dict:
    bins = np.linspace(0, 1, 21)
    share = np.histogram(u["p_ks"], bins=bins)[0] / len(u) * 100
    ax.bar(bins[:-1], share, width=np.diff(bins), align="edge", edgecolor="white", zorder=2, label="CVe clips")
    ax.axhline(5, color="k", ls="--", zorder=3, label="uniform arrivals (5%)")
    ax.set_xlim(0, 1)
    ax.set_xlabel("per-clip KS $p$-value")
    ax.set_ylabel("% CVe clips with 5 or more fish")
    ax.set_title("The $p$-values pile up at zero")
    ax.legend(loc="upper right")
    return dict(bin_share_pct=[round(float(s), 2) for s in share],
                first_bin_pct=round(float(share[0]), 1))


def main() -> int:
    u = run()
    ref = check(u)
    fig, ax = plt.subplots(figsize=(COL_WIDTH_IN, 2.6), layout="constrained")
    nums = {"n_clips": int(len(u)), "alpha": ALPHA,
            "ks_reject_pct": round(100 * float((u.p_ks < ALPHA).mean()), 1),
            "mc_reject_pct": round(100 * float((u.p_mc < ALPHA).mean()), 1),
            "ks_median_p": round(float(u.p_ks.median()), 3),
            "camera_day_bootstrap_ci_pct": [round(100 * v, 1) for v in ref["cluster_bootstrap"]["ks_frac_p_lt_05_ci"]]}
    nums["hist"] = panel_hist(ax, u)
    scale = save(fig, STEM, COL_WIDTH_IN)
    plt.close(fig)
    nums["print_scale"] = round(float(scale), 3)
    NUMBERS_OUT.write_text(json.dumps(nums, indent=2))
    print(f"wrote {NUMBERS_OUT}\n")
    print(f"{nums['n_clips']} clips with at least {MIN_N} clicked fish")
    print(f"  reject uniformity at p < {ALPHA}: KS {nums['ks_reject_pct']}%, "
          f"tie-aware MC {nums['mc_reject_pct']}%  (chance alone: {100 * ALPHA:.0f}%)")
    print(f"  median p-value {nums['ks_median_p']}; camera-day bootstrap 95% CI on the KS rate "
          f"{nums['camera_day_bootstrap_ci_pct'][0]}-{nums['camera_day_bootstrap_ci_pct'][1]}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
