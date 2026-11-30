"""Supplement section "F-cap interval approaches": the four ways of turning a capped clip into a label,
the band each one gives, and what training a counter on each one does to upstream nMNE.

The four approaches (label on an F-cap clip -> what the trainer reads):

  none          T / t_F extrapolation, round(s * T / t_F) + kings per direction
                (extrapolated_expert_*_count_per_clip). A number, no interval. Arm adfg11k_count_ttf.
  Bernoulli     independent Bernoulli seconds, MLE Beta(2.27, 3.62) prior on p, 95 % predictive band
                (m95lo, m95hi). Arm adfg11k_interval_bernoulli_mle.
  conformal     the flat-prior Bernoulli band widened by q-hat times its own width (q-hat = 1.0, fitted on
                136 CVe cap-hit train clips), [wlo, whi]. wlo clamps to 0 on 87 % of clips, so the hinge
                keeps the Bernoulli floor: (lo, whi). Arm adfg11k_interval_conformal (the paper's ADFG-11k interval arm).
  clustered     Thomas-process ABC band, geometric cluster sizes, pi rising with density, 95 %
                (tlo, thi). Arm adfg11k_interval_clustered.
  clustered mean  no interval either: the count loss on the same Thomas process's predictive MEAN (tmean)
                instead of T / t_F (--fcap-point thomas_mean). Arms adfg11k_count_tailfill (pairs
                adfg11k_count_ttf) and adfg574_count_tailfill (pairs adfg574_count_ttf). Hatched in the training figure.

Every interval arm is adfg11k_interval_conformal's recipe on tier_full(_bands).json with only --band-bounds changed.
Collapsed seeds (v2_runs' zero-collapse rule) are excluded, as in every v3 figure.

Outputs  figures/paper/ci-approaches-bands.pdf      four stacked band panels on the 259 CVe cap-hit clips,
                                                    ordered by the time left after the 5th mark (tau, as in
                                                    fig7_fcap_bands_orderings.py; ties by the flat-prior mean)
         figures/paper/ci-approaches-training.pdf   (a) test nMNE (upstream), (b) split F-cap / other test clips
         paper/data/fig_ci_approaches.json          every number the supplement text and table quote

Run:  python figures/code/fig_ci_approaches.py
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import LADS_REPO

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import fig7_fcap_bands as F7  # noqa: E402
from fig7_fcap_bands_orderings import minute_ticks  # noqa: E402
import arms as V  # noqa: E402
import eval_count as ec  # noqa: E402
from paper_style import (  # noqa: E402
    COL_WIDTH_IN, CSV_PATH, DATA_DIR, FONT, FULL_WIDTH_IN, MODEL_COLORS, panel_title, paper_frame, save,
)

SPLIT = Path(f"{LADS_REPO}/data/splits/tier_full_bands.json")
NUMBERS_OUT = Path(DATA_DIR) / "fig_ci_approaches.json"
INK, MISS = F7.INK, F7.MISS

COLORS = {"none": MODEL_COLORS["null"], "bernoulli": MODEL_COLORS["alternative"],
          "conformal": MODEL_COLORS["linear"], "clustered": MODEL_COLORS["chosen"]}

# (key, colour key, tick label, training set, arm)
ARMS = [
    ("none",          "none",      "none\n($T/t_F$)",          V.ADFG11K, "adfg11k_count_ttf"),
    ("clustered_mean", "clustered", "clustered\nmean",         V.ADFG11K, "adfg11k_count_tailfill"),
    ("bernoulli",     "bernoulli", "Bernoulli\nMLE",           V.ADFG11K, "adfg11k_interval_bernoulli_mle"),
    ("conformal",     "conformal", "conformal",                V.ADFG11K, "adfg11k_interval_conformal"),
    ("clustered",     "clustered", "clustered",                V.ADFG11K, "adfg11k_interval_clustered"),
    ("none",          "none",      "none",                     V.ADFG574, "adfg574_count_ttf"),
    ("clustered_mean", "clustered", "clustered mean",          V.ADFG574, "adfg574_count_tailfill"),
    ("conformal",     "conformal", "conformal",                V.ADFG574, "adfg574_interval_conformal"),
    ("bernoulli",     "bernoulli", "Bernoulli\nMLE",           V.ADFG574, "adfg574_interval_bernoulli_mle"),
    ("clustered",     "clustered", "clustered",                V.ADFG574, "adfg574_interval_clustered"),
]


# ----------------------------------------------------------------------------------------------------------
# bands on the 259 CVe cap-hit clips
# ----------------------------------------------------------------------------------------------------------

def band_models(df: pd.DataFrame, qhat: float) -> tuple[list[dict], np.ndarray]:
    models, y = F7.build_models(df)
    by = {m["stem"]: m for m in models}
    lo, hi = df.exact_lo.to_numpy(float), df.exact_hi.to_numpy(float)
    w = np.maximum(hi - lo, 1.0)
    wlo, whi = np.maximum(lo - qhat * w, 0.0), hi + qhat * w     # make_bands.conformal_band
    ext = df.point_est.to_numpy(float)                            # == extrapolated_expert total (asserted)
    return [
        dict(key="none", title="(a) No interval: $T/t_F$ extrapolation of the marked fish",
             mean=ext, lo=None, hi=None),
        dict(key="bernoulli", title="(b) Independent Bernoulli seconds, MLE Beta prior, 95 %",
             mean=by["fcap-band-bernoulli-mle"]["mean"], lo=by["fcap-band-bernoulli-mle"]["lo95"],
             hi=by["fcap-band-bernoulli-mle"]["hi95"]),
        dict(key="conformal", title="(c) Conformal widening of the flat-prior Bernoulli band, Bernoulli floor",
             mean=by["fcap-band-bernoulli-flat"]["mean"], lo=lo, hi=whi, full_lo=wlo),
        dict(key="clustered", title="(d) Clustered arrivals (Thomas process), 95 %",
             mean=by["fcap-band-clustered"]["mean"], lo=by["fcap-band-clustered"]["lo95"],
             hi=by["fcap-band-clustered"]["hi95"]),
    ], y


def band_stats(m: dict, y: np.ndarray) -> dict:
    s = dict(sum_mean=int(round(float(np.sum(m["mean"])))), sum_cve=int(round(float(y.sum()))),
             mae=round(float(np.mean(np.abs(m["mean"] - y))), 1))
    s["mean_over_cve_pct"] = round(100 * s["sum_mean"] / s["sum_cve"] - 100, 1)
    if m["lo"] is not None:
        inb = (m["lo"] <= y) & (y <= m["hi"])
        s.update(cov95=round(100 * float(inb.mean()), 1), n95=int(inb.sum()),
                 width95=round(float(np.median(m["hi"] - m["lo"])), 1),
                 above=int((y > m["hi"]).sum()), below=int((y < m["lo"]).sum()))
    if "full_lo" in m:
        inf = (m["full_lo"] <= y) & (y <= m["hi"])
        s.update(full_cov95=round(100 * float(inf.mean()), 1),
                 full_zero_floor_pct=round(100 * float((m["full_lo"] == 0).mean()), 1),
                 full_width95=round(float(np.median(m["hi"] - m["full_lo"])), 1))
    return s


def draw_bands(models: list[dict], y: np.ndarray, tau: np.ndarray) -> tuple[plt.Figure, dict]:
    """Four stacked band panels, one slot per clip, clips ordered by `tau` (seconds left after the 5th mark).

    The x ticks sit on the boundary before the first clip with at least m minutes left (m = 0..9), and a light
    vertical line at each boundary runs through all four panels, so the uneven tick spacing reads as how many
    clips fall in each minute. Returns the figure and the minute -> clip-rank map."""
    n = len(y)
    x = np.arange(n)
    pos, labels, ranks = minute_ticks(tau)
    bounds = pos - 0.5
    ymax = 1.25 * max(float(np.max(m["hi"])) for m in models if m["hi"] is not None)
    fig, axes = plt.subplots(len(models), 1, figsize=(FULL_WIDTH_IN - 0.02, 1.85 * len(models) + 0.35),
                             sharex=True, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.03)
    for ax, m in zip(axes, models):
        c = COLORS[m["key"]]
        if m["lo"] is not None:
            ax.fill_between(x, m["lo"], m["hi"], step="mid", color=F7._shade(c, 0.55), lw=0, zorder=2)
            inb = (m["lo"] <= y) & (y <= m["hi"])
        else:
            inb = np.ones(n, bool)
        ax.plot(x, m["mean"], color=c if m["key"] != "none" else INK, lw=1.1, drawstyle="steps-mid", zorder=3)
        ax.scatter(x[inb], y[inb], s=6, color=INK if m["lo"] is not None else "#9a9a9a", lw=0, zorder=5)
        ax.scatter(x[~inb], y[~inb], s=13, marker="x", color=MISS, lw=0.9, zorder=5)
        paper_frame(ax, ylab="fish in clip", grid_axis="y")
        ax.set_yscale("function", functions=(lambda v: np.log10(np.maximum(v, 0) + 1), lambda u: 10 ** u - 1))
        ax.set_yticks(F7.FISH_TICKS)
        ax.set_yticklabels([f"{t:,}" for t in F7.FISH_TICKS])
        ax.yaxis.set_minor_locator(mticker.NullLocator())
        ax.set_ylim(2.5, ymax)
        ax.set_xlim(-1.5, n + 0.5)
        for b in bounds[1:]:
            ax.axvline(b, color="#d9d9d9", lw=0.6, zorder=0)
        panel_title(ax, m["title"])
    axes[-1].set_xticks(bounds)
    axes[-1].set_xticklabels(labels)
    # two lines: a one-line label is wider than the page and would shrink the whole figure in print
    axes[-1].set_xlabel(f"{n} $F$-cap-hit clips with a CVe count, ordered by minutes left after the 5th marked fish\n"
                        f"(tick $m$: first clip with at least $m$ minutes left)")
    handles = [Line2D([], [], color=INK, lw=1.1), Patch(color="#d4d4d4", lw=0),
               Line2D([], [], marker="o", ls="none", color=INK, markersize=3.2, markeredgewidth=0),
               Line2D([], [], marker="x", ls="none", color=MISS, markersize=4.4, markeredgewidth=0.9)]
    labels = ["label / predictive mean", "95 % band (panel colour)", "CVe inside band", "CVe outside band"]
    axes[0].legend(handles, labels, loc="upper left", ncol=2)
    return fig, ranks


# ----------------------------------------------------------------------------------------------------------
# training: test nMNE (upstream) per approach
# ----------------------------------------------------------------------------------------------------------

def training_numbers(cap_stems: set[str]) -> pd.DataFrame:
    reg = V.v2_runs.discover(V.RUNS, family="v3")
    rows = []
    for key, ckey, tick, ts, arm in ARMS:
        for r in reg[reg.arm == arm].itertuples():
            P = pd.read_csv(Path(r.dir) / "test_predictions_final.csv")
            m = P.stem.isin(cap_stems).to_numpy()
            f = lambda Q: ec.nmne_upstream(Q.pred_up, Q.true_up, Q.pred_dn, Q.true_dn)  # noqa: E731
            rows.append(dict(key=key, trainset=ts, arm=arm, seed=int(r.seed), status=r.status,
                             nMNE_up=f(P), nMNE_up_fcap=f(P[m]), nMNE_up_other=f(P[~m]),
                             nMAE=float(r.test_nMAE), n_fcap=int(m.sum())))
    return pd.DataFrame(rows)


def summarise(T: pd.DataFrame) -> dict:
    out = {}
    for (ts, arm), g in T[T.status == "kept"].groupby(["trainset", "arm"], sort=False):
        d = {"key": g.key.iloc[0], "seeds": g.seed.tolist(), "n": len(g),
             "collapsed_seeds": T[(T.arm == arm) & (T.status != "kept")].seed.tolist()}
        for c in ("nMNE_up", "nMNE_up_fcap", "nMNE_up_other", "nMAE"):
            d[c] = round(float(g[c].mean()), 3)
            d[c + "_sd"] = round(float(g[c].std()), 3) if len(g) > 1 else None
        out[f"{ts}/{arm}"] = d
    return out


def draw_training(T: pd.DataFrame) -> plt.Figure:
    K = T[(T.status == "kept") & (T.trainset == V.ADFG11K)]
    order = [a for a in ARMS if a[3] == V.ADFG11K]
    # drawn ~7.9 in wide (prints at ~0.87x) so the two default-size panel titles fit side by side
    fig, axes = plt.subplots(1, 2, figsize=(7.85, 3.2), layout="constrained",
                             gridspec_kw=dict(width_ratios=[1, 1.12]), sharey=True)
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.02)
    rng = np.random.default_rng(0)

    def bars(ax, xs, col, arm, ckey, hatch):
        g = K[K.arm == arm]
        v = g[col].to_numpy(float)
        c = COLORS[ckey]
        ax.bar(xs, v.mean(), width=0.7, color=F7._shade(c, 0.35), edgecolor=c, lw=0.8,
               hatch=hatch, zorder=2)
        ax.scatter(xs + rng.uniform(-0.13, 0.13, len(v)), v, s=11, color=INK, lw=0, zorder=4)

    hatch = lambda key: "///" if key == "clustered_mean" else None  # noqa: E731
    ax = axes[0]
    for i, (key, ckey, tick, ts, arm) in enumerate(order):
        bars(ax, i, "nMNE_up", arm, ckey, hatch(key))
    ax.set_xticks([])
    ax.set_xlabel("all 597 test clips")
    panel_title(ax, "(a) ADFG-11k counters, whole test set")

    ax = axes[1]
    n_fcap = int(K.n_fcap.iloc[0])
    gap = len(order) + 0.8
    for i, (key, ckey, tick, ts, arm) in enumerate(order):
        bars(ax, i, "nMNE_up_fcap", arm, ckey, hatch(key))
        bars(ax, i + gap, "nMNE_up_other", arm, ckey, hatch(key))
    ax.set_xticks([(len(order) - 1) / 2, gap + (len(order) - 1) / 2])
    ax.set_xticklabels([f"{n_fcap} $F$-capped test clips", f"{597 - n_fcap} other test clips"])
    panel_title(ax, "(b) the same counters, split by test clip")

    names = {"none": "no interval ($T/t_F$ count)", "clustered_mean": "no interval (clustered mean)",
             "bernoulli": "Bernoulli, MLE prior",
             "conformal": "conformal", "clustered": "clustered (Thomas)"}
    handles = [Patch(facecolor=F7._shade(COLORS[a[1]], 0.35), edgecolor=COLORS[a[1]], hatch=hatch(a[0]))
               for a in order]
    # above the canvas (save() crops to the tight bbox): matplotlib's "outside upper center" overlapped the titles
    fig.legend(handles, [names[a[0]] for a in order], loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)

    lo = min(K[["nMNE_up", "nMNE_up_fcap", "nMNE_up_other"]].min().min(), -0.1) - 0.04
    hi = max(K[["nMNE_up", "nMNE_up_fcap", "nMNE_up_other"]].max().max(), 0.1) + 0.04
    for j, ax in enumerate(axes):
        paper_frame(ax, ylab="test nMNE (upstream)" if j == 0 else None, grid_axis="y")
        ax.axhline(0, color=INK, lw=0.8, zorder=3)
        ax.set_ylim(lo, hi)
    return fig


def main() -> int:
    split = json.loads(SPLIT.read_text())
    qhat = float(split["label_qhat"])
    tr = pd.DataFrame(split["train"])
    tb = tr[tr.tier == "band"]
    test = pd.DataFrame(split["test"])
    cap_stems = set(test.video_file[test.fcap == 1].str.replace(".aris", "", regex=False))

    df = F7.load()
    # x order: time left to predict on after the 5th mark (tau = T - (t5 + 1) whole seconds), least first;
    # ties (same second) keep load()'s flat-prior-mean order
    assert (df.tau == (df["T"] - df.n_trials).clip(lower=0)).all(), "tau is not the seconds left after the 5th mark"
    df = df.sort_values(["tau", "N_mean"], kind="stable").reset_index(drop=True)
    ann = pd.read_csv(CSV_PATH, low_memory=False, usecols=[
        "video_file", "extrapolated_expert_upstream_count_per_clip", "extrapolated_expert_downstream_count_per_clip"])
    ann["clip"] = ann.video_file.str.replace(".aris", "", regex=False)
    ann["ext"] = ann.extrapolated_expert_upstream_count_per_clip + ann.extrapolated_expert_downstream_count_per_clip
    ann = ann[ann["clip"].isin(df["clip"])]
    assert ann.groupby("clip").ext.nunique().max() == 1      # duplicate CSV rows agree on the label
    chk = df.merge(ann[["clip", "ext"]].drop_duplicates("clip"), on="clip", how="left", validate="one_to_one")
    assert np.array_equal(chk.ext.to_numpy(float), df.point_est.to_numpy(float)), "point_est != training label"

    models, y = band_models(df, qhat)
    numbers = {"n_clips": len(df), "label_qhat": qhat, "label_qhat_n": split["label_qhat_n"],
               "bands": {m["key"]: band_stats(m, y) for m in models}}
    # the same four bands on the 2,484 ADFG-11k train band clips the hinge actually reads (no CVe there)
    numbers["train_band_clips"] = {
        "n": len(tb),
        "median_width": {"bernoulli_mle": float(np.median(tb.m95hi - tb.m95lo)),
                         "conformal_lo_whi": float(np.median(tb.whi - tb.lo)),
                         "conformal_full": float(np.median(tb.whi - tb.wlo)),
                         "clustered": float(np.median(tb.thi - tb.tlo)),
                         "clustered_lo_thi": float(np.median(tb.thi - tb.lo))},
        "median_floor": {"bernoulli_mle": float(np.median(tb.m95lo)), "conformal_lo": float(np.median(tb.lo)),
                         "clustered": float(np.median(tb.tlo))},
        "conformal_zero_floor_pct": round(100 * float((tb.wlo == 0).mean()), 1),
    }
    fig, ranks = draw_bands(models, y, df.tau.to_numpy(float))
    numbers["bands_x_order"] = "tau (seconds left after the 5th mark) ascending, ties by flat-prior N_mean"
    numbers["bands_minute_rank"] = ranks
    numbers["bands_tau_zero_clips"] = int((df.tau == 0).sum())
    numbers["bands_print_scale"] = round(float(save(fig, "ci-approaches-bands", FULL_WIDTH_IN)), 3)
    plt.close(fig)

    T = training_numbers(cap_stems)
    numbers["training"] = summarise(T)
    numbers["training_per_seed"] = T.round(4).to_dict(orient="records")
    test_df = pd.read_csv(Path(V.v2_runs.discover(V.RUNS, family="v3").query("arm == 'adfg11k_count_ttf'").dir.iloc[0])
                          / "test_predictions_final.csv")
    net = test_df.true_up - test_df.true_dn
    numbers["fcap_test_net_up_share_pct"] = round(100 * float(net[test_df.stem.isin(cap_stems)].sum() / net.sum()), 1)
    fig = draw_training(T)
    numbers["training_print_scale"] = round(float(save(fig, "ci-approaches-training", FULL_WIDTH_IN)), 3)
    plt.close(fig)

    NUMBERS_OUT.write_text(json.dumps(numbers, indent=2))
    print(json.dumps({k: v for k, v in numbers.items() if k != "training_per_seed"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
