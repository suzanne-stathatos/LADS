"""Workshop drafts for the season figure's wording: same data, same panels, different framing.

Variant A  labels only: legend rewritten as train -> test with the paper's S-ID / S-OOD terms, the
           x-axis names the training set, tick 0 says "counter", the reference line named in the
           legend as the LADS-trained counter (LADS S-ID).
Variant B  A plus a two-line heading stating the design, a bracket under the axis separating the
           counter from the box detectors, a square marker for the counter rung, and the reference
           line labelled inside the panels.

Variant C  A plus the square counter marker and BOTH directions of the LADS-trained counter
           (ADFG-11k-mass-sampled, one seed; A and B keep adfg11k_count_ttf, 3 seeds): the
           purple dashed line (LADS -> LADS test, S-ID) and a cyan dashed line (LADS -> CFC26-Kenai
           test, S-OOD, results/training_runs/*_v3_adfg11k_count_ttf_on_CFC26kenai_seed*), so colour stays
           "which test set" and dashing stays "trained on LADS".

Variant D  the box ladder alone: C without the LADS-trained counter's lines, which moved to
           fig_cross_season.py when the figure was split in two (2026-09-28).

Outputs figures/drafts/2018_to_2021_season_variant{A,B,C,D}.png. Nothing here touches the paper
figure or the paper repo.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import LADS_REPO

import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_2018_to_2021_season as F  # noqa: E402
import arms as V  # noqa: E402
from paper_style import FONT, FULL_WIDTH_IN, PAD_IN, panel_title, paper_frame, _text_artists  # noqa: E402

OUT = Path(f"{LADS_REPO}/figures/drafts")
GREY = "#555555"
TOL, TOL_KEY = 0.1, "\u00b10.1 error"       # reference band drawn on every panel (user, 2026-09-28)


def tolerance_lines(ax, metric):
    """Dashed lines at +-TOL; nMAE cannot go negative, so it gets the +TOL line only."""
    for k, y in enumerate((TOL, -TOL) if metric != "nMAE" else (TOL,)):
        ax.axhline(y, color="#6b6b6b", lw=0.9, ls=(0, (4, 2.5)), zorder=1.5,
                   label=TOL_KEY if k == 0 else None)
# The LADS-trained counter: ADFG-11k with uniform sampling (adfg11k_count_ttf), seeds 0-2 (user's call
# 2026-10-28; until then ADFG-11k-mass-sampled, seed 1 only). Both of its directions -- on the
# LADS test and on the CFC26 test -- come from the same per-seed checkpoint (model_best_nMAE.pt).
LADS_ARM_RUN = "kymograph_density_scaleup_10568train_246val_7epochs_3e-04lr_v3_adfg11k_count_ttf_seed{seed}"
LADS_ON_CFC26 = ("kymograph_density_scaleup_10568train_246val_7epochs_3e-04lr"
                 "_v3_adfg11k_count_ttf_on_CFC26kenai_seed{seed}")
LADS_SEEDS = (0, 1, 2)
REF_CFC26_KEY = "LADS-trained counter on CFC26 test"


def lads_counter_on_cfc26(id_truth):
    """The LADS-trained counter (adfg11k_count_ttf, best-nMAE checkpoints) on the 2018 bucket."""
    import numpy as np, pandas as pd
    rows = []
    for seed in LADS_SEEDS:
        p = F.LAD / "results" / "training_runs" / LADS_ON_CFC26.format(seed=seed) / "test_predictions_final.csv"
        d = F._read(p, False).sort_values("stem")
        t = d.set_index("stem")[["true_up", "true_dn"]]
        assert set(t.index) == set(id_truth.index) and np.allclose(t.loc[id_truth.index], id_truth), \
            f"LADS->CFC26 seed{seed}: not the ladder's 2018 bucket"
        rows.append(dict(seed=seed, **F.score(d)))
    return pd.DataFrame(rows)


def lads_counter_on_lads(v3):
    """The same checkpoint on the 597-clip LADS v3 test."""
    import pandas as pd
    rows = []
    for seed in LADS_SEEDS:
        d = pd.read_csv(F.LAD / "results" / "training_runs" / LADS_ARM_RUN.format(seed=seed) / "test_predictions_final.csv")
        d = d[d["stem"].isin(v3)]
        assert set(d["stem"]) == v3, f"LADS counter seed{seed}: not the whole v3 test bucket"
        rows.append(dict(seed=seed, **F.score(d)))
    return pd.DataFrame(rows)


def draw(variant: str, tab, status, paper: bool = False, axes=None):
    """Draw one variant. With `axes` (one per panel) it paints into them and returns the legend
    entries as (handles, labels) instead of making, saving and closing its own figure -- this is how
    fig_season_combined.py stacks variant D over the cross-season bars."""
    ticks = [t for _, t in F.RUNGS]
    tick_status = {F.TICK[r]: F.slot_state(status, r) for r, _ in F.RUNGS}
    landed = {b: [F.TICK[r] for r, _ in F.RUNGS if status[(r, b)] == F.LANDED] for b in (F.ID, F.OOD)}
    drawn = tab[(tab.status == F.LANDED) & (tab.rung != "reference")]
    g = drawn.groupby(["tick", "bucket"])
    mean, sd = g.mean(numeric_only=True), g.std(numeric_only=True)
    ref = tab[tab.rung == "reference"]
    n = {b: (int(drawn[drawn.bucket == b]["n"].iloc[0]) if landed[b] else 0) for b in (F.ID, F.OOD)}
    ref_cfc26 = None
    if variant == "C":
        id_truth = F.id_frame("kymograph", 1).sort_values("stem").set_index("stem")[["true_up", "true_dn"]]
        ref_cfc26 = lads_counter_on_cfc26(id_truth)
        ref = lads_counter_on_lads(F.v3_test_stems())      # C: the same mass-sampled checkpoint in-season

    xlab = "box annotations per track (training)"
    tick_text = ["0\ncounter"] + ticks[1:]
    external = axes is not None
    if not external:
        fig_h = F.FIG_H + (0.55 if variant == "B" else 0.25)
        fig, axes = plt.subplots(*F.LAYOUT, figsize=(FULL_WIDTH_IN + 0.02, fig_h), layout="constrained")
        axes = axes.ravel()
        fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03, wspace=0.05, hspace=0.08)

    for i, (ax, (metric, title)) in enumerate(zip(axes, F.PANELS)):
        bottom = True if external else i >= len(F.PANELS) - F.LAYOUT[1]
        F._ladder_axis(ax, ticks, tick_status)
        ax.set_xticklabels(tick_text, fontsize=FONT["tick"])
        for bucket, color in ((F.ID, F.C_ID), (F.OOD, F.C_OOD)):
            F._series(ax, mean, sd, ticks, landed[bucket], bucket, metric, color, bucket)
            if variant in ("B", "C", "D") and "0" in landed[bucket]:      # the counter rung as a square
                ax.plot([0], [mean.loc[("0", bucket), metric]], marker="s", ms=6.2, color=color,
                        markeredgecolor="black", markeredgewidth=0.35, ls="none", zorder=5)
        m, s = ref[metric].mean(), ref[metric].std()
        c_ref = F.C_OOD if variant == "C" else F.C_REF        # C: dashed = LADS-trained, colour = test set
        band = metric != "nMNE"   # (a): pooled image-L-R nMNE is ill-conditioned; a +-SD band floods the panel
        if band and len(ref) > 1 and variant != "D":
            ax.axhspan(m - s, m + s, color=c_ref, alpha=0.13, lw=0, zorder=1)
        if variant != "D":   # D = the box ladder alone; the LADS counter lives in fig_cross_season
            ax.axhline(m, color=c_ref, lw=1.2, ls="--", zorder=2, label=F.REF_KEY)
        if ref_cfc26 is not None:
            m2, s2 = ref_cfc26[metric].mean(), ref_cfc26[metric].std()
            if band and len(ref_cfc26) > 1:
                ax.axhspan(m2 - s2, m2 + s2, color=F.C_ID, alpha=0.13, lw=0, zorder=1)
            ax.axhline(m2, color=F.C_ID, lw=1.2, ls="--", zorder=2, label=REF_CFC26_KEY)
        if metric != "nMAE":
            ax.axhline(0, color="black", lw=0.8, zorder=1)
        tolerance_lines(ax, metric)
        # one row of panels: the long x label goes under the middle panel only (three copies collide)
        mid = (i == len(F.PANELS) // 2) if (external or F.LAYOUT[0] == 1) else bottom
        paper_frame(ax, ylab=f"test {F.YLAB[metric]}", grid_axis="y", xlab=xlab if mid else None)
        panel_title(ax, title)
        F._slot_labels(ax, ticks, tick_status)
        if variant == "B" and bottom:
            # bracket under the ticks: the counter alone, the detectors together
            tr = ax.get_xaxis_transform()
            y0, y1 = -0.19, -0.235
            for x0, x1, text in ((0.65, 7.35, "YOLOv5 box detectors (detect, ByteTrack, line-of-interest count)"),):
                ax.plot([x0, x0, x1, x1], [y0, y1 + 0.015, y1 + 0.015, y0], transform=tr, clip_on=False,
                        color=GREY, lw=0.8, solid_capstyle="butt")
                ax.text(0.5 * (x0 + x1), y1, text, transform=tr, ha="center", va="top",
                        fontsize=FONT["annot"] - 2, color=GREY, clip_on=False)
            ax.xaxis.labelpad = 26

    if variant == "B" and not external:
        fig.suptitle("All ladder models are trained on CFC26-Kenai 2018 with the box budget on the x-axis,\n"
                     "then tested in-season (S-ID) and on LADS 2021 (S-OOD). Dashed: the LADS-trained counter, in-season (S-ID).",
                     fontsize=FONT["annot"] - 0.5, color="black", linespacing=1.35)

    h, lab = axes[0].get_legend_handles_labels()
    by = dict(zip(lab, h))
    want = [(F.ID, f"trained CFC26-Kenai 2018 → tested CFC26-Kenai 2018 test, S-ID  ({n[F.ID]} clips)"),
            (F.OOD, f"trained CFC26-Kenai 2018 → tested LADS 2021 test, S-OOD  ({n[F.OOD]} clips)"),
            (F.REF_KEY, ("trained LADS 2021 → tested LADS 2021 test, S-ID reference  (the counter, 0 boxes)"
                         if variant != "C" else "trained LADS 2021 → tested LADS 2021 test, S-ID  (ADFG-11k-mass-sampled counter, 1 seed)")),
            (REF_CFC26_KEY, "trained LADS 2021 → tested CFC26-Kenai 2018 test, S-OOD  (ADFG-11k-mass-sampled counter, 1 seed)")]
    want.append((TOL_KEY, TOL_KEY))
    want = [(k, v) for k, v in want if k in by]
    if external:
        return [by[k] for k, _ in want], [v for _, v in want]
    fig.legend([by[k] for k, _ in want], [v for _, v in want], loc="outside lower left", ncol=1,
               fontsize=FONT["legend"], frameon=False, handlelength=1.8, handletextpad=0.6,
               borderaxespad=0.3)
    if paper:     # the adopted layout (variant C since 2026-09-28): figures/paper/<STEM>.pdf/.png
        from paper_style import save
        save(fig, F.STEM, FULL_WIDTH_IN)
        plt.close(fig)
        return Path(F.FIGURES_DIR if hasattr(F, "FIGURES_DIR") else ".") / f"{F.STEM}.pdf"
    OUT.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    p = OUT / f"2018_to_2021_season_variant{variant}.png"
    fig.savefig(p, bbox_inches="tight", pad_inches=PAD_IN, dpi=200, bbox_extra_artists=_text_artists(fig))
    bb = fig.get_tightbbox(fig.canvas.get_renderer(), bbox_extra_artists=_text_artists(fig))
    print(f"wrote {p}  (prints at {FULL_WIDTH_IN / (bb.width + 2 * PAD_IN):.2f}x)")
    plt.close(fig)
    return p


def main() -> int:
    tab, status = F.load()
    for v in ("A", "B", "C", "D"):
        draw(v, tab, status)
    return 0


if __name__ == "__main__":
    sys.exit(main())
