"""Per-camera nMNE resolved to the recording day: how much of a camera's number is one bad day.

fig_per_camera.py gives one number per camera over the whole test bucket. That number hides
whether an arm is steadily biased on a camera or is being carried by a handful of days, and the
two are different claims about the model. This figure resolves each camera onto a real calendar
axis, so the May-August span of the v3 test bucket is drawn to scale and the recording gaps stay
visible as gaps rather than being closed up by an ordinal tick.

WHAT IS PLOTTED. Exactly one arm per training set: the plain point arm, the one whose whole
supervision is a count loss on point targets. Three lines, one question -- what does the CORPUS
buy, day to day -- with the split, the loss form, the cadence and the seed numbers held fixed
across them.

WHY NOT EVERY ARM. Every supervision form beyond plain point targets was only ever trained on
ADFG-11k: the two 574-clip sets have a point arm and nothing else. Drawing all landed arms and
pooling them by training set therefore put a mean over seven supervision forms (orange) beside two
single runs (green and blue), which is not a comparison. The arms are selected here by the rule
`variant == trainset`, which is the three plain point arms and nothing else, so an arm that lands
later with extra supervision on the 11k corpus does not silently rejoin this figure.

The shaded ribbon is the min-max over the arm's kept seeds, so it is the same quantity on all
three lines and reading a gap between lines against it is meaningful.

WHICH CELLS ARE DROPPED. A (camera, day) cell holds a handful of clips, so its net movement can be
one or two fish and its nMNE is then a division by something near zero. Cells whose absolute net
movement is under NET_FLOOR fish are left out and counted in the panel title instead. The axis is
clipped at +-YCLIP and anything past it is drawn at the edge as an open marker, so a clipped point
is never mistaken for a value.

READ THE TWO FAR-CAMERA PANELS AS FISH, NOT RATIOS. RightFar's whole-bucket net movement is 39
fish over 27 days and LeftFar's is 128 over 30, one to four net fish on a typical day. A one-fish
net day with a three-fish error is nMNE 3 there. The swings on those panels measure how few fish
were present, not how the models differ.

Inputs   results/training_runs/*_v3_*_seed*/  via figures/code/arms.py
Outputs  figures/paper/camera_day.pdf / .png
         paper/data/camera_day.csv   (one row per arm, seed, camera and day, dropped ones too)

Run:
  python figures/code/fig_camera_day.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

import arms as V  # noqa: E402
import eval_count as ec  # noqa: E402  (arms puts the repo root on sys.path)
from paper_style import DATA_DIR, FONT, FULL_WIDTH_IN, paper_frame, save  # noqa: E402

NET_FLOOR = 1.0      # fish of |net movement| below which a (camera, day) nMNE is not a ratio
YCLIP = 3.0          # the axis limit; points past it are drawn at the edge, open


def point_arms(L: V.Loaded) -> list[V.Arm]:
    """The plain point arm of each training set: the one whose name IS its training set."""
    return [a for a in V.ARMS if a.variant == a.trainset and a.key in L.preds]


def cell_rows(L: V.Loaded, arms: list[V.Arm]) -> pd.DataFrame:
    """One row per (arm, seed, camera, day). Seeds are kept apart so the ribbon can be their
    min-max; L.preds concatenates them, which would average the seeds away before they are seen."""
    rows = []
    for a in arms:
        for r in L.reg[L.reg["arm"] == a.key].itertuples():
            P = pd.read_csv(Path(r.dir) / "test_predictions_final.csv")
            P["day"] = P["stem"].str.extract(r"_(\d{4}-\d{2}-\d{2})_")[0]
            left = P["camera"].map(ec.KENAI_UPSTREAM_IS_LEFT).astype(bool).values
            P["zl"], P["zr"] = ec.cfc26_left_right(P["true_up"], P["true_dn"], left)
            P["hl"], P["hr"] = ec.cfc26_left_right(P["pred_up"], P["pred_dn"], left)
            for (cam, day), g in P.groupby(["camera", "day"]):
                # upstream-oriented; within ONE camera this equals the CFC26 image-oriented
                # value (numerator and denominator flip sign together), so only the label changes
                nmne = ec.nmne_upstream(g["pred_up"], g["true_up"], g["pred_dn"], g["true_dn"])
                rows.append(dict(name=V.display_name(a), tag=a.tag, arm=a.key,
                                 trainset=a.trainset, seed=r.seed, camera=cam, day=day,
                                 nMNE=nmne, net=float((g["zl"] - g["zr"]).sum()), clips=len(g),
                                 fish=float((g["true_up"] + g["true_dn"]).sum())))
    return pd.DataFrame(rows)


def main() -> None:
    L = V.load()
    arms = point_arms(L)
    cells = cell_rows(L, arms)
    cells["readable"] = cells["net"].abs() >= NET_FLOOR
    Path(DATA_DIR).mkdir(parents=True, exist_ok=True)
    cells.to_csv(Path(DATA_DIR) / "camera_day.csv", index=False)

    size = V.group_sizes(L, "camera")
    order = list(size.sort_values("fish", ascending=False).index)

    fig, axes = plt.subplots(len(order), 1, figsize=(FULL_WIDTH_IN, 1.42 * len(order) + 1.0),
                             sharex=True)
    for ax, cam in zip(axes, order):
        sub = cells[(cells["camera"] == cam) & cells["readable"]]
        for a in arms:
            g = sub[sub["arm"] == a.key]
            if g.empty:
                continue
            st = g.groupby("day")["nMNE"].agg(["mean", "min", "max"]).reset_index()
            x = pd.to_datetime(st["day"])
            y = st["mean"].clip(-YCLIP, YCLIP)
            col = V.DISTINCT_TRAINSET_COLORS[a.trainset]
            n = len(L.seeds[a.key])
            if n > 1:
                ax.fill_between(x, st["min"].clip(-YCLIP, YCLIP), st["max"].clip(-YCLIP, YCLIP),
                                color=col, alpha=0.18, lw=0, zorder=1)
            ax.plot(x, y, "-o", ms=3.0, lw=1.1, color=col, markeredgecolor="black",
                    markeredgewidth=0.25, zorder=3,
                    label=f"{V.display_name(a)}, {n} seed{'s' if n != 1 else ''}")
            over = st["mean"].abs() > YCLIP
            if over.any():
                ax.plot(x[over.values], y[over.values], "o", ms=5.5, mfc="white", mec=col,
                        mew=1.2, zorder=4)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_ylim(-YCLIP - 0.35, YCLIP + 0.35)
        ax.set_yticks([-3, -1.5, 0, 1.5, 3])
        c = cells[cells["camera"] == cam].groupby("day").agg(net=("net", "first"),
                                                             clips=("clips", "first"),
                                                             fish=("fish", "first"))
        keep = int((c["net"].abs() >= NET_FLOOR).sum())
        paper_frame(ax, ylab="nMNE (upstream)", grid_axis="y")
        ax.set_title(f"{cam} — {int(c['clips'].sum())} clips, {int(c['fish'].sum())} fish, "
                     f"net upstream {size.loc[cam, 'net_up']:+.0f} over {len(c)} days; "
                     f"{len(c) - keep} days dropped (|net| < {NET_FLOOR:.0f} fish)",
                     fontsize=FONT["panel_title"] - 0.5, loc="left", pad=3)

    axes[-1].xaxis.set_major_locator(mdates.MonthLocator())
    axes[-1].xaxis.set_minor_locator(mdates.DayLocator(bymonthday=(1, 8, 15, 22)))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %-d"))
    axes[-1].set_xlabel("recording day, 2021 (calendar axis: gaps are recording gaps)",
                        fontsize=FONT["label"])

    V.legend_below(fig, axes[-1], ncol=3, y=-0.92, fontsize=8.2, source=axes[0])
    fig.text(0.5, 1.003, "the plain point arm of each training set, so only the corpus differs;  "
             f"ribbon = seed min-max;  open marker = clipped at ±{YCLIP:.0f}",
             ha="center", va="bottom", fontsize=FONT["annot"] - 0.5, color="#4a4a4a")
    fig.tight_layout()
    fig.subplots_adjust(hspace=0.42)
    # (status footer removed from the figure on request 2026-09-28; V.inflight_report still prints it)
    save(fig, "camera_day")

    print("  arms drawn: " + ", ".join(f"{V.display_name(a)} ({len(L.seeds[a.key])} seeds)"
                                       for a in arms))
    days = cells.groupby(["camera", "day"])["net"].first()
    drop = days.abs().lt(NET_FLOOR).groupby("camera").sum()
    print(f"  days dropped per camera (|net| < {NET_FLOOR:.0f} fish): "
          + "  ".join(f"{c} {int(drop[c])}" for c in order))


if __name__ == "__main__":
    main()
