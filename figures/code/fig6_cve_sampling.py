"""Figure 6 (fig:sampling): CVe sampling and the coverage it produces.

Replaces the Slides collage figures/cve-annotation-sampling.pdf, which pasted four matplotlib panels from
scripts/plot_aris_download_plan_fcap_adjusted.py (week / count bucket) and dataset_analysis.py
plot_cve_coverage + plot_cve_coverage_by_hour (camera / hour) at 2-4 pt type. This draws the same four
quantities at print size (one figure*, \textwidth) straight from the current annotation CSV.

Definitions (same as the old scripts unless noted):
  * CVe-annotated clip: total_upstream_count_CVE != -1 or total_downstream_count_CVE != -1.
  * expert-counted clip: both total_expert_reviewed_{up,down}stream_count != -1.
  * week bin: (start_date.date - 2021-05-16) // 7 days, 14 bins (0..13).
  * count buckets on the clip total up+down: 0, 1-2, 3-10, 11-30, 31+; "raw" uses the expert counts,
    "F-cap-adjusted" uses extrapolated_expert_{up,down}stream_count_per_clip (= raw on non-cap-hit clips).
  * Denominators. Panels (a), (c), (d) use the whole corpus (22,534 clips; week, camera and hour are clip
    properties) and all CVe clips; panel (b) and tab:count_samples need an expert count, so they use the
    22,511 expert-counted clips and the 1,744 CVe clips among them. The old figure's "1744 / 22499" also
    dropped 12 expert-counted rows whose video_file cell is empty; they are clips (they carry ADFG files),
    so they are kept here.

Outputs  figures/paper/cve-annotation-sampling.{pdf,png}
         paper/data/tab_count_samples.csv         (the recomputed tab:count_samples, raw and F-cap bucketing)
Run      python figures/code/fig6_cve_sampling.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import ScaledTranslation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_style import (CAMERA_ORDER, CAMERA_SHORT, CSV_PATH, DATA_DIR, FONT, FULL_WIDTH_IN,  # noqa: E402
                         SERIES, paper_frame, save)

SEASON_START = pd.Timestamp("2021-05-16")
N_WEEKS = 14
BUCKET_EDGES = [-0.5, 0.5, 2.5, 10.5, 30.5, np.inf]
BUCKET_NAMES = ["0", "1-2", "3-10", "11-30", "31+"]
C_ALL, C_CVE, C_EXP = SERIES["all"], SERIES["cve"], SERIES["raw"]
FCAP_HATCH = "////"


def panel_title(ax, text):
    """Plain default matplotlib title."""
    ax.set_title(text)


_LEGENDS: list = []     # (axes, handles, labels, ncol): drawn under each panel by legends_below()


def legends_below(fig):
    """Each panel's legend sits under its x-axis label (anchored a fixed distance below the axes, so
    constrained layout makes room): inside the axes, the right-hand share axis drew over it."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for ax, handles, labels, ncol in _LEGENDS:
        drop_in = (ax.get_window_extent(r).y0 - ax.xaxis.label.get_window_extent(r).y0) / fig.dpi + 0.05
        ax.legend(handles, labels, loc="upper center", ncol=ncol, bbox_to_anchor=(0.5, 0),
                  bbox_transform=ax.transAxes + ScaledTranslation(0, -drop_in, fig.dpi_scale_trans))


SHARE_YMAX = 16     # right-axis range shared by (b), (c), (d); (a) peaks at 19% and gets its own


def share_axis(ax, x, pct, ymax=SHARE_YMAX, label="CVe share (right)", ylabel="CVe share (%)"):
    """Right-hand axis with the CVe share of each bin as a black line; every panel carries one."""
    ax2 = ax.twinx()
    ax2.plot(x, pct, color="black", lw=1.0, marker="o", ms=3, label=label, zorder=5)
    ax2.set_ylim(0, ymax)
    ax2.set_ylabel(ylabel)
    return ax2


def load() -> pd.DataFrame:
    df = pd.read_csv(CSV_PATH, low_memory=False)
    up, dn = df["total_expert_reviewed_upstream_count"], df["total_expert_reviewed_downstream_count"]
    df["has_expert"] = (up != -1) & (dn != -1)
    df["has_cve"] = (df["total_upstream_count_CVE"] != -1) | (df["total_downstream_count_CVE"] != -1)
    t = pd.to_datetime(df["start_date"])
    df["week"] = (t.dt.normalize() - SEASON_START).dt.days // 7
    df["hour"] = t.dt.hour
    df["raw_total"] = up + dn
    df["fcap_total"] = (df["extrapolated_expert_upstream_count_per_clip"]
                        + df["extrapolated_expert_downstream_count_per_clip"])
    assert df["week"].between(0, N_WEEKS - 1).all(), df["week"].describe()
    return df


def bucket(n: pd.Series) -> pd.Series:
    return pd.cut(n, BUCKET_EDGES, labels=BUCKET_NAMES)


def bucket_table(E: pd.DataFrame, col: str) -> pd.DataFrame:
    """Corpus / CVe clips per count bucket on column `col`, restricted to expert-counted clips E."""
    corpus = bucket(E[col]).value_counts().reindex(BUCKET_NAMES).astype(int)
    cve = bucket(E.loc[E.has_cve, col]).value_counts().reindex(BUCKET_NAMES).astype(int)
    t = pd.DataFrame({"corpus": corpus, "corpus_pct": 100 * corpus / corpus.sum(),
                      "cve": cve, "cve_pct": 100 * cve / cve.sum(), "sampled_pct": 100 * cve / corpus})
    t.index.name = "bucket"
    return t


# ----------------------------------------------------------------------------------------------- panels
def panel_week(ax, df):
    w_all = df.groupby("week").size().reindex(range(N_WEEKS), fill_value=0)
    w_cve = df[df.has_cve].groupby("week").size().reindex(range(N_WEEKS), fill_value=0)
    n_cve, n_all = int(df.has_cve.sum()), len(df)
    x = np.arange(N_WEEKS)
    ax.bar(x, w_all.values, width=0.8, color=C_ALL, label=f"full corpus ({n_all:,} clips)")
    ax.bar(x, w_cve.values, width=0.8, color=C_CVE,
           label=f"CVe sample ({n_cve:,} clips, {100 * n_cve / n_all:.1f}%)")
    ax.set_xticks(x)
    ax.set_xticklabels([(SEASON_START + pd.Timedelta(days=7 * i)).strftime("%-d %b") for i in x],
                       rotation=90)
    ax.set_xlim(-0.6, N_WEEKS - 0.4)
    ax.set_ylim(0, w_all.max() * 1.1)
    paper_frame(ax, "week of season (bin start, 2021)", "clips", grid_axis="y")
    ax2 = share_axis(ax, x, 100 * w_cve.values / w_all.values, 32)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    _LEGENDS.append((ax, h1 + h2, l1 + l2, 1))
    panel_title(ax, "(a) Clips by week of season")
    return w_all, w_cve


def panel_buckets(ax, df):
    E = df[df.has_expert]
    T = {k: bucket_table(E, c) for k, c in (("raw", "raw_total"), ("fcap", "fcap_total"))}
    x = np.arange(len(BUCKET_NAMES))
    w = 0.26
    layout = [("raw", "corpus", -1.0), ("raw", "cve", 0.0), ("fcap", "corpus", 1.0)]
    for key, pop, off in layout:
        ax.bar(x + off * w, T[key][pop].values, w, color=C_ALL if pop == "corpus" else C_CVE,
               hatch=FCAP_HATCH if key == "fcap" else None, edgecolor="white", linewidth=0.4)
    ax.set_yscale("log")
    ax.set_ylim(10, 1e5)
    ax.set_xticks(x)
    ax.set_xticklabels(BUCKET_NAMES)
    ax.set_xlim(-0.6, len(BUCKET_NAMES) - 0.4)
    paper_frame(ax, "fish per clip", "clips (log)", grid_axis="y")
    panel_title(ax, "(b) Clips by count bucket")
    n_e, n_s = len(E), int(E.has_cve.sum())
    ax2 = share_axis(ax, x, T["fcap"]["sampled_pct"].values, ylabel="CVe share, F-cap-adj. (%)")
    handles = [Patch(facecolor=C_ALL, label=f"corpus (n={n_e:,})"),
               Patch(facecolor=C_CVE, label=f"CVe (n={n_s:,})"),
               Patch(facecolor="white", edgecolor="black", linewidth=0.6, hatch=FCAP_HATCH,
                     label="F-cap-adj. count"),
               ax2.get_lines()[0]]
    _LEGENDS.append((ax, handles, [h.get_label() for h in handles], 2))
    return T


def panel_camera(ax, df):
    g = df.groupby("camera").agg(all=("has_cve", "size"), expert=("has_expert", "sum"),
                                 cve=("has_cve", "sum")).reindex(CAMERA_ORDER)
    g["cve_pct"] = 100 * g.cve / g["all"]
    x = np.arange(len(CAMERA_ORDER))
    w = 0.27
    ax.bar(x - w, g["all"], w, color=C_ALL, label="all clips")
    ax.bar(x, g["expert"], w, color=C_EXP, label="with ADFG count")
    ax.bar(x + w, g["cve"], w, color=C_CVE, label="with CVe count")
    ax.set_xticks(x)
    ax.set_xticklabels([CAMERA_SHORT[c] for c in CAMERA_ORDER])
    ax.set_xlim(-0.6, len(CAMERA_ORDER) - 0.4)
    ax.set_ylim(0, g["all"].max() * 1.1)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v / 1000:g}k" if v else "0")
    paper_frame(ax, "camera", "clips", grid_axis="y")
    ax2 = share_axis(ax, x, g.cve_pct.values)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    _LEGENDS.append((ax, h1 + h2, l1 + l2, 2))
    panel_title(ax, "(c) Clips per camera")
    return g


def panel_hour(ax, df):
    g = df.groupby("hour").agg(all=("has_cve", "size"), cve=("has_cve", "sum")).reindex(range(24), fill_value=0)
    g["cve_pct"] = 100 * g.cve / g["all"]
    x = np.arange(24)
    ax.bar(x, g["all"], 0.8, color=C_ALL, label="all clips")
    ax.bar(x, g["cve"], 0.8, color=C_CVE, label="CVe sample")
    ax.set_ylim(0, g["all"].max() * 1.1)
    ax.set_xlim(-0.6, 23.6)
    ax.set_xticks(np.arange(0, 24, 3))
    ax.set_xticks(x, minor=True)
    paper_frame(ax, "hour of day (clip start)", "clips", grid_axis="y")
    ax2 = share_axis(ax, x, g.cve_pct.values)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    _LEGENDS.append((ax, h1 + h2, l1 + l2, 2))
    panel_title(ax, "(d) Clips by hour of day")
    return g


def main() -> int:
    df = load()
    # drawn wider than \textwidth (prints at ~0.9x) so the default-size text and the legends under each panel fit
    fig = plt.figure(figsize=(FULL_WIDTH_IN / 0.9, 7.4), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.04, h_pad=0.06, wspace=0.03, hspace=0.05)
    rows = fig.add_gridspec(2, 1, height_ratios=[1, 1])
    top = rows[0].subgridspec(1, 2, width_ratios=[1.0, 1.15])
    bot = rows[1].subgridspec(1, 2, width_ratios=[1.15, 1.0])
    ax_a, ax_b = fig.add_subplot(top[0]), fig.add_subplot(top[1])
    ax_c, ax_d = fig.add_subplot(bot[0]), fig.add_subplot(bot[1])

    w_all, w_cve = panel_week(ax_a, df)
    T = panel_buckets(ax_b, df)
    g_cam = panel_camera(ax_c, df)
    g_hr = panel_hour(ax_d, df)
    legends_below(fig)
    scale = save(fig, "cve-annotation-sampling", FULL_WIDTH_IN)
    plt.close(fig)

    # ---- numbers quoted by the caption / text / tab:count_samples ----------------------------------------
    n_all, n_cve = len(df), int(df.has_cve.sum())
    n_exp, n_cve_exp = int(df.has_expert.sum()), int((df.has_cve & df.has_expert).sum())
    n_novf = int(df["video_file"].isna().sum())
    print(f"\ncorpus {n_all:,} clips; expert-counted {n_exp:,}; CVe {n_cve:,} ({100 * n_cve / n_all:.2f}% of corpus), "
          f"{n_cve_exp:,} with expert counts ({100 * n_cve_exp / n_exp:.2f}% of expert-counted); "
          f"{n_novf} expert-counted rows have an empty video_file (old denominator {n_exp - n_novf:,})")
    print(f"F-cap flag set on {int((df.fcap_correction_applied == 1).sum()):,} clips; CVe & cap-hit "
          f"{int((df.has_cve & (df.fcap_correction_applied == 1)).sum())}, CVe & not cap-hit & expert "
          f"{int((df.has_cve & (df.fcap_correction_applied != 1) & df.has_expert).sum())}, CVe & no expert "
          f"{int((df.has_cve & ~df.has_expert).sum())}")
    wk = pd.DataFrame({"corpus": w_all, "cve": w_cve, "pct": (100 * w_cve / w_all).round(1)})
    print("\nweek bins (all clips):\n" + wk.T.to_string())
    out = []
    for key in ("raw", "fcap"):
        t = T[key].copy()
        t.loc["all"] = [t.corpus.sum(), 100.0, t.cve.sum(), 100.0, 100 * t.cve.sum() / t.corpus.sum()]
        t.insert(0, "bucketing", key)
        out.append(t)
        print(f"\ntab:count_samples, {key} bucketing (expert-counted clips):\n" + t.round(1).to_string())
    Path(DATA_DIR).mkdir(parents=True, exist_ok=True)
    pd.concat(out).to_csv(Path(DATA_DIR) / "tab_count_samples.csv", float_format="%.2f")
    print(f"wrote {Path(DATA_DIR) / 'tab_count_samples.csv'}")
    print("\nper camera:\n" + g_cam.round(2).T.to_string())
    print(f"per-camera CVe share range {g_cam.cve_pct.min():.2f}-{g_cam.cve_pct.max():.2f}%")
    print("\nper hour:\n" + g_hr.round(2).T.to_string())
    print(f"per-hour CVe clips {int(g_hr.cve.min())}-{int(g_hr.cve.max())}, share "
          f"{g_hr.cve_pct.min():.2f}-{g_hr.cve_pct.max():.2f}%, all clips per hour "
          f"{int(g_hr['all'].min())}-{int(g_hr['all'].max())}")
    print(f"\nprint scale {scale:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
