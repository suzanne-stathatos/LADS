"""How CVe clicks are matched to ADFG marks, and what the match rate is.

The two annotation protocols record the same fish crossings as two lists of timestamped events. To compare
their timing we pair them one-to-one with the Hungarian algorithm (scipy.optimize.linear_sum_assignment) on
|delta t|, forbidding pairs that disagree on direction or that sit more than the tolerance apart
(scripts/hungarian_match.py). This figure shows the mechanics, how many events the pairing recovers, and the
timing offset it exposes.

  (a) one clip, both timelines, with the matched pairs joined. Chosen automatically: among non-cap-hit clips
      with 12-18 events on each side and at least one unmatched event on each side, the clip whose mean
      offset is closest to the pooled mean, so the example is typical rather than picked.
  (b) share of each side's events that the pairing matches, against the tolerance window. The paper's
      +-10 s is marked. Wider windows recover more pairs and buy it with looser pairs.
  (c) signed offset of every matched pair over all non-cap-hit clips, split at zero by which annotator
      clicked first.

Population: the 1,485 clips that carry both an CVe re-annotation and an ADFG annotation and did NOT hit the
F-cap (cap-hit clips are excluded because the ADFG timeline there stops at the fifth small fish, so its later
marks are missing by protocol rather than by disagreement).

Outputs  figures/paper/hungarian-matching.pdf / .png
         paper/data/fig_hungarian_matching.json   (every number the caption or the text quotes)

Run (~1 min, dominated by parsing the ADFG text files):
  python figures/code/fig_hungarian_matching.py
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import LADS_REPO

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, f"{LADS_REPO}")
sys.path.insert(0, f"{LADS_REPO}/scripts")

import matplotlib.pyplot as plt  # noqa: E402  (paper_style selects the Agg backend)
from matplotlib.lines import Line2D  # noqa: E402

import hungarian_match as H  # noqa: E402
from paper_style import (  # noqa: E402
    DATA_DIR, FONT, FULL_WIDTH_IN, SERIES, panel_title, paper_frame, save,
)

STEM = "hungarian-matching"
NUMBERS_OUT = Path(DATA_DIR) / "fig_hungarian_matching.json"

TOL_MAIN = 10.0                                   # the window the paper reports
TOL_SWEEP = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15]
WINDOW_S = 45.0                                   # (a) zooms here; clicks arrive in bursts
FAN_DY = 0.17                                     # (a) fans coincident events apart vertically
C_ADFG, C_CVE = SERIES["raw"], SERIES["cve"]       # expert purple, CVe brown, as elsewhere in the paper
C_LINK, C_MISS = "#9e9e9e", "#000000"


def collect() -> tuple[list[dict], dict]:
    """Match every non-cap-hit paired clip at each tolerance; keep the main-window pairs per clip."""
    clips, sweep = [], {t: dict(tp=0, n_cve=0, n_adfg=0) for t in TOL_SWEEP}
    for c in H.iter_paired_clips():
        if c.get("fcap_correction_applied") == 1:
            continue
        for t in TOL_SWEEP:
            r = H.match_events(c["events_cve"], c["events_adfg"], tolerance_s=float(t))
            sweep[t]["tp"] += len(r.tp)
            sweep[t]["n_cve"] += r.n_a
            sweep[t]["n_adfg"] += r.n_b
        r = H.match_events(c["events_cve"], c["events_adfg"], tolerance_s=TOL_MAIN)
        clips.append(dict(clip=c["video_file"], camera=c["camera"], res=r,
                          cve=c["events_cve"], adfg=c["events_adfg"],
                          dt=np.array([d for _, _, d in r.tp])))
    return clips, sweep


def pick_example(clips: list[dict], pooled_mean: float) -> dict:
    """A typical clip rather than a flattering one: closest mean offset to the pooled mean."""
    ok = [c for c in clips
          if 12 <= len(c["cve"]) <= 18 and 12 <= len(c["adfg"]) <= 18
          and len(c["res"].fp) >= 1 and len(c["res"].fn) >= 1 and len(c["dt"]) >= 8]
    assert ok, "no clip meets the example criteria"
    return min(ok, key=lambda c: abs(c["dt"].mean() - pooled_mean))


# ----------------------------------------------------------------------------------------------------------
# panels
# ----------------------------------------------------------------------------------------------------------

def panel_example(ax, ex: dict) -> dict:
    """Both timelines of one clip, matched pairs joined by a line."""
    res, cve, adfg = ex["res"], ex["cve"], ex["adfg"]
    y_adfg, y_cve = 1.0, 0.0
    matched_a = {i for i, _, _ in res.tp}
    matched_b = {j for _, j, _ in res.tp}

    # ADFG marks are recorded to the whole second and CVe bursts put several clicks on one frame, so 13 % of
    # all events sit within 0.3 s of a neighbour on their own row. Drawn at a single y they overlap into one
    # marker with two lines leaving it, which reads as a many-to-one pairing when the assignment is strictly
    # one-to-one. Coincident events are therefore fanned out vertically; x still carries the exact time.
    def stack(evts, y0):
        ys, i = [0.0] * len(evts), 0
        order = sorted(range(len(evts)), key=lambda k: evts[k].t_s)
        while i < len(order):
            j = i
            while j + 1 < len(order) and evts[order[j + 1]].t_s - evts[order[i]].t_s < 0.3:
                j += 1
            grp = order[i:j + 1]
            for r, k in enumerate(grp):
                ys[k] = y0 + (r - (len(grp) - 1) / 2) * FAN_DY
            i = j + 1
        return ys

    y_of_cve, y_of_adfg = stack(cve, y_cve), stack(adfg, y_adfg)
    for i, j, _ in res.tp:
        ax.plot([cve[i].t_s, adfg[j].t_s], [y_of_cve[i], y_of_adfg[j]], color=C_LINK, lw=0.7, zorder=1)
    for evts, ys, col in ((adfg, y_of_adfg, C_ADFG), (cve, y_of_cve, C_CVE)):
        keep = matched_b if evts is adfg else matched_a
        for k, e in enumerate(evts):
            m = "^" if e.direction == "up" else "v"
            if k in keep:
                ax.plot(e.t_s, ys[k], marker=m, color=col, ms=5, mew=0, ls="none", zorder=3)
            else:
                ax.plot(e.t_s, ys[k], marker=m, mfc="white", mec=C_MISS, mew=0.9, ms=5, ls="none", zorder=3)

    # Clicks arrive in bursts separated by minutes, so the whole clip would compress every pair into a
    # few pixels. Zoom to the WINDOW_S window holding the most pairs; the caption gives the whole-clip count.
    centres = np.array([0.5 * (cve[i].t_s + adfg[j].t_s) for i, j, _ in res.tp])
    best = max(centres, key=lambda c0: int(np.sum(np.abs(centres - c0) <= WINDOW_S / 2)))
    lo, hi = best - WINDOW_S / 2, best + WINDOW_S / 2
    in_win = lambda v: lo <= v <= hi  # noqa: E731
    shown_pairs = sum(1 for i, j, _ in res.tp if in_win(cve[i].t_s) or in_win(adfg[j].t_s))
    shown_cve = sum(1 for e in cve if in_win(e.t_s))
    shown_adfg = sum(1 for e in adfg if in_win(e.t_s))
    # shrink onto the events themselves so the panel is not mostly empty axis
    seen = [e.t_s for e in list(cve) + list(adfg) if in_win(e.t_s)]
    pad = max(0.08 * (max(seen) - min(seen)), 1.0)
    ax.set_xlim(min(seen) - pad, max(seen) + pad)
    ax.set_ylim(-0.62, 2.35)          # headroom so the default-size legend row clears the ADFG markers
    ax.set_yticks([y_cve, y_adfg])
    ax.set_yticklabels(["CVe", "ADFG"])
    paper_frame(ax, xlab="seconds from clip start", grid_axis="x")
    # No marker counts in the title: burst clicks land on the same second and their markers overlap, so a
    # reader counting dots would not reach the stated number. The counts go to the JSON and the caption.
    panel_title(ax, f"(a) One clip, busiest {WINDOW_S:.0f}\u2009s: each CVe click leads the one ADFG mark "
                    f"it pairs with")
    handles = [Line2D([], [], marker="^", color=C_ADFG, ls="none", ms=5, mew=0),
               Line2D([], [], marker="^", color=C_CVE, ls="none", ms=5, mew=0),
               Line2D([], [], marker="^", mfc="white", mec=C_MISS, mew=0.9, color="none", ls="none", ms=5),
               Line2D([], [], color=C_LINK, lw=0.7)]
    labels = ["ADFG mark, paired", "CVe click, paired", "unpaired", "pairing"]
    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=4)
    return dict(clip=ex["clip"], camera=ex["camera"], n_cve=len(cve), n_adfg=len(adfg),
                n_pairs=len(res.tp), mean_dt=round(float(ex["dt"].mean()), 2),
                window_s=WINDOW_S, window_pairs=shown_pairs,
                window_cve=shown_cve, window_adfg=shown_adfg)


def panel_rate(ax, sweep: dict) -> dict:
    """What share of each side the pairing recovers, against the tolerance."""
    t = np.array(TOL_SWEEP, dtype=float)
    pct_adfg = np.array([100 * sweep[k]["tp"] / sweep[k]["n_adfg"] for k in TOL_SWEEP])
    pct_cve = np.array([100 * sweep[k]["tp"] / sweep[k]["n_cve"] for k in TOL_SWEEP])
    ax.plot(t, pct_adfg, color=C_ADFG, lw=1.4, marker="o", ms=3, mew=0, label="of ADFG marks")
    ax.plot(t, pct_cve, color=C_CVE, lw=1.4, marker="o", ms=3, mew=0, label="of CVe clicks")
    k = TOL_SWEEP.index(int(TOL_MAIN))
    ax.axvline(TOL_MAIN, color="#606060", lw=0.9, ls="--", zorder=1)
    for v, col in ((pct_adfg[k], C_ADFG), (pct_cve[k], C_CVE)):
        ax.annotate(f"{v:.0f}%", (TOL_MAIN, v), textcoords="offset points", xytext=(-4, 4),
                    ha="right", color=col)
    ax.set_ylim(20, 100)
    ax.set_xlim(0, max(TOL_SWEEP) + 0.5)
    paper_frame(ax, xlab="tolerance window $\\pm$ (s)", ylab="events paired (%)", grid_axis="both")
    panel_title(ax, "(b) Pairing rate")
    ax.legend(loc="lower right")
    return {f"tol_{k}": dict(pairs=sweep[k]["tp"],
                             pct_of_adfg=round(100 * sweep[k]["tp"] / sweep[k]["n_adfg"], 1),
                             pct_of_cve=round(100 * sweep[k]["tp"] / sweep[k]["n_cve"], 1))
            for k in TOL_SWEEP}


def panel_offsets(ax, dt: np.ndarray) -> dict:
    """Signed offset of every matched pair, split at zero by who clicked first."""
    bins = np.arange(-TOL_MAIN, TOL_MAIN + 0.5, 0.5)
    n_neg, _, _ = ax.hist(dt[dt < 0], bins=bins, color=C_CVE, alpha=0.85, edgecolor="white", linewidth=0.3,
            label=f"CVe first ({100 * (dt < 0).mean():.0f}%)")
    n_pos, _, _ = ax.hist(dt[dt >= 0], bins=bins, color=C_ADFG, alpha=0.85, edgecolor="white", linewidth=0.3,
            label=f"ADFG first ({100 * (dt >= 0).mean():.0f}%)")
    ax.axvline(0, color="#606060", lw=0.9, zorder=4)
    ax.axvline(dt.mean(), color="black", lw=1.2, ls=":", zorder=5,
               label=f"mean {dt.mean():+.2f} s")
    ax.set_xlim(-TOL_MAIN, TOL_MAIN)
    ax.set_ylim(0, 2.0 * max(n_neg.max(), n_pos.max()))    # headroom for the legend above the bars
    paper_frame(ax, xlab="CVe click $-$ ADFG mark (s)", ylab="matched pairs", grid_axis="y")
    panel_title(ax, "(c) Timing offset of the pairs")
    ax.legend(loc="upper left")
    return dict(n_pairs=int(len(dt)), mean=round(float(dt.mean()), 2),
                median_signed=round(float(np.median(dt)), 2),
                median_abs=round(float(np.median(np.abs(dt))), 2),
                p95_abs=round(float(np.percentile(np.abs(dt), 95)), 2),
                pct_cve_first=round(100 * float((dt < 0).mean()), 1))


def main() -> int:
    clips, sweep = collect()
    dt = np.concatenate([c["dt"] for c in clips if len(c["dt"])])
    ex = pick_example(clips, float(dt.mean()))

    fig = plt.figure(figsize=(FULL_WIDTH_IN + 0.02, 4.8), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.05, wspace=0.04, hspace=0.06)
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.1, 1.25])
    ax_a = top.subplots()
    ax_b, ax_c = bottom.subplots(1, 2)

    nums = {"n_clips": len(clips), "tolerance_s": TOL_MAIN,
            "n_cve_clicks": sweep[int(TOL_MAIN)]["n_cve"], "n_adfg_marks": sweep[int(TOL_MAIN)]["n_adfg"]}
    nums["example"] = panel_example(ax_a, ex)
    nums["rate"] = panel_rate(ax_b, sweep)
    nums["offsets"] = panel_offsets(ax_c, dt)

    scale = save(fig, STEM, FULL_WIDTH_IN)
    plt.close(fig)
    nums["print_scale"] = round(float(scale), 3)
    NUMBERS_OUT.write_text(json.dumps(nums, indent=2))
    print(f"wrote {NUMBERS_OUT}")

    o, r = nums["offsets"], nums["rate"][f"tol_{int(TOL_MAIN)}"]
    print(f"\nOver {nums['n_clips']:,} non-cap-hit paired clips at +-{TOL_MAIN:g} s:")
    print(f"  {o['n_pairs']:,} matched pairs = {r['pct_of_cve']}% of {nums['n_cve_clicks']:,} CVe clicks, "
          f"{r['pct_of_adfg']}% of {nums['n_adfg_marks']:,} ADFG marks")
    print(f"  mean offset {o['mean']:+.2f} s; median signed {o['median_signed']:+.2f} s; "
          f"median |dt| {o['median_abs']:.2f} s; p95 |dt| {o['p95_abs']:.2f} s")
    print(f"  CVe clicked first on {o['pct_cve_first']}% of matched pairs")
    print(f"  example clip: {nums['example']['clip']} ({nums['example']['camera']}), "
          f"mean {nums['example']['mean_dt']:+.2f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
