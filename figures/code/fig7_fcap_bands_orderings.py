"""Figure 3 (fcap-band-clustered) redrawn with two other clip orderings along the x axis.

Same 259 F-cap-hit clips with an CVe count, same clustered-arrival band, mean, markers and y axis as
fig7_fcap_bands.py (y_max is read from its paper/data/fig7_fcap_bands.json so the panels overlay):

  fcap-band-clustered-by-cve       clips sorted by the CVe count (ties broken by the predictive mean),
                                   so the black dots form a monotone curve and the band wobbles around it
  fcap-band-clustered-by-timeleft  clips sorted by the time left to predict on: tau = T - (t5 + 1), the
                                   whole seconds after the second holding the 5th mark (fcap_bernoulli_ci.csv
                                   `tau`). No time left (tau = 0) is at the left, most time left at the
                                   right. The x ticks mark the first clip with >= m minutes left, m = 0..9,
                                   so the tick spacing shows how many clips fall in each minute.
  fcap-band-clustered-vs-timeleft  the same clips on a TIME axis (fig7_fcap_bands.draw_time_axis). Since
                                   2026-10-22 this IS Figure 3 (fcap-band-clustered); kept as a stem so old
                                   references still resolve.

Outputs  figures/paper/fcap-band-clustered-by-{cve,timeleft}.pdf / .png, fcap-band-clustered-vs-timeleft.pdf / .png
         paper/data/fig7_fcap_bands_orderings.json   (coverage stats, the minute -> rank map)

Run (seconds; no grid predictives are needed, the clustered band is read from the CSV):
  python figures/code/fig7_fcap_bands_orderings.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402

import fig7_fcap_bands as F  # noqa: E402

from paper_style import DATA_DIR, FONT, FULL_WIDTH_IN, MODEL_COLORS, panel_title, paper_frame, save  # noqa: E402

NUMBERS_IN = Path(DATA_DIR) / "fig7_fcap_bands.json"
NUMBERS_OUT = Path(DATA_DIR) / "fig7_fcap_bands_orderings.json"


def clustered(df: pd.DataFrame) -> dict:
    """The clustered-arrival model entry, as build_models() in fig7_fcap_bands.py defines it."""
    return dict(stem="fcap-band-clustered", color=MODEL_COLORS["chosen"],
                title=F.CLUSTERED_TITLE,
                mean=df.clust_mean.to_numpy(float),
                lo95=df.clust_lo95.to_numpy(float), hi95=df.clust_hi95.to_numpy(float),
                lo4=df.clust_lo9999.to_numpy(float), hi4=df.clust_hi9999.to_numpy(float))


def minute_ticks(tau: np.ndarray) -> tuple[np.ndarray, list[str], dict]:
    """Tick at the rank of the first clip with at least m minutes left, for every m some clip reaches."""
    assert np.all(np.diff(tau) >= 0), "clips must be sorted by tau"
    pos, labels, ranks = [], [], {}
    for m in range(0, int(tau.max() // 60) + 1):
        r = int(np.searchsorted(tau, 60 * m, side="left"))
        pos.append(r)
        labels.append(str(m))
        ranks[m] = r
    return np.array(pos), labels, ranks


def main() -> int:
    df = F.load()
    assert (df.tau == (df["T"] - df.n_trials).clip(lower=0)).all(), "tau is not the seconds left after the 5th mark"
    ymax = float(json.loads(NUMBERS_IN.read_text())["y_max"])
    numbers = {"n_clips": len(df), "y_max": ymax}

    variants = [
        dict(stem="fcap-band-clustered-by-cve", keys=["cve", "clust_mean"],
             order="ordered by CVe count", xticks=None, legend_below=True),
        dict(stem="fcap-band-clustered-by-timeleft", keys=["tau", "clust_mean"],
             order="ordered by time left after the 5th mark (min)", xticks="minutes"),
    ]
    for v in variants:
        d = df.sort_values(v["keys"], kind="stable").reset_index(drop=True)
        y = d.cve.to_numpy(float)
        xt = None
        if v["xticks"] == "minutes":
            pos, labels, ranks = minute_ticks(d.tau.to_numpy(float))
            xt = (pos, labels)
            numbers[v["stem"] + "_minute_rank"] = ranks
            numbers[v["stem"] + "_tau_zero_clips"] = int((d.tau == 0).sum())
        # sorted by CVe, the 99.99 % band spikes up into the upper-left corner, so that legend goes below
        fig, stats = F.draw(clustered(d), y, ymax, order=v["order"], xticks=xt,
                            legend_below=v.get("legend_below", False))
        scale = save(fig, v["stem"], FULL_WIDTH_IN)
        plt.close(fig)
        stats["print_scale"] = round(float(scale), 3)
        stats["sort_keys"] = v["keys"]
        numbers[v["stem"]] = stats

    d = df.sort_values(["tau", "clust_mean"], kind="stable").reset_index(drop=True)
    fig, stats = F.draw_time_axis(clustered(d), d.cve.to_numpy(float), d.tau.to_numpy(float), ymax)
    stats["print_scale"] = round(float(save(fig, "fcap-band-clustered-vs-timeleft", FULL_WIDTH_IN)), 3)
    plt.close(fig)
    numbers["fcap-band-clustered-vs-timeleft"] = stats

    NUMBERS_OUT.write_text(json.dumps(numbers, indent=2))
    print(f"wrote {NUMBERS_OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
