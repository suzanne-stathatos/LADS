"""Shared by export_trainset_counts.py and export_testset_composition.py: one pie -> wedge rows.

Geometry as in the matplotlib figures' draw_pie(): wedges start at 12 o'clock and run clockwise in bucket
order; a wedge's percent label sits inside it (radius r_in, black or white by contrast) when its share is at
least `inside_min` percent, otherwise outside at 1.16 (r_out) pie radii, stepped out to 1.3 when the previous
outside label is within 22 degrees; shares under `skip_below` percent get no label.
"""
from __future__ import annotations

import numpy as np

RAMP = ["#2c7bb6", "#abd9e9", "#ffffbf", "#fdae61", "#d7191c"]     # the five count buckets, cool to warm
BUCKET_LABELS = ["0", "1-5", "6-25", "26-100", "100+"]


def white_ink(hex_color: str) -> int:
    r, g, b = (int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5))
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in (r, g, b)]
    return int(not (0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]) > 0.32)


def wedge_rows(pie: int, values, *, skip_below: float, inside_min: float, r_in: float, r_out: float):
    v = np.array(values, dtype=float)
    share = 100 * v / v.sum()
    cum = np.concatenate([[0], np.cumsum(v)]) / v.sum()
    rows, last_out = [], None
    for i, s in enumerate(share):
        if v[i] <= 0:
            continue
        a0, a1 = 90 - 360 * cum[i], 90 - 360 * cum[i + 1]
        deg = (a0 + a1) / 2
        labelled = int(s >= skip_below)
        inside = s >= inside_min
        if not labelled:
            r = 0.0
        elif inside:
            r = r_in
        else:
            r = 1.3 if (last_out is not None and abs(deg - last_out) < 22) else r_out
            last_out = deg
        rows.append(f"{pie} {i} {a0:.3f} {a1:.3f} {s:.2f} {s:.0f} {labelled} {deg:.3f} {r:.2f} "
                    f"{white_ink(RAMP[i]) if inside else 0}")
    return rows


HEADER = "pie bucket a0 a1 share pct labelled mid r white"
