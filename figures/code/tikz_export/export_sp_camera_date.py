"""Data tables for the TikZ version of fig:splits_camera_date (figures/tikz/sp_camera_date.tex).

Replaces the camera x date drawing of latex/splits/make_v3_split_fig.py. That script draws at import
time, so its logic (load, corpus_schedule, shade, depth, draw_panel) is replicated here instead of imported.
The v3 split JSONs are FROZEN: they are only read.

  sp_camera_date_cells_full.dat   panel (A), tier_full: one row per recorded camera-day
  sp_camera_date_cells_cve.dat    panel (B), tier_cve
        x = calendar-day column (0 = first split day), y = camera row, share = split clips / recorded clips,
        rgb = the cell colour matplotlib drew: the day's bucket colour blended toward white by
        depth = 0.15 + 0.85 sqrt(share). Camera-days ARIS did not record have no row (they stay white).
  sp_camera_date_bars_full.dat / _bars_cve.dat   clips per camera and bucket, with cumulative left edges
  sp_camera_date_meta.tex         \def macros: number of day columns, month tick positions and labels,
                                     the per-bucket clip counts of the two panel titles

    python figures/code/tikz_export/export_sp_camera_date.py
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[3]))
from paths import LADS_DATA, LADS_PAPER, LADS_REPO

import csv
import json
import sys
from collections import Counter
from datetime import date as ddate, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(f"{LADS_REPO}")
SP = ROOT / "data" / "splits"
OUT = Path(f"{LADS_PAPER}/figures/tikz/data")
STEM = "sp_camera_date"

# as in make_v3_split_fig.py
C = {"train": "#2a78d6", "cal": "#117733", "val": "#d9a300", "test": "#cc3311"}
BK = ["train", "cal", "val", "test"]
CAMS = ["Channel", "LeftNear", "LeftFar", "RightNear", "RightFar"]
PANELS = [("tier_full", "full"), ("tier_cve", "cve")]
MONTH = {5: "May", 6: "Jun", 7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct"}
FLOOR = 0.15
CORPUS_CSV = Path(f"{LADS_DATA}/annotations/Kenai_2021_Full_Season.csv")
CACHE = ROOT / "data" / "corpus_clip_schedule.csv"


def hex_rgb(h):
    return np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])


def load(name):
    d = json.loads((SP / f"{name}.json").read_text())
    cells, cam_bucket, day_bucket, per_bucket = Counter(), Counter(), {}, {}
    for b in BK:
        per_bucket[b] = len(d[b])
        for c in d[b]:
            cells[(c["camera"], c["date"])] += 1
            cam_bucket[(c["camera"], b)] += 1
            prev = day_bucket.setdefault(c["date"], b)
            assert prev == b, f"{name}: {c['date']} is in both {prev} and {b}"
    return cells, day_bucket, per_bucket, cam_bucket


def recorded() -> Counter:
    """(camera, date) -> clips ARIS recorded. Same rows as corpus_schedule(), but the cache is never rewritten."""
    rec = Counter()
    if CORPUS_CSV.exists() and CORPUS_CSV.stat().st_size:
        csv.field_size_limit(10 ** 8)
        with CORPUS_CSV.open() as fh:
            for r in csv.DictReader(fh):
                st, cam = (r.get("start_date") or ""), (r.get("camera") or "")
                if st and cam and (r.get("video_file") or "").strip():
                    rec[(cam, st[:10])] += 1
        return rec
    assert CACHE.exists(), f"{CORPUS_CSV} unreachable and no cache at {CACHE}"
    with CACHE.open() as fh:
        for r in csv.DictReader(fh):
            rec[(r["camera"], r["date"])] += int(r["n"])
    return rec


def main() -> int:
    REC = recorded()
    loaded = {name: load(name) for name, _ in PANELS}
    daybk = loaded[PANELS[0][0]][1]
    assert all(loaded[n][1] == daybk for n, _ in PANELS), "the v3 splits disagree on day buckets"
    d0, d1 = ddate.fromisoformat(min(daybk)), ddate.fromisoformat(max(daybk))
    dates = [str(d0 + timedelta(k)) for k in range((d1 - d0).days + 1)]

    meta = [f"% written by figures/code/tikz_export/export_{STEM}.py", f"\\def\\spvNdays{{{len(dates)}}}"]
    for name, short in PANELS:
        cells, day_bucket, per_bucket, cam_bucket = loaded[name]
        kept = n_rows = 0
        with open(OUT / f"{STEM}_cells_{short}.dat", "w") as fh:
            fh.write("x y date cam bucket share rgb\n")
            for j, d in enumerate(dates):
                b = day_bucket.get(d)
                for i, cam in enumerate(CAMS):
                    nr = REC.get((cam, d), 0)
                    if not nr or b is None:
                        continue
                    ns = cells.get((cam, d), 0)
                    kept += ns
                    depth = FLOOR + (1 - FLOOR) * np.sqrt(ns / nr)
                    rgb = 1.0 - (1.0 - hex_rgb(C[b])) * depth
                    fh.write(f"{j} {i} {d} {cam} {b} {ns / nr:.4f} {rgb[0]:.3f},{rgb[1]:.3f},{rgb[2]:.3f}\n")
                    n_rows += 1
        assert kept == sum(per_bucket.values()), f"{name}: split clips missing from the schedule"
        with open(OUT / f"{STEM}_bars_{short}.dat", "w") as fh:
            fh.write("y cam " + " ".join(BK) + " " + " ".join(f"l_{b}" for b in BK) + " total\n")
            for i, cam in enumerate(CAMS):
                ns = [cam_bucket[(cam, b)] for b in BK]
                lefts = np.concatenate([[0], np.cumsum(ns)[:-1]])
                fh.write(f"{i} {cam} " + " ".join(map(str, ns)) + " " + " ".join(map(str, lefts))
                         + f" {sum(ns)}\n")
        tag = short.capitalize()
        counts = ", ".join(f"{per_bucket[b]:,} {b}" for b in BK)
        meta.append(f"\\def\\spvCounts{tag}{{{counts}}}")
        meta.append(f"\\def\\spvBarMax{tag}{{{max(sum(cam_bucket[(c, b)] for b in BK) for c in CAMS)}}}")
        print(f"{name}: {n_rows} recorded camera-days, {kept:,} clips  ({counts})")

    firsts = [j for j, d in enumerate(dates) if j == 0 or d[5:7] != dates[j - 1][5:7]]
    bounds = firsts + [len(dates)]
    centres = [(bounds[k] + bounds[k + 1] - 1) / 2 for k in range(len(firsts))]
    meta.append("\\def\\spvMonthTicks{" + ",".join(f"{c:g}" for c in centres) + "}")
    meta.append("\\def\\spvMonthLabels{" + ",".join(MONTH[int(dates[j][5:7])] for j in firsts) + "}")
    meta.append("\\def\\spvMonthBounds{" + ",".join(f"{j - 0.5:g}" for j in firsts[1:]) + "}")
    (OUT / f"{STEM}_meta.tex").write_text("\n".join(meta) + "\n")
    print(f"wrote {OUT}/{STEM}_{{cells,bars}}_{{full,cve}}.dat and {STEM}_meta.tex  ({len(dates)} day columns)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
