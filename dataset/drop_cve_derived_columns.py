"""Remove columns that modify CVe, and the variant-B calibrated point estimate.

Policy decision (2026-08-07): the CVe click counts are ground truth and must
never be transformed. Any column that applies the F-cap extrapolation to CVe
clicks is therefore removed:

  cve_clip_upstream_extrap           F-cap factor applied to CVe clicks
  cve_clip_downstream_extrap         (expert-t5 window)
  cve_clip_upstream_extrap_cve_t5    same, CVe's own t5 window
  cve_clip_downstream_extrap_cve_t5

These were never trustworthy anyway: CVe reviewers click in bursts on a single
paused frame, so the click *timestamps* are workflow-driven rather than
passage-driven, and the extrapolation inflates wildly (fcap_extrapolation_math.md
§4 documents a clip whose CVe truth is 837 receiving cve_clip_upstream_extrap =
60,384).

Also removed, as a separate decision: the variant-B calibrated point estimate,
which rewrote the EXPERT estimate rather than only its error bar.

  fcap_cal_loglin
  fcap_cal_loglin_lo95
  fcap_cal_loglin_hi95

What is deliberately KEPT:
  total_upstream_count_CVE / total_downstream_count_CVE   raw, untouched truth
  fcap_cal_lo95 / fcap_cal_hi95    error bar on the EXPERT estimate, widened to
                                   cover the raw CVe clicks; the point estimate
                                   and CVe are both left alone

Backs up the CSV before writing.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[1]))
from paths import LADS_DATA

import csv
import datetime as _dt
import os as _os
import shutil
import sys
from pathlib import Path

CSV_PATH = Path(_os.environ.get(
    "LAD_KENAI_CSV",
    f"{LADS_DATA}/annotations/Kenai_2021_Full_Season.csv",
))

DROP = [
    "cve_clip_upstream_extrap",
    "cve_clip_downstream_extrap",
    "cve_clip_upstream_extrap_cve_t5",
    "cve_clip_downstream_extrap_cve_t5",
    "fcap_cal_loglin",
    "fcap_cal_loglin_lo95",
    "fcap_cal_loglin_hi95",
]
MUST_KEEP = [
    "total_upstream_count_CVE", "total_downstream_count_CVE",
    "fcap_cal_lo95", "fcap_cal_hi95",
]


def main() -> int:
    if not CSV_PATH.exists():
        print(f"ERR: {CSV_PATH} not found (drive mounted?)", file=sys.stderr)
        return 1
    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = CSV_PATH.with_suffix(f".csv.bak.{stamp}")
    shutil.copy2(CSV_PATH, backup)
    print(f"backed up to {backup}")

    with CSV_PATH.open() as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fields = list(reader.fieldnames or [])

    missing_keep = [c for c in MUST_KEEP if c not in fields]
    if missing_keep:
        print(f"ERR: refusing to run, expected columns absent: {missing_keep}",
              file=sys.stderr)
        return 1

    present = [c for c in DROP if c in fields]
    absent = [c for c in DROP if c not in fields]
    new_fields = [c for c in fields if c not in DROP]
    for row in rows:
        for c in present:
            row.pop(c, None)

    tmp = CSV_PATH.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=new_fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(CSV_PATH)

    print(f"wrote {CSV_PATH} ({len(rows)} rows, "
          f"{len(fields)} -> {len(new_fields)} columns)")
    for c in present:
        print(f"  dropped  {c}")
    for c in absent:
        print(f"  (absent) {c}")
    print("  kept     " + ", ".join(MUST_KEEP))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
