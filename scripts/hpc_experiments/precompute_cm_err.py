"""Precompute camera-month rel_err off the FULL local dataset and dump it
to a JSON file the training script can load via --cm-err-path.

Rationale: build_camera_month_rel_err aggregates over every ADFG-annotated
clip in the CSV, which needs ~24k ARIS JSON sidecars + all ADFG txts to be
present locally. That's ~23GB — too big to rsync to HPC every time. Instead
we compute the mapping once here (where the full dataset lives) and ship
only the tiny JSON.

Output: JSON with string keys "CameraName|YYYY-MM" → float rel_err.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_ROOT / "models"))
sys.path.insert(0, str(_ROOT))
from density_counter import (  # noqa: E402
    build_camera_month_rel_err, build_clip_records,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path,
                    default=_ROOT / "scripts/hpc_experiments/cm_err.json")
    args = ap.parse_args()

    # require_adfg=False + no kymo requirement so we get the widest set of
    # clip records — cm_err's own iter_paired_clips already re-filters to
    # require_adfg=True internally, so we just need everything else loadable.
    print("Building clip records (kymograph check off)...", flush=True)
    records = build_clip_records(require_kymographs=False, require_adfg=False)
    print(f"  {len(records)} records", flush=True)

    print("Aggregating camera-month rel_err...", flush=True)
    cm_err = build_camera_month_rel_err(records)
    print(f"  {len(cm_err)} (camera, month) entries", flush=True)

    serial = {f"{cam}|{ym}": v for (cam, ym), v in cm_err.items()}
    args.out.write_text(json.dumps(serial, indent=2, sort_keys=True))
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
