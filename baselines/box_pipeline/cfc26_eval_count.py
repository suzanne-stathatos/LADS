#!/usr/bin/env python3
"""Score CFC26 detect-then-track counts against crossings.csv.

Ground truth is built exactly as the density counter's labels are: each row of
crossings.csv is one MOT track crossing the frame x-midline, with ltr/rtl mapped
to up/dn by camera. Reading the same file the counter was trained and scored on
is what makes this number comparable to the counter's in-domain result rather
than merely similar-looking.

Reports MAE + RMSE + WRAE {up, dn, total} and overall nMAE, via eval_count so the
definitions match every other number in the sheet.

Usage:
    python baselines/box_pipeline/cfc26_eval_count.py \\
        --pred inference_results/<run>_on_CFC26test/pred_counts.csv
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import CFC26_DATA

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from eval_count import mae_rmse, nmae_overall, wrae_overall  # noqa: E402
from cfc26_records import _direction_to_updn  # noqa: E402

CROSSINGS = Path(f"{CFC26_DATA}/crossings.csv")


def gt_counts(path: Path) -> dict[str, tuple[int, int]]:
    """stem -> (up, dn) from a crossings CSV, one crossing per row.

    Direction is resolved by cfc26_records._direction_to_updn — the same
    function build_cfc26_clip_records uses to build events_cve/events_adfg for
    the density counter's train/test labels. Reusing it (rather than a local
    copy of the Kenai CAM_UPSTREAM map) means this also works unmodified on
    crossings_nonkenai.csv, where direction is a per-river majority vote
    instead of a fixed camera->side table, and guarantees the two count
    methods are scored against provably identical ground truth.
    """
    out: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    with path.open() as f:
        for r in csv.DictReader(f):
            stem = r.get("stem", "")
            cam = r.get("camera_lad", "")
            d = (r.get("direction_x") or "").strip()
            if not stem or d not in ("ltr", "rtl"):
                continue
            updn = _direction_to_updn(d, cam)
            if updn is None:
                continue
            out[stem][0 if updn == "up" else 1] += 1
    return {k: (v[0], v[1]) for k, v in out.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--crossings", type=Path, default=CROSSINGS)
    ap.add_argument("--out-csv", type=Path, default=None)
    args = ap.parse_args()

    gt = gt_counts(args.crossings)
    rows = list(csv.DictReader(args.pred.open()))
    if not rows:
        raise SystemExit(f"no predictions in {args.pred}")

    joined, missing_gt = [], 0
    for r in rows:
        stem = r["stem"]
        # A clip absent from crossings.csv has ZERO midline crossings, not
        # unknown truth — every test clip has MOT annotations, and a track that
        # never crosses is dropped when the CSV is built. Treating it as missing
        # would silently drop the true-zero clips, which are the ones a detector
        # most easily over-counts.
        g = gt.get(stem)
        if g is None:
            g = (0, 0)
            missing_gt += 1
        joined.append({
            "stem": stem, "camera": r.get("camera", ""),
            "pred_up": float(r["pred_up"]), "pred_dn": float(r["pred_dn"]),
            "true_up": float(g[0]), "true_dn": float(g[1]),
            "n_frames": float(r.get("n_frames") or 0),
            "n_tracks": float(r.get("n_tracks") or 0),
        })

    pu = [j["pred_up"] for j in joined]; gu = [j["true_up"] for j in joined]
    pd_ = [j["pred_dn"] for j in joined]; gd = [j["true_dn"] for j in joined]
    nf = [j["n_frames"] for j in joined]

    mr = mae_rmse(pu, gu, pd_, gd)
    wr = wrae_overall(pu, gu, pd_, gd, clip_lengths=nf)
    nm = nmae_overall(pu, gu, pd_, gd)

    out = args.out_csv or args.pred.with_name("per_clip_vs_crossings.csv")
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(joined[0].keys()))
        w.writeheader(); w.writerows(joined)

    print(f"\n=== detect-then-track vs {args.crossings.name} ===")
    print(f"  clips            = {len(joined)}")
    print(f"  clips with 0 GT crossings = {missing_gt}")
    print(f"  GT total  up/dn  = {int(sum(gu))} / {int(sum(gd))}")
    print(f"  pred total up/dn = {int(sum(pu))} / {int(sum(pd_))}")
    print(f"  up_mae    = {mr['up_mae']:.3f}   up_rmse    = {mr['up_rmse']:.3f}   "
          f"up_wrae    = {wr.get('up_wrae', float('nan')):.2f}%")
    print(f"  dn_mae    = {mr['dn_mae']:.3f}   dn_rmse    = {mr['dn_rmse']:.3f}   "
          f"dn_wrae    = {wr.get('dn_wrae', float('nan')):.2f}%")
    print(f"  total_mae = {mr['total_mae']:.3f}   total_rmse = {mr['total_rmse']:.3f}   "
          f"total_wrae = {wr.get('total_wrae', float('nan')):.2f}%")
    print(f"  nMAE_overall = {nm:.4f}")
    print(f"\n  per-clip -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
