#!/usr/bin/env python3
"""Join fisheye per-clip crossings against LAD per-clip CVe annotations.

Reads FCe_<clip>.txt files produced by baselines/box_pipeline/infer.py, extracts (up, dn)
counts per clip, joins by video_file with the CVe annotations CSV, and
reports MAE / RMSE / WRAE for up / dn / total counts.
"""
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import LADS_DATA
import argparse
import json
import os
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_count import mae_rmse, nmae_overall, wrae_overall


# Row shape (whitespace-separated):
#   File Total Frame# Dir  R(m)  Theta  L(cm)  dR(cm)  L/dR  Aspect  Time  Date  ...
# Latitude/Longitude/Comment fields have embedded spaces, so only the first
# four tokens are safe to whitespace-split on.
DIR_ROW_RE = re.compile(r"^\s*\d+\s+\d+\s+\d+\s+(Up|Down)\b")


def count_from_adfg(adfg_path: Path) -> tuple[int, int]:
    """Return (up, dn) count of fish-crossing rows in an ADFG file."""
    up = dn = 0
    if not adfg_path.exists():
        return 0, 0
    with adfg_path.open() as f:
        for line in f:
            m = DIR_ROW_RE.match(line)
            if not m:
                continue
            if m.group(1) == "Up":
                up += 1
            else:
                dn += 1
    return up, dn


def _n_frames(clip_frames_dir: Path) -> int:
    if not clip_frames_dir.is_dir():
        return 0
    return sum(
        1 for f in clip_frames_dir.iterdir()
        if f.suffix.lower() in (".jpg", ".jpeg", ".png")
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--infer_dir", type=Path, required=True,
                   help="Root of baselines/box_pipeline/infer.py output: <infer_dir>/<Camera>/<clip>/FCe_<clip>.txt")
    p.add_argument("--split", type=Path, required=True,
                   help="Split JSON with val entries {video_file, camera, ...}")
    p.add_argument("--split_key", type=str, default="val", choices=["train", "val", "test"])
    p.add_argument("--annotations_csv", type=Path,
                   default=Path(f"{LADS_DATA}/annotations/Kenai_2021_Full_Season.csv"))
    p.add_argument("--gt_up_col", type=str, default="total_upstream_count_CVE",
                   help="CSV column for GT upstream count (default: raw CVe count)")
    p.add_argument("--gt_dn_col", type=str, default="total_downstream_count_CVE")
    p.add_argument("--frames_root", type=Path, default=Path(f"{LADS_DATA}/raw_bs_l1"),
                   help="Used only to weight WRAE by clip length (n_frames)")
    p.add_argument("--frame_counts_csv", type=Path, default=None,
                   help="camera,stem,n_frames rows, used instead of counting files under "
                        "--frames_root (for runs that delete frames after inference)")
    p.add_argument("--out_csv", type=Path, required=True,
                   help="Per-clip results CSV")
    p.add_argument("--drop_fcap", action="store_true",
                   help="Exclude clips with fcap_correction_applied==1 (per CVe truncation memory)")
    args = p.parse_args()
    frame_counts = {}
    if args.frame_counts_csv:
        for line in args.frame_counts_csv.read_text().splitlines():
            if line.strip():
                cam, stem, n = line.strip().split(",")
                frame_counts[(cam, stem)] = int(n)

    split = json.loads(args.split.read_text())
    val = split[args.split_key]

    ann = pd.read_csv(args.annotations_csv)
    ann_by_vf = {r["video_file"]: r for _, r in ann.iterrows()}

    rows = []
    missing_pred = missing_gt = 0
    for entry in val:
        video_file = entry["video_file"]
        stem = video_file.rsplit(".", 1)[0]
        camera = entry["camera"]

        adfg = args.infer_dir / camera / stem / f"FCe_{stem}.txt"
        pred_up, pred_dn = count_from_adfg(adfg)
        if not adfg.exists():
            missing_pred += 1

        ann_row = ann_by_vf.get(video_file)
        if ann_row is None:
            missing_gt += 1
            gt_up = gt_dn = float("nan")
            fcap = 0
        else:
            gt_up = ann_row.get(args.gt_up_col, float("nan"))
            gt_dn = ann_row.get(args.gt_dn_col, float("nan"))
            fcap = int(ann_row.get("fcap_correction_applied", 0) or 0)

        n_frames = frame_counts.get((camera, stem)) or _n_frames(args.frames_root / camera / stem)
        rows.append({
            "video_file": video_file,
            "camera": camera,
            "stem": stem,
            "pred_up": pred_up,
            "pred_dn": pred_dn,
            "gt_up": gt_up,
            "gt_dn": gt_dn,
            "fcap": fcap,
            "n_frames": n_frames,
            "adfg_exists": adfg.exists(),
        })

    df = pd.DataFrame(rows)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(f"Wrote per-clip results -> {args.out_csv}")
    print(f"  clips={len(df)}  missing_pred={missing_pred}  missing_gt={missing_gt}")
    if args.drop_fcap:
        pre = len(df)
        df = df[df["fcap"] == 0].reset_index(drop=True)
        print(f"  --drop_fcap: {pre} -> {len(df)} (excluded {pre - len(df)} fcap==1 clips)")

    # Report on rows with both pred+gt available
    mask = df["gt_up"].notna() & df["gt_dn"].notna()
    dfm = df[mask]
    if len(dfm) == 0:
        print("No rows with both pred and gt — skipping summary metrics.")
        return

    mr = mae_rmse(dfm["pred_up"].tolist(), dfm["gt_up"].tolist(),
                  dfm["pred_dn"].tolist(), dfm["gt_dn"].tolist())
    wr = wrae_overall(dfm["pred_up"].tolist(), dfm["gt_up"].tolist(),
                      dfm["pred_dn"].tolist(), dfm["gt_dn"].tolist(),
                      clip_lengths=dfm["n_frames"].tolist())
    nmae = nmae_overall(dfm["pred_up"].tolist(), dfm["gt_up"].tolist(),
                        dfm["pred_dn"].tolist(), dfm["gt_dn"].tolist())

    print(f"\n=== Summary ({len(dfm)} clips, gt_up={args.gt_up_col}, gt_dn={args.gt_dn_col}) ===")
    print(f"  up_mae     = {mr['up_mae']:.3f}    up_rmse    = {mr['up_rmse']:.3f}    up_wrae   = {wr.get('up_wrae', float('nan')):.2f}%")
    print(f"  dn_mae     = {mr['dn_mae']:.3f}    dn_rmse    = {mr['dn_rmse']:.3f}    dn_wrae   = {wr.get('dn_wrae', float('nan')):.2f}%")
    print(f"  total_mae  = {mr['total_mae']:.3f}    total_rmse = {mr['total_rmse']:.3f}    total_wrae= {wr.get('total_wrae', float('nan')):.2f}%")
    print(f"  nmae_overall = {nmae:.4f}   (Σ|err| / Σ gt-crossings)")


if __name__ == "__main__":
    main()
