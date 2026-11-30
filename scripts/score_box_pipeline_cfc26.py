#!/usr/bin/env python3
"""Score a box pipeline's per-clip counts on the CFC26-literal metrics.

Input: the per-clip CSVs a box run writes, one per seed --- either

    inference_results/<tag>_box_seed<S>/count_eval/per_clip_vs_cve_csv_direction.csv
        (LAD buckets; columns pred_up, pred_dn, gt_up, gt_dn, camera, n_frames)
    inference_results/<run>_on_CFC26test/per_clip_vs_crossings.csv
        (CFC26's own test; columns pred_up, pred_dn, true_up, true_dn, camera)

Headline is nMNE exactly as CFC26.pdf Eq. 3 --- IMAGE left/right (nMANE is oriented up/down per camera since 2026-10-08, eval_count.nmane_upstream),
oriented per camera by `upstream_direction` (eval_count.cfc26_net_metrics) ---
reported pooled and per camera, with nMAE / MAE / RMSE / WRAE as secondary
columns. Pooled nMNE is ill-conditioned wherever the cameras' true nets
cancel (its denominator is a signed sum), so the per-camera block is the one
to read; `gt_net_lr` is printed next to it so an unstable cell is visible.

On LAD CSVs the ground truth is re-read from the live annotations CSV by
default (--no-refresh-truth to keep whatever was staged when the run was
scored), so runs scored months apart sit on one label set.

    python scripts/score_box_pipeline_cfc26.py \
        --out-csv inference_results/v3_allboxes_cfc26_metrics.csv \
        inference_results/v3_allboxes_box_seed*/count_eval/per_clip_vs_cve_csv_direction.csv
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[1]))
from paths import LADS_DATA

import argparse
import csv as _csv
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval_count import (  # noqa: E402
    KENAI_UPSTREAM_IS_LEFT, cfc26_net_metrics, mae_rmse, nmae_overall, nmane_upstream, wrae_overall)

ANNOTATIONS_CSV = Path(f"{LADS_DATA}/annotations/Kenai_2021_Full_Season.csv")
CAMS = ["Channel", "LeftFar", "LeftNear", "RightFar", "RightNear"]


def live_cve_truth(path: Path) -> dict[str, tuple[float, float]]:
    """video_file -> (upstream, downstream) from the annotations CSV's CVe columns."""
    _csv.field_size_limit(1 << 26)
    out: dict[str, tuple[float, float]] = {}
    with open(path, newline="") as f:
        for r in _csv.DictReader(f):
            vf = (r.get("video_file") or "").strip()
            if not vf:
                continue
            try:
                out[vf] = (float(r["total_upstream_count_CVE"] or 0),
                           float(r["total_downstream_count_CVE"] or 0))
            except (KeyError, ValueError):
                continue
    return out


def load(path: Path, refresh_truth: bool) -> pd.DataFrame:
    df = pd.read_csv(path)
    gu, gd = ("gt_up", "gt_dn") if "gt_up" in df.columns else ("true_up", "true_dn")
    df = df.rename(columns={gu: "gt_up", gd: "gt_dn"})
    df["gt_up"] = df["gt_up"].astype(float)
    df["gt_dn"] = df["gt_dn"].astype(float)
    if refresh_truth and "video_file" in df.columns and ANNOTATIONS_CSV.is_file():
        truth = live_cve_truth(ANNOTATIONS_CSV)
        hit = df["video_file"].map(lambda v: truth.get(v))
        found = hit.notna()
        if found.any():
            df.loc[found, "gt_up"] = [t[0] for t in hit[found]]
            df.loc[found, "gt_dn"] = [t[1] for t in hit[found]]
    df = df[df["gt_up"].notna() & df["gt_dn"].notna()].reset_index(drop=True)
    if "n_frames" not in df.columns:
        df["n_frames"] = 1
    return df


def score_group(g: pd.DataFrame) -> dict:
    m = cfc26_net_metrics(g.pred_up, g.gt_up, g.pred_dn, g.gt_dn, g.camera)
    mr = mae_rmse(g.pred_up.tolist(), g.gt_up.tolist(), g.pred_dn.tolist(), g.gt_dn.tolist())
    wr = wrae_overall(g.pred_up.tolist(), g.gt_up.tolist(), g.pred_dn.tolist(),
                      g.gt_dn.tolist(), clip_lengths=g.n_frames.tolist())
    left = np.array([KENAI_UPSTREAM_IS_LEFT.get(c, False) for c in g.camera])
    net_lr = np.where(left, g.gt_up - g.gt_dn, g.gt_dn - g.gt_up)
    return {
        "n_clips": len(g),
        "nmne": m["nmne_cfc26"],
        "nmane": nmane_upstream(g.pred_up, g.gt_up, g.pred_dn, g.gt_dn),   # up/down per camera (2026-10-08)
        "nmae": nmae_overall(g.pred_up, g.gt_up, g.pred_dn, g.gt_dn),
        "total_mae": mr["total_mae"], "total_rmse": mr["total_rmse"],
        "total_wrae": wr.get("total_wrae", float("nan")),
        "gt_net_lr": float(np.sum(net_lr)),
        "gt_up": float(g.gt_up.sum()), "gt_dn": float(g.gt_dn.sum()),
        "pred_up": float(g.pred_up.sum()), "pred_dn": float(g.pred_dn.sum()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("per_clip_csvs", nargs="+", type=Path)
    ap.add_argument("--out-csv", type=Path, default=None)
    ap.add_argument("--no-refresh-truth", action="store_true",
                    help="keep each CSV's stored gt columns instead of re-reading the live CVe CSV")
    ap.add_argument("--label", default=None, help="name for this run in the printout (default: from the paths)")
    args = ap.parse_args()

    rows = []
    for path in args.per_clip_csvs:
        if not path.is_file():
            print(f"!! missing {path}", file=sys.stderr)
            continue
        m = re.search(r"seed(\d+)", str(path))
        seed = int(m.group(1)) if m else len(rows)
        df = load(path, refresh_truth=not args.no_refresh_truth)
        for cam, g in [("pooled", df)] + [(c, df[df.camera == c]) for c in CAMS]:
            if not len(g):
                continue
            rows.append({"seed": seed, "camera": cam, **score_group(g), "source": str(path)})
    if not rows:
        print("nothing to score", file=sys.stderr)
        return 1
    out = pd.DataFrame(rows)

    label = args.label or re.sub(r"_seed\d+$", "", Path(args.per_clip_csvs[0]).parts[-3])
    seeds = sorted(out.seed.unique())
    print(f"\n=== {label} — CFC26-literal metrics, seeds {seeds} "
          f"({int(out[out.camera == 'pooled'].n_clips.iloc[0])} clips) ===")
    print(f"{'camera':<11}{'n':>5}  {'nMNE':>16}  {'nMANE':>16}  {'nMAE':>15}  "
          f"{'MAE':>7}  {'RMSE':>7}  {'WRAE%':>7}  {'gt_net_lr':>9}")
    for cam in ["pooled"] + CAMS:
        g = out[out.camera == cam]
        if not len(g):
            continue
        def ms(col, fmt="{:+.3f}"):
            v = g[col].to_numpy(dtype=float)
            v = v[np.isfinite(v)]
            if not len(v):
                return "     nan"
            return (fmt.format(v.mean()) + (" ± " + fmt.format(v.std(ddof=1)).lstrip("+")
                                            if len(v) > 1 else ""))
        print(f"{cam:<11}{int(g.n_clips.iloc[0]):>5}  {ms('nmne'):>16}  {ms('nmane'):>16}  "
              f"{ms('nmae', '{:.3f}'):>15}  {g.total_mae.mean():>7.2f}  {g.total_rmse.mean():>7.2f}  "
              f"{g.total_wrae.mean():>7.1f}  {g.gt_net_lr.iloc[0]:>9.0f}")
    p = out[out.camera == "pooled"]
    print(f"\ncount mass (mean over seeds): pred up {p.pred_up.mean():.0f} / dn {p.pred_dn.mean():.0f}"
          f"   vs CVe up {p.gt_up.iloc[0]:.0f} / dn {p.gt_dn.iloc[0]:.0f}")
    if args.out_csv:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(args.out_csv, index=False)
        print(f"wrote {args.out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
