"""Clustered-arrival F-cap band (mean, median, 95% and 99.99% edges) for EVERY cap-hit clip.

latex/bands/make_clustered_bands.py defines the model and computes the band for the 259 cap-hit clips that
have an CVe re-annotation. The paper's season-wide figures (fcap_figure_panel: daily totals over all clips)
need the same predictive on the other ~4,500 cap-hit clips, whose inputs (clip length T, 5th-mark trial n,
kings K) are in the same files. This script reuses that module's functions unchanged, keeps its 259 rows
verbatim (so bands.tex's numbers are untouched), and computes the rest in parallel with a per-clip seed.

Inputs   latex/bands/data/fcap_bernoulli_ci.csv, latex/bands/data/caphit_cache.json,
         latex/bands/data/clustered_bands.csv
Output   paper/data/clustered_bands_all_caphit.csv   one row per cap-hit clip:
           camera, clip, T, n, kings, cve (NaN when no CVe), point_est (= stored F*T/t5 + kings total),
           clust_mean, clust_median, clust_lo95, clust_hi95, clust_lo9999, clust_hi9999, n_acc,
           mc_*, in_clust95, in_clust9999 (NaN when no CVe), source ("bands.tex" | "this script")

    python figures/code/clustered_bands_all_caphit.py [--workers 12]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zlib
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BANDS = ROOT / "latex" / "bands"
OUT = ROOT / "paper" / "data" / "clustered_bands_all_caphit.csv"
sys.path.insert(0, str(BANDS))
import make_clustered_bands as M  # noqa: E402  (fits pi(lam) at import; main() is guarded)

BANKS = None   # filled in the parent before forking; workers inherit it copy-on-write


def band_row(r: dict) -> dict:
    T, K, n = int(r["T"]), int(r["kings"]), int(r["n"])
    row = dict(camera=r["camera"], clip=r["clip"], T=T, n=n, kings=K, cve=r["cve"], point_est=r["point_est"])
    if n > T:
        row.update(clust_mean=float(M.F + K), clust_median=float(M.F + K), n_acc=0,
                   **{f"clust_{s}{tag}": float(M.F + K) for tag in M.LEVELS for s in ("lo", "hi")},
                   **{f"mc_{s}{tag}": 0.0 for tag in M.LEVELS for s in ("lo", "hi")})
    else:
        rng = np.random.default_rng(zlib.crc32(r["clip"].encode()))       # reproducible per clip
        parts = [M.totals(b, M.accepted(b, n), T, K, rng) for b in BANKS]
        eA, eB = M.edges(parts[0]), M.edges(parts[1])
        tot = np.concatenate(parts)
        e = M.edges(tot)
        row.update(clust_mean=float(tot.mean()), clust_median=float(np.median(tot)), n_acc=int(tot.size // M.DRAWS),
                   **{f"clust_{k}": v for k, v in e.items()}, **{f"mc_{k}": abs(eA[k] - eB[k]) for k in e})
    y = r["cve"]
    for tag in M.LEVELS:
        row[f"in_clust{tag}"] = (int(row[f"clust_lo{tag}"] <= y <= row[f"clust_hi{tag}"]) if y == y else np.nan)
    row["source"] = "this script"
    return row


def main() -> int:
    global BANKS
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    t0 = time.time()
    D = pd.read_csv(BANDS / "data" / "fcap_bernoulli_ci.csv", low_memory=False)
    hit = D[D.fcap_flag == 1].reset_index(drop=True)
    cache = {(r["camera"], r["clip"]): r for r in json.loads((BANDS / "data" / "caphit_cache.json").read_text()) if r["clip"]}
    done = pd.read_csv(BANDS / "data" / "clustered_bands.csv")
    done["source"] = "bands.tex"
    done = done.merge(hit[["clip", "point_est"]], on="clip", how="left")
    done_clips = set(done["clip"])
    todo, skipped = [], []
    for r in hit.to_dict("records"):
        if r["clip"] in done_clips:
            continue
        rec = cache.get((r["camera"], r["clip"]))
        marks = rec["t_marks"] if rec else []
        if not marks:
            skipped.append(r["clip"])
            continue
        todo.append(dict(camera=r["camera"], clip=r["clip"], T=int(r["T"]), kings=int(r["kings"]),
                         n=max(int(t) for t in marks) + 1, cve=float(r["cve"]) if r["cve"] == r["cve"] else np.nan,
                         point_est=r["point_est"]))
    print(f"{len(hit)} cap-hit clips: {len(done)} from bands.tex, {len(todo)} to compute, {len(skipped)} skipped "
          f"(no ADFG marks in cache): {skipped[:10]}", flush=True)
    print(f"logit pi = {M.B0:.3f} + {M.B1:.3f} log lam; building banks ...", flush=True)
    BANKS = [M.build_bank(20260917), M.build_bank(20260918)]
    print(f"bank sizes {[b['n'].size for b in BANKS]}  ({time.time() - t0:.0f}s)", flush=True)
    rows = []
    with get_context("fork").Pool(args.workers) as pool:
        for i, row in enumerate(pool.imap_unordered(band_row, todo, chunksize=8), 1):
            rows.append(row)
            if i % 250 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} clips  ({time.time() - t0:.0f}s)", flush=True)
    out = pd.concat([done, pd.DataFrame(rows)], ignore_index=True, sort=False)
    out = out.sort_values(["camera", "clip"]).reset_index(drop=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    new = out[out.source == "this script"]
    print(f"\nwrote {OUT}: {len(out)} rows | new rows: mean clust_mean/point_est "
          f"{(new.clust_mean / new.point_est.replace(0, np.nan)).median():.3f} (median), "
          f"sum point {new.point_est.sum():.0f} vs sum clust_mean {new.clust_mean.sum():.0f}; "
          f"min n_acc {int(out.loc[out.n_acc > 0, 'n_acc'].min())}; {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
