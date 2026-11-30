"""Calibration-budget sweep, step 1: fit the arrival model's pi(lambda) on nested random SUBSETS of the
CVe clips, the way the paper fits it on all of them.

The paper's F-cap band (latex/bands/make_clustered_bands.py) draws its synthetic arrivals from a geometric
cluster model whose only fitted parameter is pi, the share of fish with a cluster-mate (sigma = 3.25 s is held
fixed). pi is fitted on the 899 CVe clips with >= 2 fish (latex/fish_stats/fit_one_param.py: geom model, pi on
a 0.05 grid matching the share of fish with a neighbour within w = 2/3/5/7/10 s), once pooled and once per
density bin (2-9 / 10-49 / 50+ fish); logit pi is then linear in log lambda through the three bin fits. This
script repeats exactly that fit on calibration sets of x CVe clips.

Pool: the CVe clips NOT in the v3 test bucket (1,155 of 1,752), so the test clips the sweep is scored on never
inform the fit (the paper's fit pooled all 1,752). N_DRAWS random permutations of the pool are drawn once; the
calibration set of size x under draw d is the first x clips of permutation d, so the sets are nested in x. x
counts CVe-ANNOTATED clips (the annotation cost); only those with >= 2 fish enter the fit, as in the paper.

Small-set rule: a density bin with fewer than MIN_BIN fit clips is left out of the logit-linear fit; with two
bins left the line goes through those two; with fewer, pi(lambda) is flat at the pooled pi. The rule used is
recorded per (x, draw).

Outputs  results/analysis/calib_budget/pi_fits.csv    one row per (x, draw)
         results/analysis/calib_budget/pi_fits.json   the chosen permutation (closest to the across-draw median
                                                      pi(lambda) at 0.03 / 0.1 / 0.3 fish/s over TRAIN_SIZES),
                                                      its B0/B1 and clip list per training size -> step 2
                                                      (experiments/calibration_budget_build_splits.sh) builds the splits from it
Run (~5 min):
  python scripts/calibration_budget_pi.py
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "latex" / "fish_stats"))
import fit_one_param as FO  # noqa: E402  (loads cve_clips.csv / cve_clicks.csv at import)

OUT_DIR = ROOT / "results" / "analysis" / "calib_budget"
SPLIT_V3 = ROOT / "data" / "splits" / "tier_full.json"
SIGMA = 3.25
R_DRAWS = 6                                   # simulated clips per (grid pi, clip), as fit_one_param main
GRID = np.round(np.linspace(0, 1, 21), 3)     # pi grid, 0.05 steps
BINS = {"2-9": (2, 9), "10-49": (10, 49), "50+": (50, 10**6)}
MIN_BIN = 10
SIZES = [10, 20, 30, 50, 100, 200, 300, 500, 800]      # + the whole pool, appended at run time
TRAIN_SIZES = [10, 30, 100, 300]                        # + the whole pool; x = 0 is pi = 0 (no fit needed)
N_DRAWS = 20
PERM_SEED = 20261026
REF_RATES = (0.03, 0.1, 0.3)                            # fish/s, where cap-hit clips live

# ------------------------------------------------------------------ data (module globals: forked workers read them)
_test = {c["video_file"].rsplit(".", 1)[0] for c in json.loads(SPLIT_V3.read_text())["test"]}
POOL = sorted(c for c in FO.clips["clip"] if c not in _test)
_times = {}
for c, g in FO.ev.groupby("clip"):
    if c in _test:
        continue
    t = np.sort(g["t_s"].to_numpy())
    if len(t) >= 2:
        _times[c] = t
FIT_STEMS = sorted(_times)                              # pool clips with >= 2 clicked fish
N_FISH = np.array([len(_times[c]) for c in FIT_STEMS])
OBS = np.array([FO.counts_within(_times[c]) for c in FIT_STEMS], float)        # (clips, W)
_clips = FO.clips.set_index("clip")
CVE_TOTAL = _clips.loc[FIT_STEMS, "cve_total"].to_numpy(float)
T_S = _clips.loc[FIT_STEMS, "T_s"].to_numpy(float)
POS = {c: i for i, c in enumerate(FIT_STEMS)}


def _sim_grid_point(gi: int) -> np.ndarray:
    """Simulated neighbour counts of every fit clip at pi = GRID[gi]: (clips, W), averaged over R_DRAWS."""
    theta = min(float(1 - math.sqrt(1 - GRID[gi])), 0.999)
    rng = np.random.default_rng(1000 + gi)
    out = np.zeros((len(FIT_STEMS), len(FO.W_ALL)))
    for ci, c in enumerate(FIT_STEMS):
        T = float(FO.T_of[c])
        acc = np.zeros(len(FO.W_ALL))
        for _ in range(R_DRAWS):
            acc += FO.counts_within(FO.sim_geom(int(N_FISH[ci]), T, theta, SIGMA, rng))
        out[ci] = acc / R_DRAWS
    return out


def fit_subset(S: np.ndarray, idx: np.ndarray) -> dict:
    """The paper's pi fit on the fit clips `idx` (indices into FIT_STEMS): pooled pi (grid argmin + parabolic
    refinement), per-bin grid pi, bin rates, and the logit-linear pi(lambda) with the small-set rule."""
    if idx.size == 0:
        return dict(n_fit=0, fish=0, pi_pooled=np.nan, B0=np.nan, B1=np.nan, rule="no fit clips",
                    **{f"n_{b}": 0 for b in BINS}, **{f"pi_{b}": np.nan for b in BINS})
    n = N_FISH[idx]
    nn = n.sum()
    obs = (OBS[idx] * 1.0).sum(0) / nn
    pooled = (S[:, idx, :]).sum(1) / nn                                    # (grid, W)
    sse = ((pooled[:, FO.fit_idx] - obs[FO.fit_idx]) ** 2).sum(1)
    best = int(np.argmin(sse))
    if 0 < best < len(GRID) - 1:
        y0, y1, y2 = sse[best - 1], sse[best], sse[best + 1]
        den = y0 - 2 * y1 + y2
        off = 0.5 * (y0 - y2) / den if den > 0 else 0.0
        pi_hat = float(np.clip(GRID[best] + off * (GRID[1] - GRID[0]), 0.0, 1.0))
    else:
        pi_hat = float(GRID[best])
    res = dict(n_fit=int(idx.size), fish=int(nn), pi_pooled=pi_hat, rmse_fit_pp=float(100 * math.sqrt(sse[best] / len(FO.fit_idx))))
    xs, ys = [], []
    for b, (lo, hi) in BINS.items():
        m = (n >= lo) & (n <= hi)
        res[f"n_{b}"] = int(m.sum())
        if m.sum() == 0:
            res[f"pi_{b}"] = np.nan
            continue
        nb = n[m].sum()
        ob = (OBS[idx][m]).sum(0) / nb
        pb = (S[:, idx[m], :]).sum(1) / nb
        sb = ((pb[:, FO.fit_idx] - ob[FO.fit_idx]) ** 2).sum(1)
        p = float(GRID[int(np.argmin(sb))])
        res[f"pi_{b}"] = p
        # the bin's fish-weighted rate, as make_clustered_bands.py (cve_total / T_s of the clips in the bin)
        mb = (CVE_TOTAL[idx] >= lo) & (CVE_TOTAL[idx] <= hi)
        if m.sum() >= MIN_BIN and mb.sum() > 0 and 0.0 < p < 1.0:
            xs.append(math.log(float(np.sum(CVE_TOTAL[idx][mb] ** 2 / T_S[idx][mb]) / np.sum(CVE_TOTAL[idx][mb]))))
            ys.append(math.log(p / (1 - p)))
    if len(xs) >= 2:
        B1, B0 = np.polyfit(xs, ys, 1)
        res.update(B0=float(B0), B1=float(B1), rule=f"logit-linear through {len(xs)} bins")
    else:
        pc = min(max(pi_hat, 0.02), 0.95)
        res.update(B0=float(math.log(pc / (1 - pc))), B1=0.0, rule="flat at pooled pi (< 2 bins with >= %d clips)" % MIN_BIN)
    return res


def pi_at(B0: float, B1: float, lam: float) -> float:
    return float(np.clip(1 / (1 + math.exp(-(B0 + B1 * math.log(lam)))), 0.02, 0.95))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--draws", type=int, default=N_DRAWS)
    ap.add_argument("--workers", type=int, default=21)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sizes = SIZES + [len(POOL)]
    train_sizes = TRAIN_SIZES + [len(POOL)]
    print(f"pool {len(POOL)} non-test CVe clips, {len(FIT_STEMS)} with >= 2 fish ({N_FISH.sum()} fish); "
          f"sizes {sizes}; training sizes {train_sizes}; {args.draws} draws", flush=True)
    with get_context("fork").Pool(min(args.workers, len(GRID))) as pool:
        S = np.stack(pool.map(_sim_grid_point, range(len(GRID))))         # (grid, clips, W)
    print(f"simulated the pi grid in {time.time() - t0:.0f} s", flush=True)
    full = fit_subset(S, np.arange(len(FIT_STEMS)))
    print(f"whole pool: pi {full['pi_pooled']:.3f}, bins {full['pi_2-9']}/{full['pi_10-49']}/{full['pi_50+']} "
          f"(n {full['n_2-9']}/{full['n_10-49']}/{full['n_50+']}), logit pi = {full['B0']:.3f} + {full['B1']:.3f} log lam",
          flush=True)

    rng = np.random.default_rng(PERM_SEED)
    perms = [rng.permutation(len(POOL)) for _ in range(args.draws)]
    rows = []
    for d, perm in enumerate(perms):
        for x in sizes:
            drawn = [POOL[i] for i in perm[:x]]
            idx = np.array(sorted(POS[c] for c in drawn if c in POS), int)
            r = fit_subset(S, idx)
            rows.append(dict(x=x, draw=d, n_drawn=x, **r,
                             **{f"pi_at_{lam:g}": pi_at(r["B0"], r["B1"], lam) for lam in REF_RATES}))
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT_DIR / "pi_fits.csv", index=False)

    # the training permutation: closest to the across-draw median pi(lambda) over the training sizes
    cols = [f"pi_at_{lam:g}" for lam in REF_RATES]
    sub = tab[tab["x"].isin(train_sizes)].copy()
    for c in cols:
        sub[c + "_logit"] = np.log(sub[c] / (1 - sub[c]))
        sub[c + "_dev"] = (sub[c + "_logit"] - sub.groupby("x")[c + "_logit"].transform("median")).abs()
    score = sub.groupby("draw")[[c + "_dev" for c in cols]].sum().sum(1)
    chosen = int(score.idxmin())
    by_x = {}
    for x in train_sizes:
        r = tab[(tab["x"] == x) & (tab["draw"] == chosen)].iloc[0]
        by_x[str(x)] = dict(B0=float(r["B0"]), B1=float(r["B1"]), rule=str(r["rule"]), n_fit=int(r["n_fit"]),
                            fish=int(r["fish"]), pi_pooled=float(r["pi_pooled"]),
                            pi_bins={b: (None if pd.isna(r[f"pi_{b}"]) else float(r[f"pi_{b}"])) for b in BINS},
                            n_bins={b: int(r[f"n_{b}"]) for b in BINS},
                            pi_at={f"{lam:g}": float(r[f"pi_at_{lam:g}"]) for lam in REF_RATES},
                            clips=[POOL[i] for i in perms[chosen][:x]])
    meta = dict(pool_n=len(POOL), pool_fit_n=len(FIT_STEMS), pool_fish=int(N_FISH.sum()), perm_seed=PERM_SEED,
                n_draws=args.draws, sizes=sizes, train_sizes=train_sizes, sigma_s=SIGMA, min_bin=MIN_BIN,
                grid_step=float(GRID[1] - GRID[0]), r_draws=R_DRAWS, whole_pool_fit=full,
                chosen_draw=chosen, chosen_score=float(score.loc[chosen]),
                draw_scores={int(k): float(v) for k, v in score.items()}, by_x=by_x,
                x0=dict(note="x = 0: pi = 0 at every rate (independent arrivals, the Poisson band); "
                             "built with LAD_PI_CONST=0"),
                runtime_s=float(time.time() - t0))
    (OUT_DIR / "pi_fits.json").write_text(json.dumps(meta, indent=1))

    print(f"\nchosen draw {chosen} (score {score.loc[chosen]:.3f}; draws range {score.min():.3f}-{score.max():.3f})")
    print(f"{'x':>5} {'n_fit':>5} {'pi_pool':>7}  {'pi 2-9/10-49/50+':>18}  {'B0':>6} {'B1':>6}  pi@0.03/0.1/0.3   rule")
    for x in train_sizes:
        b = by_x[str(x)]
        pb = "/".join("-" if v is None else f"{v:.2f}" for v in b["pi_bins"].values())
        pa = "/".join(f"{v:.2f}" for v in b["pi_at"].values())
        print(f"{x:>5} {b['n_fit']:>5} {b['pi_pooled']:>7.3f}  {pb:>18}  {b['B0']:>6.2f} {b['B1']:>6.2f}  {pa}   {b['rule']}")
    print("\nacross-draw spread of pi at 0.1 fish/s (median [min, max]) per size:")
    for x in sizes:
        g = tab[tab["x"] == x]["pi_at_0.1"]
        print(f"  x {x:>5}: {g.median():.3f} [{g.min():.3f}, {g.max():.3f}]  n_fit median {tab[tab['x'] == x]['n_fit'].median():.0f}")
    print(f"wrote {OUT_DIR / 'pi_fits.csv'} and pi_fits.json in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
