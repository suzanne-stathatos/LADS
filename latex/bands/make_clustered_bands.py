"""Clustered-arrival F-cap bands for the 259 flagged CVe clips (ADFG window).

Model (fish_stats, "Within a clip, fish arrive in clusters"): cluster centres ~ Poisson(kappa),
sizes K ~ Geom(q) on {1, 2, ...}, arrival offsets N(0, sigma^2) with sigma = 3.25 s;
pi = 1 - (1-q)^2 is the share of fish with a cluster-mate and the fish rate is
lam = kappa / (1-q). pi depends on density: logit pi is linear in log lam through the
per-density-bin fits of latex/fish_stats/data/one_param_fit_s3.25.json (fish-weighted
bin rates from cve_clips.csv).

Band = posterior predictive of the clip total given the F-cap window, by ABC over a
simulated bank: lam log-uniform on a grid, 5th fish's whole-second trial n matched exactly
(n <= 30) or within +-3 % (n > 30, widened to 6 % / 12 % if < 400 simulations match),
total = F + K + fish in (t5, t5+40] (simulated exactly, so the open cluster's spill is
included) + a Polya-Aeppli draw for the rest of the clip. A 5th mark stamped at or after
T leaves no unwatched time, so the band is the counted F + K.

Two independent banks (seeds A, B) are built; the band is read from their union and the
A-vs-B difference of each edge is written out as the Monte-Carlo error of that edge.

Output: data/clustered_bands.csv, one row per flagged clip:
  clust_mean, clust_median, clust_lo95/hi95, clust_lo9999/hi9999, n_acc,
  mc_hi95 / mc_hi9999 (|edge_A - edge_B|), in_clust95, in_clust9999
Run (~10 min):
  python latex/bands/make_clustered_bands.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / "data"
FS = ROOT / "latex" / "fish_stats" / "data"

SIGMA = 3.25
F = 5
D = 40                                   # seconds after the 5th fish simulated exactly
T_MAX = 600
R_PER_BANK = 50_000                      # simulated clips per rate value, per bank
DRAWS = 12                               # far-remainder draws per accepted simulation
LAM = np.exp(np.linspace(math.log(1e-3), math.log(10.0), 130))   # fish / s, log-uniform prior
LEVELS = {"95": 0.95, "9999": 0.9999}

# ---------------------------------------------------------------- pi(lam)
# Default: logit pi linear in log lam through the three density-bin fits of the paper (899 CVe clips).
# Calibration-budget sweep (scripts/calibration_budget_pi.py): the relation is overridden by
#   LAD_PI_LOGIT="B0,B1"   the logit-linear coefficients fitted on a SUBSET of CVe clips
#   LAD_PI_CONST="p"       a flat pi(lam) = p for every rate (p = 0 is independent arrivals: the
#                          Poisson band, i.e. zero calibration clips)
# so the whole band machinery below runs unchanged on another calibration set.
import os as _os
clips = pd.read_csv(FS / "cve_clips.csv")
fit = json.loads((FS / "one_param_fit_s3.25.json").read_text())["models"]["geom"]
_x, _y = [], []
for b, (lo, hi) in {"2-9": (2, 9), "10-49": (10, 49), "50+": (50, 10**6)}.items():
    c = clips[(clips.cve_total >= lo) & (clips.cve_total <= hi)]
    _x.append(math.log(float(np.sum(c.cve_total ** 2 / c.T_s) / np.sum(c.cve_total))))
    p = fit["by_density"][b]["pi_best"]
    _y.append(math.log(p / (1 - p)))
B1, B0 = np.polyfit(_x, _y, 1)
PI_CONST = None                           # set -> pi_of ignores lam
if _os.environ.get("LAD_PI_LOGIT"):
    B0, B1 = (float(v) for v in _os.environ["LAD_PI_LOGIT"].split(","))
if _os.environ.get("LAD_PI_CONST"):
    PI_CONST = float(_os.environ["LAD_PI_CONST"])
    assert 0.0 <= PI_CONST <= 0.95, PI_CONST
    B0, B1 = (math.log(PI_CONST / (1 - PI_CONST)) if PI_CONST > 0 else -50.0), 0.0   # finite for JSON


def pi_of(lam: float) -> float:
    if PI_CONST is not None:
        return PI_CONST
    return float(np.clip(1 / (1 + math.exp(-(B0 + B1 * math.log(lam)))), 0.02, 0.95))


# ---------------------------------------------------------------- simulation bank
def simulate(lam: float, R: int, rng) -> dict:
    q = 1 - math.sqrt(1 - pi_of(lam)); kappa = lam * (1 - q)
    H = min(T_MAX + D, D + 60 * F / lam)
    lo, hi = -5 * SIGMA, H + 5 * SIGMA
    ncl = rng.poisson(kappa * (hi - lo), size=R)
    csim = np.repeat(np.arange(R), ncl)
    cent = rng.uniform(lo, hi, size=int(ncl.sum()))
    size = rng.geometric(1 - q, size=cent.size)
    fsim = np.repeat(csim, size)
    t = np.repeat(cent, size) + rng.normal(0, SIGMA, size=int(size.sum()))
    keep = (t >= 0) & (t < H)
    fsim, t = fsim[keep], t[keep]
    key = np.sort(fsim * 1e4 + t)
    cnt = np.bincount(fsim, minlength=R)
    start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    sims = np.flatnonzero(cnt >= F)
    t5 = key[start[sims] + F - 1] - sims * 1e4
    valid = t5 < min(T_MAX, H - D)
    lost = int(np.sum((t5 >= H - D) & (t5 < T_MAX) & (H < T_MAX + D)))
    if lost:
        print(f"  warning: lam {lam:.4g}: {lost} sims past the simulated horizon dropped", flush=True)
    sims, t5 = sims[valid], t5[valid]
    cum = np.stack([np.searchsorted(key, sims * 1e4 + t5 + d, side="right") - (start[sims] + F)
                    for d in range(D + 1)], 1).astype(np.int16)
    return dict(n=(np.floor(t5).astype(np.int32) + 1), t5=t5.astype(np.float32), cum=cum,
                q=np.full(t5.size, q, np.float32), kappa=np.full(t5.size, kappa, np.float32))


def build_bank(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    parts = [simulate(lam, R_PER_BANK, rng) for lam in LAM]
    bank = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    order = np.argsort(bank["n"], kind="stable")
    return {k: v[order] for k, v in bank.items()}


def accepted(bank: dict, n: int, min_acc: int = 400) -> np.ndarray:
    for tol in (0.03, 0.06, 0.12):
        w = 0 if n <= 30 else max(1, int(round(tol * n)))
        a, b = np.searchsorted(bank["n"], [n - w, n + w + 1])
        if b - a >= min_acc or tol == 0.12:
            return np.arange(a, b)


def totals(bank: dict, sel: np.ndarray, T: int, K: int, rng) -> np.ndarray:
    sel = np.repeat(sel, DRAWS)
    tau = np.maximum(T - bank["t5"][sel].astype(float), 0.0)
    near = bank["cum"][sel, np.minimum(np.floor(tau).astype(int), D)].astype(np.int64)
    C = rng.poisson(bank["kappa"][sel] * np.maximum(tau - D, 0.0))
    extra = np.zeros_like(C)
    pos = C > 0
    extra[pos] = rng.negative_binomial(C[pos], 1 - bank["q"][sel][pos].astype(float))
    return F + K + near + C + extra


def edges(tot: np.ndarray) -> dict:
    out = {}
    for tag, L in LEVELS.items():
        a = (1 - L) / 2
        out[f"lo{tag}"] = float(np.quantile(tot, a, method="inverted_cdf"))
        out[f"hi{tag}"] = float(np.quantile(tot, 1 - a, method="inverted_cdf"))
    return out


def main() -> None:
    Dcsv = pd.read_csv(DATA / "fcap_bernoulli_ci.csv", low_memory=False)
    P = Dcsv[(Dcsv.fcap_flag == 1) & Dcsv.cve.notna()].reset_index(drop=True)
    cache = {(r["camera"], r["clip"]): r for r in json.loads((DATA / "caphit_cache.json").read_text()) if r["clip"]}
    print(f"logit pi = {B0:.3f} + {B1:.3f} log lam; building banks ...", flush=True)
    banks = [build_bank(20260917), build_bank(20260918)]
    print("bank sizes:", [b["n"].size for b in banks], flush=True)
    rng = np.random.default_rng(7)
    rows = []
    for r in P.to_dict("records"):
        rec = cache[(r["camera"], r["clip"])]
        T, K, y = int(r["T"]), int(r["kings"]), float(r["cve"])
        n = max(int(t) for t in rec["t_marks"]) + 1
        row = dict(camera=r["camera"], clip=r["clip"], T=T, n=n, kings=K, cve=y)
        if n > T:                                      # 5th mark stamped after the clip: nothing unwatched
            e = {f"{s}{tag}": float(F + K) for tag in LEVELS for s in ("lo", "hi")}
            row.update(clust_mean=float(F + K), clust_median=float(F + K), n_acc=0,
                       mc_hi95=0.0, mc_hi9999=0.0, mc_lo95=0.0, mc_lo9999=0.0,
                       **{f"clust_{k}": v for k, v in e.items()})
        else:
            parts = [totals(b, accepted(b, n), T, K, rng) for b in banks]
            eA, eB = edges(parts[0]), edges(parts[1])
            tot = np.concatenate(parts)
            e = edges(tot)
            row.update(clust_mean=float(tot.mean()), clust_median=float(np.median(tot)),
                       n_acc=int(tot.size // DRAWS),
                       **{f"clust_{k}": v for k, v in e.items()},
                       **{f"mc_{k}": abs(eA[k] - eB[k]) for k in e})
        for tag in LEVELS:
            row[f"in_clust{tag}"] = int(row[f"clust_lo{tag}"] <= y <= row[f"clust_hi{tag}"])
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(DATA / "clustered_bands.csv", index=False)
    for tag in LEVELS:
        lo, hi = out[f"clust_lo{tag}"], out[f"clust_hi{tag}"]
        print(f"{tag}: coverage {100 * out[f'in_clust{tag}'].mean():.1f}% ({out[f'in_clust{tag}'].sum()}/{len(out)}), "
              f"above {(out.cve > hi).sum()}, below {(out.cve < lo).sum()}, median width {(hi - lo).median():.0f}, "
              f"MC |A-B| on hi edge: median {out[f'mc_hi{tag}'].median():.1f}, 90th pct {out[f'mc_hi{tag}'].quantile(.9):.1f}")
    print("min accepted sims (clips with n <= T):", int(out.loc[out.n_acc > 0, "n_acc"].min()))


if __name__ == "__main__":
    main()
