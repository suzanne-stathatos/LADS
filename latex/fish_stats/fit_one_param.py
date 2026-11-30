"""Single-parameter clustering models for CVe arrival times, 0 = independent fish,
1 = every fish has at least one cluster-mate. Fit conditional on each clip's own
fish count n and length T (so density is never a free parameter).

Models (sigma = fixed cluster spread, seconds):
  pairs(pi):   each fish is paired w.p. pi (pairs share a centre, members at centre+N(0,s^2)),
               the rest are uniform singletons.       pi = fraction of fish with a mate.
  geom(theta): Neyman-Scott clusters with Geometric sizes P(k)=(1-theta)theta^(k-1) (Polya-Aeppli);
               fish-weighted P(has a mate) = 1-(1-theta)^2 =: pi.
Statistic: S(w) = fraction of fish whose nearest other fish (any direction) is within w seconds.
Fit window: w in 2..10 s (sub-2 s is shaped by click mechanics: 46.7 % same-frame ties).

Results (2026-09-16, geom model, pooled over 899 clips / 27,399 clicks): pi = 0.68 [0.65, 0.70]
at sigma 2 s, 0.77 [0.75, 0.80] at 3.25 s, 0.85 at 5 s, 0.65 at 3.25 s with same-frame clicks
merged. A single pi does not fit across strata: fitted alone it is ~0.35-0.50 on clips with
2-9 fish and on LeftFar/RightFar, ~0.70-0.95 on clips with 50+ fish and on Channel/LeftNear.
Interactive check of the model: the "Kenai Clustering Explorer" artifact built from these fits.

Run (writes data/one_param_fit_<tag>.json):
    python fit_one_param.py main   # sigma 3.25 s, 6 draws
    python fit_one_param.py sens   # sigma 2 / 5 s, merged ties
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
D = HERE / "data"
OUT = D
clips = pd.read_csv(D / "cve_clips.csv")
ev = pd.read_csv(D / "cve_clicks.csv")
T_of = dict(zip(clips["clip"], clips["T_s"]))
cam_of = dict(zip(clips["clip"], clips["camera"]))
date_of = dict(zip(clips["clip"], clips["date"]))

W_ALL = np.array([0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30, 45, 60], float)
W_FIT = np.array([2, 3, 5, 7, 10], float)
fit_idx = np.searchsorted(W_ALL, W_FIT)


def nn_dist(t: np.ndarray) -> np.ndarray:
    t = np.sort(t)
    d = np.diff(t)
    left = np.r_[np.inf, d]
    right = np.r_[d, np.inf]
    return np.minimum(left, right)


def counts_within(t: np.ndarray) -> np.ndarray:
    nn = nn_dist(t)
    return (nn[:, None] <= W_ALL[None, :]).sum(0)


def reflect(x, T):
    x = np.abs(x)
    x = np.where(x > T, 2 * T - x, x)
    return np.clip(x, 0, T)


def sim_pairs(n, T, pi, sigma, rng):
    k = rng.binomial(n, pi)
    k -= k % 2
    npairs = k // 2
    single = rng.uniform(0, T, n - 2 * npairs)
    if npairs:
        c = rng.uniform(0, T, npairs)
        mem = reflect(np.repeat(c, 2) + rng.normal(0, sigma, 2 * npairs), T)
        return np.r_[single, mem]
    return single


def sim_geom(n, T, theta, sigma, rng):
    sizes = []
    tot = 0
    while tot < n:
        s = int(rng.geometric(1 - theta)) if theta > 0 else 1
        s = min(s, n - tot)
        sizes.append(s)
        tot += s
    sizes = np.array(sizes)
    c = rng.uniform(0, T, len(sizes))
    return reflect(np.repeat(c, sizes) + rng.normal(0, sigma, n), T)


def main(sigma: float = 3.25, R: int = 6, merge_ties: bool = False, tag: str = "") -> dict:
    times = {}
    for c, g in ev.groupby("clip"):
        if merge_ties:
            t = g.groupby("t_frame")["t_s"].first().to_numpy()
        else:
            t = g["t_s"].to_numpy()
        if len(t) >= 2:
            times[c] = np.sort(t)
    stems = sorted(times)
    obs = np.array([counts_within(times[c]) for c in stems], float)      # (clips, W)
    n = np.array([len(times[c]) for c in stems])
    grid = np.round(np.linspace(0, 1, 21), 3)
    models = {"pairs": (sim_pairs, grid), "geom": (sim_geom, np.round(1 - np.sqrt(1 - grid), 4))}  # theta s.t. pi grid
    res = {"sigma": sigma, "merge_ties": merge_ties, "n_clips": len(stems), "n_fish": int(n.sum()),
           "W_ALL": W_ALL.tolist(), "obs_S": (obs.sum(0) / n.sum()).tolist(), "models": {}}
    sims = {}
    for name, (fn, params) in models.items():
        S = np.zeros((len(params), len(stems), len(W_ALL)))
        for gi, p in enumerate(params):
            rng = np.random.default_rng(1000 + gi)
            for ci, c in enumerate(stems):
                T = float(T_of[c])
                acc = np.zeros(len(W_ALL))
                for _ in range(R):
                    acc += counts_within(fn(n[ci], T, p if name == "pairs" else min(p, 0.999), sigma, rng))
                S[gi, ci] = acc / R
        sims[name] = S
        pooled = S.sum(1) / n.sum()                                         # (grid, W)
        sse = ((pooled[:, fit_idx] - res["obs_S"] and 0) if False else
               ((pooled[:, fit_idx] - np.array(res["obs_S"])[fit_idx]) ** 2).sum(1))
        best = int(np.argmin(sse))
        # parabolic refinement on the pi grid
        if 0 < best < len(grid) - 1:
            y0, y1, y2 = sse[best - 1], sse[best], sse[best + 1]
            den = y0 - 2 * y1 + y2
            off = 0.5 * (y0 - y2) / den if den > 0 else 0.0
            pi_hat = float(grid[best] + off * (grid[1] - grid[0]))
        else:
            pi_hat = float(grid[best])
        # block bootstrap over camera-days (precomputed per-clip sims)
        blocks = pd.Series([f"{cam_of[c]}|{date_of[c]}" for c in stems])
        codes, uniq = pd.factorize(blocks)
        rng = np.random.default_rng(7)
        boot = []
        for _ in range(400):
            pick = rng.integers(0, len(uniq), len(uniq))
            w = np.bincount(pick, minlength=len(uniq))[codes].astype(float)
            nn_ = (w * n).sum()
            o = (w[:, None] * obs).sum(0) / nn_
            p = (w[None, :, None] * S).sum(1) / nn_
            s = ((p[:, fit_idx] - o[fit_idx]) ** 2).sum(1)
            boot.append(float(grid[int(np.argmin(s))]))
        # per density bucket: best pi when fitted on that bucket alone + fit at the pooled best
        buckets = {"2-9": (n >= 2) & (n <= 9), "10-49": (n >= 10) & (n <= 49), "50+": n >= 50}
        by_bucket = {}
        for bname, msk in buckets.items():
            nb = n[msk].sum()
            ob = obs[msk].sum(0) / nb
            pb = S[:, msk].sum(1) / nb
            sb = ((pb[:, fit_idx] - ob[fit_idx]) ** 2).sum(1)
            by_bucket[bname] = dict(clips=int(msk.sum()), fish=int(nb), pi_best=float(grid[int(np.argmin(sb))]),
                                    obs_S=ob.tolist(), fit_S_at_pooled=pb[best].tolist(), indep_S=pb[0].tolist())
        by_cam = {}
        cams = np.array([cam_of[c] for c in stems])
        for cam in sorted(set(cams)):
            msk = cams == cam
            nb = n[msk].sum()
            ob = obs[msk].sum(0) / nb
            pb = S[:, msk].sum(1) / nb
            sb = ((pb[:, fit_idx] - ob[fit_idx]) ** 2).sum(1)
            by_cam[cam] = dict(clips=int(msk.sum()), fish=int(nb), pi_best=float(grid[int(np.argmin(sb))]),
                               obs_S=ob.tolist(), fit_S_at_pooled=pb[best].tolist(), indep_S=pb[0].tolist())
        res["models"][name] = dict(
            pi_hat=pi_hat, pi_grid_best=float(grid[best]), pi_boot_ci=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            theta_hat=(float(1 - np.sqrt(max(1 - pi_hat, 0))) if name == "geom" else None),
            mean_cluster_size=(float(1 / np.sqrt(max(1 - pi_hat, 1e-9))) if name == "geom" else None),
            sse_best=float(sse[best]), rmse_fit_pp=float(100 * np.sqrt(sse[best] / len(W_FIT))),
            fit_S=pooled[best].tolist(), indep_S=pooled[0].tolist(), all_clustered_S=pooled[-1].tolist(),
            by_density=by_bucket, by_camera=by_cam)
    (OUT / f"one_param_fit{tag}.json").write_text(json.dumps(res, indent=1))
    return res


def show(res):
    print(f"\n=== sigma {res['sigma']} s, merge_ties={res['merge_ties']}: {res['n_clips']} clips, {res['n_fish']} fish")
    w = res["W_ALL"]
    print("w (s):        " + " ".join(f"{x:>5g}" for x in w))
    print("observed S %: " + " ".join(f"{100*x:5.1f}" for x in res["obs_S"]))
    for name, m in res["models"].items():
        print(f"-- {name}: pi_hat {m['pi_hat']:.3f}  (boot 95% {m['pi_boot_ci'][0]:.2f}-{m['pi_boot_ci'][1]:.2f})  "
              f"fit RMSE {m['rmse_fit_pp']:.2f} pp" + (f"  theta {m['theta_hat']:.3f}, mean cluster size {m['mean_cluster_size']:.2f}" if m["theta_hat"] is not None else ""))
        print("   pi=0     S %: " + " ".join(f"{100*x:5.1f}" for x in m["indep_S"]))
        print("   fitted   S %: " + " ".join(f"{100*x:5.1f}" for x in m["fit_S"]))
        print("   pi=1     S %: " + " ".join(f"{100*x:5.1f}" for x in m["all_clustered_S"]))
        for b, v in m["by_density"].items():
            print(f"   density {b:>5} fish ({v['clips']} clips): pi fitted alone {v['pi_best']:.2f}; obs vs fitted@pooled at 2/5/10 s: "
                  + " ".join(f"{100*v['obs_S'][i]:.1f}/{100*v['fit_S_at_pooled'][i]:.1f}" for i in (2, 4, 6)))
        print("   per camera pi fitted alone: " + ", ".join(f"{c} {v['pi_best']:.2f}" for c, v in m["by_camera"].items()))


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "main"
    if which == "main":
        show(main(3.25, tag="_s3.25"))
    elif which == "sens":
        for s in (2.0, 5.0):
            show(main(s, R=4, tag=f"_s{s}"))
        show(main(3.25, R=4, merge_ties=True, tag="_s3.25_merged"))
