"""fig_pi_variation.py -- supplement figure fig:pi-variation: how pi is fitted, and how it varies with clip density.

(a) The statistic pi is fitted to: the share of fish whose nearest other fish in the clip is within w seconds, for
    the 899 CVe clips with at least two clicked fish, against the geometric-cluster model simulated on the same
    clips (own count and length, sigma = 3.25 s) at pi = 0, 0.5, the fitted pi_hat and 1. Curves use
    fit_one_param.py's simulator with R = 40 simulations per clip (the fit itself: 21-point grid, R = 6,
    parabolic refinement to pi_hat; its own curves are in one_param_fit_s3.25.json).
(b) pi fitted separately to clips with 2-9, 10-49 and 50+ fish, at sigma = 3.25 s (points) and over
    sigma = 2-5 s (vertical bars), against the pooled fit and its camera-day bootstrap interval.

Reads   latex/fish_stats/data/one_param_fit_s{2.0,3.25,5.0}.json; cve_clicks.csv / cve_clips.csv via fit_one_param
Writes  figures/paper/pi_variation.{pdf,png}; paper/data/fig_pi_variation.json (curves cached there; --recompute)
    python figures/code/fig_pi_variation.py [--recompute]
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[2]))
from paths import LADS_REPO

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, f"{LADS_REPO}/latex/fish_stats/one_param")
import matplotlib.pyplot as plt  # noqa: E402
from paper_style import FULL_WIDTH_IN, DATA_DIR, save  # noqa: E402  (output path + print-scale check only)

plt.rcdefaults()                                   # matplotlib defaults for text and style (2026-10-12)
plt.rcParams["pdf.fonttype"] = 42                 # embed TrueType so the PDF text stays searchable

FS = Path(f"{LADS_REPO}/latex/fish_stats/data")
CACHE = Path(DATA_DIR) / "fig_pi_variation.json"
SIGMA, R = 3.25, 40
FITS = {"s2": "one_param_fit_s2.0.json", "main": "one_param_fit_s3.25.json", "s5": "one_param_fit_s5.0.json"}
BINS = [("2-9", 2, 9), ("10-49", 10, 49), ("50+", 50, None)]


_CTX: dict = {}      # filled before forking; workers inherit it


def _one(args):
    gi, pi = args
    F, stems, n = _CTX["F"], _CTX["stems"], _CTX["n"]
    theta = min(1 - np.sqrt(1 - pi), 0.999)
    rng = np.random.default_rng(1000 + gi)
    acc = np.zeros(len(F.W_ALL))
    for ci, c in enumerate(stems):
        T = float(F.T_of[c])
        for _ in range(R):
            acc += F.counts_within(F.sim_geom(n[ci], T, theta, SIGMA, rng))
    return (acc / (R * _CTX["N"])).tolist()


def simulate_curves(pis: list[float]) -> dict:
    """Pooled S(w) at each pi, on the same clips as the fit, with the fit's own simulator."""
    import fit_one_param as F
    times = {c: np.sort(g["t_s"].to_numpy()) for c, g in F.ev.groupby("clip") if len(g) >= 2}
    stems = sorted(times)
    n = np.array([len(times[c]) for c in stems])
    N = int(n.sum())
    obs = np.array([F.counts_within(times[c]) for c in stems], float).sum(0) / N
    _CTX.update(F=F, stems=stems, n=n, N=N)
    t0 = time.time()
    with Pool(min(len(pis), 8)) as p:
        S = p.map(_one, list(enumerate(pis)))
    fit_idx = F.fit_idx.tolist()
    rmse = [float(100 * np.sqrt(((np.array(s)[fit_idx] - obs[fit_idx]) ** 2).mean())) for s in S]
    med = {name: float(np.median(n[(n >= lo) & ((n <= hi) if hi else True)])) for name, lo, hi in BINS}
    return dict(W=F.W_ALL.tolist(), W_FIT=F.W_FIT.tolist(), pis=pis, S=S, obs=obs.tolist(), rmse_fit_pp=rmse,
                n_clips=len(stems), n_fish=N, n_max=int(n.max()), bin_median_n=med, sigma=SIGMA, R=R,
                runtime_s=time.time() - t0)


def main() -> int:
    fits = {k: json.loads((FS / f).read_text())["models"]["geom"] for k, f in FITS.items()}
    main_fit = fits["main"]
    pi_hat, ci = main_fit["pi_hat"], main_fit["pi_boot_ci"]
    pis = [0.0, 0.5, round(pi_hat, 4), 1.0]
    if CACHE.exists() and "--recompute" not in sys.argv and json.loads(CACHE.read_text())["pis"] == pis:
        cur = json.loads(CACHE.read_text())
    else:
        cur = simulate_curves(pis)
    W, S, obs = np.array(cur["W"]), 100 * np.array(cur["S"]), 100 * np.array(cur["obs"])
    wf = cur["W_FIT"]

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(FULL_WIDTH_IN, 2.9), layout="constrained",
                                   gridspec_kw=dict(width_ratios=[1.45, 1.0]))

    # ---- (a) the statistic pi is fitted to
    ax = axa
    ax.axvspan(wf[0], wf[-1], color="0.85", lw=0, zorder=0, label="fit window")
    labels = [r"$\pi$ = 0 (independent)", r"$\pi$ = 0.5", rf"$\pi$ = {pi_hat:.2f} (best fit)", r"$\pi$ = 1"]
    for s_, lab in zip(S, labels):
        ax.plot(W, s_, label=lab)
    ax.plot(W, obs, "ko", label="CVe clips")
    ax.set_xscale("log")
    ax.set_xlim(0.45, 70)
    ax.set_ylim(0, 102)
    ax.set_xticks([0.5, 1, 2, 5, 10, 20, 60])
    ax.set_xticklabels(["0.5", "1", "2", "5", "10", "20", "60"])
    ax.set_xlabel("$w$ (s)")
    ax.set_ylabel("fish with another fish within $w$ (%)")
    ax.set_title(r"(a) The statistic $\pi$ is fitted to")
    ax.legend(loc="lower right")

    # ---- (b) pi by clip density
    ax = axb
    ax.axhspan(ci[0], ci[1], color="0.85", lw=0, zorder=0, label="95% interval")
    ax.axhline(pi_hat, color="k", ls="--", zorder=1, label="pooled fit")
    first = True
    for name, lo, hi in BINS:
        x = cur["bin_median_n"][name]
        hi_ = hi if hi else cur["n_max"]
        v = {k: fits[k]["by_density"][name]["pi_best"] for k in fits}
        ylo, yhi = min(v.values()), max(v.values())
        ax.errorbar(x, v["main"], xerr=[[x - lo], [hi_ - x]], yerr=[[v["main"] - ylo], [yhi - v["main"]]],
                    fmt="o", color="C0", capsize=3, zorder=3,
                    label="per count range" if first else None)
        first = False
    ax.set_xscale("log")
    ax.set_xlim(1.6, 1300)
    ax.set_xticks([2, 5, 10, 20, 50, 100, 500])
    ax.set_xticklabels(["2", "5", "10", "20", "50", "100", "500"])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_ylim(0, 1)
    ax.set_xlabel("fish clicked in the clip")
    ax.set_ylabel(r"$\pi$")
    ax.set_title("(b) By clip density")
    ax.legend(loc="lower right")

    scale = save(fig, "pi_variation")
    plt.close(fig)

    out = dict(cur, pi_hat=pi_hat, pi_boot_ci=ci, print_scale=scale,
               by_density={name: {k: fits[k]["by_density"][name]["pi_best"] for k in fits} for name, _, _ in BINS},
               by_density_clips={name: main_fit["by_density"][name]["clips"] for name, _, _ in BINS},
               paper_fit=dict(grid="0..1 step 0.05 (21 values)", R=6, rmse_fit_pp=main_fit["rmse_fit_pp"],
                              pi_grid_best=main_fit["pi_grid_best"]))
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(out, indent=1))
    for pi, s, r in zip(cur["pis"], S, cur["rmse_fit_pp"]):
        print(f"pi {pi:<6} S(2 s) {s[2]:5.1f} %   RMSE on fit windows {r:5.2f} pp")
    print(f"observed S(2 s) {obs[2]:.1f} %;  bins {out['by_density']}  medians {cur['bin_median_n']}")
    print(f"wrote {CACHE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
