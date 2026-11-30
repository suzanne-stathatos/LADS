"""Maximum-likelihood tuning of the Beta(a, b) prior on p for the analytic F-cap band.

Instead of guessing priors (flat, Jeffreys, the sparse/dense season fits of Figure 8),
fit the two Beta parameters on the deal-1 CALIBRATION clips -- the same clips the
conformal band fits q-hat on -- and score the resulting analytic 95 % band on the
deal-1 HELD-OUT clips, which play no part in the fit.

Four likelihoods are maximised, all on the 101-point p grid of
scripts/fcap_bernoulli_grid_ci.py (so a fitted prior can be dropped straight into the
band):

  pred  the bands-curve likelihood: the probability the band's own predictive
        distribution puts on the clip's CVe count,
            L_i(a, b) = P_ab(X_i = x_i*),  x_i* = round((y_i - F_i - K_i) / m_i),
        where P_ab(X = x) = sum_j post_j(a, b) Binomial(tau_i, p_j).pmf(x) is the
        predictive the 95 % band is read from (posterior = Beta(a,b) x window
        likelihood, grid-normalised).  Clips whose CVe count lies outside the model's
        support (y < F+K or y > F+K+m*tau) have zero likelihood under EVERY prior, so
        they carry no information about (a, b) and are left out of this fit; they
        still count as misses in every coverage number.
  win   type-II (empirical-Bayes) likelihood of the watched windows the band sees,
            L_i(a, b) = sum_j w_j(a, b) p_j^{s_i} (1 - p_j)^{f_i}
        (the grid form of the Beta-Binomial marginal; the stopping rule of the
        window is likelihood-ignorable, so the binomial coefficient is a constant).
        Uses no CVe labels.
  cve   the same marginal likelihood on the CVe-observed whole-clip activity,
            L_i(a, b) = sum_j w_j(a, b) p_j^{S_i} (1 - p_j)^{T_i - S_i},
        S_i = CVe active seconds in the whole clip -- the maximum-likelihood version
        of the moment-fitted "season" priors of Figure 8.
  full  the model's full marginal for a clip, window AND count: win x pred (the
        binomial coefficients cancel), i.e. sum_j w_j p_j^{s+x*} (1-p_j)^{f+tau-x*}.
        'pred' is the conditional (forecast) likelihood given the window and 'win' the
        window marginal; both are partial likelihoods of the same model, 'full' is
        their product.  The F-th mark closes the window (negative-binomial sampling),
        whose p-dependence is the same p^s (1-p)^f, so the stopping rule is ignorable.

Each objective is evaluated on a log-spaced (a, b) grid, then the best grid point is
refined with Nelder-Mead in (log a, log b).  The same (a, b) grid is scanned for the
coverage and median width of the 95 % band on the calibration and on the held-out
clips, which gives (i) the ceiling: the best coverage ANY single Beta prior reaches on
the held-out clips, even when tuned on them, and (ii) the honest number: the prior
that maximises calibration coverage, scored on the held-out clips.  A clip bootstrap
of the calibration set gives the spread of the pred-MLE and of its held-out coverage.

Because coverage of one clip under one prior does not depend on the split, the scan keeps
the (prior x clip) in-band matrix, and the deal-1 numbers are then checked against random
re-deals of the same 130/129 shape: the prior that maximises coverage on one half, scored
on the other, against the flat prior (wins / ties / losses), the in-sample gain any single
prior can show on the scoring half, and the same for the pred-MLE refitted per deal.

Outputs (all in latex/bands/)
  figs/fig9_priors_MLE.pdf   A likelihood landscape, B held-out coverage landscape,
                             C fitted priors on p, D held-out bands under the pred-MLE
  tab_priors_mle.tex         one row per prior: parameters, fit, coverage, width
  macros_mle.tex             every number quoted in bands.tex (\\mle* macros)
  data/beta_prior_mle.json   the fitted parameters and scan results
  data/beta_prior_mle_scan.npz  the (prior x clip) in-band and width matrices of the scan

Run:
  python latex/bands/fit_beta_prior_mle.py
  ... --figure-only    rebuild the figure, table and macros from the scan and bootstrap cached in
                       data/beta_prior_mle.json (seconds instead of ~10 min); the JSON is not rewritten
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy import optimize, stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
import scripts.fcap_bernoulli_grid_ci as M  # noqa: E402

DATA = HERE / "data"
SPLIT = ROOT / "results" / "fcap_bernoulli_grid" / "panelE_deal1_split.csv"
FIGS = HERE / "figs"
FIGURE_ONLY = "--figure-only" in sys.argv[1:]
SMOKE = "--smoke" in sys.argv[1:]            # tiny grid and counts, outputs to a scratch dir: exercises every code path
SEED = 20260914
N_BOOT = 200 if not SMOKE else 3             # clip bootstraps of the calibration set
N_REDEAL = 1000 if not SMOKE else 20         # random 130/129 re-deals scored from the in-band matrix
N_REDEAL_MLE = 100 if not SMOKE else 2       # re-deals on which the pred-MLE is refitted (expensive)
N_GRID = 101                      # p grid, as shipped
LEVEL = 0.95
# (a, b) scan grid, log-spaced.  a+b is the prior's worth in pseudo-trials; the window
# likelihood carries median f ~ 150 quiet seconds, so priors worth < 1 up to ~10^4
# trials are all in range.  Both grids contain 0, so the flat prior Beta(1, 1) is a grid point.
LOG_A = np.linspace(-1.5, 2.0, 57 if not SMOKE else 8)          # a = 0.03 .. 100
LOG_B = np.linspace(-1.0, 4.0, 61 if not SMOKE else 6)          # b = 0.1  .. 10,000
OUT = HERE if not SMOKE else Path(sys.argv[sys.argv.index("--smoke") + 1])
FIGS_OUT, DATA_OUT = (FIGS, DATA) if not SMOKE else (OUT, OUT)
if SMOKE:
    OUT.mkdir(parents=True, exist_ok=True)

# ---- palette (make_bands.py)
SURF = "#ffffff"; INK = "#0b0b0b"; INK2 = "#52514e"; MUTED = "#898781"
GRIDC = "#e1e0d9"; AXISC = "#c3c2b7"
AN = "#2a78d6"; AQ = "#1baf7a"; MISS = "#d03b3b"; DENSE_C = "#7b3fb3"; CF = "#eb6834"
MLE_C = "#c98a00"                  # the fitted prior (amber, the "fitted on calibration" slot of Fig. 8)
WIN_C = "#0e8a8a"; CVE_C = "#8a5a0e"; FULL_C = "#5b7f1e"
TEXTW = 6.5
plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7.2, "axes.edgecolor": AXISC, "axes.linewidth": 0.8,
    "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "grid.color": GRIDC,
    "grid.linewidth": 0.6, "grid.linestyle": "-", "legend.frameon": False,
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "pdf.fonttype": 42, "xtick.major.size": 3, "ytick.major.size": 3,
})
NUM: dict[str, str] = {}


def pct(v: float) -> str:
    return f"{100 * v:.1f}"


def tag(ax, s, x=-0.01):
    ax.text(x, 1.03, s, transform=ax.transAxes, fontsize=10, fontweight="bold", ha="right", va="bottom")


def fishlog(ax, ticks=(0, 1, 3, 10, 30, 100, 300, 1000, 3000)):
    fns = (lambda v: np.log10(np.maximum(v, 0) + 1), lambda u: 10 ** u - 1)
    ax.set_yscale("function", functions=fns)
    ax.set_yticks(ticks); ax.set_yticklabels([f"{t:,}" for t in ticks])
    ax.yaxis.set_minor_locator(mticker.NullLocator())


# ============================================================ data: the 259 flagged CVe clips, deal 1
D = pd.read_csv(DATA / "fcap_bernoulli_ci.csv", low_memory=False)
P = D[(D.fcap_flag == 1) & D.cve.notna()].copy()
P["m"] = P.F_clip / P.s_active
split = pd.read_csv(SPLIT)[["camera", "clip", "bucket"]]
P = P.merge(split, on=["camera", "clip"], how="left").reset_index(drop=True)
assert P.bucket.notna().all(), "flagged clip missing from the deal-1 split"
cal = (P.bucket == "calibration").values
held = ~cal
n_pop, n_cal, n_held = len(P), int(cal.sum()), int(held.sum())

y = P.cve.values.astype(float)
base = (P.F_clip + P.kings).values.astype(float)
m = P.m.values.astype(float)
tau = P.tau.values.astype(int)
s = P.s_active.values.astype(int)
f = P.f_quiet.values.astype(int)
T = P["T"].values.astype(int)
S_cve = P.cve_active_s.values                              # whole-clip CVe active seconds (may be NaN)
ceiling = base + m * tau
in_support = (y >= base - 1e-9) & (y <= ceiling + 1e-9)
x_star = np.clip(np.round((y - base) / m), 0, tau).astype(int)   # lattice cell holding the CVe count

M.set_grid_and_prior(N_GRID, "uniform")
G = M.GRID
# per-clip pieces that do not depend on the prior
LIK = np.stack([np.nan_to_num(G ** s[i] * (1 - G) ** f[i]) for i in range(n_pop)])        # (n, 101)
TAU_MAX = int(tau.max())
PM = np.zeros((n_pop, N_GRID, TAU_MAX + 1))                                                # binomial tables
for i in range(n_pop):
    PM[i, :, : tau[i] + 1] = stats.binom.pmf(np.arange(tau[i] + 1)[None, :], tau[i], G[:, None])
ok_cve = np.isfinite(S_cve)
LIK_CVE = np.zeros((n_pop, N_GRID))
for i in np.flatnonzero(ok_cve):
    with np.errstate(divide="ignore", invalid="ignore"):
        LIK_CVE[i] = np.nan_to_num(G ** int(S_cve[i]) * (1 - G) ** int(T[i] - S_cve[i]))


def beta_w(a: float, b: float) -> np.ndarray:
    """Beta(a, b) prior weights on the p grid, normalised (M._beta_w: half-bin clip at the ends)."""
    w = M._beta_w(N_GRID, a, b)
    return w / w.sum()


def predictive(w: np.ndarray, idx=slice(None)) -> np.ndarray:
    """(n_idx, TAU_MAX+1) predictive pmf of X for every clip in idx under prior weights w."""
    post = w[None, :] * LIK[idx]
    post /= post.sum(1, keepdims=True)
    pmf = np.einsum("ij,ijk->ik", post, PM[idx])
    return pmf / pmf.sum(1, keepdims=True)


def band(pmf: np.ndarray, idx=slice(None), level=LEVEL):
    """Exact-quantile band [lo, hi] in fish for the rows of pmf (clips idx)."""
    a = (1 - level) / 2
    cdf = np.cumsum(pmf, 1)
    xlo = (cdf < a).sum(1)                       # == searchsorted(cdf, a, 'left') per row
    xhi = (cdf < 1 - a).sum(1)
    return base[idx] + m[idx] * xlo, base[idx] + m[idx] * xhi


def score_w(yv, lov, hiv):
    w = np.maximum(hiv - lov, 1.0)
    return np.maximum((lov - yv) / w, (yv - hiv) / w)


def qhat(scores, alpha=0.05):
    n = len(scores)
    k = math.ceil((n + 1) * (1 - alpha))
    return float(np.sort(scores)[k - 1]) if k <= n else math.inf


def conformal_band(lov, hiv, q):
    w = np.maximum(hiv - lov, 1.0)
    return np.maximum(lov - q * w, 0.0), hiv + q * w


def cov_width(w: np.ndarray, idx: np.ndarray):
    lo, hi = band(predictive(w, idx), idx)
    inb = (lo <= y[idx]) & (y[idx] <= hi)
    return float(inb.mean()), float(np.median(hi - lo)), int(inb.sum())


# ---------------------------------------------------------------- the three log-likelihoods (per clip, mean)
FIT_PRED = cal & in_support           # the bands-curve fit uses in-support calibration clips only
FIT_WIN = cal
FIT_CVE = cal & ok_cve


def ll_pred(a: float, b: float, idx=FIT_PRED) -> float:
    pmf = predictive(beta_w(a, b), idx)
    p_y = pmf[np.arange(pmf.shape[0]), x_star[idx]]
    return float(np.mean(np.log(np.maximum(p_y, 1e-300))))


def ll_win(a: float, b: float, idx=FIT_WIN) -> float:
    return float(np.mean(np.log(np.maximum(LIK[idx] @ beta_w(a, b), 1e-300))))


def ll_cve(a: float, b: float, idx=FIT_CVE) -> float:
    return float(np.mean(np.log(np.maximum(LIK_CVE[idx] @ beta_w(a, b), 1e-300))))


def ll_full(a: float, b: float, idx=FIT_PRED) -> float:
    return ll_win(a, b, idx) + ll_pred(a, b, idx)


OBJ = {"pred": ll_pred, "win": ll_win, "cve": ll_cve, "full": ll_full}


def refine(fn, a0: float, b0: float) -> tuple[float, float, float]:
    """Nelder-Mead in (log a, log b) from the best grid point; returns (a, b, value)."""
    res = optimize.minimize(lambda v: -fn(math.exp(v[0]), math.exp(v[1])),
                            x0=[math.log(a0), math.log(b0)], method="Nelder-Mead",
                            options=dict(xatol=1e-4, fatol=1e-7, maxiter=2000))
    return math.exp(res.x[0]), math.exp(res.x[1]), -res.fun


def fit_coarse(fn, step=4):
    """MLE of fn on a resample: coarse grid (every `step`-th point), then Nelder-Mead from the best
    interior point AND from the best point on the b -> 0 edge (where the likelihood is flat and a
    single restart can stall), keeping the higher.  Returns (a, b, value)."""
    pts = [(i, j) for i in range(0, AA.shape[0], step) for j in range(0, AA.shape[1], step)]
    vals = {ij: fn(float(AA[ij]), float(BB[ij])) for ij in pts}
    edge = [ij for ij in pts if ij[1] == 0]
    interior = [ij for ij in pts if ij[1] > 0]
    fits = [refine(fn, float(AA[ij]), float(BB[ij])) for ij in (max(interior, key=vals.get), max(edge, key=vals.get))]
    return max(fits, key=lambda t: t[2])


# ---------------------------------------------------------------- scan the (a, b) grid
print(f"{n_pop} flagged CVe clips: {n_cal} calibration / {n_held} held-out; "
      f"in-support {int(in_support.sum())} (calibration {int(FIT_PRED.sum())}); CVe activity known {int(ok_cve.sum())}")
AA, BB = np.meshgrid(10.0 ** LOG_A, 10.0 ** LOG_B, indexing="ij")
LL = {k: np.full(AA.shape, np.nan) for k in OBJ}
INB = np.zeros(AA.shape + (n_pop,), dtype=bool)          # in-band matrix: (a, b, clip) -- split-independent
WIDM = np.zeros(AA.shape + (n_pop,), dtype=np.float32)   # band width per (a, b, clip)
I_FLAT, J_FLAT = int(np.argmin(np.abs(LOG_A))), int(np.argmin(np.abs(LOG_B)))
assert abs(AA[I_FLAT, J_FLAT] - 1) < 1e-9 and abs(BB[I_FLAT, J_FLAT] - 1) < 1e-9, "flat prior must be a grid point"
if FIGURE_ONLY:
    _J = json.loads((DATA_OUT / "beta_prior_mle.json").read_text())
    assert _J["log_a"] == LOG_A.tolist() and _J["log_b"] == LOG_B.tolist(), "saved scan grid differs from the script's"
    for k in OBJ:
        LL[k] = np.array(_J["scan"][f"ll_{k}"])
    _Z = np.load(DATA_OUT / "beta_prior_mle_scan.npz")
    INB, WIDM = _Z["inb"], _Z["width"]
    FITS = {k: dict(v) for k, v in _J["fits"].items()}
    print("figure-only: scan, fits, bootstrap and re-deals read from data/beta_prior_mle.json / _scan.npz")
for i in range(0 if FIGURE_ONLY else AA.shape[0]):
    for j in range(AA.shape[1]):
        a, b = float(AA[i, j]), float(BB[i, j])
        for k, fn in OBJ.items():
            LL[k][i, j] = fn(a, b)
        lo_, hi_ = band(predictive(beta_w(a, b)))
        INB[i, j] = (lo_ <= y) & (y <= hi_)
        WIDM[i, j] = hi_ - lo_
    print(f"  scan row {i + 1}/{AA.shape[0]} (a = {AA[i, 0]:.3g})", end="\r")
print()
COV_CAL, COV_HELD, COV_ALL = INB[:, :, cal].mean(2), INB[:, :, held].mean(2), INB.mean(2)
WID_CAL, WID_HELD = np.median(WIDM[:, :, cal], axis=2), np.median(WIDM[:, :, held], axis=2)
assert abs(COV_HELD[I_FLAT, J_FLAT] - cov_width(beta_w(1, 1), np.flatnonzero(held))[0]) < 1e-12

# ---------------------------------------------------------------- the MLEs
if not FIGURE_ONLY:
    FITS = {}
for k, fn in ([] if FIGURE_ONLY else OBJ.items()):
    i, j = np.unravel_index(np.nanargmax(LL[k]), LL[k].shape)
    a, b, v = refine(fn, float(AA[i, j]), float(BB[i, j]))
    FITS[k] = dict(a=a, b=b, ll=v, grid_a=float(AA[i, j]), grid_b=float(BB[i, j]), grid_ll=float(LL[k][i, j]))
    print(f"MLE {k:4s}: a = {a:.4g}, b = {b:.4g}, mean p = {a / (a + b):.4f}, a+b = {a + b:.4g}, "
          f"mean log-lik {v:.4f} (grid best {LL[k][i, j]:.4f} at {AA[i, j]:.3g}, {BB[i, j]:.3g})")

# coverage-maximising priors: (i) tuned on calibration, scored held-out; (ii) tuned on held-out itself (ceiling)
def argmax_cov(cov, wid):
    """Highest coverage; ties broken by the narrowest median width."""
    best = np.nanmax(cov)
    cand = np.argwhere(cov >= best - 1e-12)
    i, j = min(cand, key=lambda ij: wid[ij[0], ij[1]])
    return int(i), int(j)


ic, jc = argmax_cov(COV_CAL, WID_CAL)
ih, jh = argmax_cov(COV_HELD, WID_HELD)


def refine_cov(cov, wid, idx, top=0.03):
    """Coverage is a step function of (a, b), so its maximum can sit between grid points:
    re-scan every grid cell within `top` of the grid maximum at 5x resolution in log a and
    log b, scoring the clips idx.  The maximum is a tie set (same coverage, same narrowest
    width); the canonical member is the tie with the highest bands-curve likelihood.
    Returns (a, b, coverage, width, n_evaluated, ties) with ties = dict(n, a_lo, a_hi, b_lo, b_hi)."""
    best = np.nanmax(cov)
    da, db = (LOG_A[1] - LOG_A[0]) / 5, (LOG_B[1] - LOG_B[0]) / 5
    seen = {}
    for i, j in np.argwhere(cov >= best - top):
        for la in LOG_A[i] + da * np.arange(-2, 3):
            for lb in LOG_B[j] + db * np.arange(-2, 3):
                key = (round(la, 6), round(lb, 6))
                if key not in seen:
                    seen[key] = cov_width(beta_w(10.0 ** la, 10.0 ** lb), idx)
    c_max = max(v[0] for v in seen.values())
    w_min = min(v[1] for v in seen.values() if v[0] >= c_max - 1e-12)
    ties = [k for k, v in seen.items() if v[0] >= c_max - 1e-12 and v[1] <= w_min + 1e-9]
    la, lb = max(ties, key=lambda k: ll_pred(10.0 ** k[0], 10.0 ** k[1]))
    tie = dict(n=len(ties), a_lo=10.0 ** min(t[0] for t in ties), a_hi=10.0 ** max(t[0] for t in ties),
               b_lo=10.0 ** min(t[1] for t in ties), b_hi=10.0 ** max(t[1] for t in ties))
    return 10.0 ** la, 10.0 ** lb, c_max, w_min, len(seen), tie


if FIGURE_ONLY:
    a_cc, b_cc = FITS["covcal"]["a"], FITS["covcal"]["b"]; a_ch, b_ch = FITS["covheld"]["a"], FITS["covheld"]["b"]
    c_cc, w_cc, _ = cov_width(beta_w(a_cc, b_cc), np.flatnonzero(cal)); n_cc = FITS["covcal"]["n_refined"]
    c_ch, w_ch, _ = cov_width(beta_w(a_ch, b_ch), np.flatnonzero(held)); n_ch = FITS["covheld"]["n_refined"]
    tie_cc, tie_ch = FITS["covcal"]["ties"], FITS["covheld"]["ties"]
else:
    a_cc, b_cc, c_cc, w_cc, n_cc, tie_cc = refine_cov(COV_CAL, WID_CAL, np.flatnonzero(cal))
    a_ch, b_ch, c_ch, w_ch, n_ch, tie_ch = refine_cov(COV_HELD, WID_HELD, np.flatnonzero(held))
print(f"refined max coverage: calibration {100 * c_cc:.1f} % at Beta({a_cc:.3g}, {b_cc:.3g}) width {w_cc:.0f} "
      f"({n_cc} points, {tie_cc['n']} ties over a [{tie_cc['a_lo']:.2f}, {tie_cc['a_hi']:.2f}] b [{tie_cc['b_lo']:.2f}, {tie_cc['b_hi']:.2f}]); "
      f"held-out {100 * c_ch:.1f} % at Beta({a_ch:.3g}, {b_ch:.3g}) width {w_ch:.0f} "
      f"({n_ch} points, {tie_ch['n']} ties over a [{tie_ch['a_lo']:.2f}, {tie_ch['a_hi']:.2f}] b [{tie_ch['b_lo']:.2f}, {tie_ch['b_hi']:.2f}])")
FITS["covcal"] = dict(a=a_cc, b=b_cc, grid_a=float(AA[ic, jc]), grid_b=float(BB[ic, jc]), n_refined=n_cc, ties=tie_cc)
FITS["covheld"] = dict(a=a_ch, b=b_ch, grid_a=float(AA[ih, jh]), grid_b=float(BB[ih, jh]), n_refined=n_ch, ties=tie_ch)

# reference priors of Figure 8 (Beta form on the same clipped grid; flat == the shipped band)
REF = {"flat": (1.0, 1.0), "jeffreys": (0.5, 0.5), "sparse": (0.946, 53.60), "dense": (0.450, 5.64)}
_w_flat = beta_w(1.0, 1.0)
assert np.allclose(_w_flat, np.full(N_GRID, 1.0 / N_GRID))
_lo, _hi = band(predictive(_w_flat))
assert max(np.abs(_lo - P.exact_lo.values).max(), np.abs(_hi - P.exact_hi.values).max()) < 1e-3, \
    "flat-prior band does not reproduce the shipped CSV"          # the CSV is rounded to 4 dp

# ---------------------------------------------------------------- summary rows
ROWS = []
SHORT = {"flat": "flat (shipped)", "jeffreys": "Jeffreys", "sparse": "sparse season fit", "dense": "dense season fit",
         "win": "MLE: watched windows", "cve": "MLE: whole-clip CVe", "pred": "MLE: bands curve",
         "full": "MLE: window $\\times$ count", "covcal": "max cov., calibration", "covheld": "max cov., held-out"}
for key, label in (("flat", "flat (shipped)"), ("jeffreys", "Jeffreys"), ("sparse", "sparse season fit"),
                   ("dense", "dense season fit"),
                   ("win", "MLE on the watched windows"), ("cve", "MLE on whole-clip CVe activity"),
                   ("pred", "MLE on the bands curve (predictive)"), ("full", "MLE on window x count (full model)"),
                   ("covcal", "max coverage on calibration"), ("covheld", "max coverage on held-out (ceiling)")):
    a, b = REF[key] if key in REF else (FITS[key]["a"], FITS[key]["b"])
    w = beta_w(a, b)
    cc, wc, nc = cov_width(w, np.flatnonzero(cal))
    ch, wh, nh = cov_width(w, np.flatnonzero(held))
    ca, wa, na = cov_width(w, np.arange(n_pop))
    row = dict(key=key, label=label, a=a, b=b, mean_p=a / (a + b), pseudo=a + b,
               ll_pred=ll_pred(a, b), ll_win=ll_win(a, b), ll_cve=ll_cve(a, b),
               cov_cal=cc, width_cal=wc, n_cal=nc, cov_held=ch, width_held=wh, n_held=nh,
               cov_all=ca, width_all=wa, n_all=na)
    # "just make the band a bit larger": the same prior at wider nominal levels, and the conformal
    # stretch fitted on the calibration clips with this band as its base (deal 1, alpha = 0.05)
    pmf_all = predictive(w)
    lo95, hi95 = band(pmf_all, slice(None), 0.95)
    for level, tag_ in ((0.99, "NinetyNine"), (0.9999, "FourNines")):
        lo_, hi_ = band(pmf_all, slice(None), level)
        inb = (lo_ <= y) & (y <= hi_)
        row[f"cov_held_{tag_}"] = float(inb[held].mean()); row[f"n_held_{tag_}"] = int(inb[held].sum())
        row[f"width_held_{tag_}"] = float(np.median((hi_ - lo_)[held]))
    sc = score_w(y, lo95, hi95)
    q = qhat(sc[cal])
    clo, chi = conformal_band(lo95, hi95, q)
    inc = (clo <= y) & (y <= chi)
    row.update(qhat=q, cov_cf=float(inc[held].mean()), n_cf=int(inc[held].sum()),
               width_cf=float(np.median((chi - clo)[held])))
    # how far the held-out misses of the 95 % band sit from its edge
    above = held & (y > hi95); below = held & (y < lo95)
    r_above = y[above] / hi95[above]
    row.update(n_above=int(above.sum()), n_below=int(below.sum()),
               above_ratio_median=float(np.median(r_above)) if above.any() else float("nan"),
               n_above_within_ten=int((r_above <= 1.10).sum()), n_above_within_quarter=int((r_above <= 1.25).sum()),
               n_miss_within_quarter_width=int((sc[held & ~((lo95 <= y) & (y <= hi95))] <= 0.25).sum()))
    # McNemar against the flat prior on the held-out clips: discordant pairs and the exact two-sided p
    in95 = (lo95 <= y) & (y <= hi95)
    flat_in = INB[I_FLAT, J_FLAT]
    fo, oo = int((flat_in & ~in95)[held].sum()), int((~flat_in & in95)[held].sum())
    nd = fo + oo
    row.update(disc_flat_only=fo, disc_other_only=oo,
               mcnemar_p=float(min(1.0, 2 * stats.binom.cdf(min(fo, oo), nd, 0.5))) if nd else 1.0)
    ROWS.append(row)
    print(f"{label:38s} Beta({a:8.4g}, {b:8.4g})  mean p {a / (a + b):.4f}  "
          f"ll pred/win/cve {ll_pred(a, b):8.4f} {ll_win(a, b):8.4f} {ll_cve(a, b):9.4f}  "
          f"cov cal {100 * cc:5.1f} ({nc:3d}) held {100 * ch:5.1f} ({nh:3d}/{n_held}) width held {wh:5.1f}  "
          f"| 99%: {100 * row['cov_held_NinetyNine']:.1f} @ {row['width_held_NinetyNine']:.0f}  "
          f"99.99%: {100 * row['cov_held_FourNines']:.1f} @ {row['width_held_FourNines']:.0f}  "
          f"| conformal q-hat {q:.2f}: {100 * row['cov_cf']:.1f} ({row['n_cf']}) @ {row['width_cf']:.0f}  "
          f"| misses above {row['n_above']} (median y/hi {row['above_ratio_median']:.2f}, <=10% {row['n_above_within_ten']}) below {row['n_below']}  "
          f"| vs flat: flat-only {row['disc_flat_only']} / other-only {row['disc_other_only']}, McNemar p {row['mcnemar_p']:.3f}")
RB = {r["key"]: r for r in ROWS}

# ---------------------------------------------------------------- bootstrap of the pred-MLE over calibration clips
rng = np.random.default_rng(SEED)
cal_idx = np.flatnonzero(FIT_PRED)
held_idx = np.flatnonzero(held)
boot = []
for _ in range(0 if FIGURE_ONLY else N_BOOT):
    idx = rng.choice(cal_idx, size=len(cal_idx), replace=True)
    a, b, _ = fit_coarse(lambda a, b, idx=idx: ll_pred(a, b, idx))
    ch, wh, nh = cov_width(beta_w(a, b), held_idx)
    boot.append((a, b, ch, wh))
if FIGURE_ONLY:
    _b = json.loads((DATA_OUT / "beta_prior_mle.json").read_text())["bootstrap"]
    boot = [(a, b, c, w) for a, b, c, w in zip(_b["a"], _b["b"], _b["cov_held"], _b["width_held"])]
boot = np.array(boot)
# On the clipped grid Beta(a, b) has a finite end-heavy limit as b -> 0 (weights g^(a-1)/(1-g)), so the
# likelihood is flat in log b below ~0.1 and Nelder-Mead may run there: count those fits as "at the edge"
# rather than quoting a meaningless tiny b.  The prior mean is taken on the grid (E_w[p]) for the same reason.
B_EDGE = 10.0 ** LOG_B[0]
boot_edge = int((boot[:, 1] < B_EDGE).sum())
boot_meanp = np.array([float(beta_w(a, b) @ G) for a, b in boot[:, :2]])
boot_meanp_int = boot_meanp[boot[:, 1] >= B_EDGE]        # spread of the prior mean over the interior fits
print(f"bootstrap ({N_BOOT}): a 5-95 % [{np.percentile(boot[:, 0], 5):.3g}, {np.percentile(boot[:, 0], 95):.3g}], "
      f"b median {np.median(boot[:, 1]):.3g} ({boot_edge} fits at the b -> 0 edge), "
      f"prior mean p 5-95 % over the interior fits [{np.percentile(boot_meanp_int, 5):.2f}, {np.percentile(boot_meanp_int, 95):.2f}], "
      f"held-out coverage [{100 * np.percentile(boot[:, 2], 5):.1f}, {100 * np.percentile(boot[:, 2], 95):.1f}] %, "
      f"width [{np.percentile(boot[:, 3], 5):.0f}, {np.percentile(boot[:, 3], 95):.0f}]; "
      f"fits with held-out coverage >= flat: {int((boot[:, 2] >= RB['flat']['cov_held'] - 1e-12).sum())}")

# ---------------------------------------------------------------- re-deals: is deal 1 typical?
# Coverage of a clip under a prior is split-independent, so a re-deal is a column sum of INB.
rng_d = np.random.default_rng(SEED + 1)
if FIGURE_ONLY:
    REDEAL = json.loads((DATA_OUT / "beta_prior_mle.json").read_text())["redeal"]
else:
    n_flat = INB[I_FLAT, J_FLAT]
    diffs, gains, flat_at_max, sel = [], [], 0, []
    for _ in range(N_REDEAL):
        perm = rng_d.permutation(n_pop)
        c, t = perm[:n_cal], perm[n_cal:]
        cov_c = INB[:, :, c].mean(2)
        cand = np.argwhere(cov_c >= cov_c.max() - 1e-12)
        wid_c = np.median(WIDM[:, :, c], axis=2)
        i, j = min(cand, key=lambda ij: wid_c[ij[0], ij[1]])          # calibration-tuned prior
        diffs.append(int(INB[i, j, t].sum()) - int(n_flat[t].sum()))    # scored on the other half, vs flat
        sel.append((float(AA[i, j]), float(BB[i, j])))
        cov_t = INB[:, :, t].sum(2)
        gains.append(int(cov_t.max()) - int(n_flat[t].sum()))            # in-sample: best prior on that half
        flat_at_max += int(n_flat[t].sum() >= cov_t.max())
    diffs, gains = np.array(diffs), np.array(gains)
    # the pred-MLE refitted on each deal's calibration half, scored on the other half
    mle_diffs = []
    for _ in range(N_REDEAL_MLE):
        perm = rng_d.permutation(n_pop)
        c, t = perm[:n_cal], perm[n_cal:]
        c_fit = c[in_support[c]]
        a, b, _ = fit_coarse(lambda a, b, idx=c_fit: ll_pred(a, b, idx))
        lo_, hi_ = band(predictive(beta_w(a, b), t), t)
        mle_diffs.append(int(((lo_ <= y[t]) & (y[t] <= hi_)).sum()) - int(n_flat[t].sum()))
        print(f"  MLE re-deal {len(mle_diffs)}/{N_REDEAL_MLE}", end="\r")
    print()
    mle_diffs = np.array(mle_diffs)
    REDEAL = dict(n=N_REDEAL, wins=int((diffs > 0).sum()), ties=int((diffs == 0).sum()), losses=int((diffs < 0).sum()),
                  mean_diff=float(diffs.mean()), diff_lo=float(np.percentile(diffs, 5)), diff_hi=float(np.percentile(diffs, 95)),
                  gain_median=float(np.median(gains)), gain_lo=float(np.percentile(gains, 5)), gain_hi=float(np.percentile(gains, 95)),
                  flat_at_max=flat_at_max, sel=sel,
                  n_mle=N_REDEAL_MLE, mle_wins=int((mle_diffs > 0).sum()), mle_ties=int((mle_diffs == 0).sum()),
                  mle_losses=int((mle_diffs < 0).sum()), mle_mean_diff=float(mle_diffs.mean()),
                  mle_diff_lo=float(np.percentile(mle_diffs, 5)), mle_diff_hi=float(np.percentile(mle_diffs, 95)))
print(f"re-deals ({REDEAL['n']}): calibration-tuned prior vs flat on the other half: wins {REDEAL['wins']} / ties {REDEAL['ties']} / "
      f"losses {REDEAL['losses']}, mean {REDEAL['mean_diff']:+.2f} clips [{REDEAL['diff_lo']:+.0f}, {REDEAL['diff_hi']:+.0f}]; "
      f"in-sample gain of the best prior on the scoring half: median {REDEAL['gain_median']:.0f} clips [{REDEAL['gain_lo']:.0f}, {REDEAL['gain_hi']:.0f}], "
      f"flat at that maximum in {REDEAL['flat_at_max']} deals; pred-MLE refit ({REDEAL['n_mle']}): wins {REDEAL['mle_wins']} / ties {REDEAL['mle_ties']} / "
      f"losses {REDEAL['mle_losses']}, mean {REDEAL['mle_mean_diff']:+.2f} clips")
# pooled over all clips
ip, jp = np.unravel_index(int(np.argmax(COV_ALL)), COV_ALL.shape)
n_above_flat = int((INB.sum(2) > INB[I_FLAT, J_FLAT].sum()).sum())

# ---------------------------------------------------------------- macros
def fmt_ab(v: float) -> str:
    return f"{v:.3g}" if v < 100 else f"{v:,.0f}"


for key, mac in (("pred", "Pred"), ("win", "Win"), ("cve", "Cve"), ("full", "Full"), ("covcal", "CovCal"),
                 ("covheld", "CovHeld"), ("flat", "Flat"), ("jeffreys", "Jeffreys"), ("dense", "Dense"), ("sparse", "Sparse")):
    r = RB[key]
    NUM.update({f"mle{mac}DiscFlatOnly": str(r["disc_flat_only"]), f"mle{mac}DiscOtherOnly": str(r["disc_other_only"]),
                f"mle{mac}McNemarP": f"{r['mcnemar_p']:.2f}"})
    NUM.update({f"mle{mac}CovNinetyNine": pct(r["cov_held_NinetyNine"]), f"mle{mac}NNinetyNine": str(r["n_held_NinetyNine"]),
                f"mle{mac}WidthNinetyNine": f"{r['width_held_NinetyNine']:.0f}",
                f"mle{mac}CovFourNines": pct(r["cov_held_FourNines"]), f"mle{mac}NFourNines": str(r["n_held_FourNines"]),
                f"mle{mac}WidthFourNines": f"{r['width_held_FourNines']:.0f}",
                f"mle{mac}Qhat": f"{r['qhat']:.2f}", f"mle{mac}CovCf": pct(r["cov_cf"]), f"mle{mac}NCf": str(r["n_cf"]),
                f"mle{mac}WidthCf": f"{r['width_cf']:.0f}",
                f"mle{mac}NAbove": str(r["n_above"]), f"mle{mac}NBelow": str(r["n_below"]),
                f"mle{mac}AboveRatioMedian": f"{r['above_ratio_median']:.2f}",
                f"mle{mac}NAboveWithinTen": str(r["n_above_within_ten"]),
                f"mle{mac}NAboveWithinQuarter": str(r["n_above_within_quarter"]),
                f"mle{mac}NMissWithinQuarterWidth": str(r["n_miss_within_quarter_width"])})
    NUM.update({f"mle{mac}A": fmt_ab(r["a"]), f"mle{mac}B": fmt_ab(r["b"]),
                f"mle{mac}MeanP": f"{r['mean_p']:.3f}", f"mle{mac}Pseudo": fmt_ab(r["pseudo"]),
                f"mle{mac}CovCal": pct(r["cov_cal"]), f"mle{mac}CovHeld": pct(r["cov_held"]),
                f"mle{mac}NHeld": str(r["n_held"]), f"mle{mac}WidthHeld": f"{r['width_held']:.0f}",
                f"mle{mac}CovAll": pct(r["cov_all"]), f"mle{mac}WidthAll": f"{r['width_all']:.0f}"})
NUM.update({
    "mleNCal": str(n_cal), "mleNHeld": str(n_held), "mleNPop": str(n_pop),
    "mleNFitPred": str(int(FIT_PRED.sum())), "mleNOutSupportCal": str(int((cal & ~in_support).sum())),
    "mleNOutSupportHeld": str(int((held & ~in_support).sum())),
    "mleNGridA": str(len(LOG_A)), "mleNGridB": str(len(LOG_B)),
    "mleARangeLo": f"{10 ** LOG_A[0]:.2g}", "mleARangeHi": f"{10 ** LOG_A[-1]:.0f}",
    "mleBRangeLo": f"{10 ** LOG_B[0]:.1g}", "mleBRangeHi": f"{10 ** LOG_B[-1]:,.0f}",
    "mleFlatLLPred": f"{RB['flat']['ll_pred']:.2f}", "mlePredLLPred": f"{RB['pred']['ll_pred']:.2f}",
    "mleSparseLLPred": f"{RB['sparse']['ll_pred']:.2f}", "mleDenseLLPred": f"{RB['dense']['ll_pred']:.2f}",
    "mleWinLLPred": f"{RB['win']['ll_pred']:.2f}", "mleCveLLPred": f"{RB['cve']['ll_pred']:.2f}",
    "mleLLGainPred": f"{RB['pred']['ll_pred'] - RB['flat']['ll_pred']:.2f}",
    "mleNBoot": str(N_BOOT),
    "mleBootALo": fmt_ab(float(np.percentile(boot[:, 0], 5))), "mleBootAHi": fmt_ab(float(np.percentile(boot[:, 0], 95))),
    "mleBootBMedian": fmt_ab(float(np.median(boot[:, 1]))), "mleBootBEdge": str(boot_edge),
    "mleBootMeanPLo": f"{np.percentile(boot_meanp_int, 5):.2f}", "mleBootMeanPHi": f"{np.percentile(boot_meanp_int, 95):.2f}",
    "mleBootCovMedian": pct(float(np.median(boot[:, 2]))),
    "mleBootNAtLeastFlat": str(int((boot[:, 2] >= RB['flat']['cov_held'] - 1e-12).sum())),
    "mleBootCovLo": pct(float(np.percentile(boot[:, 2], 5))), "mleBootCovHi": pct(float(np.percentile(boot[:, 2], 95))),
    "mleBootWidthLo": f"{np.percentile(boot[:, 3], 5):.0f}", "mleBootWidthHi": f"{np.percentile(boot[:, 3], 95):.0f}",
    "mleScanCovHeldMax": pct(c_ch), "mleScanCovCalMax": pct(c_cc), "mleScanWidthAtHeldMax": f"{w_ch:.0f}",
    "mleScanNHeldMax": str(int(round(c_ch * n_held))), "mleScanNRefined": f"{n_cc + n_ch:,}",
    "mleCovHeldMin": pct(float(np.nanmin(COV_HELD))),
    "mleNInSupportHeld": str(int((held & in_support).sum())),
    "mleCovHeldTies": str(tie_ch["n"]), "mleCovHeldTieALo": f"{tie_ch['a_lo']:.2f}", "mleCovHeldTieAHi": f"{tie_ch['a_hi']:.2f}",
    "mleCovHeldTieBLo": f"{tie_ch['b_lo']:.2f}", "mleCovHeldTieBHi": f"{tie_ch['b_hi']:.2f}",
    "mleCovCalTies": str(tie_cc["n"]),
    # pooled over all clips
    "mlePooledFlatN": str(int(INB[I_FLAT, J_FLAT].sum())), "mlePooledFlatCov": pct(float(COV_ALL[I_FLAT, J_FLAT])),
    "mlePooledMaxN": str(int(INB[ip, jp].sum())), "mlePooledMaxCov": pct(float(COV_ALL[ip, jp])),
    "mlePooledMaxA": fmt_ab(float(AA[ip, jp])), "mlePooledMaxB": fmt_ab(float(BB[ip, jp])),
    "mlePooledNAboveFlat": str(n_above_flat), "mleNGridPoints": f"{AA.size:,}",
    # re-deals
    "mleRedealN": f"{REDEAL['n']:,}", "mleRedealWins": str(REDEAL["wins"]), "mleRedealTies": str(REDEAL["ties"]),
    "mleRedealLosses": str(REDEAL["losses"]), "mleRedealMeanDiff": f"{REDEAL['mean_diff']:+.1f}",
    "mleRedealDiffLo": f"{REDEAL['diff_lo']:+.0f}", "mleRedealDiffHi": f"{REDEAL['diff_hi']:+.0f}",
    "mleRedealGainMedian": f"{REDEAL['gain_median']:.0f}", "mleRedealGainLo": f"{REDEAL['gain_lo']:.0f}",
    "mleRedealGainHi": f"{REDEAL['gain_hi']:.0f}", "mleRedealFlatAtMax": str(REDEAL["flat_at_max"]),
    "mleRedealFlatAtMaxPct": pct(REDEAL["flat_at_max"] / REDEAL["n"]),
    "mleRedealMleN": str(REDEAL["n_mle"]), "mleRedealMleWins": str(REDEAL["mle_wins"]), "mleRedealMleTies": str(REDEAL["mle_ties"]),
    "mleRedealMleLosses": str(REDEAL["mle_losses"]), "mleRedealMleMeanDiff": f"{REDEAL['mle_mean_diff']:+.1f}",
})
# the shape of the coverage plateau: which priors reach each coverage rung, in pseudo-trials and mean p
_PSEUDO, _MEANP = AA + BB, AA / (AA + BB)
for rung, mac in ((0.75, "SeventyFive"), (0.77, "SeventySeven"), (0.79, "SeventyNine")):
    ok = COV_HELD >= rung - 1e-9
    NUM.update({f"mlePlateau{mac}N": str(int(ok.sum())), f"mlePlateau{mac}Share": pct(float(ok.mean())),
                f"mlePlateau{mac}PseudoLo": f"{_PSEUDO[ok].min():.2g}", f"mlePlateau{mac}PseudoHi": f"{_PSEUDO[ok].max():.2g}",
                f"mlePlateau{mac}MeanPLo": f"{_MEANP[ok].min():.2f}", f"mlePlateau{mac}MeanPHi": f"{_MEANP[ok].max():.2f}"})
for lim, mac in ((20, "Twenty"), (100, "Hundred"), (1000, "Thousand")):
    NUM[f"mleCovMaxPseudo{mac}"] = pct(float(np.nanmax(COV_HELD[_PSEUDO >= lim])))
# the narrowest prior that reaches each coverage rung on the held-out clips (the width price of coverage)
for rung, mac in ((0.80, "Eighty"), (0.85, "EightyFive"), (0.90, "Ninety"), (0.95, "NinetyFive")):
    ok = COV_HELD >= rung - 1e-12
    if ok.any():
        i, j = min(np.argwhere(ok), key=lambda ij: WID_HELD[ij[0], ij[1]])
        NUM[f"mleWidthFor{mac}"] = f"{WID_HELD[i, j]:.0f}"; NUM[f"mleAFor{mac}"] = fmt_ab(float(AA[i, j]))
        NUM[f"mleBFor{mac}"] = fmt_ab(float(BB[i, j])); NUM[f"mleCovFor{mac}"] = pct(float(COV_HELD[i, j]))
    else:
        NUM[f"mleWidthFor{mac}"] = "---"; NUM[f"mleCovFor{mac}"] = "---"
        NUM[f"mleAFor{mac}"] = NUM[f"mleBFor{mac}"] = "---"

# ---------------------------------------------------------------- table
with (OUT / "tab_priors_mle.tex").open("w") as fh:
    fh.write("\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{@{}llrrrrrrrr@{}}\n\\toprule\n")
    fh.write("& & & & \\multicolumn{3}{c}{95\\,\\% band, held-out} & 99\\,\\% band & "
             "\\multicolumn{2}{c}{conformal on this base}\\\\\n"
             "\\cmidrule(lr){5-7}\\cmidrule(lr){8-8}\\cmidrule(l){9-10}\n")
    fh.write("prior on $p$ & $\\mathrm{Beta}(a,\\,b)$ & $a{+}b$ & "
             "$\\bar\\ell_{\\mathrm{pred}}$ & coverage & width & vs flat & coverage (width) & $\\hat q$ & coverage (width)"
             "\\\\\n\\midrule\n")
    for r in ROWS:
        if r["key"] == "win":
            fh.write("\\midrule\n")
        if r["key"] == "covcal":
            fh.write("\\midrule\n")
        vs = "---" if r["key"] == "flat" else f"$+{r['disc_other_only']}/{{-}}{r['disc_flat_only']}$"
        fh.write(f"{SHORT[r['key']]} & $({fmt_ab(r['a'])},\\,{fmt_ab(r['b'])})$ & {fmt_ab(r['pseudo'])} & "
                 f"${r['ll_pred']:.2f}$ & {pct(r['cov_held'])}\\,\\% ({r['n_held']}) & {r['width_held']:.0f} & {vs} & "
                 f"{pct(r['cov_held_NinetyNine'])}\\,\\% ({r['width_held_NinetyNine']:.0f}) & "
                 f"{r['qhat']:.2f} & {pct(r['cov_cf'])}\\,\\% ({r['width_cf']:.0f})\\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")

# ---------------------------------------------------------------- figure 9
from matplotlib.lines import Line2D  # noqa: E402

MARK = [("flat", "flat (shipped)", AN, "o", "-"), ("jeffreys", "Jeffreys", INK2, "v", None),
        ("sparse", "sparse season fit", AQ, "s", "--"), ("dense", "dense season fit", DENSE_C, "D", "--"),
        ("win", "MLE, watched windows", WIN_C, "^", "--"), ("cve", "MLE, whole-clip CVe activity", CVE_C, "P", "--"),
        ("pred", "MLE, bands curve", MLE_C, "*", "-"), ("full", "MLE, window × count", FULL_C, "d", "--"),
        ("covcal", "max coverage on calibration", MISS, "X", None),
        ("covheld", "max coverage on held-out", MISS, "+", None)]
COL = {k: c for k, _, c, _, _ in MARK}


def mark(ax):
    for key, lab, col, mk, _ in MARK:
        r = RB[key]
        kw = dict(edgecolors=SURF, lw=0.7) if mk != "+" else dict(lw=1.4)
        ax.scatter([r["a"]], [r["b"]], s=80 if mk == "*" else 34, marker=mk, color=col, zorder=5, **kw)


def landscape(ax, Z, cmap, levels, lines, xlabel_b=True, extend="neither"):
    cs = ax.contourf(AA, BB, Z, levels=levels, cmap=cmap, extend=extend)
    ax.contour(AA, BB, Z, levels=lines, colors=INK2, linewidths=0.55)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("a"); ax.set_ylabel("b" if xlabel_b else "")
    ax.set_xticks([0.1, 1, 10, 100]); ax.set_yticks([0.1, 1, 10, 100, 1000, 10000])
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,g}"))
    mark(ax)
    return cs


# clustered-arrival bands (make_clustered_bands.py) for panel E, when they have been built
CLU_C = "#d55181"              # magenta: validated all-pairs against AN and MLE_C on the white surface
CLU_CSV = DATA / "clustered_bands.csv"
CLU = None
if CLU_CSV.exists():
    CLU = P[["camera", "clip"]].merge(pd.read_csv(CLU_CSV), on=["camera", "clip"], how="left", validate="one_to_one")
    assert CLU.clust_lo95.notna().all(), "clustered_bands.csv is missing a flagged clip"
else:
    print(f"no {CLU_CSV.name}: panel E (clustered arrivals) skipped -- run make_clustered_bands.py first")

if CLU is None:
    fig = plt.figure(figsize=(TEXTW, 7.4))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.08, 0.95], hspace=.5, wspace=.45, width_ratios=[1, 1])
else:
    # rows A-D keep their 7.4-inch-figure sizes; E adds a row the size of D
    fig = plt.figure(figsize=(TEXTW, 7.4 * (1.0 + 1.08 + 0.95 + 0.95) / (1.0 + 1.08 + 0.95)))
    gs = fig.add_gridspec(4, 2, height_ratios=[1.0, 1.08, 0.95, 0.95], hspace=.5, wspace=.45, width_ratios=[1, 1])
axA, axB = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
axC, axL = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
axD = fig.add_subplot(gs[2, :])

# A: the bands-curve likelihood surface on the calibration clips (relative to its maximum)
Z = LL["pred"]; zmax = float(np.nanmax(Z))
cA = landscape(axA, np.maximum(Z - zmax, -3.0), "Blues", np.linspace(-3.0, 0.0, 13), [-1.0, -0.25], extend="min")
cb = fig.colorbar(cA, ax=axA, fraction=0.05, pad=0.03)
cb.set_ticks([-3, -2, -1, 0]); cb.ax.set_yticklabels(["−3", "−2", "−1", "max"], fontsize=6.5)
cb.set_label("log-lik. − max (nats/clip)", fontsize=6.5, labelpad=2)
axA.set_title(f"bands-curve log-likelihood, {int(FIT_PRED.sum())} calibration clips", fontsize=7.8, color=INK, pad=9)
tag(axA, "A", x=-0.2)

# B: held-out coverage surface, with the median-width contours where coverage is bought with width
cB = landscape(axB, 100 * COV_HELD, "Oranges", np.arange(30, 81, 5), [70, 75, 79], xlabel_b=False, extend="min")
NUM["mleWidthContours"] = " and ".join(str(v) for v in sorted({int(round(v / 5) * 5) for v in np.percentile(WID_HELD, [50, 90])}))
cb = fig.colorbar(cB, ax=axB, fraction=0.05, pad=0.03)
cb.ax.tick_params(labelsize=6.5); cb.set_label("coverage (%)", fontsize=6.5, labelpad=2)
_wl = sorted({int(round(v / 5) * 5) for v in np.percentile(WID_HELD, [50, 90])})   # width contours inside the data range
assert all(WID_HELD.min() < v < WID_HELD.max() for v in _wl), (_wl, WID_HELD.min(), WID_HELD.max())
wc = axB.contour(AA, BB, WID_HELD, levels=_wl, colors=INK, linewidths=0.5, linestyles="--")
axB.clabel(wc, fmt=lambda v: f"width {v:.0f}", fontsize=5.5, inline=True)
axB.set_title(f"coverage of the 95 % band, {n_held} held-out clips", fontsize=7.8, color=INK, pad=9)
tag(axB, "B", x=-0.2)

# C: the priors on p (log mass per bin), the shipped and fitted ones
for key, lab, col, mk, ls in MARK:
    if ls is None:
        continue
    r = RB[key]
    axC.plot(G, beta_w(r["a"], r["b"]), color=col, lw=1.9 if key == "pred" else 1.2, ls=ls)
axC.set_yscale("log"); axC.set_ylim(1e-7, 1.5)
axC.set_xlim(0, 1); axC.set_xticks([0, .25, .5, .75, 1]); axC.set_xticklabels(["0", ".25", ".5", ".75", "1"])
axC.set_xlabel("p = P(second is active)"); axC.set_ylabel("prior mass per bin (log)")
axC.set_title("the priors on p", fontsize=7.8, color=INK, pad=4)
tag(axC, "C", x=-0.3)

# legend panel: one entry per prior -- marker as in A/B, line style as in C
axL.axis("off")
handles, labels = [], []
for key, lab, col, mk, ls in MARK:
    r = RB[key]
    handles.append(Line2D([], [], color=col, marker=mk, ls=ls or "none", lw=1.4 if ls else 0,
                          markersize=9 if mk == "*" else 6, markeredgecolor=SURF if mk != "+" else col,
                          markeredgewidth=0.7 if mk != "+" else 1.4))
    labels.append(f"{lab}: Beta({fmt_ab(r['a'])}, {fmt_ab(r['b'])}), mean p {r['mean_p']:.2f}\n"
                  f"held-out {pct(r['cov_held'])} % ({r['n_held']}/{n_held}), width {r['width_held']:.0f}")
axL.legend(handles, labels, loc="upper left", bbox_to_anchor=(-0.08, 1.1), fontsize=5.8, handlelength=2.0,
           labelspacing=0.5, borderaxespad=0)

# D: held-out bands under the flat prior and the bands-curve MLE
H = P[held].sort_values("N_mean")
h_idx = H.index.values
xh = np.arange(n_held); hy = y[h_idx]
axD.grid(axis="y", zorder=0)
r = RB["pred"]
pmf_h = predictive(beta_w(r["a"], r["b"]), h_idx)
lo4, hi4 = band(pmf_h, h_idx, 0.9999)
in4 = (lo4 <= hy) & (hy <= hi4)
axD.vlines(xh + 0.22, lo4, hi4, color=COL["pred"], lw=3.2, alpha=.32, zorder=1,
           label=f"99.99 % band, MLE prior ({int(in4.sum())}/{n_held} covered, median width {np.median(hi4 - lo4):.0f})")
for key, dx, lab in (("flat", -0.22, "flat prior, Beta(1, 1)"), ("pred", 0.22, f"MLE prior, Beta({fmt_ab(RB['pred']['a'])}, {fmt_ab(RB['pred']['b'])})")):
    r = RB[key]
    lo_, hi_ = band(predictive(beta_w(r["a"], r["b"]), h_idx), h_idx)
    inb = (lo_ <= hy) & (hy <= hi_)
    axD.vlines(xh + dx, lo_, hi_, color=COL[key], lw=1.05, zorder=2,
               label=f"95 % band, {lab} ({int(inb.sum())}/{n_held} covered, median width {np.median(hi_ - lo_):.0f})")
    zz = lo_ == hi_
    axD.scatter(xh[zz] + dx, lo_[zz], marker="_", s=14, color=COL[key], lw=1.05, zorder=2)
axD.scatter(xh, hy, s=8, color=INK, zorder=4, lw=0, label="CVe count")
fishlog(axD)
axD.set_xlim(-1.5, n_held + .5)
axD.set_xlabel(f"{n_held} held-out flagged clips (deal 1), sorted by the flat-prior E[N]")
axD.set_ylabel("fish in clip")
axD.legend(loc="upper left", fontsize=6.6, handlelength=1.4, borderaxespad=0.6, labelspacing=0.45)
axD.text(-0.075, 1.08, "D", transform=axD.transAxes, fontsize=10, fontweight="bold", ha="right", va="bottom")

# E: the bands-curve MLE prior against the clustered-arrival model, same clips, order and axis as D
if CLU is not None:
    axE = fig.add_subplot(gs[3, :], sharex=axD)
    axE.grid(axis="y", zorder=0)
    lo95_m, hi95_m = band(pmf_h, h_idx)
    GROUPS = (("pred", -0.25, COL["pred"], f"MLE prior Beta({fmt_ab(RB['pred']['a'])}, {fmt_ab(RB['pred']['b'])})",
               lo95_m, hi95_m, lo4, hi4),
              ("clust", 0.25, CLU_C, "clustered arrivals",
               CLU.clust_lo95.values[h_idx], CLU.clust_hi95.values[h_idx],
               CLU.clust_lo9999.values[h_idx], CLU.clust_hi9999.values[h_idx]))
    for key, dx, col, lab, l95, h95, l4, h4 in GROUPS:
        i95 = (l95 <= hy) & (hy <= h95)
        i4 = (l4 <= hy) & (hy <= h4)
        axE.vlines(xh + dx, l4, h4, color=col, lw=1.7, alpha=.35, zorder=1,
                   label=f"99.99 %, {lab}: {int(i4.sum())}/{n_held} covered, width {np.median(h4 - l4):.0f}")
        axE.vlines(xh + dx, l95, h95, color=col, lw=0.9, zorder=2,
                   label=f"95 %, {lab}: {int(i95.sum())}/{n_held} covered, width {np.median(h95 - l95):.0f}")
        zz = l95 == h95
        axE.scatter(xh[zz] + dx, l95[zz], marker="_", s=10, color=col, lw=0.9, zorder=2)
        if key == "clust":
            NUM.update(clustNHeld=str(int(i95.sum())), clustCovHeld=pct(i95.mean()),
                       clustWidthHeld=f"{np.median(h95 - l95):.0f}", clustNHeldFourNines=str(int(i4.sum())),
                       clustCovHeldFourNines=pct(i4.mean()), clustWidthHeldFourNines=f"{np.median(h4 - l4):.0f}")
    axE.scatter(xh, hy, s=8, color=INK, zorder=4, lw=0, label="CVe count")
    top = max(float(CLU.clust_hi9999.values[h_idx].max()), float(hi4.max()))
    fishlog(axE, ticks=(0, 1, 3, 10, 30, 100, 300, 1000, 3000) + ((10000,) if top > 10000 else ()))
    axE.set_xlim(-1.5, n_held + .5)
    axE.set_xlabel(axD.get_xlabel())
    axD.set_xlabel("")
    axD.tick_params(labelbottom=False)
    axE.set_ylabel("fish in clip")
    # legend above the panel, MLE entries in the left column and clustered in the right: the clustered
    # 99.99 % bands reach the top of the axis, so an inset legend would sit on data
    hE, lE = axE.get_legend_handles_labels()
    order = [1, 0, 4, 3, 2]            # MLE 95, MLE 99.99, CVe | clustered 95, clustered 99.99
    axE.legend([hE[i] for i in order], [lE[i] for i in order], loc="lower left", bbox_to_anchor=(0.0, 1.0),
               ncol=2, fontsize=6.2, handlelength=1.4, columnspacing=1.2, labelspacing=0.35, borderaxespad=0.2)
    tag(axE, "E", x=-0.075)


def text_overlaps(fig):
    """Pairs of drawn text artists whose bounding boxes intersect: titles, axis labels, the tick
    labels in view, legend entries, annotations and contour labels.  (fig.findobj(Text) would also
    return tick labels of ticks outside the view, which are never drawn.)"""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    items = []

    def add(t, where):
        if t is None or not t.get_visible() or not t.get_text().strip():
            return
        bb = t.get_window_extent(rend)
        if bb.width > 0 and bb.height > 0:
            items.append((t, bb, where))

    for t in fig.texts:
        add(t, "fig")
    for k, ax in enumerate(fig.axes):
        where = f"ax{k}"
        if not ax.axison:                       # axis('off'): nothing of the axes' own text is drawn
            for t in ax.texts:
                add(t, where)
            leg = ax.get_legend()
            if leg is not None:
                for t in leg.get_texts():
                    add(t, where)
            continue
        for t in (ax.title, ax._left_title, ax._right_title, ax.xaxis.label, ax.yaxis.label):
            add(t, where)
        for axis in (ax.xaxis, ax.yaxis):
            if not axis.get_visible():
                continue
            lo_v, hi_v = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not (lo_v <= tick.get_loc() <= hi_v):    # locator positions outside the view are not drawn
                    continue
                for t in (tick.label1, tick.label2):
                    if t.get_visible() and t.get_text().strip():
                        add(t, where)
        for t in ax.texts:
            add(t, where)
        for art in ax.artists:
            if isinstance(art, matplotlib.text.Text):
                add(art, where)
        leg = ax.get_legend()
        if leg is not None:
            for t in leg.get_texts():
                add(t, where)
    bad = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            (ti, bi, wi), (tj, bj, wj) = items[i], items[j]
            if bi.overlaps(bj):
                bad.append((f"{wi}: " + ti.get_text().replace("\n", " / ")[:55],
                            f"{wj}: " + tj.get_text().replace("\n", " / ")[:55]))
    return bad


_ov = text_overlaps(fig)
if _ov:
    print(f"TEXT OVERLAPS ({len(_ov)}):")
    for a_, b_ in _ov:
        print(f"  [{a_}]  x  [{b_}]")
else:
    print("no text overlaps")
fig.savefig(FIGS_OUT / "fig9_priors_MLE.pdf", bbox_inches="tight")
fig.savefig(FIGS_OUT / "fig9_priors_MLE.png", dpi=160, bbox_inches="tight")

# ---------------------------------------------------------------- outputs
with (OUT / "macros_mle.tex").open("w") as fh:
    fh.write("% generated by fit_beta_prior_mle.py -- do not edit\n")
    for k, v in NUM.items():
        assert not any(ch.isdigit() for ch in k), k
        fh.write("\\newcommand{\\%s}{%s}\n" % (k, v))
out = dict(seed=SEED, n_pop=n_pop, n_cal=n_cal, n_held=n_held, level=LEVEL, n_grid=N_GRID,
           log_a=LOG_A.tolist(), log_b=LOG_B.tolist(), fits=FITS, rows=ROWS,
           scan=dict(ll_pred=LL["pred"].tolist(), ll_win=LL["win"].tolist(), ll_cve=LL["cve"].tolist(),
                     ll_full=LL["full"].tolist(), cov_cal=COV_CAL.tolist(), cov_held=COV_HELD.tolist(),
                     cov_all=COV_ALL.tolist(), width_cal=WID_CAL.tolist(), width_held=WID_HELD.tolist()),
           redeal=REDEAL,
           bootstrap=dict(n=N_BOOT, a=boot[:, 0].tolist(), b=boot[:, 1].tolist(), mean_p=boot_meanp.tolist(),
                          cov_held=boot[:, 2].tolist(), width_held=boot[:, 3].tolist(), n_edge=boot_edge))
if FIGURE_ONLY:
    print("figure-only: figure, table and macros rewritten from the cached scan; data/beta_prior_mle.json untouched")
else:
    (DATA_OUT / "beta_prior_mle.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(DATA_OUT / "beta_prior_mle_scan.npz", inb=INB, width=WIDM)
print(json.dumps(NUM, indent=1))
