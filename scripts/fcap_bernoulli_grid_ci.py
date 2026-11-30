"""Per-clip 95% intervals for the F-cap extrapolation from a Bernoulli-per-second
grid-Bayes model  (the "probability of probabilities" formulation).

Model
-----
Chop the reviewed clip into T one-second trials.  In each second a fish
either crosses (1) or does not (0), independently, with the same unknown
probability p.  p lives on a grid  {0.00, 0.01, ..., 1.00}  (101 bins) with a
UNIFORM prior.

The ADFG reviewer watched seconds 1..t5 and recorded the first F = 5 small
fish; the remaining tau = T - t5 seconds were NOT recorded for smalls.

  window   : ADFG stamps HH:MM:SS are floors, so a mark stamped t occurred in
             [t, t+1) = trial t+1 and the watched window is n = t5 + 1 trials
             (38 cap-hit clips carry a mark at t = 0, which only makes sense
             this way; --window legacy reproduces the stored column's t5).
             s = number of DISTINCT trials holding a mark  (<= F)
             f = n - s    watched trials with no mark
  posterior: P(p_j | s, f)  ∝  prior_j * p_j^s (1 - p_j)^f       (grid Bayes)
  predictive for the unwatched part, X = active seconds in tau:
             P(X = x) = sum_j P(p_j | data) * Binomial(tau, p_j).pmf(x)
  fish     : N = F + m * X + kings,   m = F / s   (fish per active second,
             = 1 unless two marks share a second)

Two 95 % intervals per clip:
  gauss : mean ± 1.96 sd of N          (the Gaussian the user asked for)
  exact : 2.5 / 97.5 % quantiles of the grid predictive itself

Kings (>= 75 cm) were recorded for the whole clip and enter as constants.
Direction is a binomial thinning of the extrapolated fish. The split fraction
theta lives on the SAME grid as p, with weights
    w_j  proportional to  theta_j^(s_dir - 1/2) * (1 - theta_j)^(s_other - 1/2)
so a 5-up / 0-down window does NOT assert a certain zero downstream. Then
Var[theta*N] = E[theta^2] Var[N] + E[theta(1-theta)] E[N] + Var[theta] E[N]^2,
with all theta moments taken as sums over the grid.

Everything is computed on the grid itself; no continuous distribution is
involved at any point. The grid quantities have exact closed forms as power
sums -- writing T(s, f) = sum_j p_j^s (1-p_j)^f = (1/100^(s+f)) * sum_m m^s
(100-m)^f, the posterior is p_j^s (1-p_j)^f / T(s,f), the mean is
T(s+1,f)/T(s,f) and the second moment T(s+2,f)/T(s,f). Grid resolution is
checked by re-running with --grid 1001 rather than against any limit law.

Outputs
  results/fcap_bernoulli_grid/fcap_bernoulli_ci.csv   one row per cap-hit clip
  results/fcap_bernoulli_grid/summary.json            coverage etc. on CVe clips

Run:
  python scripts/fcap_bernoulli_grid_ci.py \
      [--cache /path/to/caphit_clips.json]
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[1]))
from paths import LADS_DATA

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataset.add_fcap_corrected_columns import (  # noqa: E402
    F_CAP, build_adfg_index, clip_start_s_from_aris_name, is_king, is_small,
    parse_adfg_marks,
)
from dataset.add_cve_clip_extrap_columns import native_fps_for  # noqa: E402

CSV_PATH = Path(f"{LADS_DATA}/annotations/Kenai_2021_Full_Season.csv")
OUT_DIR = ROOT / "results" / "fcap_bernoulli_grid"

F = F_CAP                                    # ADFG protocol default; per-clip F overrides it
# A clip is cap-hit if the reviewer stopped early. `fcap_correction_applied` only
# ever fires on exactly 5 small marks, so it misses reviewers who quit at 4, 6, 7...
# Test: had they watched the whole clip, k marks would spread out, and
# P(t_last/T <= x | k uniform marks) = x^k. A tiny p means they quit.
# Retained for diagnostics and for reconstructing narrower populations from the CSV
# (`quit_p`, `F_clip`, `recovery`); they no longer gate membership -- see is_caphit.
CAP_ALPHA = 1e-4          # one-sided KS: marks bunched far earlier than uniform
CAP_ALPHA_CVE = 1e-2
CAP_CVE_RATIO = 2.0
CAP_SPAN = 0.60
CAP_NMIN, CAP_NMAX = 3, 8  # marks outside this range are sparse clips / genuine bursts
GRID = np.linspace(0.0, 1.0, 101)          # p bins 0.00 .. 1.00  (set by --grid)
PRIOR = np.full(GRID.size, 1.0 / GRID.size)  # uniform               (set by --prior)
Z95 = 1.959964
WINDOW = "floor"                             # or "legacy" (set by --window)


def _beta_w(n_bins: int, a: float, b: float) -> np.ndarray:
    """Beta(a, b) weights on the p grid, clipped half a bin from each end so
    a < 1 or b < 1 (both hold for the fitted seasonal priors) stays finite."""
    eps = 0.5 / (n_bins - 1)
    g = np.clip(np.linspace(0.0, 1.0, n_bins), eps, 1 - eps)
    lw = (a - 1) * np.log(g) + (b - 1) * np.log(1 - g)
    return np.exp(lw - lw.max())


def set_grid_and_prior(n_bins: int, prior: str) -> None:
    """Rebuild the p grid and the prior weights in place (module globals)."""
    global GRID, PRIOR
    GRID = np.linspace(0.0, 1.0, n_bins)
    if prior == "uniform":                       # flat: every bin equally likely
        w = np.ones(n_bins)
    elif prior == "jeffreys":                    # w_j proportional to 1/sqrt(p(1-p))
        g = np.clip(GRID, 0.5 / (n_bins - 1), 1 - 0.5 / (n_bins - 1))
        w = g ** -0.5 * (1 - g) ** -0.5
    elif prior == "sparse":       # fitted to CVe-observed p on pre-July clips
        w = _beta_w(n_bins, 0.946, 53.60)
    elif prior == "gaussian":     # a bell on p, centred between sparse and dense
        g = np.linspace(0.0, 1.0, n_bins)
        w = np.exp(-0.5 * ((g - 0.0388) / 0.060) ** 2)
    elif prior == "dense":        # fitted to CVe-observed p on August clips
        w = _beta_w(n_bins, 0.450, 5.64)
    elif prior == "haldane":                     # w_j proportional to 1/(p(1-p)); improper at the ends
        g = np.clip(GRID, 0.5 / (n_bins - 1), 1 - 0.5 / (n_bins - 1))
        w = 1.0 / (g * (1 - g))
    else:
        raise ValueError(prior)
    PRIOR = w / w.sum()


# ---------------------------------------------------------------- data

def quit_early_p(t_marks: list[int], total_s: int) -> float:
    """One-sided KS p: are the k marks bunched EARLIER than Uniform(0, T)?

    D+ = max_i (i/k - t_(i)/T), exact tail from `ksone`. This uses EVERY mark, not
    just the last one -- an earlier version tested only t_last/T, which a single
    trailing mark defeats (RN_2021-08-05_070007: marks 1,3,9,26,30,491 in a 572 s
    clip scored p = 0.40 on t_last but 1.1e-4 here, against CVe = 42 vs ADFG = 6).
    """
    k = len(t_marks)
    if not k or not total_s:
        return 1.0
    u = np.sort(np.clip(np.asarray(t_marks, float) / total_s, 0.0, 1.0))
    d_plus = float(np.max(np.arange(1, k + 1) / k - u))
    return float(stats.ksone.sf(d_plus, k)) if d_plus > 0 else 1.0


def is_caphit(flagged: bool, t_marks: list[int], total_s: int,
              cve_total: int | None = None, adfg_total: int | None = None) -> tuple[bool, str]:
    """(is_caphit, how). USER DECISION 2026-08-28: every clip carrying at least one
    small-fish mark is treated as F-cap-enabled, whatever F is.

    This is deliberately maximal and was chosen over two narrower rules. The
    evidence against it, recorded so it is not lost: among the 759 newly included
    clips that carry CVe, 84 % have CVe/ADFG < 2, i.e. their counts show no sign of
    being truncated -- median CVe/ADFG is ~1.0 at every value of F from 1 to 13+.
    Those clips are now extrapolated from as little as a single mark. It also
    reduces the non-cap-hit control set to the 726 clips with NO marks at all, so
    panels C / D / D-upstream become a near-degenerate baseline sitting at (0, 0).

    `quit_early_p` (one-sided KS on the mark times) is still computed per clip and
    stored as `quit_p`, so a narrower population can be recovered by filtering the
    CSV without re-deriving anything.
    """
    if flagged:
        return True, "flag"
    if not t_marks or not total_s:
        return False, ""
    return True, "marks"


def load_caphit(cache: Path | None = None) -> list[dict]:
    """Sufficient statistics for every cap-hit clip (+ CVe where present)."""
    if cache and cache.exists():
        return json.loads(cache.read_text())
    idx = build_adfg_index()
    out = []
    with CSV_PATH.open() as f:
        for row in csv.DictReader(f):
            path = idx.get((row.get("associated_text_file") or "").strip())
            if path is None:
                continue

            def _i0(k):
                try:
                    return int((row.get(k) or "-1").strip())
                except ValueError:
                    return -1

            total_s, marks = parse_adfg_marks(
                path, clip_start_s=clip_start_s_from_aris_name(row.get("video_file") or ""))
            smalls = sorted((t, d) for (t, d, L) in marks if is_small(L))
            kings = [(t, d) for (t, d, L) in marks if is_king(L)]
            flagged = row.get("fcap_correction_applied") == "1"
            tm = [int(t) for t, _ in smalls]
            _su, _sd = _i0("total_upstream_count_CVE"), _i0("total_downstream_count_CVE")
            _fu, _fd = _i0("total_expert_reviewed_upstream_count"), _i0("total_expert_reviewed_downstream_count")
            _cve = (_su + _sd) if min(_su, _sd) >= 0 else None
            _adfg = (_fu + _fd) if min(_fu, _fd) >= 0 else None
            ok, how = is_caphit(flagged, tm, int(total_s) if total_s else 0, _cve, _adfg)
            if not total_s or not ok:
                continue
            if flagged and len(smalls) != F:      # the flag only ever fires on 5
                continue

            def _i(k):
                try:
                    return int((row.get(k) or "-1").strip())
                except ValueError:
                    return -1

            cve_up, cve_dn = _i("total_upstream_count_CVE"), _i("total_downstream_count_CVE")
            has_cve = cve_up >= 0 and cve_dn >= 0
            fp_t, fr = [], None
            if has_cve:
                try:
                    pts = json.loads(row.get("fish_points") or "[]")
                    fp_t = [p.get("t") for p in pts
                            if isinstance(p, dict) and p.get("t") is not None]
                except Exception:
                    fp_t = []
                fr = native_fps_for(row.get("camera") or "", row.get("video_file") or "")
            out.append(dict(
                clip=(row.get("video_file") or "").replace(".aris", ""),
                camera=row.get("camera"), T=int(total_s),
                F_clip=len(smalls), fcap_flag=int(flagged), recovery=how,
                quit_p=quit_early_p(tm, int(total_s)),
                t5=int(max(smalls[-1][0], 1)),
                t_marks=[int(t) for t, _ in smalls],
                s_up=sum(1 for _, d in smalls if d.startswith("Up")),
                s_dn=sum(1 for _, d in smalls if d.startswith(("Dn", "Down"))),
                k_up=sum(1 for _, d in kings if d.startswith("Up")),
                k_dn=sum(1 for _, d in kings if d.startswith(("Dn", "Down"))),
                pt_up=_i("extrapolated_expert_upstream_count_per_clip"),
                pt_dn=_i("extrapolated_expert_downstream_count_per_clip"),
                cve_up=cve_up if has_cve else -1, cve_dn=cve_dn if has_cve else -1,
                cal_lo=row.get("fcap_cal_lo95"), cal_hi=row.get("fcap_cal_hi95"),
                fish_points_t=fp_t, frame_rate=fr,
            ))
    if cache:
        cache.write_text(json.dumps(out))
    return out


# ---------------------------------------------------------------- model

def trial_of(t: int, n: int) -> int:
    """Trial index (1..n) holding a mark stamped at integer second t, under WINDOW."""
    return int(t) + 1 if WINDOW == "floor" else min(max(int(t), 1), n)


def window_trials(t_marks: list[int], t5: int | None = None) -> tuple[int, int, int, list[int]]:
    """Map the five ADFG mark times onto 1-second trials 1..n.

    floor (default): a mark stamped HH:MM:SS = t occurred during [t, t+1), i.e.
    in trial t + 1; the window runs to the trial holding the last mark, so
    n = max(t) + 1.  legacy: trial t, n = max(max(t), 1), t = 0 clamped to 1 --
    the convention of the stored F*T/t5 column.

    Returns (n_trials, s_active, f_quiet, active_trial_indices).  s < F when
    two marks share a second.
    """
    tmax = max(int(t) for t in t_marks)
    if WINDOW == "floor":
        n = tmax + 1
        active = sorted({int(t) + 1 for t in t_marks})
    else:
        n = max(tmax, 1)
        active = sorted({min(max(int(t), 1), n) for t in t_marks})
    s = len(active)
    return n, s, n - s, active


def theta_moments(s_dir: int, s_other: int) -> tuple[float, float]:
    """(E[theta], E[theta^2]) for the direction split, as sums over the p grid.

    Weights w_j proportional to theta_j^(s_dir - 1/2) (1 - theta_j)^(s_other - 1/2),
    clipped half a bin from each end so the -1/2 powers stay finite. This is the
    same grid the crossing probability lives on; nothing continuous is used.
    """
    eps = 0.5 / (GRID.size - 1)
    g = np.clip(GRID, eps, 1 - eps)
    w = g ** (s_dir - 0.5) * (1 - g) ** (s_other - 0.5)
    w = w / w.sum()
    return float(w @ GRID), float(w @ GRID ** 2)


def thinned_moments(mean_n: float, var_n: float, s_dir: int, s_other: int) -> tuple[float, float]:
    """Mean and variance of theta * N for a binomial thinning of N, with theta
    drawn from the grid posterior above and independent of N."""
    Et, Et2 = theta_moments(s_dir, s_other)
    Vt = max(Et2 - Et ** 2, 0.0)
    return Et * mean_n, Et2 * var_n + (Et - Et2) * mean_n + Vt * mean_n ** 2


def grid_moment(s: int, f: int, k: int = 1) -> float:
    """k-th raw moment of the grid posterior for counts (s, f), computed exactly.

    With T(s, f) = sum_j p_j^s (1-p_j)^f, the posterior is
    p_j^s (1-p_j)^f / T(s, f) and its k-th raw moment is T(s+k, f) / T(s, f).
    Used for cross-checking; the pipeline itself works with the weight vector.
    """
    num = float((GRID ** (s + k) * (1 - GRID) ** f).sum())
    den = float((GRID ** s * (1 - GRID) ** f).sum())
    return num / den


def grid_posterior(s: int, f: int, prior: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return (likelihood, posterior) over GRID for s hits in s+f trials."""
    with np.errstate(divide="ignore", invalid="ignore"):
        lik = GRID ** s * (1.0 - GRID) ** f
    lik = np.nan_to_num(lik)          # 0**0 -> 1 is already numpy's convention
    post = (PRIOR if prior is None else prior) * lik
    post /= post.sum()
    return lik, post


def predictive_active_seconds(post: np.ndarray, tau: int) -> np.ndarray:
    """pmf of X = number of active seconds in tau unwatched trials,
    marginalised over the grid posterior on p."""
    if tau <= 0:
        return np.array([1.0])
    x = np.arange(tau + 1)
    # (101, tau+1) binomial table, weighted by the posterior
    pm = stats.binom.pmf(x[None, :], tau, GRID[:, None])
    pmf = post @ pm
    pmf /= pmf.sum()
    return pmf


def moments(post: np.ndarray, tau: int) -> tuple[float, float, float, float]:
    """Closed-form E[p], sd[p], E[X], sd[X] under the grid posterior."""
    Ep = float(post @ GRID)
    Vp = float(post @ GRID ** 2) - Ep ** 2
    EX = tau * Ep
    # Var[X] = E[Var(X|p)] + Var(E[X|p]) = tau*E[p(1-p)] + tau^2 Var[p]
    VX = tau * (Ep - float(post @ GRID ** 2)) + tau ** 2 * Vp
    return Ep, math.sqrt(max(Vp, 0.0)), EX, math.sqrt(max(VX, 0.0))


def quantile_from_pmf(pmf: np.ndarray, q: float) -> int:
    c = np.cumsum(pmf)
    return int(np.searchsorted(c, q, side="left"))


def credible_p(post: np.ndarray, lo=0.025, hi=0.975) -> tuple[float, float]:
    c = np.cumsum(post)
    return float(GRID[np.searchsorted(c, lo)]), float(GRID[min(np.searchsorted(c, hi), GRID.size - 1)])


def cve_active_seconds(fp_t: list, frame_rate, T: int) -> tuple[int, int] | None:
    """(s_cve, n_trials) : distinct 1-s trials holding an CVe click, over the
    whole clip.  fish_points[].t is an ARIS frame index -> seconds = t / fps."""
    if not fp_t or not frame_rate:
        return None
    secs = set()
    for t in fp_t:
        try:
            sec = int(math.floor(float(t) / float(frame_rate))) + 1   # trial index 1..T
        except (TypeError, ValueError):
            continue
        secs.add(min(max(sec, 1), max(T, 1)))
    return len(secs), max(T, 1)


def clip_interval(rec: dict) -> dict:
    T, t5 = int(rec["T"]), int(rec["t5"])
    Fc = int(rec.get("F_clip", F))            # marks the reviewer made before stopping
    n, s, f, active = window_trials(rec["t_marks"], t5)
    tau = max(T - n, 0)
    t5_after_T = int(max(rec["t_marks"]) >= T)      # 5th mark at/after Total Time: ADFG clock skew
    m = Fc / s                                  # fish per active second in-window
    K = rec["k_up"] + rec["k_dn"]

    lik, post = grid_posterior(s, f)
    Ep, sdp, EX, sdX = moments(post, tau)
    p_lo, p_hi = credible_p(post)

    mean_N = Fc + m * EX + K
    sd_N = m * sdX
    g_lo, g_hi = mean_N - Z95 * sd_N, mean_N + Z95 * sd_N

    pmf = predictive_active_seconds(post, tau)
    x_lo, x_hi = quantile_from_pmf(pmf, 0.025), quantile_from_pmf(pmf, 0.975)
    x_med = quantile_from_pmf(pmf, 0.5)
    e_lo, e_hi = Fc + m * x_lo + K, Fc + m * x_hi + K

    cve = rec["cve_up"] + rec["cve_dn"] if rec["cve_up"] >= 0 else None
    out = dict(
        clip=rec["clip"], camera=rec["camera"], T=T, t5=t5, n_trials=n, tau=tau,
        F_clip=Fc, fcap_flag=rec.get("fcap_flag", 1), recovery=rec.get("recovery", "flag"),
        quit_p=rec.get("quit_p", float("nan")),
        t5_after_T=t5_after_T, s_active=s, f_quiet=f, mult=m, kings=K,
        s_up=rec["s_up"], s_dn=rec["s_dn"], k_up=rec["k_up"], k_dn=rec["k_dn"],
        p_mean=Ep, p_sd=sdp, p_lo95=p_lo, p_hi95=p_hi, p_map=float(GRID[int(np.argmax(post))]),
        X_mean=EX, X_sd=sdX,
        N_mean=mean_N, N_sd=sd_N, N_median=Fc + m * x_med + K,
        gauss_lo=g_lo, gauss_hi=g_hi,
        gauss_lo_clamped=max(g_lo, Fc + K), gauss_hi_clamped=g_hi,
        exact_lo=e_lo, exact_hi=e_hi,
        point_est=rec["pt_up"] + rec["pt_dn"],
        cve=cve,
    )
    # direction: binomial thinning of the extrapolated fish; theta on the same grid as p
    ext_mean, ext_var = m * EX, (m * sdX) ** 2
    for d, o in (("up", "dn"), ("dn", "up")):
        mu_d, var_d = thinned_moments(ext_mean, ext_var, rec[f"s_{d}"], rec[f"s_{o}"])
        out[f"N_mean_{d}"] = rec[f"s_{d}"] + mu_d + rec[f"k_{d}"]
        out[f"N_sd_{d}"] = math.sqrt(max(var_d, 0.0))
        out[f"gauss_lo_{d}"] = out[f"N_mean_{d}"] - Z95 * out[f"N_sd_{d}"]
        out[f"gauss_hi_{d}"] = out[f"N_mean_{d}"] + Z95 * out[f"N_sd_{d}"]
    if cve is not None:
        out["in_gauss"] = int(g_lo <= cve <= g_hi)
        out["in_exact"] = int(e_lo <= cve <= e_hi)
        out["cve_z"] = (cve - mean_N) / sd_N if sd_N > 0 else float("nan")
        k_le = max(int(math.floor((cve - Fc - K) / m)) + 1, 0)            # P(N <= cve)
        out["pit"] = float(np.sum(pmf[:k_le]))
        x_eq = (cve - Fc - K) / m
        p_eq = float(pmf[int(x_eq)]) if x_eq >= 0 and float(x_eq).is_integer() and int(x_eq) < pmf.size else 0.0
        out["pit_mid"] = out["pit"] - 0.5 * p_eq                            # mid-PIT for discrete N
        out["in_up"] = int(out["gauss_lo_up"] <= rec["cve_up"] <= out["gauss_hi_up"])
        out["in_dn"] = int(out["gauss_lo_dn"] <= rec["cve_dn"] <= out["gauss_hi_dn"])
        # calibrated (conformal) interval already stored in the CSV, for comparison
        try:
            out["cal_lo"], out["cal_hi"] = float(rec["cal_lo"]), float(rec["cal_hi"])
            out["in_cal"] = int(out["cal_lo"] <= cve <= out["cal_hi"])
        except (TypeError, ValueError):
            out["cal_lo"] = out["cal_hi"] = float("nan"); out["in_cal"] = -1
        # negative-binomial (existing Poisson-doc) interval for comparison
        pnb = min(max(t5, 1) / T, 1.0)                                     # stored-column convention
        out["nb_lo"] = Fc + float(stats.nbinom.ppf(0.025, Fc, pnb)) + K
        out["nb_hi"] = Fc + float(stats.nbinom.ppf(0.975, Fc, pnb)) + K
        out["in_nb"] = int(out["nb_lo"] <= cve <= out["nb_hi"])
        # CVe-side posterior on p over the WHOLE clip (ground-truth events)
        sa = cve_active_seconds(rec["fish_points_t"], rec["frame_rate"], T)
        if sa:
            s_cve, n_cve = sa
            _, post_cve = grid_posterior(s_cve, n_cve - s_cve)
            out["cve_active_s"] = s_cve
            out["cve_p_mean"] = float(post_cve @ GRID)
            out["cve_p_lo95"], out["cve_p_hi95"] = credible_p(post_cve)
            out["cve_mult"] = cve / s_cve if s_cve else float("nan")
    return out


# ---------------------------------------------------------------- driver

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--prior",
                    choices=["uniform", "jeffreys", "haldane", "sparse", "gaussian", "dense"],
                    default="uniform")
    ap.add_argument("--grid", type=int, default=101, help="number of p bins")
    ap.add_argument("--window", choices=["floor", "legacy"], default="floor")
    a = ap.parse_args()
    global WINDOW
    WINDOW = a.window
    set_grid_and_prior(a.grid, a.prior)
    a.out.mkdir(parents=True, exist_ok=True)

    recs = [r for r in load_caphit(a.cache) if r["clip"]]     # 5 rows have no video_file: skip
    rows = [clip_interval(r) for r in recs]
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with (a.out / "fcap_bernoulli_ci.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})

    # ---- summary on the CVe-annotated subset
    S = [r for r in rows if r["cve"] is not None]
    n = len(S)
    def cov(k): return sum(r[k] for r in S if r.get(k, -1) >= 0) / max(sum(1 for r in S if r.get(k, -1) >= 0), 1)
    below_g = sum(1 for r in S if r["cve"] < r["gauss_lo"]) / n
    above_g = sum(1 for r in S if r["cve"] > r["gauss_hi"]) / n
    below_e = sum(1 for r in S if r["cve"] < r["exact_lo"]) / n
    above_e = sum(1 for r in S if r["cve"] > r["exact_hi"]) / n
    summ = dict(
        prior=a.prior, grid_bins=a.grid, window=a.window,
        n_caphit=len(rows), n_cve=n,
        n_flagged=sum(r["fcap_flag"] for r in rows),
        n_recovered=sum(1 for r in rows if not r["fcap_flag"]),
        F_clip_hist={k: sum(1 for r in rows if r["F_clip"] == k)
                     for k in sorted({r["F_clip"] for r in rows})},
        n_collision=sum(1 for r in rows if r["s_active"] < r["F_clip"]),
        n_collision_cve=sum(1 for r in S if r["s_active"] < r["F_clip"]),
        n_tau0=sum(1 for r in rows if r["tau"] == 0),
        n_t5_after_T=sum(1 for r in rows if r["t5_after_T"]),
        n_mark_at_0=sum(1 for r in recs if min(r["t_marks"]) == 0),
        n_gauss_lo_negative=sum(1 for r in rows if r["gauss_lo"] < 0),
        n_gauss_lo_below_F=sum(1 for r in rows if r["gauss_lo"] < r["F_clip"] + r["kings"]),
        coverage95=dict(gauss=cov("in_gauss"), exact=cov("in_exact"),
                        negbin_existing=cov("in_nb"), calibrated_existing=cov("in_cal"),
                        gauss_up=cov("in_up"), gauss_dn=cov("in_dn")),
        n_dn_zero_width=sum(1 for r in rows if r["N_sd_dn"] == 0),
        miss_side=dict(gauss_below=below_g, gauss_above=above_g,
                       exact_below=below_e, exact_above=above_e),
        pit_mean=float(np.mean([r["pit"] for r in S])),
        pit_mid_mean=float(np.mean([r["pit_mid"] for r in S])),
        season_sum_N_mean=float(sum(r["N_mean"] for r in rows)),
        season_sum_point=float(sum(r["point_est"] for r in rows)),
        n_cve_above_ceiling=sum(1 for r in S if r["cve"] > r["F_clip"] + r["mult"] * r["tau"] + r["kings"]),
        n_cve_below_floor=sum(1 for r in S if r["cve"] < r["F_clip"] + r["kings"]),
        median_width_ratio_exact=float(np.median([r["exact_hi"] / max(r["exact_lo"], 1) for r in S])),
        median_cv=float(np.median([r["N_sd"] / r["N_mean"] for r in rows])),
        point_vs_mean_maxabs=float(max(abs(r["N_mean"] - r["point_est"]) for r in rows)),
        point_vs_mean_medrel=float(np.median([r["N_mean"] / max(r["point_est"], 1) for r in rows])),
    )
    # coverage curve at several nominal levels (exact + gauss)
    levels = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
    curve = {}
    for lv in levels:
        z = stats.norm.ppf(0.5 + lv / 2)
        g = np.mean([(r["N_mean"] - z * r["N_sd"]) <= r["cve"] <= (r["N_mean"] + z * r["N_sd"]) for r in S])
        e = np.mean([(lv_lo := (1 - lv) / 2) <= r["pit_mid"] <= 1 - lv_lo for r in S])
        curve[str(lv)] = dict(gauss=float(g), exact_pit=float(e))
    summ["coverage_curve"] = curve
    (a.out / "summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
