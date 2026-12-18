"""F-cap band helpers shared by the split builders (build_ci_mle95.py, build_v2_ci_thomas.py).

band_from_rec gives the analytic or MLE-prior band of one F-cap clip, mle_prior the fitted Beta prior,
load_cache / load_results the per-clip F-cap inputs, label_qhat and widen the conformal widening.
This module no longer builds a split of its own.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import scripts.fcap_bernoulli_grid_ci as M  # noqa: E402

RES_CSV = ROOT / "results" / "fcap_bernoulli_grid" / "fcap_bernoulli_ci.csv"
CACHE = ROOT / "latex" / "bands" / "data" / "caphit_cache.json"
MLE_JSON = ROOT / "latex" / "bands" / "data" / "beta_prior_mle.json"
AN_DIR = ROOT / "results" / "analysis" / "ci_gauss"

ALPHA = 0.05                 # label q-hat miscoverage (as v2)
LEVEL_MLE = 0.9999           # the user's band level for the MLE prior
SIGMA_FLOOR = 1.0            # trainer default --v2-gauss-sigma-floor (fish)
# Which CVe clips fit the label q-hat of the conformal band:
#   "train" v2's own convention (train-day would-be-band CVe clips, n=141,
#           q-hat 1.00): the SAME band object every other v2 arm calls "the
#           conformal band" (tier_full's wlo/whi). Used.
#   "cal"   the v2 cal bucket's would-be-band CVe clips (never trained on).
#           Measured 2026-09-16: q-hat 2.80 on n=89 -- cal's would-be-band
#           clips are an outlier population (95th-percentile CQR score 2.33
#           vs 0.53 train / 0.87 test), so this is recorded in the split
#           meta (label_qhat_cal) but not used.
CONFORMAL_QHAT_SOURCE = "train"


def load_results() -> dict:
    csv.field_size_limit(10 ** 8)
    return {(r["camera"], r["clip"]): r for r in csv.DictReader(RES_CSV.open())}


def load_cache() -> dict:
    return {(r["camera"], r["clip"]): r for r in json.loads(CACHE.read_text()) if r["clip"]}


def mle_prior() -> tuple[np.ndarray, float, float]:
    fit = json.loads(MLE_JSON.read_text())["fits"]["pred"]
    a, b = float(fit["a"]), float(fit["b"])
    w = M._beta_w(M.GRID.size, a, b)
    return w / w.sum(), a, b


def band_from_rec(rec: dict, prior: np.ndarray | None, level: float) -> tuple[float, float, float, float]:
    """Exact-quantile band [lo, hi] of the total N = F + m X + K at `level`
    (equal tails), plus the predictive mean and median, under `prior` on p
    (None = the module's flat prior). Mirrors clip_interval / fit_beta_prior_mle.band."""
    T, t5 = int(rec["T"]), int(rec["t5"])
    Fc = int(rec.get("F_clip", M.F))
    n, s, f, _ = M.window_trials(rec["t_marks"], t5)
    tau = max(T - n, 0)
    m = Fc / s
    K = rec["k_up"] + rec["k_dn"]
    _, post = M.grid_posterior(s, f, prior=prior)
    pmf = M.predictive_active_seconds(post, tau)
    a = (1.0 - level) / 2.0
    x_lo, x_hi = M.quantile_from_pmf(pmf, a), M.quantile_from_pmf(pmf, 1.0 - a)
    x_med = M.quantile_from_pmf(pmf, 0.5)
    x_mean = float(np.arange(pmf.size) @ pmf)
    return (Fc + m * x_lo + K, Fc + m * x_hi + K,
            Fc + m * x_mean + K, Fc + m * x_med + K)


def is_band(rr: dict | None) -> bool:
    return rr is not None and int(rr["F_clip"]) >= 5 and rr.get("t5_after_T") != "1"


def label_qhat(rows: list[dict], alpha: float = ALPHA) -> tuple[float, int]:
    """Split-conformal q-hat on the CQR-r score of the analytic band
    (build_v2_daysplit.label_qhat, same formula)."""
    scores = []
    for c in rows:
        w = max(c["hi"] - c["lo"], 1.0)
        y = float(c["cve"])
        scores.append(max((c["lo"] - y) / w, (y - c["hi"]) / w))
    scores.sort()
    n = len(scores)
    k = math.ceil((n + 1) * (1 - alpha))
    return (scores[k - 1] if 0 < k <= n else float("inf")), n


def widen(lo: float, hi: float, q: float) -> tuple[float, float]:
    if not math.isfinite(q):       # as build_v2_daysplit.widen_bounds
        return lo, hi
    w = max(hi - lo, 1.0)
    return max(lo - q * w, 0.0), hi + q * w
