"""Build the CI-Gaussian split: v2_tier_cve with ADFG-derived count bands on its
cap-hit train clips (arms ci_*_gauss_{cve,adfg}).

Question (2026-09-16): does training "over the interval" -- a Gaussian
penalty centred on a count band, minimum at the band centre, growing but
never a wall -- sit between CVe point labels (exact) and ADFG point labels
(the F-cap extrapolation) on the same 669 train clips?

The split is v2_tier_cve.json (669 train / 320 cal / 305 val / 450 test,
all CVe clips) with ONE change: every train clip that would be `band` tier
in the ADFG view of build_v2_daysplit.load_clips (>= 5 small-fish marks and
no ADFG clock skew) is re-tiered to `band` and carries three count bands for
its total (up + down):

    lo,  hi    flat-prior 95 % analytic band  (exact_lo / exact_hi, as v2)
    wlo, whi   conformal band: analytic band widened by the label q-hat
               (CONFORMAL_QHAT_SOURCE below says which CVe clips fit it)
    mlo, mhi   the 99.99 % band under the MLE Beta prior on p
               (latex/bands/fit_beta_prior_mle.py, "pred" fit)

Every other train clip keeps tier `cve` (CVe point labels under
--label-source cve_else_fcap, ADFG point labels under --label-source
adfg_extrap -- the trainer routes it, the split does not decide). cal / val /
test are byte-identical to v2_tier_cve.

A sibling file adds the Gaussian CENTRE the ci_*_gauss arms train toward
(user decision 2026-09-16: centre at the distribution's median, not the band
midpoint). It is the ciband split plus two keys on every band clip:

    mmed   median of the F-cap posterior predictive under the MLE Beta prior
           (the distribution whose 99.99 % quantiles are mlo/mhi; --band-bounds mle9999)
    amed   median of the flat-prior predictive (the distribution whose 95 %
           quantiles are lo/hi, the analytic band the conformal band widens;
           --band-bounds conformal)

v2_tier_cve_ciband.json itself stays byte-identical (sha256 f67d6e21...; the
cluster-calibrated split records it as its parent).

Trainer: --v2-loss gaussian --band-bounds {mle9999|conformal}
--v2-gauss-coverage {0.9999|0.95} --v2-gauss-centre median;
see scripts/train_density_counter.py.

    python setup/splits/build_v2_ci_gauss.py
        -> data/splits/v2_tier_cve_ciband.json
        -> data/splits/v2_tier_cve_ciband_median.json
        -> results/analysis/ci_gauss/ci_gauss_labels.csv   (per band clip)
        -> results/analysis/ci_gauss/ci_gauss_labels_summary.json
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

BASE = ROOT / "data" / "splits" / "v2_tier_cve.json"
OUT = ROOT / "data" / "splits" / "v2_tier_cve_ciband.json"
OUT_MED = ROOT / "data" / "splits" / "v2_tier_cve_ciband_median.json"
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
#           conformal band" (v2_tier_full's wlo/whi). Used.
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


def main() -> None:
    base = json.loads(BASE.read_text())
    res, cache = load_results(), load_cache()
    prior_mle, a_mle, b_mle = mle_prior()
    z_mle = float(M.stats.norm.ppf(1 - (1 - LEVEL_MLE) / 2))
    z_conf = float(M.stats.norm.ppf(1 - ALPHA / 2))

    # ---- label q-hat for the conformal band: would-be-band CVe clips
    def would_be_band(bucket):
        out = []
        for c in base[bucket]:
            k = (c["camera"], c["video_file"].replace(".aris", ""))
            rr = res.get(k)
            if is_band(rr):
                out.append(dict(lo=float(rr["exact_lo"]), hi=float(rr["exact_hi"]),
                                cve=c["cve_up"] + c["cve_dn"]))
        return out
    q_cal, n_cal = label_qhat(would_be_band("cal"))
    q_train, n_train = label_qhat(would_be_band("train"))
    q_used = {"cal": q_cal, "train": q_train}[CONFORMAL_QHAT_SOURCE]
    print(f"label q-hat: cal {q_cal:.3f} (n={n_cal})   train-day {q_train:.3f} (n={n_train})"
          f"   -> using {CONFORMAL_QHAT_SOURCE} = {q_used:.3f}")

    # ---- re-tier the train bucket
    out = {k: v for k, v in base.items() if k not in ("train", "cal", "val", "test")}
    rows = []
    train = []
    for c in base["train"]:
        c = dict(c)
        stem = c["video_file"].replace(".aris", "")
        k = (c["camera"], stem)
        rr = res.get(k)
        if is_band(rr):
            rec = cache[k]
            lo, hi = float(rr["exact_lo"]), float(rr["exact_hi"])
            wlo, whi = widen(lo, hi, q_used)
            mlo, mhi, m_mean, m_med = band_from_rec(rec, prior_mle, LEVEL_MLE)
            flo9999, fhi9999, f_mean, f_med = band_from_rec(rec, None, LEVEL_MLE)
            mlo95, mhi95, _, _ = band_from_rec(rec, prior_mle, 0.95)
            # the stored analytic band is this same computation under the flat
            # prior at 95 % (CSV keeps 4 decimals)
            chk = band_from_rec(rec, None, 0.95)
            assert abs(chk[0] - lo) < 1e-3 and abs(chk[1] - hi) < 1e-3, (k, lo, hi, chk)
            c.update(tier="band", lo=lo, hi=hi, wlo=wlo, whi=whi, mlo=mlo, mhi=mhi)
            cve = c["cve_up"] + c["cve_dn"]
            adfg_pt = int(rec["pt_up"]) + int(rec["pt_dn"])
            rows.append(dict(
                stem=stem, camera=c["camera"], date=c["date"], cve=cve,
                cve_up=c["cve_up"], cve_dn=c["cve_dn"],
                F_clip=int(rr["F_clip"]), T=int(rr["T"]), t5=int(rr["t5"]),
                s_up=rec["s_up"], s_dn=rec["s_dn"], kings=int(rr["kings"]),
                adfg_point=adfg_pt, adfg_pt_up=int(rec["pt_up"]), adfg_pt_dn=int(rec["pt_dn"]),
                flat_lo95=lo, flat_hi95=hi, flat_mean=f_mean, flat_median=f_med,
                flat_lo9999=flo9999, flat_hi9999=fhi9999,
                conf_lo=wlo, conf_hi=whi,
                mle_lo95=mlo95, mle_hi95=mhi95,
                mle_lo9999=mlo, mle_hi9999=mhi, mle_mean=m_mean, mle_median=m_med,
                # the Gaussian each arm trains against (count space); *_sd is
                # BEFORE the trainer's --v2-gauss-sigma-floor, *_sd_floored after
                mle_ctr=0.5 * (mlo + mhi), mle_sd=max(0.5 * (mhi - mlo), 0.0) / z_mle,
                conf_ctr=0.5 * (wlo + whi), conf_sd=max(0.5 * (whi - wlo), 0.0) / z_conf,
                mle_sd_floored=max(max(0.5 * (mhi - mlo), 0.0) / z_mle, SIGMA_FLOOR),
                conf_sd_floored=max(max(0.5 * (whi - wlo), 0.0) / z_conf, SIGMA_FLOOR),
            ))
        train.append(c)
    out["train"] = train
    for b in ("cal", "val", "test"):
        out[b] = base[b]

    # ---- meta
    meta_note = (
        "CI-GAUSSIAN split (2026-09-16): v2_tier_cve with its cap-hit train clips "
        "(>= 5 small-fish marks, no clock skew) re-tiered to `band` and carrying "
        "three total-count bands -- lo/hi flat-prior 95% analytic (as v2), wlo/whi "
        f"conformal (analytic widened by label q-hat {q_used:.3f} fitted on the "
        f"{CONFORMAL_QHAT_SOURCE} bucket's would-be-band CVe clips, n="
        f"{n_cal if CONFORMAL_QHAT_SOURCE == 'cal' else n_train}), mlo/mhi the "
        f"{LEVEL_MLE:.2%} band under the MLE Beta({a_mle:.3f}, {b_mle:.3f}) prior on p "
        "(latex/bands/fit_beta_prior_mle.py 'pred' fit, deal-1 calibration clips). "
        "Every other train clip stays tier `cve`; cal/val/test identical to "
        "v2_tier_cve. Train with --v2-loss gaussian (Gaussian NLL on the predicted "
        "total in count space, centre = band midpoint, sd = half-width / z_level) "
        "and --band-bounds mle9999 | conformal.")
    out.update(
        strategy=meta_note,
        parent_split="data/splits/v2_tier_cve.json",
        label_qhat=q_used, label_qhat_n=(n_cal if CONFORMAL_QHAT_SOURCE == "cal" else n_train),
        label_qhat_alpha=ALPHA, label_qhat_source=CONFORMAL_QHAT_SOURCE,
        label_qhat_train_days=q_train, label_qhat_train_days_n=n_train,
        label_qhat_cal=q_cal, label_qhat_cal_n=n_cal,
        mle_prior={"a": a_mle, "b": b_mle, "source": str(MLE_JSON.relative_to(ROOT)), "fit": "pred"},
        mle_level=LEVEL_MLE, z_mle=z_mle, z_conformal=z_conf,
        label_bounds_source=str(RES_CSV.relative_to(ROOT)),
        caphit_cache=str(CACHE.relative_to(ROOT)),
    )
    OUT.write_text(json.dumps(out, indent=1))

    # ---- sibling split with the predictive medians (the trained centres)
    med_by_stem = {r["stem"]: (r["mle_median"], r["flat_median"]) for r in rows}
    out_med = json.loads(json.dumps(out))
    for c in out_med["train"]:
        if c["tier"] == "band":
            stem = c["video_file"].replace(".aris", "")
            c["mmed"], c["amed"] = med_by_stem[stem]
            assert c["mlo"] - 1e-9 <= c["mmed"] <= c["mhi"] + 1e-9, (stem, c)
            assert c["wlo"] - 1e-9 <= c["lo"] - 1e-9 <= c["amed"] <= c["hi"] + 1e-9 <= c["whi"] + 1e-9, (stem, c)
    out_med["parent_split"] = str(OUT.relative_to(ROOT))
    out_med["parent_sha256"] = __import__("hashlib").sha256(OUT.read_bytes()).hexdigest()
    out_med["strategy"] = (
        meta_note.replace("centre = band midpoint",
                          "centre = band midpoint in the parent file; the predictive median "
                          "(mmed / amed) in this sibling")
        + " MEDIAN-CENTRE sibling (user decision 2026-09-16): band clips also carry "
        "mmed = median of the MLE-prior predictive (centre for --band-bounds mle9999) and "
        "amed = median of the flat-prior predictive (centre for the analytic / conformal "
        "bands). Train with --v2-gauss-centre median: the Gaussian's minimum sits at the "
        "median, its sd is unchanged (band half-width / z).")
    OUT_MED.write_text(json.dumps(out_med, indent=1))
    print(f"wrote {OUT_MED.relative_to(ROOT)} (parent sha256 {out_med['parent_sha256'][:12]})")
    tiers = Counter(c["tier"] for c in out["train"])
    print(f"wrote {OUT.relative_to(ROOT)}: train {len(out['train'])} {dict(tiers)}, "
          f"cal {len(out['cal'])}, val {len(out['val'])}, test {len(out['test'])}")

    # ---- per-clip label CSV + summary
    AN_DIR.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    with (AN_DIR / "ci_gauss_labels.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    y = np.array([r["cve"] for r in rows], float)
    cve_train_total = sum(c["cve_up"] + c["cve_dn"] for c in base["train"])

    def stats_for(name, lo, hi, ctr):
        lo, hi, ctr = map(lambda v: np.asarray(v, float), (lo, hi, ctr))
        inb = (lo <= y) & (y <= hi)
        return {
            "band": name, "n": int(y.size),
            "coverage": float(inb.mean()),
            "median_width": float(np.median(hi - lo)),
            "mean_width": float(np.mean(hi - lo)),
            "ctr_mae_vs_cve": float(np.mean(np.abs(ctr - y))),
            "ctr_bias_vs_cve": float(np.mean(ctr - y)),
            "ctr_nmae_vs_cve": float(np.abs(ctr - y).sum() / y.sum()),
            "ctr_nme_vs_cve": float((ctr - y).sum() / y.sum()),
            "median_ratio_ctr_over_cve": float(np.median(ctr / np.maximum(y, 1))),
            "lower_edge_zero_frac": float(np.mean(lo <= 0)),
        }
    adfg = np.array([r["adfg_point"] for r in rows], float)
    summary = {
        "n_train": len(base["train"]), "n_band": len(rows),
        "cve_fish_in_band_clips": float(y.sum()), "cve_fish_train_total": float(cve_train_total),
        "cve_fish_share_in_band_clips": float(y.sum() / cve_train_total),
        "label_qhat_used": q_used, "label_qhat_source": CONFORMAL_QHAT_SOURCE,
        "label_qhat_cal": q_cal, "label_qhat_cal_n": n_cal,
        "label_qhat_train_days": q_train, "label_qhat_train_days_n": n_train,
        "mle_prior": {"a": a_mle, "b": b_mle}, "z_mle": z_mle, "z_conformal": z_conf,
        "adfg_point": {
            "mae_vs_cve": float(np.mean(np.abs(adfg - y))), "bias_vs_cve": float(np.mean(adfg - y)),
            "nmae_vs_cve": float(np.abs(adfg - y).sum() / y.sum()),
            "nme_vs_cve": float((adfg - y).sum() / y.sum()),
            "median_ratio_adfg_over_cve": float(np.median(adfg / np.maximum(y, 1)))},
        "bands": [
            stats_for("flat95_analytic", [r["flat_lo95"] for r in rows], [r["flat_hi95"] for r in rows],
                      [0.5 * (r["flat_lo95"] + r["flat_hi95"]) for r in rows]),
            stats_for("flat9999", [r["flat_lo9999"] for r in rows], [r["flat_hi9999"] for r in rows],
                      [0.5 * (r["flat_lo9999"] + r["flat_hi9999"]) for r in rows]),
            stats_for("mle95", [r["mle_lo95"] for r in rows], [r["mle_hi95"] for r in rows],
                      [0.5 * (r["mle_lo95"] + r["mle_hi95"]) for r in rows]),
            stats_for("mle9999", [r["mle_lo9999"] for r in rows], [r["mle_hi9999"] for r in rows],
                      [r["mle_ctr"] for r in rows]),
            stats_for("conformal", [r["conf_lo"] for r in rows], [r["conf_hi"] for r in rows],
                      [r["conf_ctr"] for r in rows]),
            # alternative centres of the same MLE band (not used by any arm;
            # recorded so a "centre at the predictive median" variant can be
            # judged against the midpoint before it is trained)
            stats_for("mle9999_centre_median", [r["mle_lo9999"] for r in rows],
                      [r["mle_hi9999"] for r in rows], [r["mle_median"] for r in rows]),
            stats_for("mle9999_centre_mean", [r["mle_lo9999"] for r in rows],
                      [r["mle_hi9999"] for r in rows], [r["mle_mean"] for r in rows]),
            stats_for("flat95_centre_median", [r["flat_lo95"] for r in rows],
                      [r["flat_hi95"] for r in rows], [r["flat_median"] for r in rows]),
            # the conformal band with the centre the conformal arm trains toward (flat-prior median)
            stats_for("conformal_centre_median", [r["conf_lo"] for r in rows],
                      [r["conf_hi"] for r in rows], [r["flat_median"] for r in rows]),
        ],
        # what each arm set's Gaussian is centred on (2026-09-16: median)
        "trained_centres": {"E10_mle9999": "mle9999_centre_median",
                            "E11_conformal": "conformal_centre_median",
                            "cancelled_midpoint_design": {"E10": "mle9999", "E11": "conformal"}},
        "gauss_sd": {
            "mle9999": {"median": float(np.median([r["mle_sd"] for r in rows])),
                        "p10": float(np.percentile([r["mle_sd"] for r in rows], 10)),
                        "p90": float(np.percentile([r["mle_sd"] for r in rows], 90))},
            "conformal": {"median": float(np.median([r["conf_sd"] for r in rows])),
                          "p10": float(np.percentile([r["conf_sd"] for r in rows], 10)),
                          "p90": float(np.percentile([r["conf_sd"] for r in rows], 90))},
        },
    }
    (AN_DIR / "ci_gauss_labels_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "bands"}, indent=1))
    for b in summary["bands"]:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in b.items()})


if __name__ == "__main__":
    main()
