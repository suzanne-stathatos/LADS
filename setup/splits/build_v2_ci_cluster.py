"""Build the cluster-calibrated CI split (arms ci_cluster_gauss_{cve,adfg}) for the
Gaussian likelihood on a band (--v2-loss gaussian).

Why (latex/fish_stats/fish_stats.pdf, 2026-09-15): CVe arrivals are clustered
(Thomas sigma ~3.25 s, ~1.9 fish per cluster) on a drifting rate, but the
F-cap band (scripts/fcap_bernoulli_grid_ci.py) treats every second as an
independent Bernoulli trial at one p. Cutting COMPLETE CVe click streams at
their 5th fish and extrapolating with that same machinery shows the cost:
fast prefixes overshoot and the 95 % band under-covers.

Construction (all numbers land in the split meta + the summary json):

1. Synthetic F-cap. Every TRAIN-bucket CVe clip of v2_tier_cve with n >= 5
   clicks becomes a pseudo cap-hit record in the caphit_cache format: the
   first F = 5 clicks' floor seconds are the marks, T = floor(clip seconds),
   no kings. The flat-prior grid predictive gives the extrapolated remainder
   G = m * E[X] (fish), exactly the quantity behind v2's exact_lo/exact_hi.
   The truth remainder is R = n - 5.
2. Calibration model (NB2 regression, maximum likelihood):
       R ~ NB(mu, alpha),  log mu = a + b log1p(G),  log alpha = c + d log1p(G)
   b < 1 is the shrinkage a clustered, drifting stream needs (a burst of five
   fish makes the prefix rate look high); alpha absorbs the extra dispersion.
3. Cross-fitting by DAY. Train days are dealt into K folds; a band clip's
   calibration is fitted only on synthetic clips from the other folds, so no
   clip's own CVe stream (nor its day's) informs its own label. cal / val /
   test CVe never enter.
4. Each of the band clips of v2_tier_cve_ciband (same 141 clips as the ci_*_gauss arms)
   gets, for its REAL cap-hit record (ADFG marks, kings K, F):
       cmu = F + K + mu            (predictive mean: the Gaussian centre)
       csd = sqrt(mu + alpha mu^2) (predictive sd: the Gaussian sd)
       clo, chi = F + K + NB 2.5 / 97.5 % quantiles  (the 95 % band)
   The trainer reads them with --band-bounds cluster (--v2-loss gaussian uses
   cmu/csd directly; the hinge would use clo/chi).

Everything else in the split is byte-identical to v2_tier_cve_ciband (the
frozen file of the ci_*_gauss arms): same tiers, same lo/hi/wlo/whi/mlo/mhi, same
cal/val/test. A pre-registered label analysis on the band clips against their
CVe totals is written next to that of the ci_*_gauss arms.

    python setup/splits/build_v2_ci_cluster.py
        -> data/splits/v2_tier_cve_ciband_cluster.json
        -> results/analysis/ci_cluster/ci_cluster_labels.csv
        -> results/analysis/ci_cluster/ci_cluster_summary.json
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.special import gammaln

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "setup" / "splits"))
import scripts.fcap_bernoulli_grid_ci as M  # noqa: E402
import build_v2_ci_gauss as G  # noqa: E402

BASE = ROOT / "data" / "splits" / "v2_tier_cve_ciband.json"
BASE_SHA_EXPECTED = "f67d6e21"          # frozen file of the ci_*_gauss arms
OUT = ROOT / "data" / "splits" / "v2_tier_cve_ciband_cluster.json"
FS_DATA = ROOT / "latex" / "fish_stats" / "data"
AN_DIR = ROOT / "results" / "analysis" / "ci_cluster"
CI_GAUSS_SUMMARY = ROOT / "results" / "analysis" / "ci_gauss" / "ci_gauss_labels_summary.json"

F_SYN = 5              # synthetic cap: the ADFG F for the band population
K_FOLDS = 5            # day folds for cross-fitting
FOLD_SEED = 0
LEVEL = 0.95


# ---------------------------------------------------------------------------
# grid predictive on a cache-format record (flat prior, as exact_lo/exact_hi)
# ---------------------------------------------------------------------------
def grid_remainder(rec: dict, level: float = LEVEL) -> dict:
    T, Fc = int(rec["T"]), int(rec["F_clip"])
    n, s, f, _ = M.window_trials(rec["t_marks"], int(rec["t5"]))
    tau = max(T - n, 0)
    m = Fc / s
    _, post = M.grid_posterior(s, f)
    pmf = M.predictive_active_seconds(post, tau)
    a = (1.0 - level) / 2.0
    return dict(G=m * float(np.arange(pmf.size) @ pmf),
                g_lo=m * M.quantile_from_pmf(pmf, a),
                g_hi=m * M.quantile_from_pmf(pmf, 1.0 - a),
                g_med=m * M.quantile_from_pmf(pmf, 0.5),
                tau=tau, n_trials=n, s=s, m=m)


# ---------------------------------------------------------------------------
# NB2 regression with log-linear dispersion
# ---------------------------------------------------------------------------
def _nb_nll(theta: np.ndarray, x: np.ndarray, y: np.ndarray) -> float:
    a, b, c, d = theta
    mu = np.exp(np.clip(a + b * x, -20, 20))
    alpha = np.exp(np.clip(c + d * x, -20, 20))
    r = 1.0 / alpha
    ll = (gammaln(y + r) - gammaln(r) - gammaln(y + 1)
          + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu)))
    return -float(ll.sum())


def fit_nb(G_: np.ndarray, R: np.ndarray) -> np.ndarray:
    x = np.log1p(G_)
    best = None
    for start in ([0.0, 1.0, 0.0, 0.0], [0.5, 0.8, -1.0, 0.0], [1.0, 0.6, 0.0, -0.2]):
        res = optimize.minimize(_nb_nll, np.array(start), args=(x, R.astype(float)),
                                method="L-BFGS-B",
                                bounds=[(-10, 10), (-2, 3), (-10, 10), (-3, 3)])
        if best is None or res.fun < best.fun:
            best = res
    return best.x


def nb_predict(theta: np.ndarray, G_: np.ndarray, level: float = LEVEL) -> dict:
    x = np.log1p(np.asarray(G_, float))
    a, b, c, d = theta
    mu = np.exp(a + b * x)
    alpha = np.exp(c + d * x)
    r = 1.0 / alpha
    p = r / (r + mu)
    q = (1.0 - level) / 2.0
    return dict(mu=mu, alpha=alpha, sd=np.sqrt(mu + alpha * mu ** 2),
                lo=stats.nbinom.ppf(q, r, p), hi=stats.nbinom.ppf(1 - q, r, p),
                med=stats.nbinom.ppf(0.5, r, p))


# ---------------------------------------------------------------------------
def synthetic_pool(train_stems: set[str]) -> pd.DataFrame:
    clips = pd.read_csv(FS_DATA / "cve_clips.csv")
    ev = pd.read_csv(FS_DATA / "cve_clicks.csv")
    times = {c: np.sort(g["t_s"].to_numpy()) for c, g in ev.groupby("clip")}
    rows = []
    for _, c in clips.iterrows():
        stem = c["clip"]
        if stem not in train_stems:
            continue
        ts = times.get(stem, np.array([]))
        n = len(ts)
        if n < F_SYN:
            continue
        T = int(math.floor(float(c["T_s"])))
        marks = [int(math.floor(t)) for t in ts[:F_SYN]]
        if max(marks) >= T:                      # would be clock-skew-like; skip
            continue
        rec = dict(T=T, F_clip=F_SYN, t5=max(marks), t_marks=marks)
        gr = grid_remainder(rec)
        rows.append(dict(stem=stem, camera=c["camera"], date=c["date"], n=n,
                         R=n - F_SYN, t5=max(marks), T=T, **gr))
    return pd.DataFrame(rows)


def day_folds(days: list[str]) -> dict[str, int]:
    rng = np.random.default_rng(FOLD_SEED)
    order = sorted(set(days))
    perm = rng.permutation(len(order))
    return {order[i]: int(k % K_FOLDS) for k, i in enumerate(perm)}


def main() -> None:
    raw = BASE.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    assert sha.startswith(BASE_SHA_EXPECTED), f"base split changed: sha256 {sha}"
    base = json.loads(raw)
    train_rows = base["train"]
    train_stems = {c["video_file"].replace(".aris", "") for c in train_rows}
    stem_day = {c["video_file"].replace(".aris", ""): c["date"] for c in train_rows}
    folds = day_folds(list(stem_day.values()))

    # ---- 1. synthetic F-cap pool + out-of-fold calibration check
    syn = synthetic_pool(train_stems)
    syn["fold"] = syn["date"].map(folds)
    print(f"synthetic pool: {len(syn)} train CVe clips with n >= {F_SYN} "
          f"({syn['date'].nunique()} days, folds {dict(Counter(syn['fold']))})")
    thetas = {}
    for k in range(K_FOLDS):
        tr = syn[syn["fold"] != k]
        thetas[k] = fit_nb(tr["G"].to_numpy(), tr["R"].to_numpy())
    theta_all = fit_nb(syn["G"].to_numpy(), syn["R"].to_numpy())
    oof = []
    for k in range(K_FOLDS):
        te = syn[syn["fold"] == k]
        if te.empty:
            continue
        pr = nb_predict(thetas[k], te["G"].to_numpy())
        oof.append(pd.DataFrame(dict(stem=te["stem"].to_numpy(), c_mu=pr["mu"], c_sd=pr["sd"],
                                     c_lo=pr["lo"], c_hi=pr["hi"], c_med=pr["med"])))
    syn = syn.merge(pd.concat(oof), on="stem")

    def cover_block(df: pd.DataFrame) -> dict:
        R = df["R"].to_numpy(float)
        out = {"n": int(len(df))}
        for name, lo, hi, ctr in (("grid_flat95", df["g_lo"], df["g_hi"], df["G"]),
                                  ("cluster95", df["c_lo"], df["c_hi"], df["c_mu"])):
            lo, hi, ctr = (np.asarray(v, float) for v in (lo, hi, ctr))
            tot = R + F_SYN
            out[name] = dict(
                coverage=float(np.mean((lo <= R) & (R <= hi))),
                truth_below=float(np.mean(R < lo)), truth_above=float(np.mean(R > hi)),
                median_width=float(np.median(hi - lo)),
                ctr_nmae_total=float(np.abs(ctr - R).sum() / tot.sum()),
                ctr_nme_total=float((ctr - R).sum() / tot.sum()),
                median_logratio_true_over_ctr=float(np.median(np.log1p(R + F_SYN) - np.log1p(ctr + F_SYN))))
        return out

    t5_fast = syn["t5"] <= 60
    syn_summary = {
        "all": cover_block(syn),
        "t5_le_60s": cover_block(syn[t5_fast]),
        "t5_gt_60s": cover_block(syn[~t5_fast]),
    }
    print("synthetic out-of-fold:", json.dumps(syn_summary, indent=1))

    # ---- 2. real band clips: calibrated labels
    res, cache = G.load_results(), G.load_cache()
    prior_mle, _, _ = G.mle_prior()
    rows = []
    out_train = []
    for c in train_rows:
        c = dict(c)
        stem = c["video_file"].replace(".aris", "")
        if c["tier"] == "band":
            k = (c["camera"], stem)
            rec, rr = cache[k], res[k]
            assert G.is_band(rr), k
            gr = grid_remainder(rec)
            Fc, K = int(rec["F_clip"]), int(rec["k_up"] + rec["k_dn"])
            fold = folds[c["date"]]
            pr = nb_predict(thetas[fold], np.array([gr["G"]]))
            cmu = Fc + K + float(pr["mu"][0])
            csd = float(pr["sd"][0])
            clo = Fc + K + float(pr["lo"][0])
            chi = Fc + K + float(pr["hi"][0])
            c_med = Fc + K + float(pr["med"][0])
            c.update(clo=clo, chi=chi, cmu=cmu, csd=csd)
            cve = c["cve_up"] + c["cve_dn"]
            # the stored flat analytic band must be this record's grid band
            assert abs(Fc + K + gr["g_lo"] - float(rr["exact_lo"])) < 1e-3, (k, gr, rr["exact_lo"])
            assert abs(Fc + K + gr["g_hi"] - float(rr["exact_hi"])) < 1e-3, (k, gr, rr["exact_hi"])
            rows.append(dict(
                stem=stem, camera=c["camera"], date=c["date"], fold=fold, cve=cve,
                F_clip=Fc, kings=K, T=int(rec["T"]), t5=int(rec["t5"]),
                adfg_point=int(rec["pt_up"]) + int(rec["pt_dn"]),
                grid_G=gr["G"], grid_mean_total=Fc + K + gr["G"],
                flat_lo95=float(rr["exact_lo"]), flat_hi95=float(rr["exact_hi"]),
                mle_lo9999=c["mlo"], mle_hi9999=c["mhi"], conf_lo=c["wlo"], conf_hi=c["whi"],
                clo=clo, chi=chi, cmu=cmu, csd=csd, cmed=c_med,
                c_alpha=float(pr["alpha"][0])))
        out_train.append(c)

    # ---- 3. real-pair alternative (recorded, NOT trained): the same NB
    # regression fitted on the band clips' own (G, CVe - F - K), cross-fitted by day
    band = pd.DataFrame(rows)
    band["R_real"] = (band["cve"] - band["F_clip"] - band["kings"]).clip(lower=0)
    n_neg = int(((band["cve"] - band["F_clip"] - band["kings"]) < 0).sum())
    rp = np.full(len(band), np.nan)
    rp_lo = np.full(len(band), np.nan)
    rp_hi = np.full(len(band), np.nan)
    for k in range(K_FOLDS):
        tr, te = band[band["fold"] != k], band["fold"] == k
        if tr.empty or not te.any():
            continue
        th = fit_nb(tr["grid_G"].to_numpy(), tr["R_real"].to_numpy())
        pr = nb_predict(th, band.loc[te, "grid_G"].to_numpy())
        base_ = (band.loc[te, "F_clip"] + band.loc[te, "kings"]).to_numpy(float)
        rp[te.to_numpy()] = base_ + pr["mu"]
        rp_lo[te.to_numpy()] = base_ + pr["lo"]
        rp_hi[te.to_numpy()] = base_ + pr["hi"]
    band["realpair_mu"], band["realpair_lo"], band["realpair_hi"] = rp, rp_lo, rp_hi

    # ---- 4. write the split
    out = {k: v for k, v in base.items() if k not in ("train", "cal", "val", "test")}
    out["train"] = out_train
    for b in ("cal", "val", "test"):
        out[b] = base[b]
    note = (
        "CLUSTER-CALIBRATED CI split (2026-09-16, experiments.pdf E13): "
        "v2_tier_cve_ciband with its band clips additionally carrying clo/chi "
        "(95% band), cmu (predictive mean) and csd (predictive sd) of an NB2 "
        "remainder model R ~ NB(exp(a + b log1p(G)), exp(c + d log1p(G))) on the "
        "flat-prior grid extrapolation G, fitted on synthetic F-cap records cut "
        f"from complete train-day CVe click streams at their {F_SYN}th click, "
        f"cross-fitted over {K_FOLDS} day folds. Everything else identical to the "
        "parent. Train with --v2-loss gaussian --band-bounds cluster.")
    out.update(
        strategy=note, parent_split="data/splits/v2_tier_cve_ciband.json",
        parent_sha256=sha,
        cluster_calibration={
            "F_synthetic": F_SYN, "k_folds": K_FOLDS, "fold_seed": FOLD_SEED, "level": LEVEL,
            "model": "R ~ NB2(mu=exp(a+b*log1p(G)), alpha=exp(c+d*log1p(G)))",
            "theta_by_fold": {str(k): [float(v) for v in th] for k, th in thetas.items()},
            "theta_all_train": [float(v) for v in theta_all],
            "n_synthetic": int(len(syn)), "day_fold": folds,
            "synthetic_source": "latex/fish_stats/data/cve_{clips,events}.csv (train bucket only)"},
    )
    OUT.write_text(json.dumps(out, indent=1))
    tiers = Counter(c["tier"] for c in out["train"])
    print(f"wrote {OUT.relative_to(ROOT)}: train {len(out['train'])} {dict(tiers)}, "
          f"cal {len(out['cal'])}, val {len(out['val'])}, test {len(out['test'])}")

    # ---- 5. label analysis on the band clips vs CVe
    AN_DIR.mkdir(parents=True, exist_ok=True)
    band.to_csv(AN_DIR / "ci_cluster_labels.csv", index=False)
    y = band["cve"].to_numpy(float)

    def lab(name, lo, hi, ctr):
        lo, hi, ctr = (np.asarray(v, float) for v in (lo, hi, ctr))
        return dict(label=name, n=int(y.size),
                    coverage=float(np.mean((lo <= y) & (y <= hi))),
                    truth_below=float(np.mean(y < lo)), truth_above=float(np.mean(y > hi)),
                    median_width=float(np.median(hi - lo)), mean_width=float(np.mean(hi - lo)),
                    ctr_nmae=float(np.abs(ctr - y).sum() / y.sum()),
                    ctr_nme=float((ctr - y).sum() / y.sum()),
                    median_ratio_ctr_over_cve=float(np.median(ctr / np.maximum(y, 1))))

    labels = [
        lab("adfg_point", band["adfg_point"], band["adfg_point"], band["adfg_point"]),
        lab("flat95_analytic_midpoint", band["flat_lo95"], band["flat_hi95"],
            0.5 * (band["flat_lo95"] + band["flat_hi95"])),
        lab("grid_mean", band["flat_lo95"], band["flat_hi95"], band["grid_mean_total"]),
        lab("mle9999_midpoint_E10", band["mle_lo9999"], band["mle_hi9999"],
            0.5 * (band["mle_lo9999"] + band["mle_hi9999"])),
        lab("conformal_midpoint_E11", band["conf_lo"], band["conf_hi"],
            0.5 * (band["conf_lo"] + band["conf_hi"])),
        lab("cluster95_mean_E13", band["clo"], band["chi"], band["cmu"]),
        lab("cluster95_median", band["clo"], band["chi"], band["cmed"]),
        lab("realpair95_mean_not_trained", band["realpair_lo"], band["realpair_hi"], band["realpair_mu"]),
    ]
    sd = band["csd"].to_numpy(float)
    summary = dict(
        n_band=int(len(band)), n_synthetic=int(len(syn)), k_folds=K_FOLDS, F_synthetic=F_SYN,
        theta_all_train=dict(zip("abcd", map(float, theta_all))),
        theta_by_fold={str(k): dict(zip("abcd", map(float, th))) for k, th in thetas.items()},
        synthetic_oof=syn_summary,
        labels=labels,
        cluster_sd=dict(median=float(np.median(sd)), p10=float(np.percentile(sd, 10)),
                        p90=float(np.percentile(sd, 90)),
                        floor_binds_frac=float(np.mean(sd < 1.0))),
        realpair_negative_remainders=n_neg,
        ci_gauss_reference=(json.loads(CI_GAUSS_SUMMARY.read_text())["adfg_point"]
                           if CI_GAUSS_SUMMARY.exists() else None),
        parent_sha256=sha, split_sha256=hashlib.sha256(OUT.read_bytes()).hexdigest(),
    )
    (AN_DIR / "ci_cluster_summary.json").write_text(json.dumps(summary, indent=1))
    for l in labels:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in l.items()})
    print("cluster sd:", summary["cluster_sd"], " theta(all):", summary["theta_all_train"])


if __name__ == "__main__":
    main()
