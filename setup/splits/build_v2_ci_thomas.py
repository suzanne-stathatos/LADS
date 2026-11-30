"""Build the clustered-arrivals (Thomas process) CI split
(arms ci_thomas_gauss_{cve,adfg}).

Why. The earlier Gaussian-on-a-band arms (--v2-loss gaussian) supervise the 141 cap-hit train clips of v2_tier_cve with a
Gaussian over a count band. Their bands come from the per-second Bernoulli grid
model (ci_*_gauss) or from an NB2 remainder regression calibrated on synthetic
cap-hits (ci_cluster_gauss). latex/fish_stats says fish arrive in clusters: Poisson cluster
centres, geometric cluster sizes, offsets N(0, sigma^2) with sigma = 3.25 s, and
a share pi of fish with a cluster-mate that rises with density. This split gives
each band clip the 95 % band of THAT process's posterior predictive for the clip
total, read off exactly as latex/bands/make_clustered_bands.py does for the
bands note (Figure 10 there):

  * a simulation bank of Thomas-process clips per fish rate lambda (log-uniform
    prior on lambda), each simulated clip cut at its F-th fish;
  * ABC: keep the simulated clips whose F-th fish falls in the same whole-second
    trial n as the clip's F-th ADFG mark (n <= 30 exact, else +-3 %, widened to
    6 / 12 % until >= 400 match);
  * total = F + K + fish in the 40 s after the F-th fish (simulated exactly, so
    the open cluster's spill is in) + a Polya-Aeppli draw for the rest of the clip;
  * band = 2.5 / 97.5 % quantiles of the totals over two independent banks
    (their disagreement per edge is the Monte-Carlo error), centre = the median.

The bands note fixes F = 5. Here F is the clip's own mark count F_clip (5 for 78
of the 141 band clips, 6..46 for the rest: the reviewer marked more small fish
before stopping), so the F = 5 clips reuse the note's two full banks (same seeds,
same 50,000 clips per rate) and every other F gets its own two banks on the
rates that can produce its clips' windows.

What the split carries. v2_tier_cve_ciband_median (the ci_*_gauss file: same 141 band
clips, same cal/val/test, lo/hi/wlo/whi/mlo/mhi/mmed/amed) plus, on every band
clip:
    tlo, thi     the 95 % clustered-arrivals band on the total (the Gaussian's
                 half-width / 1.96 is its sd)
    tmed         the predictive median (the Gaussian's centre, as in ci_*_gauss)
    tmean        the predictive mean (recorded, not trained)
    t99lo, t99hi the 99.99 % band (recorded)
    t_nacc       accepted simulated clips behind the band
    t_mc_hi, t_mc_lo   |edge_A - edge_B| at 95 %: Monte-Carlo error of each edge
Trainer: --v2-loss gaussian --band-bounds thomas --v2-gauss-coverage 0.95
         --v2-gauss-centre median

Caveat on record: sigma and the pi(lambda) relation come from the fish_stats fits
on all CVe clips (latex/fish_stats/data/one_param_fit_s3.25.json: a two-parameter
logit-linear relation of pi to log rate over three density bins). They are
population-level nuisance parameters, not per-clip labels, but they were fitted
with the eval buckets' clips in the pool; the NB2 model of ci_cluster_gauss was cross-fitted on
train days only.

    python setup/splits/build_v2_ci_thomas.py            (~20-30 min)
        -> data/splits/v2_tier_cve_ciband_thomas.json
        -> results/analysis/ci_thomas/ci_thomas_labels.csv
        -> results/analysis/ci_thomas/ci_thomas_summary.json

Any other split with band-tier clips takes the same bands (one implementation, so the
band on a clip never depends on which split asked for it):

    python setup/splits/build_v2_ci_thomas.py \
        --base data/splits/tier_full.json \
        --out  data/splits/tier_full_thomas.json --analysis-dir results/analysis/ci_thomas_v3

The label analysis needs CVe truth on the band clips and is skipped where there is none
(tier_full's 2,484 band clips are weak-label clips: has_cve is False on every one).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "setup" / "splits"))
sys.path.insert(0, str(ROOT / "latex" / "bands"))
import build_v2_ci_gauss as G  # noqa: E402
import make_clustered_bands as CB  # noqa: E402  (imports fit the pi(lambda) relation)

_ap = argparse.ArgumentParser(description=__doc__)
_ap.add_argument("--base", type=Path, default=ROOT / "data" / "splits" / "v2_tier_cve_ciband_median.json")
_ap.add_argument("--out", type=Path, default=ROOT / "data" / "splits" / "v2_tier_cve_ciband_thomas.json")
_ap.add_argument("--analysis-dir", type=Path, default=ROOT / "results" / "analysis" / "ci_thomas")
ARGS = _ap.parse_args()


def _abs(x: Path) -> Path:        # paths are read relative to the repo root, whatever the cwd
    return x if x.is_absolute() else (ROOT / x)


BASE, OUT, AN_DIR = _abs(ARGS.base), _abs(ARGS.out), _abs(ARGS.analysis_dir)
# the ci_*_gauss median file is frozen; any other base is taken as given
BASE_SHA_EXPECTED = "42e133da" if BASE.name == "v2_tier_cve_ciband_median.json" else None
CI_GAUSS_SUMMARY = ROOT / "results" / "analysis" / "ci_gauss" / "ci_gauss_labels_summary.json"
CI_CLUSTER_CSV = ROOT / "results" / "analysis" / "ci_cluster" / "ci_cluster_labels.csv"
NOTE_CSV = ROOT / "latex" / "bands" / "data" / "clustered_bands.csv"   # the bands note's F = 5 bands

LEVEL = 0.95
Z = float(G.M.stats.norm.ppf(1 - (1 - LEVEL) / 2))
SIGMA_FLOOR = 1.0                        # --v2-gauss-sigma-floor default (fish)
BANK_SEEDS = (20260917, 20260918)        # as make_clustered_bands.py
R_PER_RATE_F5 = CB.R_PER_BANK            # 50,000: the note's banks, reused as they are
R_PER_RATE_OTHER = 20_000                # per rate for the F > 5 groups
RATE_MARGIN = 30.0                       # rates kept for a group: [F/n_max/30, 30 F/n_min]
MIN_ACCEPT_WARN = 400


def build_bank_for(F: int, n_values: list[int], seed: int) -> dict:
    """Two-bank simulation for one F: the note's full bank when F = 5, else the
    rates that can plausibly produce these clips' F-th-mark trials."""
    CB.F = F
    if F == CB.F_NOTE:
        return CB.build_bank(seed)
    lo = max(CB.LAM[0], F / max(n_values) / RATE_MARGIN)
    hi = min(CB.LAM[-1], RATE_MARGIN * F / min(n_values))
    rates = CB.LAM[(CB.LAM >= lo) & (CB.LAM <= hi)]
    rng = np.random.default_rng(seed)
    parts = [CB.simulate(lam, R_PER_RATE_OTHER, rng) for lam in rates]
    bank = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    order = np.argsort(bank["n"], kind="stable")
    bank = {k: v[order] for k, v in bank.items()}
    bank["_rates"] = rates
    return bank


def main() -> None:
    t_start = time.time()
    raw = BASE.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if BASE_SHA_EXPECTED:
        assert sha.startswith(BASE_SHA_EXPECTED), f"base split changed: sha256 {sha}"
    print(f"base {BASE.relative_to(ROOT)} (sha256 {sha[:12]}) -> {OUT.relative_to(ROOT)}", flush=True)
    base = json.loads(raw)
    cache = G.load_cache()
    CB.F_NOTE = CB.F                     # 5: remember the note's F before we vary it
    assert CB.F_NOTE == 5 and CB.SIGMA == 3.25, (CB.F_NOTE, CB.SIGMA)

    # ---- the band clips and their cap-hit records
    band = []
    for c in base["train"]:
        if c.get("tier") != "band":
            continue
        stem = c["video_file"].replace(".aris", "")
        rec = cache[(c["camera"], stem)]
        T, Fc = int(rec["T"]), int(rec["F_clip"])
        K = int(rec["k_up"]) + int(rec["k_dn"])
        n = max(int(t) for t in rec["t_marks"]) + 1
        assert len(rec["t_marks"]) == Fc, (stem, Fc, rec["t_marks"])
        assert n <= T, (stem, n, T)                     # no clock skew in the band tier
        has_cve = bool(c.get("has_cve")) and int(c["cve_up"]) >= 0
        band.append(dict(stem=stem, camera=c["camera"], date=c["date"], T=T, F=Fc, K=K, n=n,
                         has_cve=has_cve,
                         cve=(int(c["cve_up"]) + int(c["cve_dn"])) if has_cve else None,
                         adfg_point=int(rec["pt_up"]) + int(rec["pt_dn"]), c=c))
    by_F = defaultdict(list)
    for b in band:
        by_F[b["F"]].append(b)
    print(f"{len(band)} band clips; F groups: {dict(sorted(Counter(b['F'] for b in band).items()))}",
          flush=True)
    print(f"logit pi = {CB.B0:.3f} + {CB.B1:.3f} log lam; sigma {CB.SIGMA} s; D {CB.D} s; "
          f"draws {CB.DRAWS}; z {Z:.4f}", flush=True)

    # ---- simulate group by group
    rng = np.random.default_rng(7)
    rows = {}
    group_meta = {}
    for F in sorted(by_F):
        clips = by_F[F]
        n_values = [b["n"] for b in clips]
        t0 = time.time()
        banks = [build_bank_for(F, n_values, s) for s in BANK_SEEDS]
        CB.F = F                                            # totals() reads the module F
        rates = banks[0].get("_rates", CB.LAM)
        group_meta[str(F)] = dict(n_clips=len(clips), n_rates=int(len(rates)),
                                  rate_lo=float(rates[0]), rate_hi=float(rates[-1]),
                                  sims_per_rate=R_PER_RATE_F5 if F == CB.F_NOTE else R_PER_RATE_OTHER,
                                  bank_sizes=[int(b["n"].size) for b in banks])
        for b in clips:
            parts = []
            for bank in banks:
                sel = CB.accepted(bank, b["n"])
                if sel.size < 50:                       # nothing near this n: take the 400 nearest windows
                    sel = np.argsort(np.abs(bank["n"].astype(int) - b["n"]), kind="stable")[:400]
                parts.append(CB.totals(bank, sel, b["T"], b["K"], rng))
            eA, eB = CB.edges(parts[0]), CB.edges(parts[1])
            tot = np.concatenate(parts)
            e = CB.edges(tot)
            n_acc = int(tot.size // CB.DRAWS)
            if n_acc < MIN_ACCEPT_WARN:
                print(f"  warning: {b['stem']} (F {F}, n {b['n']}): only {n_acc} accepted simulations",
                      flush=True)
            rows[b["stem"]] = dict(
                tlo=float(e["lo95"]), thi=float(e["hi95"]), tmed=float(np.median(tot)),
                tmean=float(tot.mean()), t99lo=float(e["lo9999"]), t99hi=float(e["hi9999"]),
                t_nacc=n_acc, t_mc_lo=float(abs(eA["lo95"] - eB["lo95"])),
                t_mc_hi=float(abs(eA["hi95"] - eB["hi95"])),
                t_mc_hi99=float(abs(eA["hi9999"] - eB["hi9999"])))
        print(f"  F = {F:2d}: {len(clips):3d} clips, {len(rates):3d} rates, banks "
              f"{[int(b['n'].size) for b in banks]}, {time.time() - t0:5.0f} s", flush=True)
        del banks
    CB.F = CB.F_NOTE

    # ---- write the split (parent byte-identical elsewhere)
    out = {k: v for k, v in base.items() if k not in ("train", "cal", "val", "test")}
    out_train = []
    for c in base["train"]:
        c = dict(c)
        if c.get("tier") == "band":
            stem = c["video_file"].replace(".aris", "")
            r = rows[stem]
            b = next(x for x in band if x["stem"] == stem)
            assert b["F"] + b["K"] - 1e-9 <= r["tlo"] <= r["tmed"] <= r["thi"] + 1e-9, (stem, r)
            c.update(tlo=r["tlo"], thi=r["thi"], tmed=r["tmed"], tmean=r["tmean"],
                     t99lo=r["t99lo"], t99hi=r["t99hi"], t_nacc=r["t_nacc"],
                     t_mc_lo=r["t_mc_lo"], t_mc_hi=r["t_mc_hi"])
        out_train.append(c)
    out["train"] = out_train
    for bk in ("cal", "val", "test"):
        out[bk] = base[bk]
    note = (
        "CLUSTERED-ARRIVALS CI split (2026-09-17, experiments.pdf E17): "
        "v2_tier_cve_ciband_median with its band clips additionally carrying tlo/thi "
        "(the 95% band of the clip total under a Thomas process -- Poisson cluster centres, "
        f"geometric cluster sizes, N(0, {CB.SIGMA}^2 s) offsets, pi(lambda) from fish_stats -- "
        "conditioned by ABC on the whole-second trial of the clip's F-th ADFG mark, F = the clip's "
        "own mark count), tmed (its predictive median: the Gaussian centre) and tmean/t99lo/t99hi "
        "(recorded). Everything else identical to the parent. Train with --v2-loss gaussian "
        "--band-bounds thomas --v2-gauss-coverage 0.95 --v2-gauss-centre median.")
    out.update(
        strategy=note, parent_split=str(BASE.relative_to(ROOT)), parent_sha256=sha,
        thomas_calibration=dict(
            model="Thomas process: centres ~ Poisson(kappa), sizes ~ Geom(q), offsets ~ N(0, sigma^2); "
                  "pi = 1 - (1-q)^2, lam = kappa / (1-q); logit pi = B0 + B1 log lam",
            sigma_s=CB.SIGMA, B0=float(CB.B0), B1=float(CB.B1), D_exact_s=CB.D, draws_per_sim=CB.DRAWS,
            rate_prior="log-uniform on the make_clustered_bands.py grid (1e-3 .. 10 fish/s)",
            level=LEVEL, z=Z, bank_seeds=list(BANK_SEEDS), groups_by_F=group_meta,
            source="latex/bands/make_clustered_bands.py (simulate / accepted / totals / edges)",
            pi_fit_source=(os.environ.get("LAD_PI_SOURCE")      # calibration-budget sweep: pi(lam) fitted on a calibration subset
                           or "latex/fish_stats/data/one_param_fit_s3.25.json (all CVe clips; population-level)")),
    )
    OUT.write_text(json.dumps(out, indent=1))
    tiers = Counter(c["tier"] for c in out["train"])
    print(f"wrote {OUT.relative_to(ROOT)}: train {len(out['train'])} {dict(tiers)}, "
          f"cal {len(out['cal'])}, val {len(out['val'])}, test {len(out['test'])}", flush=True)

    # ---- label analysis on the band clips vs CVe (pre-registered); needs CVe truth
    AN_DIR.mkdir(parents=True, exist_ok=True)
    n_cve = sum(1 for b in band if b["has_cve"])
    if n_cve == 0:
        print(f"no band clip carries CVe truth ({len(band)} band clips): writing the split and the "
              f"construction summary, skipping the label analysis", flush=True)
        summ = dict(n_band=len(band), level=LEVEL, z=Z, sigma_s=CB.SIGMA,
                    pi_logit=dict(B0=float(CB.B0), B1=float(CB.B1)), groups_by_F=group_meta,
                    f_groups=sorted(int(k) for k in group_meta), n_clips_F5=sum(
                        1 for b in band if b["F"] == 5), label_analysis="skipped: no CVe truth",
                    parent_sha256=sha, split_sha256=hashlib.sha256(OUT.read_bytes()).hexdigest(),
                    runtime_s=float(time.time() - t_start))
        (AN_DIR / "ci_thomas_summary.json").write_text(json.dumps(summ, indent=1))
        print(f"done in {summ['runtime_s']:.0f} s", flush=True)
        return
    clu = pd.read_csv(CI_CLUSTER_CSV).set_index("stem") if CI_CLUSTER_CSV.exists() else None
    note_df = pd.read_csv(NOTE_CSV).set_index("clip") if NOTE_CSV.exists() else None
    recs = []
    for b in band:
        c, r = b["c"], rows[b["stem"]]
        d = dict(stem=b["stem"], camera=b["camera"], date=b["date"], cve=b["cve"], F_clip=b["F"],
                 kings=b["K"], T=b["T"], n=b["n"], adfg_point=b["adfg_point"],
                 flat_lo95=c["lo"], flat_hi95=c["hi"], conf_lo=c["wlo"], conf_hi=c["whi"],
                 mle_lo9999=c["mlo"], mle_hi9999=c["mhi"], mmed=c["mmed"], amed=c["amed"],
                 **r, t_sd=max(0.5 * (r["thi"] - r["tlo"]), 0.0) / Z)
        if clu is not None and b["stem"] in clu.index:
            d.update(clo=float(clu.loc[b["stem"], "clo"]), chi=float(clu.loc[b["stem"], "chi"]),
                     cmu=float(clu.loc[b["stem"], "cmu"]))
        if note_df is not None and b["stem"] in note_df.index:
            d.update(note_hi95=float(note_df.loc[b["stem"], "clust_hi95"]),
                     note_lo95=float(note_df.loc[b["stem"], "clust_lo95"]),
                     note_median=float(note_df.loc[b["stem"], "clust_median"]))
        recs.append(d)
    lab = pd.DataFrame(recs)
    lab.to_csv(AN_DIR / "ci_thomas_labels.csv", index=False)
    y = lab["cve"].to_numpy(float)

    def stats_for(name, lo, hi, ctr):
        lo, hi, ctr = (np.asarray(v, float) for v in (lo, hi, ctr))
        inb = (lo <= y) & (y <= hi)
        return dict(label=name, n=int(y.size), coverage=float(inb.mean()),
                    truth_below=float(np.mean(y < lo)), truth_above=float(np.mean(y > hi)),
                    median_width=float(np.median(hi - lo)), mean_width=float(np.mean(hi - lo)),
                    ctr_nmae=float(np.abs(ctr - y).sum() / y.sum()),
                    ctr_nme=float((ctr - y).sum() / y.sum()),
                    ctr_mae=float(np.mean(np.abs(ctr - y))), ctr_bias=float(np.mean(ctr - y)),
                    median_ratio_ctr_over_cve=float(np.median(ctr / np.maximum(y, 1))),
                    lower_edge_at_floor=float(np.mean(lo <= lab["F_clip"] + lab["kings"] + 1e-9)))

    labels = [
        stats_for("adfg_point", lab.adfg_point, lab.adfg_point, lab.adfg_point),
        stats_for("flat95_median_E11centre", lab.flat_lo95, lab.flat_hi95, lab.amed),
        stats_for("conformal95_median_E11", lab.conf_lo, lab.conf_hi, lab.amed),
        stats_for("mle9999_median_E10", lab.mle_lo9999, lab.mle_hi9999, lab.mmed),
        stats_for("thomas95_median_E17", lab.tlo, lab.thi, lab.tmed),
        stats_for("thomas95_mean_not_trained", lab.tlo, lab.thi, lab.tmean),
        stats_for("thomas9999_median_not_trained", lab.t99lo, lab.t99hi, lab.tmed),
    ]
    if "cmu" in lab:
        ok = lab["cmu"].notna()
        labels.append(stats_for("cluster95_mean_E13", lab.clo.where(ok, lab.tlo), lab.chi.where(ok, lab.thi),
                                lab.cmu.where(ok, lab.tmed)))
    sd = lab["t_sd"].to_numpy(float)
    summary = dict(
        n_band=int(len(lab)), level=LEVEL, z=Z, sigma_floor=SIGMA_FLOOR,
        sigma_s=CB.SIGMA, pi_logit=dict(B0=float(CB.B0), B1=float(CB.B1)),
        pi_at_rate={f"{lam:g}": CB.pi_of(lam) for lam in (0.01, 0.03, 0.1, 0.3, 1.0)},
        groups_by_F=group_meta, f_groups=sorted(int(k) for k in group_meta),
        n_clips_F5=int((lab.F_clip == 5).sum()),
        labels=labels,
        thomas_sd=dict(median=float(np.median(sd)), p10=float(np.percentile(sd, 10)),
                       p90=float(np.percentile(sd, 90)), floor_binds_frac=float(np.mean(sd < SIGMA_FLOOR))),
        mc_error=dict(hi95_median=float(lab.t_mc_hi.median()), hi95_p90=float(lab.t_mc_hi.quantile(.9)),
                      hi95_max=float(lab.t_mc_hi.max()), lo95_median=float(lab.t_mc_lo.median()),
                      n_acc_min=int(lab.t_nacc.min()), n_acc_median=float(lab.t_nacc.median())),
        edge_penalty=dict(  # 0.5 ((edge - median)/sd)^2 with the floored sd
            lo_median=float(np.median(0.5 * ((lab.tlo - lab.tmed) / np.maximum(sd, SIGMA_FLOOR)) ** 2)),
            hi_median=float(np.median(0.5 * ((lab.thi - lab.tmed) / np.maximum(sd, SIGMA_FLOOR)) ** 2)),
            lo_cheaper_frac=float(np.mean((lab.tlo - lab.tmed) ** 2 < (lab.thi - lab.tmed) ** 2))),
        ci_gauss_reference=(json.loads(CI_GAUSS_SUMMARY.read_text())["adfg_point"]
                           if CI_GAUSS_SUMMARY.exists() else None),
        parent_sha256=sha, split_sha256=hashlib.sha256(OUT.read_bytes()).hexdigest(),
        runtime_s=float(time.time() - t_start),
    )
    if "note_hi95" in lab:
        shared = lab[lab.note_hi95.notna() & (lab.F_clip == 5)]
        summary["bands_note_check"] = dict(
            n_shared_F5=int(len(shared)),
            max_abs_diff_hi95=float((shared.thi - shared.note_hi95).abs().max()),
            max_abs_diff_lo95=float((shared.tlo - shared.note_lo95).abs().max()),
            median_abs_diff_median=float((shared.tmed - shared.note_median).abs().median()))
    (AN_DIR / "ci_thomas_summary.json").write_text(json.dumps(summary, indent=1))
    for l in labels:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in l.items()})
    print("thomas sd:", summary["thomas_sd"], " mc:", summary["mc_error"])
    if "bands_note_check" in summary:
        print("bands-note check (shared F = 5 clips):", summary["bands_note_check"])
    print(f"done in {summary['runtime_s']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
