"""Add the 95 % MLE-prior band to the v3 band clips, giving one split that carries every
band the count+interval arms can hinge against (the comparison of interval bands).

Base: data/splits/tier_full_thomas.json, which already carries, per band clip,

    lo,  hi        flat-prior 95 % analytic band  (exact_lo / exact_hi)
    wlo, whi       conformal band: the analytic band widened by the label q-hat
    tlo, thi       clustered-arrivals (Thomas) 95 % band          + tmed
    t99lo, t99hi   clustered-arrivals 99.99 % band

This script adds the one band that was missing on v3:

    m95lo, m95hi   the 95 % band under the MLE Beta prior on p,
                   + m95med / m95mean (median / mean of the same predictive)

computed by exactly the routine that produced the v2 arms' mlo/mhi
(setup/splits/build_v2_ci_gauss.band_from_rec, `scripts/fcap_bernoulli_grid_ci`), at level
0.95 instead of 0.9999. Nothing else changes: cal / val / test and every non-band train clip
are copied byte-for-byte from the base, so a diff against tier_full_thomas.json shows only
the new keys.

CAVEAT ON RECORD. The Beta(a, b) prior is the MLE fit from latex/bands/data/beta_prior_mle.json
("pred" fit), fitted on the v2 deal-1 calibration clips -- NOT refitted on v3. It is a prior on
the per-second crossing probability p, a population quantity, so reusing it is defensible, but
it was never fitted on this corpus. The bands note (latex/bands/bands.pdf, Fig 9) also found
that no fitted prior beats the flat prior by more than a few clips at 95 %; the band comparison asks a different
question (which BOUNDS a hinge should use), not whether the prior is better.

    python setup/splits/build_ci_mle95.py
        -> data/splits/tier_full_bands.json
        -> results/analysis/ci_mle95_v3/band_widths.csv      (per band clip, every band)
        -> results/analysis/ci_mle95_v3/summary.json

The 574-clip ADFG split takes the same band on its 134 F-cap clips (the band comparison on ADFG-574, 2026-10-26):

    python setup/splits/build_ci_mle95.py --base data/splits/tier_cve_bands_thomas.json \
        --out data/splits/tier_cve_bands_all.json --analysis-dir results/analysis/ci_mle95_v3_cve
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "setup" / "splits"))
import build_v2_ci_gauss as G  # noqa: E402  (band_from_rec / mle_prior / load_cache / is_band)

BASE = ROOT / "data" / "splits" / "tier_full_thomas.json"
OUT = ROOT / "data" / "splits" / "tier_full_bands.json"
AN_DIR = ROOT / "results" / "analysis" / "ci_mle95_v3"
LEVEL = 0.95


def main() -> None:
    global BASE, OUT, AN_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, default=BASE)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--analysis-dir", type=Path, default=AN_DIR)
    a = ap.parse_args()
    BASE, OUT, AN_DIR = (p if p.is_absolute() else ROOT / p for p in (a.base, a.out, a.analysis_dir))
    base = json.loads(BASE.read_text())
    cache = G.load_cache()
    prior, a_mle, b_mle = G.mle_prior()
    print(f"MLE prior Beta({a_mle:.3f}, {b_mle:.3f}) from "
          f"{G.MLE_JSON.relative_to(ROOT)} ('pred' fit, v2 deal-1 calibration clips)")

    out = {k: v for k, v in base.items() if k not in ("train", "cal", "val", "test")}
    rows, train, n_band, missing = [], [], 0, []
    for c in base["train"]:
        c = dict(c)
        if c.get("tier") == "band":
            n_band += 1
            stem = c["video_file"].replace(".aris", "")
            rec = cache.get((c["camera"], stem))
            if rec is None:
                missing.append(stem)
                train.append(c)
                continue
            m95lo, m95hi, m95mean, m95med = G.band_from_rec(rec, prior, LEVEL)
            # the stored analytic band is the same computation under the FLAT prior at 95 %;
            # assert it so a drift in fcap_bernoulli_grid_ci cannot pass silently
            f_lo, f_hi, _, _ = G.band_from_rec(rec, None, LEVEL)
            assert abs(f_lo - float(c["lo"])) < 1e-3 and abs(f_hi - float(c["hi"])) < 1e-3, \
                (stem, c["lo"], c["hi"], f_lo, f_hi)
            assert m95lo <= m95med <= m95hi, (stem, m95lo, m95med, m95hi)
            c.update(m95lo=m95lo, m95hi=m95hi, m95med=m95med, m95mean=m95mean)
            rows.append(dict(stem=stem, camera=c["camera"], date=c["date"],
                             analytic_lo=c["lo"], analytic_hi=c["hi"],
                             conformal_lo=c["wlo"], conformal_hi=c["whi"],
                             thomas95_lo=c["tlo"], thomas95_hi=c["thi"],
                             thomas9999_lo=c["t99lo"], thomas9999_hi=c["t99hi"],
                             mle95_lo=m95lo, mle95_hi=m95hi, mle95_med=m95med))
        train.append(c)
    if missing:
        raise SystemExit(f"{len(missing)} band clips are not in the caphit cache, e.g. "
                         f"{missing[:3]} -- rebuild latex/bands/data/caphit_cache.json")
    out["train"] = train
    for b in ("cal", "val", "test"):
        out[b] = base[b]
    out["note"] = (base.get("note", "") + " | E21: + m95lo/m95hi/m95med/m95mean, the "
                   f"{LEVEL:.0%} band under the MLE Beta({a_mle:.3f}, {b_mle:.3f}) prior on p "
                   "(build_ci_mle95.py; prior fitted on v2 deal-1 cal clips, not refitted "
                   f"on v3). Every other key is byte-identical to {BASE.name}.").strip(" |")

    OUT.write_text(json.dumps(out))
    print(f"wrote {OUT.relative_to(ROOT)}  sha256 {hashlib.sha256(OUT.read_bytes()).hexdigest()[:8]}")
    print(f"  band clips {n_band}; all carry m95lo/m95hi")

    # ---- what the four compared bounds actually look like, from the analytic lower edge
    AN_DIR.mkdir(parents=True, exist_ok=True)
    import csv as _csv
    with (AN_DIR / "band_widths.csv").open("w", newline="") as fh:
        w = _csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def med(key_lo, key_hi):
        return st.median([r[key_hi] - r[key_lo] for r in rows])

    widths = {"analytic [lo, hi]": med("analytic_lo", "analytic_hi"),
              "MLE-95 [m95lo, m95hi]": med("mle95_lo", "mle95_hi"),
              "asymmetric [lo, m95hi]": st.median(
                  [r["mle95_hi"] - r["analytic_lo"] for r in rows]),
              "Thomas-95 [tlo, thi]": med("thomas95_lo", "thomas95_hi"),
              "R2a's [lo, whi]": st.median(
                  [r["conformal_hi"] - r["analytic_lo"] for r in rows]),
              "full conformal [wlo, whi] (no arm uses it)": med("conformal_lo", "conformal_hi")}
    lowers = {"analytic lo": st.median([r["analytic_lo"] for r in rows]),
              "MLE-95 lo": st.median([r["mle95_lo"] for r in rows]),
              "Thomas-95 lo": st.median([r["thomas95_lo"] for r in rows]),
              "conformal lo": st.median([r["conformal_lo"] for r in rows])}
    zero_lo = {k: sum(1 for r in rows if r[v] <= 0.0) for k, v in
               (("analytic", "analytic_lo"), ("MLE-95", "mle95_lo"),
                ("Thomas-95", "thomas95_lo"), ("conformal", "conformal_lo"))}
    print("\nmedian band width over the band clips (fish):")
    for k, v in sorted(widths.items(), key=lambda kv: kv[1]):
        print(f"  {k:38s} {v:7.1f}")
    print("median lower edge (fish), and how many clips have a lower edge at 0 of "
          f"{len(rows)} -- a zero floor makes predicting nothing free, which was the bug of an earlier round; it "
          "belongs to wlo alone, and the conformal-band count+interval arm already avoids it by hinging on lo:")
    for k, v in lowers.items():
        print(f"  {k:38s} {v:7.1f}   zero-floor clips {zero_lo[k.split()[0]]}")
    (AN_DIR / "summary.json").write_text(json.dumps(
        dict(n_band=len(rows), level=LEVEL, prior=dict(a=a_mle, b=b_mle, fit="pred",
             source=str(G.MLE_JSON.relative_to(ROOT)), refitted_on_v3=False),
             median_widths=widths, median_lower_edges=lowers, zero_lower_edge_clips=zero_lo,
             base=str(BASE.relative_to(ROOT)), out=str(OUT.relative_to(ROOT))), indent=1))
    print(f"\nwrote {(AN_DIR / 'band_widths.csv').relative_to(ROOT)} and summary.json")


if __name__ == "__main__":
    main()
