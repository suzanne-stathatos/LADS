"""Build the v2 day-blocked split for interval-censored count training.

Design (2026-09-08, see math/conformal.pdf and latex/splits/splits.pdf):
  - The atomic unit is the CALENDAR DAY: every clip from one day lands in the
    same bucket, so near-duplicate clips minutes apart can never leak across
    train/eval boundaries (the v1 splits share 26-95 days between sides).
  - Four buckets: train / cal / val / test. cal, val and test are scored
    CVe-only; cal is the conformal-calibration holdout, disjoint from the
    network's training clips so residuals are not optimistic.
  - Day assignment is stratified by MONTH on CVe-clip mass and fills the eval
    buckets from the CVe-densest days first, so the fewest ADFG-labelled
    training clips are sacrificed.
  - Every train clip carries a label tier and count bounds [lo, hi] for the
    interval-censored loss (hi = -1 encodes an unbounded upper end):
        cve            [cve, cve]          ground truth
        band           [exact_lo,exact_hi] flagged/recovered cap-hit, F >= 5
        lower_bound    [adfg, -1]           stopped-early or clock-skew clips
        point          [adfg, adfg]          raw watched-through, F 1..4
        empty          [0, 0]              no marks, zero counts
    (clips with no ADFG sidecar are excluded entirely)
  - `band` clips additionally carry CONFORMAL-WIDENED bounds [wlo, whi]: the
    analytic band stretched by the label q-hat fitted on the train-day CVe
    clips that would themselves be band tier (F >= 5, not clock-skewed) --
    the analytic band alone covers only ~72 %, so an unwidened no-penalty
    zone would punish the model for predicting the truth on ~28 % of band
    clips. For every other tier wlo/whi == lo/hi.

Existing v1 split files are NOT touched; they stay frozen for comparability.
This module is also a library: setup/splits/build_v2_variants.py reuses the
loaders to emit the v2 temporal / LOCO / tier-ladder arm files.

    python setup/splits/build_v2_daysplit.py   -> data/splits/v2_daysplit_seed42.json
"""
from __future__ import annotations

import csv
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import scripts.fcap_bernoulli_grid_ci as M  # noqa: E402

SEED = 42
# share of each month's CVe-clip mass per bucket
TARGET = {"train": 0.45, "cal": 0.15, "val": 0.15, "test": 0.25}
SPAN_STOPPED = 0.60
ALPHA = 0.05
OUT = ROOT / "data" / "splits" / f"v2_daysplit_seed{SEED}.json"
RES_CSV = ROOT / "results" / "fcap_bernoulli_grid" / "fcap_bernoulli_ci.csv"

PUBLIC_KEYS = ("video_file", "camera", "date", "cve_up", "cve_dn", "fcap",
               "tier", "lo", "hi", "wlo", "whi", "has_cve")


def trainable_pairs() -> set[tuple[str, str]]:
    """(camera, stem) pairs the trainer can actually build records for
    (models.density_counter.build_clip_records with the superset flags).

    23 corpus clips carry CSV header counts but have NO raw ADFG text file, so
    load_clip rejects them; a split that includes one aborts the trainer with
    'Missing records' (hit on HPC 2026-09-08: 8 LeftNear 2021-05-18 val
    clips). Every bucket must stay inside this universe.
    """
    sys.path.insert(0, str(ROOT / "models"))
    from density_counter import build_clip_records
    recs = build_clip_records(require_adfg=False, require_cve=False)
    return {(r["camera"], r["stem"]) for r in recs}


def load_clips() -> list[dict]:
    """Every corpus clip with tier + interval bounds. Keys starting with "_"
    are working fields (analytic band of CVe clips, for the label q-hat) and
    are stripped before writing."""
    csv.field_size_limit(10**8)
    ok = trainable_pairs()
    res = {(r["camera"], r["clip"]): r for r in csv.DictReader(RES_CSV.open())}
    n_untrainable = 0
    clips = []
    with M.CSV_PATH.open() as fh:
        for r in csv.DictReader(fh):
            vf = (r.get("video_file") or "").strip()
            if not vf:
                continue
            stem = vf.replace(".aris", "")
            cam = r.get("camera") or ""
            date = (r.get("start_date") or "")[:10]
            if not date:
                continue

            def _i(k):
                try:
                    return int((r.get(k) or "-1").strip())
                except ValueError:
                    return -1

            su, sd = _i("total_upstream_count_CVE"), _i("total_downstream_count_CVE")
            fu, fd = _i("total_expert_reviewed_upstream_count"), _i("total_expert_reviewed_downstream_count")
            has_cve = su >= 0 and sd >= 0
            has_adfg = fu >= 0 and fd >= 0
            adfg_tot = (fu + fd) if has_adfg else None
            rr = res.get((cam, stem))

            # ---- label tier + interval-loss bounds (hi = -1 means unbounded)
            band_lo = band_hi = None          # CVe clip's would-be band, for q-hat
            if (cam, stem) not in ok:         # no trainer record (lost ADFG txt)
                n_untrainable += 1
                tier, lo, hi = "excluded", None, None
            elif has_cve:
                tier, lo, hi = "cve", float(su + sd), float(su + sd)
                if rr is not None and int(rr["F_clip"]) >= 5 and rr.get("t5_after_T") != "1":
                    band_lo, band_hi = float(rr["exact_lo"]), float(rr["exact_hi"])
            elif not has_adfg:
                tier, lo, hi = "excluded", None, None
            elif rr is None:                                   # no marks at all
                tier, lo, hi = "empty", float(adfg_tot), float(adfg_tot)
            else:
                F = int(rr["F_clip"])
                span = float(rr["t5"]) / max(float(rr["T"]), 1.0)
                if F >= 5:
                    if rr.get("t5_after_T") == "1":            # clock skew: band unreliable
                        tier, lo, hi = "lower_bound", float(F) + float(rr["kings"]), -1.0
                    else:
                        tier, lo, hi = "band", float(rr["exact_lo"]), float(rr["exact_hi"])
                elif span < SPAN_STOPPED:                      # reviewer quit early
                    tier, lo, hi = "lower_bound", float(adfg_tot), -1.0
                else:
                    tier, lo, hi = "point", float(adfg_tot), float(adfg_tot)

            clips.append(dict(video_file=vf, camera=cam, date=date,
                              cve_up=su, cve_dn=sd,
                              fcap=_i("fcap_correction_applied"),
                              tier=tier, lo=lo, hi=hi, has_cve=has_cve,
                              _band_lo=band_lo, _band_hi=band_hi))
    print(f"load_clips: {len(clips)} clips, {n_untrainable} excluded "
          f"(no trainer record — lost ADFG txt)")
    return clips


def assign_days(clips: list[dict], seed: int = SEED,
                targets: dict[str, float] = TARGET) -> dict[str, str]:
    """Whole-day bucket assignment, month-stratified on CVe mass.

    Eval buckets (every target key except "train") are CVe-only, so any
    non-CVe clip on an eval day is wasted; days are therefore consumed from
    the CVe-DENSEST first (ties broken by the seeded shuffle), and every
    remaining day goes to train.
    """
    by_day = defaultdict(list)
    for c in clips:
        by_day[c["date"]].append(c)
    rng = random.Random(seed)
    eval_buckets = [b for b in targets if b != "train"]
    assign: dict[str, str] = {}
    for month in sorted({d[:7] for d in by_day}):
        days = sorted(d for d in by_day if d.startswith(month))
        rng.shuffle(days)
        cve_mass = {d: sum(1 for c in by_day[d]
                           if c["has_cve"] and c["tier"] != "excluded")
                    for d in days}
        noncve = {d: sum(1 for c in by_day[d]
                         if not c["has_cve"] and c["tier"] != "excluded")
                  for d in days}
        total = sum(cve_mass.values())
        got = {b: 0 for b in targets}

        def density(d):
            return cve_mass[d] / (cve_mass[d] + noncve[d] + 1)
        for d in sorted((d for d in days if cve_mass[d] > 0), key=lambda x: -density(x)):
            deficit = {b: targets[b] - (got[b] / total if total else 0)
                       for b in eval_buckets}
            b = max(deficit, key=lambda k: deficit[k])
            if deficit[b] <= 0:                      # eval targets met: rest is train
                assign[d] = "train"; got["train"] += cve_mass[d]
            else:
                assign[d] = b; got[b] += cve_mass[d]
        for d in days:
            assign.setdefault(d, "train")
    return assign


def label_qhat(clips: list[dict], train_days: set[str],
               alpha: float = ALPHA) -> tuple[float, int]:
    """Split-conformal q-hat for the label bands, fitted on the train-day CVe
    clips that would themselves be band tier. Returns (q_hat, n)."""
    scores = []
    for c in clips:
        if not c["has_cve"] or c["date"] not in train_days or c["_band_lo"] is None:
            continue
        w = max(c["_band_hi"] - c["_band_lo"], 1.0)
        y = float(c["cve_up"] + c["cve_dn"])
        scores.append(max((c["_band_lo"] - y) / w, (y - c["_band_hi"]) / w))
    scores.sort()
    n = len(scores)
    k = math.ceil((n + 1) * (1 - alpha))
    return (scores[k - 1] if 0 < k <= n else float("inf")), n


def widen_bounds(clips: list[dict], qhat: float) -> None:
    """Attach wlo/whi: band tier stretched by qhat of its own width, every
    other tier unchanged. lower_bound floors are hard observations and are
    never lowered."""
    for c in clips:
        if c["tier"] == "band" and math.isfinite(qhat):
            w = max(c["hi"] - c["lo"], 1.0)
            c["wlo"], c["whi"] = max(c["lo"] - qhat * w, 0.0), c["hi"] + qhat * w
        else:
            c["wlo"], c["whi"] = c["lo"], c["hi"]


def bucketize(clips: list[dict], assign: dict[str, str],
              buckets: tuple[str, ...] = ("train", "cal", "val", "test")):
    """Route clips into buckets; eval buckets keep CVe clips only (non-CVe
    eval-day clips are DROPPED, never recycled to train). Returns
    (out, n_dropped)."""
    out = {b: [] for b in buckets}
    n_dropped = 0
    for c in clips:
        if c["tier"] == "excluded":
            continue
        b = assign.get(c["date"])
        if b is None:
            continue
        if b == "train":
            out["train"].append(public(c))
        elif c["has_cve"]:
            out[b].append(public(c))
        else:
            n_dropped += 1
    for b in out:
        out[b].sort(key=lambda c: (c["date"], c["camera"], c["video_file"]))
    return out, n_dropped


def public(c: dict) -> dict:
    return {k: c[k] for k in PUBLIC_KEYS if k in c}


def write_split(path: Path, out: dict, meta: dict) -> None:
    # tolerant of foreign-corpus buckets (CFC26 records carry no tier/date)
    path.write_text(json.dumps(dict(meta, **out), indent=1))
    tiers = {b: dict(Counter(c.get("tier", "-") for c in v)) for b, v in out.items()}
    days = {b: len({c.get("date", "-") for c in v}) for b, v in out.items()}
    print(f"wrote {path.relative_to(ROOT)}")
    for b, v in out.items():
        cve = sum(1 for c in v if c.get("has_cve"))
        print(f"  {b:<6}{len(v):>7} clips  {cve:>5} CVe  {days[b]:>3} days   {tiers[b]}")


def main():
    clips = load_clips()
    assign = assign_days(clips)
    train_days = {d for d, b in assign.items() if b == "train"}
    qhat, n_cal = label_qhat(clips, train_days)
    widen_bounds(clips, qhat)
    out, n_dropped = bucketize(clips, assign)

    meta = dict(
        seed=SEED,
        strategy=("v2 day-blocked split for interval-censored count training: whole "
                  "calendar days per bucket (zero day overlap by construction); cal/val/test "
                  "CVe-only; month-stratified on CVe mass, eval days chosen CVe-densest-first "
                  "so the fewest ADFG-labelled clips are sacrificed; train clips carry tier + "
                  "[lo, hi] bounds (hi = -1 meaning unbounded) plus conformal-widened "
                  "[wlo, whi] for the band tier. Non-CVe clips on eval days are dropped, "
                  "not recycled into train."),
        span_stopped=SPAN_STOPPED,
        targets=TARGET,
        n_dropped_noncve_on_eval_days=n_dropped,
        label_qhat=qhat, label_qhat_n=n_cal, label_qhat_alpha=ALPHA,
        label_bounds_source="results/fcap_bernoulli_grid/fcap_bernoulli_ci.csv (post re-annotation 2026-09-08)",
        note=("model-side conformal q-hat must be fitted on `cal` only (the scale "
              "scalar on `val`); [wlo, whi] is the ANALYTIC band widened by the "
              "label q-hat above, fitted on train-day CVe clips of the band "
              "population -- use it as the no-penalty zone of the interval loss"),
    )
    write_split(OUT, out, meta)
    days_sets = {b: {c["date"] for c in v} for b, v in out.items()}
    names = list(days_sets)
    overlaps = [(a, b2, len(days_sets[a] & days_sets[b2]))
                for i, a in enumerate(names) for b2 in names[i + 1:]]
    print("day overlaps:", overlaps, " dropped:", n_dropped,
          f" label q-hat: {qhat:.3f} (n={n_cal})")


if __name__ == "__main__":
    main()
