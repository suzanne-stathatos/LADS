"""Build the v3 day-blocked split: the v2 rules with an eval budget re-aimed
at statistical power (2026-09-09; see latex/splits/splits.pdf §2).

Why v3 (measured on v2 seed42): nMAE weights clips by fish and fish are
heavy-tailed, so v2's eval buckets had far less power than their sizes
suggest — test 450 clips / 17 days but Kish ESS 42.5 clips / 9.0 days;
val ESS 15.8 clips with 5 clips carrying 47 % of its fish (checkpoint
selection on ~16 effective clips). Two changes:

  1. TARGETS: val's CVe-clip share drops .15 -> .10 (selection does not need
     fish mass), test rises .25 -> .30.
  2. TEST-DAY SELECTION: instead of CVe-densest-first (which grabs whale
     days and concentrates fish), test days are chosen CLOSEST TO THE
     MONTH'S MEDIAN per-day CVe fish mass until the share target is met —
     many medium days instead of few dense ones, which is what day-level
     Kish ESS rewards. Whale days land in train, where dense clips help.
     cal/val keep the v2 density-first rule on the remaining days.

Everything else is inherited from the v2 library (tiers, [lo,hi]/[wlo,whi]
bounds, label q-hat, CVe-only eval, trainable-universe gate, zero day
overlap). v2 files stay frozen; the paper's arms train on the v3 family.

    python setup/splits/build_daysplit.py
        -> data/splits/daysplit_seed42.json
           data/splits/tier_cve.json, data/splits/tier_full.json
"""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict

from build_v2_daysplit import (ROOT, SEED, ALPHA, SPAN_STOPPED, load_clips,
                               label_qhat, widen_bounds, bucketize, write_split)

TARGET = {"train": 0.45, "cal": 0.15, "val": 0.10, "test": 0.30}
SP = ROOT / "data" / "splits"


def assign_days_v3(clips, seed=SEED, targets=TARGET):
    by_day = defaultdict(list)
    for c in clips:
        by_day[c["date"]].append(c)
    rng = random.Random(seed)
    assign: dict[str, str] = {}
    for month in sorted({d[:7] for d in by_day}):
        days = sorted(d for d in by_day if d.startswith(month))
        rng.shuffle(days)
        live = [c for d in days for c in by_day[d]
                if c["tier"] != "excluded"]

        def cve_clips(d):
            return sum(1 for c in by_day[d]
                       if c["has_cve"] and c["tier"] != "excluded")

        def fish(d):
            return sum(c["cve_up"] + c["cve_dn"] for c in by_day[d]
                       if c["has_cve"] and c["tier"] != "excluded")

        def density(d):
            n_s = cve_clips(d)
            n_o = sum(1 for c in by_day[d] if not c["has_cve"]
                      and c["tier"] != "excluded")
            return n_s / (n_s + n_o + 1)

        total = sum(1 for c in live if c["has_cve"])
        cand = [d for d in days if cve_clips(d) > 0]
        # ---- 1. TEST: days closest to the median per-day fish mass, until
        # the clip-mass share target is met (equal day masses maximize the
        # day-level Kish ESS; whales stay in train).
        med = sorted(fish(d) for d in cand)[len(cand) // 2] if cand else 0
        got_test = 0
        for d in sorted(cand, key=lambda x: (abs(fish(x) - med), -density(x))):
            if total and got_test / total >= targets["test"]:
                break
            assign[d] = "test"; got_test += cve_clips(d)
        # ---- 2. cal / val: v2's density-first greedy on the remaining days.
        got = {"cal": 0, "val": 0}
        rest = [d for d in cand if d not in assign]
        for d in sorted(rest, key=lambda x: -density(x)):
            deficit = {b: targets[b] - (got[b] / total if total else 0)
                       for b in ("cal", "val")}
            b = max(deficit, key=lambda k: deficit[k])
            if deficit[b] <= 0:
                assign[d] = "train"
            else:
                assign[d] = b; got[b] += cve_clips(d)
        for d in days:
            assign.setdefault(d, "train")
    return assign


def ess(clips):
    fish = [c["cve_up"] + c["cve_dn"] for c in clips if c.get("has_cve")]
    days = Counter()
    for c in clips:
        if c.get("has_cve"):
            days[c["date"]] += c["cve_up"] + c["cve_dn"]
    def kish(w):
        w = [x for x in w if x > 0]
        return (sum(w) ** 2 / sum(x * x for x in w)) if w else 0.0
    return kish(fish), kish(days.values()), len(days)


def main():
    clips = load_clips()
    assign = assign_days_v3(clips)
    train_days = {d for d, b in assign.items() if b == "train"}
    qhat, n_cal = label_qhat(clips, train_days)
    widen_bounds(clips, qhat)
    out, n_dropped = bucketize(clips, assign)

    meta = dict(
        seed=SEED, span_stopped=SPAN_STOPPED, targets=TARGET,
        strategy=("v3 day-blocked split: v2 rules (tiers, CVe-only eval, zero day "
                  "overlap, [lo,hi]+[wlo,whi] bounds) with the eval budget re-aimed at "
                  "statistical power — val share .15->.10, test .25->.30, and TEST days "
                  "chosen closest to each month's median per-day CVe fish mass (balanced "
                  "day masses maximize day-level Kish ESS; whale days stay in train). "
                  "Built 2026-09-09 for the round-2 arms; v2 files stay frozen."),
        n_dropped_noncve_on_eval_days=n_dropped,
        label_qhat=qhat, label_qhat_n=n_cal, label_qhat_alpha=ALPHA,
        label_bounds_source="results/fcap_bernoulli_grid/fcap_bernoulli_ci.csv",
        note=("model-side conformal q-hat from `cal` only; scale scalar from `val`; "
              "[wlo,whi] = analytic band widened by label_qhat (NB 81% of band wlo==0 "
              "— prefer --band-bounds asymmetric, see experiments.pdf E2)"),
    )
    write_split(SP / f"daysplit_seed{SEED}.json", out, meta)
    for b in ("cal", "val", "test"):
        ec, ed, nd = ess(out[b])
        print(f"  {b:4s} ESS: {ec:5.1f} clips, {ed:4.1f} days  ({nd} days)")

    # tier endpoints for the paper's arms
    for slug, tiers in (("cve", ("cve",)),
                        ("full", ("cve", "lower_bound", "point", "band", "empty"))):
        o = dict(out)
        o["train"] = [c for c in out["train"] if c["tier"] in tiers]
        m = dict(meta)
        m["strategy"] = (f"v3 TIER endpoint '{slug}': train restricted to {list(tiers)} "
                         "of the v3 day assignment; cal/val/test identical. "
                         "Round-2 counterpart of v2_tier_" + slug + ".")
        write_split(SP / f"tier_{slug}.json", o, m)

    days_sets = {b: {c["date"] for c in v} for b, v in out.items()}
    names = list(days_sets)
    overlaps = [(a, b2, len(days_sets[a] & days_sets[b2]))
                for i, a in enumerate(names) for b2 in names[i + 1:]]
    print("day overlaps:", overlaps, " dropped:", n_dropped,
          f" label q-hat: {qhat:.3f} (n={n_cal})")


if __name__ == "__main__":
    main()
