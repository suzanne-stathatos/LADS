"""Build the interval-supervision split for the 574-clip tier: data/splits/tier_cve_bands.json.

Why this file has to exist. Every v3 interval arm trains on ADFG-11k, because that is the only tier whose
split carries a band to supervise with. The 574-clip tier (tier_cve.json) is the clips that carry an exact
CVe count, so build_v2_daysplit.load_clips() files each of them as tier "cve" with lo == hi == the CVe total,
and its band is thrown away. An arm trained on that split with --v2-loss gaussian has a point target on every
clip and is the point arm under another name.

But the ADFG-574 arm does not train on the CVe counts. It relabels the same 574 clips with the F-cap
extrapolation (label_source=adfg_extrap), and on a clip where the reviewer hit the cap that label IS uncertain
by exactly the amount the full split calls a band. load_clips() already computes it, as the working fields
_band_lo/_band_hi (the analytic [exact_lo, exact_hi] of results/fcap_bernoulli_grid/fcap_bernoulli_ci.csv),
because the label q-hat is fitted on it. This builder keeps that band instead of discarding it.

What changes, and what does not:
  * TRAIN only. A train clip of tier "cve" that has a would-be band becomes tier "band" carrying that band,
    widened to [wlo, whi] by the same conformal q-hat the other v3 splits use. Everything else about the clip
    is untouched, and a train clip with no band stays an exact point.
  * cal / val / test are copied from the v3 day assignment unchanged, so this split is scored against exactly
    the same evaluation clips as tier_cve and tier_full. Comparisons across tiers stay honest.

This builder EDITS THE FROZEN tier_cve.json rather than re-deriving the day assignment. It has to: the
annotation CSV has been revised since the v3 splits were frozen on 2026-09-09, and re-deriving moves the CVe
count on 8 evaluation clips (2 in cal, 6 in test). Those are the very clips every landed arm was scored on,
so a rebuild would quietly make the new arm incomparable to them. The band edges themselves have NOT drifted
(checked: 0 of the 2,484 band clips of tier_full change), because their source CSV predates the freeze.
So cal/val/test are copied through byte for byte and only train records change.

Not included: the Thomas columns (tlo/thi/tmed/t99lo/t99hi). Those are simulated per clip by
build_v2_ci_thomas.py, which must be pointed at this split to produce a tier_cve_bands_thomas.json before
any *-t95hi arm can train on this tier.

Run:
  python setup/splits/build_tier_cve_bands.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from build_v2_daysplit import load_clips, write_split  # noqa: E402

SP = HERE.parents[1] / "data" / "splits"
OUT = SP / "tier_cve_bands.json"


def main() -> int:
    frozen = json.loads((SP / "tier_cve.json").read_text())
    qhat = float(frozen["label_qhat"])

    # Band edges, from the same source and the same rule the frozen splits used.
    band = {c["video_file"]: (c["_band_lo"], c["_band_hi"]) for c in load_clips()
            if c["_band_lo"] is not None and c["_band_hi"] > c["_band_lo"]}

    out = {b: [dict(r) for r in frozen[b]] for b in ("train", "cal", "val", "test")}
    promoted = 0
    for r in out["train"]:
        e = band.get(r["video_file"])
        if e is None:
            continue
        lo, hi = e
        r["tier"], r["lo"], r["hi"] = "band", lo, hi
        w = max(hi - lo, 1.0)
        r["wlo"], r["whi"] = max(lo - qhat * w, 0.0), hi + qhat * w
        promoted += 1
    for b in ("cal", "val", "test"):
        assert out[b] == frozen[b], f"{b} must be identical to the frozen split"

    meta = {k: v for k, v in frozen.items() if k not in ("train", "cal", "val", "test")}
    meta["strategy"] = (
        "v3 TIER endpoint 'cve' WITH ITS BANDS KEPT: the frozen tier_cve.json with every train clip that "
        "has an F-cap band (F_clip >= 5, fifth mark not after Total Time) re-filed from tier 'cve' to tier "
        "'band', carrying [lo, hi] = its analytic [exact_lo, exact_hi] instead of the exact CVe point and "
        "[wlo, whi] = the same widened by that file's own label q-hat. cal/val/test are copied verbatim, so "
        "this split scores against exactly the clips every landed v3 arm was scored on. Built so the "
        "interval arms can run on ADFG-574: under label_source=adfg_extrap the label on those clips is the "
        "F-cap extrapolation, whose uncertainty is that band. Carries NO Thomas columns; run "
        "build_v2_ci_thomas.py against this file for a *_thomas variant.")
    meta["note"] = (
        "[lo,hi] on band clips is the analytic F-cap band, [wlo,whi] the same widened by label_qhat. Train "
        "with label_source=adfg_extrap: on the CVe counts these clips are exact and the band is meaningless. "
        "Derived from the frozen tier_cve.json, NOT re-derived, because the annotation CSV has moved "
        "since the freeze and re-deriving would change 8 evaluation labels.")
    write_split(OUT, out, meta)

    widths = sorted(r["hi"] - r["lo"] for r in out["train"] if r["tier"] == "band")
    print(f"wrote {OUT}")
    print(f"  train {len(out['train'])} clips: {promoted} band, {len(out['train']) - promoted} exact point")
    print(f"  band width fish: median {widths[len(widths) // 2]:.0f}, min {widths[0]:.0f}, max {widths[-1]:.0f}")
    print(f"  label q-hat {qhat:.3f} (inherited from the frozen split)")
    for b in ("cal", "val", "test"):
        print(f"  {b:4s} {len(out[b])} clips, identical to tier_cve")
    return 0


if __name__ == "__main__":
    sys.exit(main())
