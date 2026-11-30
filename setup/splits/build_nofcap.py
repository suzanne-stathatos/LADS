#!/usr/bin/env python3
"""Label-budget split without F-cap clips: the 574 CVe train clips plus every ADFG train clip that is NOT an F-cap clip.

Question (user, 2026-11-11, for the paper's label-budget table): what does adding only the ADFG clips whose count is
exact (the reviewer never hit the F-cap) buy over CVe-574, against adding all of them (ADFG-11k)?

    data/splits/tier_full_nofcap.json   train = tier_full's train records that are
        has_cve (the 574 CVe clips, whatever their fcap flag: their label is the exact CVe count)       574
        or tier 'empty' / 'point' (no marks, or fewer than F = 5 small marks watched to the end)      6,093
        or tier 'lower_bound' with fcap == 0 (fewer than 5 small marks, reviewer stopped early)       1,390
    Dropped: tier 'band' (F >= 5 small marks, the paper's 2,484 F-cap train clips) and the 27 'lower_bound' clips
    with fcap == 1 (F >= 5 with a clock skew). cal / val / test are the parent's, untouched, so the run is scored
    on the same 597 test clips as every v3 arm. Records are the parent's, in the parent's order (never re-derived:
    the v3 splits are frozen).

    python setup/splits/build_nofcap.py [--parent data/splits/tier_full.json] [--out data/splits/tier_full_nofcap.json]
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path


def keep(r: dict) -> bool:
    if r["has_cve"]:
        return True
    return r["tier"] in ("empty", "point") or (r["tier"] == "lower_bound" and int(r["fcap"]) == 0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parent", type=Path, default=Path("data/splits/tier_full.json"))
    ap.add_argument("--out", type=Path, default=Path("data/splits/tier_full_nofcap.json"))
    args = ap.parse_args()
    raw = args.parent.read_bytes()
    d = json.loads(raw)
    train = [r for r in d["train"] if keep(r)]
    dropped = [r for r in d["train"] if not keep(r)]
    d["train"] = train
    d["strategy"] = d["strategy"] + " | E39: train restricted to the CVe clips plus the non-F-cap ADFG clips"
    d["nofcap8k"] = {"parent": str(args.parent), "parent_sha256": hashlib.sha256(raw).hexdigest(),
                       "n_train": len(train), "n_dropped": len(dropped),
                       "rule": "has_cve or tier in (empty, point) or (tier == lower_bound and fcap == 0)"}
    args.out.write_text(json.dumps(d))
    print(f"wrote {args.out}: train {len(train)} (dropped {len(dropped)})")
    print("  kept   ", dict(collections.Counter((r["tier"], r["fcap"]) for r in train)))
    print("  dropped", dict(collections.Counter((r["tier"], r["fcap"]) for r in dropped)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
