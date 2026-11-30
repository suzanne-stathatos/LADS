"""Per-variant clip worklists for the CountVid HPC runs (self-contained: the cluster
side needs no annotation CSV or ARIS sidecars).

Variants (= exemplar source):
    cve   exemplars from CVe-574 train clicks      -> scored as the CVe-574 row
    adfg   exemplars from ADFG-574 train marks       -> scored as the ADFG-574 AND ADFG-11k rows
    text  no exemplars, text prompt "white blob"   -> zero-shot reference (test only)

CountVid is training-free, so a training set enters only through (a) the exemplar
source and (b) a per-direction count calibration fitted on a fixed random sample of
that training set's clips under its own labels (score.py). The calibration samples:
    cve574 -> --n-calib clips of tier_cve train, run with the cve exemplars
    adfg574 -> --n-calib clips of tier_cve train, run with the adfg exemplars
    adfg11k -> --n-calib clips of tier_full train, run with the adfg exemplars

Writes baselines/countvid/worklists/<variant>.tsv (stem, camera, frame_rate,
upstream_is_left, n_frames, roles) and calib_samples.json.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common as C  # noqa: E402

OUT = Path(__file__).resolve().parent / "worklists"
CALIB = {"cve574": "cve", "adfg574": "adfg", "adfg11k": "adfg"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-calib", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    recs = C.load_records()
    roles: dict[str, dict[str, set]] = {v: {} for v in ("cve", "adfg", "text")}
    test = C.load_trainset("cve574").buckets["test"]
    for v in roles:
        for s in test:
            roles[v].setdefault(s, set()).add("test")
    samples = {}
    for ts_name, variant in CALIB.items():
        pool = C.load_trainset(ts_name).buckets["train"]
        pick = sorted(random.Random(f"{args.seed}-{ts_name}").sample(pool, min(args.n_calib, len(pool))))
        samples[ts_name] = pick
        for s in pick:
            roles[variant].setdefault(s, set()).add(f"calib_{ts_name}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "calib_samples.json").write_text(json.dumps(samples, indent=1))
    for v, m in roles.items():
        with (OUT / f"{v}.tsv").open("w") as fh:
            fh.write("stem\tcamera\tframe_rate\tupstream_is_left\tn_frames\troles\n")
            for s in sorted(m):
                r = recs[s]
                fh.write(f"{s}\t{r['camera']}\t{float(r['frame_rate']):.4f}\t"
                         f"{int(C.upstream_is_left(r))}\t{r.get('adfg_total_frames') or ''}\t"
                         f"{','.join(sorted(m[s]))}\n")
        print(f"{v}: {len(m)} clips")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
