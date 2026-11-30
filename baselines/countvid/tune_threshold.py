"""Pick CountVid's CountGD detection threshold per training set on its calibration sample.

For each training set (cve574 -> cve exemplars; adfg574, adfg11k -> adfg exemplars) and
each threshold in the grid run by run_countvid.py --thresholds, score the set's
calibration clips (worklists/calib_samples.json) against THAT SET's labels (CVe
clicks / ADFG extrapolated counts):

    feasible  every calibration clip produced a count (none "flooded")
    choose    the feasible threshold with the lowest nMAE (ties -> the higher threshold)

--per-camera applies the same rule per camera (a camera whose clips flood at every
grid value has no operating point, reported as such). The selection metric is nMAE,
the well-conditioned total-error metric; CFC26 nMNE / nMANE are reported alongside.

Writes results/baselines/<name>/tuning.json and prints the table plus the test runs
still needed (variant, threshold).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common as C  # noqa: E402

HERE = Path(__file__).resolve().parent
SETS = {"cve574": "cve", "adfg574": "adfg", "adfg11k": "adfg"}


def grid(root: Path, variant: str) -> list[float]:
    return sorted(float(m.group(1)) for d in root.glob(f"{variant}_t*")
                  if (m := re.fullmatch(rf"{variant}_t([0-9.]+)", d.name)))


def load(root: Path, variant: str, thr: float, stems: list[str]) -> dict[str, dict]:
    d = root / f"{variant}_t{C.thr_tag(thr)}" / "clips"
    return {s: json.loads((d / f"{s}.json").read_text()) for s in stems if (d / f"{s}.json").exists()}


def evaluate(recs, stems, label_source, res) -> dict:
    rows = [C.prediction_row(recs[s], res[s]["pred_up"], res[s]["pred_dn"], label_source,
                             n_frames=res[s]["n_native"]) for s in stems]
    m = C.score(rows, prefix="")
    return {k: m[k] for k in ("n", "nmae_overall", "nmne_cfc26", "nmane_cfc26", "total_mae")}


def select(recs, stems, label_source, root, variant, thrs, allow_missing: bool = False) -> dict:
    table, best = [], None
    for t in thrs:
        res = load(root, variant, t, stems)
        missing = [s for s in stems if s not in res]
        flooded = [s for s in res if res[s]["status"] != "ok"]
        row = {"thr": t, "n_have": len(res), "n_missing": len(missing), "n_flooded": len(flooded)}
        if (allow_missing or not missing) and not flooded and res:
            # allow_missing: tune on the calibration clips that have detections (ADFG-11k: 65 of
            # its 150 clips have no mp4 on the cluster); n_missing is kept in the table
            row.update(evaluate(recs, [s for s in stems if s in res], label_source, res))
            key = (row["nmae_overall"], -t)
            if best is None or key < best[0]:
                best = (key, t)
        table.append(row)
    return {"table": table, "chosen": None if best is None else best[1]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="countvid")
    ap.add_argument("--set", action="append", default=[], metavar="TAG=TRAINSET:VARIANT",
                    help="extra set to tune, e.g. sam3=cve574:sam3 (CVe-574 calib clips + labels, dirs sam3_t*)")
    ap.add_argument("--only", action="store_true", help="tune only the --set entries (results merge into tuning.json)")
    ap.add_argument("--allow-missing", action="store_true",
                    help="score each threshold on the calibration clips that have detections instead of "
                         "requiring all of them (recorded as allow_missing / n_missing in tuning.json)")
    args = ap.parse_args()
    root = C.RESULTS_DIR / args.name
    sets = {} if args.only else {t: (t, v) for t, v in SETS.items()}
    for spec in args.set:
        tag, rest = spec.split("=", 1)
        tsn, var = rest.split(":", 1)
        sets[tag] = (tsn, var)
    recs = C.load_records()
    samples = json.loads((HERE / "worklists" / "calib_samples.json").read_text())
    out, needed = {}, set()
    for tag, (ts_name, variant) in sets.items():
        ts = C.load_trainset(ts_name)
        stems = samples[ts_name]
        thrs = grid(root, variant)
        g = select(recs, stems, ts.label_source, root, variant, thrs, args.allow_missing)
        cams = {}
        for cam in sorted({recs[s]["camera"] for s in stems}):
            cs = [s for s in stems if recs[s]["camera"] == cam]
            cams[cam] = select(recs, cs, ts.label_source, root, variant, thrs, args.allow_missing)
        out[tag] = {"variant": variant, "trainset": ts_name, "label_source": ts.label_source, "grid": thrs,
                    "allow_missing": args.allow_missing, "global": g, "per_camera": cams}
        print(f"\n== {tag} ({variant} dets, {ts.label_source} labels, {len(stems)} calib clips)")
        print(f"{'thr':>6}{'have':>6}{'flood':>7}{'nMAE':>8}{'nMNE':>9}{'nMANE':>9}")
        for r in g["table"]:
            ok = "nmae_overall" in r
            print(f"{r['thr']:>6.2f}{r['n_have']:>6}{r['n_flooded']:>7}"
                  + (f"{r['nmae_overall']:>8.3f}{r['nmne_cfc26']:>+9.3f}{r['nmane_cfc26']:>+9.3f}" if ok else "       -"))
        print(f"global choice: {g['chosen']}")
        for cam, c in cams.items():
            fl = [r["thr"] for r in c["table"] if r["n_flooded"]]
            print(f"  {cam:<10} choice {c['chosen']}   flooded at {fl if fl else 'none'}")
            if c["chosen"] is not None:
                needed.add((variant, c["chosen"]))
        if g["chosen"] is not None:
            needed.add((variant, g["chosen"]))
    tp = root / "tuning.json"
    merged = json.loads(tp.read_text()) if tp.exists() else {}
    merged.update(out)
    tp.write_text(json.dumps(merged, indent=1))
    print("\ntest runs needed (variant, threshold):", sorted(needed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
