"""Score CountVid per training set on v3 test-597 (CVe truth), raw and calibrated.

    cve574  <- variant cve (CVe-574 click exemplars)
    adfg574  <- variant adfg (ADFG-574 mark exemplars)
    adfg11k  <- variant adfg (same exemplars; differs only in the calibration sample)
    text    <- variant text ("white blob" prompt, no exemplars): zero-shot reference, raw only

Calibration: CountVid is training-free, so the training set's labels are used the one
way a count needs no gradient: a per-direction ratio estimator
s_d = sum(label_d) / sum(pred_d) over the training-set sample in
worklists/calib_samples.json, under that set's labels (CVe clicks / ADFG extrapolated
counts), applied to test predictions. A direction with no predicted crossings keeps s = 1.

Tuned (tune_threshold.py -> tuning.json): <trainset>_tuned uses the set's single
threshold, <trainset>_tunedcam its per-camera thresholds; test predictions come from
<variant>_t<thr>/clips. A test clip that FLOODS at its threshold has no count and is
scored as 0 (n_flooded_test says how many); a camera with no operating point is
scored as 0 throughout and listed.

Writes results/baselines/countvid/<trainset>_{raw,cal,tuned,tunedcam}/{test_predictions_final.csv,
metrics.json} (same columns / keys as the counter runs) and prints a summary table.
Refuses to score an incomplete test set unless --allow-partial (then says so in metrics).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common as C  # noqa: E402

HERE = Path(__file__).resolve().parent
SETS = {"cve574": "cve", "adfg574": "adfg", "adfg11k": "adfg"}


def load_clips(root: Path, variant: str) -> dict[str, dict]:
    d = root / variant / "clips"
    return {p.stem: json.loads(p.read_text()) for p in d.glob("*.json")} if d.is_dir() else {}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="countvid", help="results/baselines/<name> (countvid_pilot for the pilot)")
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--set", action="append", default=[], metavar="TAG=TRAINSET:VARIANT",
                    help="extra set to score, e.g. sam3=cve574:sam3")
    ap.add_argument("--only", action="store_true", help="score only the --set entries")
    args = ap.parse_args()
    root = C.RESULTS_DIR / args.name
    sets = {} if args.only else {t: (t, v) for t, v in SETS.items()}
    for spec in args.set:
        tag, rest = spec.split("=", 1)
        tsn, var = rest.split(":", 1)
        sets[tag] = (tsn, var)
    recs = C.load_records()
    test = C.load_trainset("cve574").buckets["test"]
    samples = json.loads((HERE / "worklists" / "calib_samples.json").read_text())
    clips = {v: load_clips(root, v) for v in sorted({v for _, v in sets.values()} | ({"text"} if not args.only else set()))}
    summary = []

    def emit(tag: str, variant: str, scale: tuple[float, float], extra: dict):
        have = [s for s in test if s in clips[variant]]
        if len(have) < len(test) and not args.allow_partial:
            print(f"[{tag}] {len(have)}/{len(test)} test clips; skipped (--allow-partial to score)")
            return
        rows = []
        for s in have:
            c = clips[variant][s]
            rows.append(C.prediction_row(recs[s], c["pred_up"] * scale[0], c["pred_dn"] * scale[1],
                                         "cve", n_frames=c["n_native"]))
        out = root / tag
        C.write_predictions(out / "test_predictions_final.csv", rows)
        m = C.write_metrics(out, rows, {"baseline": "CountVid", "variant": variant,
                                        "scale_up": scale[0], "scale_dn": scale[1],
                                        "n_test_scored": len(rows), "n_test_expected": len(test),
                                        "partial": len(rows) < len(test), **extra})
        summary.append((tag, m))

    for tag, (ts_name, variant) in sets.items():
        ts = C.load_trainset(ts_name)
        emit(f"{tag}_raw", variant, (1.0, 1.0), {"trainset": ts_name})
        cal = [s for s in samples[ts_name] if s in clips[variant]]
        if not cal:
            print(f"[{tag}_cal] no calibration clips yet")
            continue
        lu = sum(C.true_counts(recs[s], ts.label_source)[0] for s in cal)
        ld = sum(C.true_counts(recs[s], ts.label_source)[1] for s in cal)
        pu = sum(clips[variant][s]["pred_up"] for s in cal)
        pd_ = sum(clips[variant][s]["pred_dn"] for s in cal)
        scale = (lu / pu if pu > 0 else 1.0, ld / pd_ if pd_ > 0 else 1.0)
        emit(f"{tag}_cal", variant, scale,
             {"trainset": ts_name, "label_source": ts.label_source, "n_calib": len(cal),
              "n_calib_expected": len(samples[ts_name]), "calib_label_up": lu,
              "calib_label_dn": ld, "calib_pred_up": pu, "calib_pred_dn": pd_})
    if "text" in clips:
        emit("text_raw", "text", (1.0, 1.0), {"trainset": None, "input_text": "white blob"})

    tuning_p = root / "tuning.json"
    if tuning_p.exists():
        tuning = json.loads(tuning_p.read_text())
        for ts_name, t in tuning.items():
            if args.only and ts_name not in sets:
                continue
            variant = t["variant"]
            for mode in ("global", "per_camera"):
                if mode == "global":
                    thr_of = {c: t["global"]["chosen"] for c in {recs[s]["camera"] for s in test}}
                else:
                    thr_of = {c: v["chosen"] for c, v in t["per_camera"].items()}
                tag = f"{ts_name}_tuned" + ("cam" if mode == "per_camera" else "")
                rows, missing, flooded, no_op = [], [], [], set()
                for s in test:
                    cam = recs[s]["camera"]
                    thr = thr_of.get(cam)
                    if thr is None:
                        no_op.add(cam)
                        rows.append(C.prediction_row(recs[s], 0.0, 0.0, "cve"))
                        continue
                    f = root / f"{variant}_t{C.thr_tag(thr)}" / "clips" / f"{s}.json"
                    if not f.exists():
                        missing.append(s)
                        continue
                    c = json.loads(f.read_text())
                    if c["status"] != "ok":
                        flooded.append(s)
                    rows.append(C.prediction_row(recs[s], c["pred_up"] or 0.0, c["pred_dn"] or 0.0,
                                                 "cve", n_frames=c["n_native"]))
                if missing and not args.allow_partial:
                    print(f"[{tag}] {len(missing)} test clips missing at the tuned thresholds; skipped")
                    continue
                m = C.write_metrics(root / tag, rows, {
                    "baseline": "CountVid", "variant": variant, "trainset": ts_name,
                    "tuning": mode, "thresholds": thr_of, "n_flooded_test": len(flooded),
                    "cameras_without_operating_point": sorted(no_op),
                    "n_test_missing": len(missing), "scale_up": 1.0, "scale_dn": 1.0})
                C.write_predictions(root / tag / "test_predictions_final.csv", rows)
                summary.append((tag, m))

    if summary:
        print(f"\n{'run':<14}{'nMNE':>9}{'nMANE':>9}{'nMAE':>8}{'MAE':>8}  scale(up,dn)")
        for tag, m in summary:
            print(f"{tag:<14}{m['test_nmne_cfc26']:>+9.3f}{m['test_nmane_cfc26']:>+9.3f}"
                  f"{m['test_nmae_overall']:>8.3f}{m['test_total_mae']:>8.2f}  "
                  f"({m['scale_up']:.2f}, {m['scale_dn']:.2f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
