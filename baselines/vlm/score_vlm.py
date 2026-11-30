"""Score a VLM run (run_qwen_vl.py) on the test clips in the shared baseline format.

Reads results/baselines/vlm/<out_name>/clips/<stem>.json for every worklist row with the
test role and writes results/baselines/vlm/<out_name>_raw/{test_predictions_final.csv,
metrics.json} with common.prediction_row / write_predictions / write_metrics (CVe truth,
same columns and metric keys as every other baseline run dir). Missing clips abort unless
--allow-partial.

  PYTHONNOUSERSITE=1 ~/miniconda3/envs/sam3/bin/python baselines/vlm/score_vlm.py --out-name qwen3vl8b
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common as C  # noqa: E402
from run_qwen_vl import load_worklist  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-name", default="qwen3vl8b")
    ap.add_argument("--roles", default="test")
    ap.add_argument("--allow-partial", action="store_true")
    args = ap.parse_args()

    root = C.RESULTS_DIR / "vlm"
    clips_dir = root / args.out_name / "clips"
    rows_wl = load_worklist({r for r in args.roles.split(",") if r}, set())
    recs = C.load_records()
    rows, missing, first = [], [], None
    n_unparsed = n_chunks = 0
    for r in rows_wl:
        p = clips_dir / f"{r['stem']}.json"
        if not p.exists():
            missing.append(r["stem"])
            continue
        j = json.loads(p.read_text())
        first = first or j
        n_unparsed += j["n_unparsed"]
        n_chunks += j["n_chunks"]
        rows.append(C.prediction_row(recs[r["stem"]], j["pred_up"], j["pred_dn"], "cve", n_frames=j["n_native"]))
    if missing and not args.allow_partial:
        raise SystemExit(f"{len(missing)} of {len(rows_wl)} clips missing (first: {missing[:3]}); "
                         f"use --allow-partial to score what exists")
    if not rows:
        raise SystemExit("nothing to score")
    out_dir = root / f"{args.out_name}_raw"
    C.write_predictions(out_dir / "test_predictions_final.csv", rows)
    extra = {"baseline": "video-language model, zero-shot", "model": first["model"],
             "prompt_id": first.get("prompt_id"), "prompt": first["prompt"], "fps": first.get("target_fps", first["fps"]),
             "chunk_s": first["chunk_s"], "max_pixels": first["max_pixels"], "n_clips": len(rows),
             "n_missing": len(missing), "n_chunks": n_chunks, "n_unparsed_chunks": n_unparsed,
             "scale_up": 1.0, "scale_dn": 1.0}
    m = C.write_metrics(out_dir, rows, extra)
    print(f"{len(rows)} clips ({len(missing)} missing), {n_unparsed}/{n_chunks} chunks unparsed")
    for cam, b in m["per_camera"].items():
        print(f"  {cam:<10} n {b['test_n']:>4.0f}  nMNE {b['test_nmne_upstream']:+.2f}  "
              f"nMAE {b['test_nmae_overall']:.2f}  up MAE {b['test_up_mae']:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
