"""Re-label a box pipeline's per-clip up/down counts with the annotation CSV's upstream direction.

baselines/box_pipeline/infer.py labels every crossing from the clip's ARIS sidecar `upstream_direction`
(fisheye/format.py: Dir = "Up" if upstream_direction == crossing side else "Down"). On many
RightNear/RightFar 2021 clips that field says "right", while the annotation CSV -- the convention
the CVe ground truth and every counter use -- says "left" (RightNear 4,037 left vs 7 right). On
those clips every crossing is mislabelled, so predicted up and down are swapped exactly.

This writes <name>_csv_direction.csv next to each per-clip CSV with pred_up/pred_dn swapped
wherever the direction inference used disagrees with the CSV. The original file is not touched.

    python scripts/fix_box_counts_upstream_direction.py inference_results/*/count_eval/per_clip_vs_cve.csv
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl; _sys.path.append(str(_pl.Path(__file__).resolve().parents[1]))
from paths import LADS_DATA, LADS_WORK

import argparse
import json
from pathlib import Path

import pandas as pd

ARIS_JSON_ROOTS = [Path(f"{LADS_WORK}/lad_test_stage/aris_jsons"),
                   Path(f"{LADS_DATA}/aris_jsons")]
ANNOTATIONS_CSV = Path(f"{LADS_DATA}/annotations/Kenai_2021_Full_Season.csv")
# baselines/box_pipeline/infer.py's fallback when the sidecar has no usable upstream_direction
UPSTREAM_DIRECTION_FALLBACK = {"Channel": "right", "LeftFar": "right", "LeftNear": "right",
                               "RightFar": "left", "RightNear": "left"}


def direction_used_by_inference(camera: str, stem: str) -> str:
    for root in ARIS_JSON_ROOTS:
        hits = sorted(root.glob(f"*{stem}*"))
        if hits:
            d = json.loads(hits[0].read_text()).get("upstream_direction")
            return d if d in ("left", "right") else UPSTREAM_DIRECTION_FALLBACK[camera]
    raise FileNotFoundError(f"no aris_json for {camera}/{stem}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("per_clip_csvs", nargs="+", type=Path)
    args = ap.parse_args()

    annotations = pd.read_csv(ANNOTATIONS_CSV, usecols=["video_file", "upstream_direction"],
                              low_memory=False).dropna(subset=["video_file"])
    csv_direction = dict(zip(annotations["video_file"].str[:-5], annotations["upstream_direction"]))

    for path in args.per_clip_csvs:
        clips = pd.read_csv(path)
        used = [direction_used_by_inference(c, s) for c, s in zip(clips["camera"], clips["stem"])]
        truth = clips["stem"].map(csv_direction)
        swap = (pd.Series(used, index=clips.index) != truth).to_numpy()
        fixed = clips.copy()
        fixed.loc[swap, ["pred_up", "pred_dn"]] = clips.loc[swap, ["pred_dn", "pred_up"]].to_numpy()
        out = path.with_name(path.stem + "_csv_direction.csv")
        fixed.to_csv(out, index=False)
        by_camera = clips.loc[swap, "camera"].value_counts().to_dict()
        print(f"{path}: swapped up/down on {int(swap.sum())} of {len(clips)} clips {by_camera} -> {out.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
