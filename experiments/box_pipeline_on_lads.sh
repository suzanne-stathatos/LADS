#!/usr/bin/env bash
# YOLOv5 + ByteTrack trained on all CFC26 Kenai (2018) boxes, run on the 597-clip LADS test set.
# The "YOLOv5 + ByteTrack" row of Fig. 4 / Tab. 7 / Tab. 6, the lower block of
# Tab. 5, and the "all" point of Fig. 36 (S-OOD).
#
# Nothing is trained. The three checkpoints come from experiments/cfc26_all_boxes_detector.sh:
#   yolo_train/cfc26_kenai_3ch_yolov5s_2ep_seed{1,2,3}/weights/best.pt
# Output: inference_results/v3_allboxes_box_seed<S>/count_eval/per_clip_vs_cve_csv_direction.csv
# The pipeline is experiments/_box_pipeline_on_lads.sh, which documents every stage.
#
# Usage: experiments/box_pipeline_on_lads.sh [--gpus 1,1,1] [--chunk 8] [--build-jobs 6] [--seeds 1,2,3]
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec "$REPO_ROOT/experiments/_box_pipeline_on_lads.sh" \
    --split data/splits/daysplit_seed42.json \
    --tag v3_allboxes \
    --gpus 1,1,1 --chunk 8 --build-jobs 6 \
    "$@"
