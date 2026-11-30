#!/usr/bin/env bash
# Box budgets: detect-then-track with fewer boxes per track. Main text "Label value (boxes)" and
# Supp. "Cross-season transfer in detail" (Fig. 36, top row: same season, S-ID).
#
# Trains a YOLOv5s detector on CFC26 Kenai (2018) boxes subsampled to each budget, three seeds, and
# scores YOLOv5 + ByteTrack on the 247-clip CFC26 Kenai test set.
#
#   boxes per track   --arm         which boxes
#   1                 crossing1     the box on the crossing frame
#   5                 around5       five consecutive boxes around the crossing
#   10 / 20 / 50 / 100   uniform10 / uniform20 / uniform50 / uniform100   uniform over the track
#   all               the full-box detector, experiments/cfc26_all_boxes_detector.sh
#
# The same detectors are scored on the LADS test set (S-OOD, bottom row of the figure) by
# experiments/box_budget_on_lads.sh. Stages, flags and outputs are documented in
# experiments/_box_budget_core.sh.
#
# Usage: experiments/box_budget.sh [--arm uniform20[,uniform50,...]] [--seeds 1,2,3] [--gpus 0,1] [--dry-run]
exec "$(dirname "${BASH_SOURCE[0]}")/_box_budget_core.sh" \
    --arm crossing1,around5,uniform10,uniform20,uniform50,uniform100 --stage cfc26only "$@"
