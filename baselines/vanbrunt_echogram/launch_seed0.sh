#!/usr/bin/env bash
# Trains the three seed-0 echogram arms as make_echograms.py (log: $1, two sequential stages:
# cve574 all buckets, then adfg11k train) finishes each stage:
#   stage 1 done -> cve574 then adfg574 on cuda:0 (same 574 clips, CVe vs ADFG labels)
#   stage 2 done -> adfg11k on cuda:1 (40 epochs, patience 5: ~250k windows / epoch)
# Launched 2026-10-08: nohup bash baselines/vanbrunt_echogram/launch_seed0.sh <build log> &
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/envs.sh"
set -u
LOG=${1:-/tmp/claude-1000/echograms_build.log}
PY=${LADS_CONDA_ENVS}/lads_env/bin/python
cd ${LADS_REPO}
OUT=results/baselines/vanbrunt_echogram/logs; mkdir -p "$OUT"
T=baselines/vanbrunt_echogram/train_echogram_counter.py
wait_done() { until [ "$(grep -c '^done,' "$LOG" 2>/dev/null)" -ge "$1" ]; do sleep 120; done; }
( wait_done 1
  echo "$(date -u +%FT%TZ) stage 1 done -> cve574, adfg574 on cuda:0"
  $PY $T --trainset cve574 --seed 0 --device cuda:0 --workers 8 > "$OUT/cve574_seed0.log" 2>&1
  $PY $T --trainset adfg574 --seed 0 --device cuda:0 --workers 8 > "$OUT/adfg574_seed0.log" 2>&1
  echo "$(date -u +%FT%TZ) 574 arms finished" ) &
( wait_done 2
  echo "$(date -u +%FT%TZ) stage 2 done -> adfg11k on cuda:1"
  $PY $T --trainset adfg11k --seed 0 --device cuda:1 --workers 10 --epochs 40 --patience 5 > "$OUT/adfg11k_seed0.log" 2>&1
  echo "$(date -u +%FT%TZ) adfg11k finished" ) &
wait
