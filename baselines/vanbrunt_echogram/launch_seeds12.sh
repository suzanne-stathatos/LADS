#!/usr/bin/env bash
# Seeds 1 and 2 of the three two-channel echogram arms, same recipe as launch_seed0.sh
# (seed 0 ran 2026-10-08/09). 574 arms on cuda:0, adfg11k on cuda:1.
# Launched 2026-11-18: setsid nohup bash baselines/vanbrunt_echogram/launch_seeds12.sh &
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/envs.sh"
set -u
PY=${LADS_CONDA_ENVS}/lads_env/bin/python
cd ${LADS_REPO}
OUT=results/baselines/vanbrunt_echogram/logs; mkdir -p "$OUT"
T=baselines/vanbrunt_echogram/train_echogram_counter.py
( for s in 1 2; do
    $PY $T --trainset cve574 --seed $s --device cuda:0 --workers 8 > "$OUT/cve574_seed$s.log" 2>&1
    $PY $T --trainset adfg574 --seed $s --device cuda:0 --workers 8 > "$OUT/adfg574_seed$s.log" 2>&1
  done
  echo "$(date -u +%FT%TZ) 574 arms finished" ) &
( for s in 1 2; do
    $PY $T --trainset adfg11k --seed $s --device cuda:1 --workers 10 --epochs 40 --patience 5 > "$OUT/adfg11k_seed$s.log" 2>&1
  done
  echo "$(date -u +%FT%TZ) adfg11k finished" ) &
wait
echo "$(date -u +%FT%TZ) ALL DONE"
