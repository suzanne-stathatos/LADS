#!/usr/bin/env bash
# CSRNet-on-xt (baselines/density_xt/train_csrnet_xt.py), CVe-574 seeds 0-2, sequential on GPU 0.
# A finished seed (metrics.json present) is skipped, so re-running resumes.
#   cd ~/LAD && mkdir -p results/baselines/density_xt_logs && \
#   nohup bash baselines/density_xt/launch_cve574_seeds.sh > results/baselines/density_xt_logs/cve574.log 2>&1 &
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/envs.sh"
set -u
cd "$(dirname "$0")/../.."
export PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0
PY=${LADS_CONDA_ENVS}/sam3/bin/python
TRAINSET=${TRAINSET:-cve574}
EXTRA=${EXTRA:-}                      # e.g. EXTRA="--crops-per-epoch 2400" for adfg11k
for s in ${SEEDS:-0 1 2}; do
  echo "--- [$(date -u +%FT%TZ)] $TRAINSET seed $s"
  $PY baselines/density_xt/train_csrnet_xt.py --trainset "$TRAINSET" --seed "$s" --device cuda:0 $EXTRA 2>&1 | grep --line-buffered -v NVML
done
echo "--- [$(date -u +%FT%TZ)] $TRAINSET all seeds done"
