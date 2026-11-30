#!/usr/bin/env bash
# Follows local_run_dets.sh: as each detection stage finishes (its "done" marker in the runner
# log), tracks the new dets with the paper's ByteTrack stack and tunes / scores, so the
# CountGD+ByteTrack numbers accumulate unattended. Everything is resumable: re-running this
# script redoes only what is missing.
#   nohup bash baselines/countvid/local_bytetrack_chain.sh > results/baselines/countvid_bytetrack_chain.log 2>&1 &
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/envs.sh"
set -uo pipefail
export PYTHONNOUSERSITE=1
LAD=${LADS_REPO}; cd "$LAD"
RUNLOG=$LAD/results/baselines/countvid_local_dets.log
DETS=${LADS_SCRATCH}/countvid_local
FISH=${LADS_CONDA_ENVS}/fisheye-conda/bin/python
SAM=${LADS_CONDA_ENVS}/lads_env/bin/python
GRID=0.5,0.7,0.9,0.95,0.96,0.97,0.98,0.99,0.995,0.998,0.999
ts() { date -u +%FT%TZ; }
wait_marker() { until grep -q "$1" "$RUNLOG" 2>/dev/null; do sleep 600; done; echo "--- [$(ts)] marker: $1"; }
track() {   # variant roles [extra args]
    local v="$1" roles="$2"; shift 2
    $FISH baselines/countvid/track_dets.py --name countvid --dets-root "$DETS" --variant "$v" \
        --roles "$roles" --workers 12 "$@" 2>&1 | grep -v "Warning\|pkg_resources" | tail -3
}
tune()  { $SAM baselines/countvid/tune_threshold.py --name countvid_bytetrack 2>&1 | grep -E "^== |choice|global|needed"; }
score() { $SAM baselines/countvid/score.py --name countvid_bytetrack --allow-partial 2>&1 | grep -E "^\[|test nMNE|skipped|no calib"; }

wait_marker "cve (calib_cve574) done";                 track cve calib_cve574 --thresholds $GRID; tune
wait_marker "cve (test) done";                         track cve test --thresholds $GRID; tune; score
wait_marker "adfg (calib_adfg574,calib_adfg11k) done";    track adfg calib_adfg574,calib_adfg11k --thresholds $GRID; tune
wait_marker "adfg (test) done";                         track adfg test --thresholds $GRID; tune; score
wait_marker "text (test) done";                        track text test --thresholds 0.23 --out-tag text; score
echo "=== [$(ts)] chain complete"
