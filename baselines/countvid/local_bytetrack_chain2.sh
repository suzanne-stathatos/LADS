#!/usr/bin/env bash
# Chain v2 (follows local_run_dets2.sh's stage order): cve test -> text -> k1 -> k5 -> adfg calib -> adfg test.
# Each stage: track the new dets with the paper's ByteTrack stack, then tune / score. Resumable.
#   nohup bash baselines/countvid/local_bytetrack_chain2.sh >> results/baselines/countvid_bytetrack_chain.log 2>&1 &
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/envs.sh"
set -uo pipefail
export PYTHONNOUSERSITE=1
LAD=${LADS_REPO}; cd "$LAD"
RUNLOG=$LAD/results/baselines/countvid_local_dets.log
SSD=${LADS_SCRATCH}
FISH=${LADS_CONDA_ENVS}/fisheye-conda/bin/python
SAM=${LADS_CONDA_ENVS}/lads_env/bin/python
GRID=0.5,0.7,0.9,0.95,0.96,0.97,0.98,0.99,0.995,0.998,0.999
ts() { date -u +%FT%TZ; }
wait_marker() { until grep -q "$1" "$RUNLOG" 2>/dev/null; do sleep 600; done; echo "--- [$(ts)] marker: $1"; }
track() {   # dets_root out_name variant roles [extra]
    local dr="$1" on="$2" v="$3" roles="$4"; shift 4
    $FISH baselines/countvid/track_dets.py --name countvid --dets-root "$dr" --out-name "$on" --variant "$v" \
        --roles "$roles" --workers 12 "$@" 2>&1 | grep -v "Warning\|pkg_resources" | tail -2
}
tune()  { $SAM baselines/countvid/tune_threshold.py --name "$1" 2>&1 | grep -E "^== |choice|global|needed"; }
score() { $SAM baselines/countvid/score.py --name "$1" --allow-partial 2>&1 | grep -E "^\[|test nMNE|skipped|no calib"; }
D=$SSD/countvid_local; B=countvid_bytetrack
wait_marker "cve (test) done";                      track $D $B cve test --thresholds $GRID; tune $B; score $B
wait_marker "text (test) done";                     track $D $B text test --thresholds 0.23 --out-tag text; score $B
wait_marker "cve-k1 (calib_cve574) done";           track $SSD/countvid_local_k1 ${B}_k1 cve calib_cve574 --thresholds $GRID; tune ${B}_k1
wait_marker "cve-k5 (calib_cve574) done";           track $SSD/countvid_local_k5 ${B}_k5 cve calib_cve574 --thresholds $GRID; tune ${B}_k5
wait_marker "adfg (calib_adfg574,calib_adfg11k) done"; track $D $B adfg calib_adfg574,calib_adfg11k --thresholds $GRID; tune $B
wait_marker "adfg (test) done";                      track $D $B adfg test --thresholds $GRID; tune $B; score $B
echo "=== [$(ts)] chain v2 complete"
