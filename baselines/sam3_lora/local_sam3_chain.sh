#!/usr/bin/env bash
# SAM 3 (CFC22 LoRA, TRACE source checkpoint) dets -> the paper's ByteTrack + crossing rule
# (track_dets.py, CFC26 tracker recipe on the ~3 fps sampled frames), TEST CLIPS ONLY
# (2026-10-28 user decision: no calibration clips, no tuning).
#   TRACE point  high 0.0145 / low 0.0096 (= 0.662 x high): the ByteTrack gates TRACE measured for this
#                checkpoint + "white blob" prompt on CFC22 kenai-channel. Label-free. Dir sam3/clips,
#                scored by score.py as sam3_raw (sam3_cal / tuned need calibration clips: skipped).
#   grid         0.005 .. 0.2 with the same low ratio, tracked on the test clips as a SENSITIVITY sweep
#                only (no tuning; anything chosen on it would be test-set tuning).
# Waits on the count of TEST dets (597). Resumable: rerun the same command.
#   nohup bash baselines/sam3_lora/local_sam3_chain.sh >> results/baselines/sam3_chain.log 2>&1 &
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/envs.sh"
set -uo pipefail
export PYTHONNOUSERSITE=1
LAD=${LADS_REPO}; cd "$LAD"
FISH=${LADS_CONDA_ENVS}/fisheye-conda/bin/python
SAM=${LADS_CONDA_ENVS}/lads_env/bin/python
DETS=${LADS_SCRATCH}/sam3_local
OUT=sam3_bytetrack
GRID=0.005,0.0071,0.0096,0.0145,0.02,0.03,0.05,0.1,0.2
TRACE_HI=0.0145; LOW_RATIO=0.662
ts() { date -u +%FT%TZ; }
n_test_dets() { awk -F'\t' 'NR>1 && $6 ~ /(^|,)test(,|$)/ {print $1}' baselines/countvid/worklists/sam3.tsv \
    | while read -r s; do [ -f "$DETS/sam3_dets/$s.npz" ] && echo x; done | wc -l; }
wait_test_dets() { until [ "$(n_test_dets)" -ge 597 ]; do sleep 600; done; echo "--- [$(ts)] $(n_test_dets)/597 test dets"; }
track() {   # roles extra...
    local roles="$1"; shift
    $FISH baselines/countvid/track_dets.py --name countvid --dets-root "$DETS" --out-name "$OUT" --variant sam3 \
        --roles "$roles" --low-ratio $LOW_RATIO --workers 12 "$@" 2>&1 | grep -v "Warning\|pkg_resources" | tail -2
}
wait_test_dets
echo "--- [$(ts)] test: TRACE point"
track test --thresholds $TRACE_HI --out-tag sam3
$SAM baselines/countvid/score.py --name "$OUT" --set sam3=cve574:sam3 --only --allow-partial 2>&1 | grep -E "^\[sam3|test nMNE|skipped|no calib"
echo "--- [$(ts)] test: sensitivity grid (not tuned)"
track test --thresholds $GRID
echo "=== [$(ts)] sam3 chain complete"
