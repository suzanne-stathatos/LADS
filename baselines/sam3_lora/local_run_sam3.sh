#!/usr/bin/env bash
# SAM 3 + CFC22 LoRA (TRACE source checkpoint) as a per-frame detector over the CVe-574 calibration
# + test clips (worklists/sam3.tsv): N shards (PER_GPU per GPU), calibration clips first so tuning can
# start early, then the test clips. Prompt "white blob" (TRACE's validated prompt for this LoRA) and
# floor 0.005, below TRACE's ByteTrack gates 0.0145 / 0.0096. Resumable (existing npz are skipped).
#   nohup bash baselines/sam3_lora/local_run_sam3.sh >> results/baselines/sam3_local_dets.log 2>&1 &
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/envs.sh"
set -uo pipefail
export PYTHONNOUSERSITE=1
SSD=${LADS_SCRATCH}
mountpoint -q "$SSD" || { echo "!! $SSD is not mounted; refusing to start" >&2; exit 3; }
PY=${LADS_CONDA_ENVS}/sam3/bin/python
LAD=${LADS_REPO}; CFC=${LADS_HOME}/cfc_denoiser
LOGS=$LAD/results/baselines/sam3_local_logs; mkdir -p "$LOGS"
PER_GPU=${PER_GPU:-2}; GPUS=(0 1); N=$(( PER_GPU * ${#GPUS[@]} ))
ts() { date -u +%FT%TZ; }
run_stage() {   # roles tag
    local roles="$1" tag="$2" pids=()
    echo "--- [$(ts)] sam3 $tag ($roles): $N shards"
    for ((t=0; t<N; t++)); do
        local g=${GPUS[$(( t % ${#GPUS[@]} ))]}
        ( cd "$CFC" && CUDA_VISIBLE_DEVICES=$g "$PY" "$LAD/baselines/sam3_lora/detect_sam3.py" \
            --roles "$roles" --task-id "$t" --n-tasks "$N" \
            --floor 0.005 --text-prompt "white blob" --out-root "$SSD/sam3_local" \
            > "$LOGS/${tag}_shard$t.log" 2>&1 ) &
        pids+=($!)
    done
    wait "${pids[@]}"
    echo "--- [$(ts)] sam3 $tag done: $(ls "$SSD/sam3_local/sam3_dets" 2>/dev/null | wc -l) dets files"
}
# 2026-10-28 (user decision): no calibration clips -- the TRACE gates are used as-is, so only the test clips run.
# STAGES="calib_cve574:calib test:test" restores the calibration pass.
for st in ${STAGES:-test:test}; do run_stage "${st%%:*}" "${st##*:}"; done
echo "done, sam3 detection complete [$(ts)]"
