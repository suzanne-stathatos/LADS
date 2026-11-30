#!/usr/bin/env bash
# CountGD detection pass (run_countvid.py --dets-only) on the two local A6000s, over the weekend.
# Order = what unblocks a result first: cve calib+test (the CVe-574 CountGD+ByteTrack arm needs
# both: calib for tune_threshold.py, test for the number), then adfg calib+test, then text test.
# Each variant runs as $PER_GPU shards per GPU (CountGD alone fits several times in 48 GB);
# shards are resumable (a clip with a dets file is skipped), so re-running this script resumes.
# Dets land on the SSD: $LADS_SCRATCH/countvid_local/<variant>_dets/<stem>.npz
# (track_dets.py --dets-root $LADS_SCRATCH/countvid_local).
#
#   nohup bash baselines/countvid/local_run_dets.sh > results/baselines/countvid_local_dets.log 2>&1 &
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/envs.sh"
set -uo pipefail
export PYTHONNOUSERSITE=1   # ~/.local has a broken CUDA-11 torch for python3.10 that would shadow the env's
SSD=${LADS_SCRATCH}
ENVP=$HOME/miniconda3/envs/countvid
CV=$SSD/code/CountVid
LAD=${LADS_REPO}
OUT=$SSD/countvid_local
PER_GPU=${PER_GPU:-2}
GPUS=(0 1)
N=$(( PER_GPU * ${#GPUS[@]} ))
export TMPDIR=$SSD/tmp; mkdir -p "$TMPDIR" "$OUT"
LOGS=$LAD/results/baselines/countvid_local_logs; mkdir -p "$LOGS"
ts() { date -u +%FT%TZ; }

run_variant() {   # variant roles
    local v="$1" roles="$2"
    echo "--- [$(ts)] $v ($roles): $N shards"
    local pids=()
    for ((t=0; t<N; t++)); do
        local g=${GPUS[$(( t % ${#GPUS[@]} ))]}
        ( cd "$CV" && CUDA_VISIBLE_DEVICES=$g "$ENVP/bin/python" "$LAD/baselines/countvid/run_countvid.py" \
            --variant "$v" --worklist "$LAD/baselines/countvid/worklists/$v.tsv" \
            --exemplar-root "$LAD/baselines/countvid/exemplars" \
            --mp4-root "$SSD/Data/mp4" --out-root "$OUT" --countvid-root "$CV" \
            --task-id "$t" --n-tasks "$N" --roles "$roles" \
            --dets-only --thresholds 0.5 \
            > "$LOGS/${v}_${roles//,/+}_shard${t}.log" 2>&1 ) &
        pids+=($!)
    done
    wait "${pids[@]}"
    echo "--- [$(ts)] $v ($roles) done: $(ls "$OUT/${v}_dets" 2>/dev/null | wc -l) dets files"
}

run_variant cve  calib_cve574
run_variant cve  test
run_variant adfg  calib_adfg574,calib_adfg11k
run_variant adfg  test
run_variant text test
echo "=== [$(ts)] all variants done"
