#!/usr/bin/env bash
# Takes over from local_run_dets.sh (2026-10-11, user decision): its parent was stopped so it would
# not start adfg after the cve test; this script waits for those cve-test shards to finish, prints
# the done-marker the chain expects, then runs the two CountVid rescues BEFORE adfg:
#   text        zero-shot "white blob" prompt (test clips)
#   cve-k1/k5   exemplar-count sweep on the cve calibration clips (exemplars_k1 / exemplars_k5,
#               dets to countvid_local_k1 / _k5 so the k=3 sets are untouched)
# then adfg calib + test. Same sharding / resumability / dets layout as local_run_dets.sh.
#   nohup bash baselines/countvid/local_run_dets2.sh >> results/baselines/countvid_local_dets.log 2>&1 &
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/envs.sh"
set -uo pipefail
export PYTHONNOUSERSITE=1
SSD=${LADS_SCRATCH}
# 2026-10-22 guard: with the drive off the bus $SSD is an empty nofail mountpoint, every shard dies at `cd`, and this
# script prints every stage's "done" marker with 0 dets files (it did, 2026-10-18T20:19Z) -- which the ByteTrack
# chain then takes as real. Refuse to run at all in that state.
mountpoint -q "$SSD" || { echo "!! $SSD is not mounted; refusing to start (2026-10-22 guard)" >&2; exit 3; }
ENVP=$HOME/miniconda3/envs/countvid
CV=$SSD/code/CountVid
LAD=${LADS_REPO}
OUT=$SSD/countvid_local
EX=$LAD/baselines/countvid/exemplars
PER_GPU=${PER_GPU:-2}
GPUS=(0 1)
N=$(( PER_GPU * ${#GPUS[@]} ))
export TMPDIR=$SSD/tmp; mkdir -p "$TMPDIR" "$OUT"
LOGS=$LAD/results/baselines/countvid_local_logs; mkdir -p "$LOGS"
ts() { date -u +%FT%TZ; }

run_variant() {   # variant roles [exemplar_root] [out_root] [tag]
    local v="$1" roles="$2" exroot="${3:-$EX}" out="${4:-$OUT}" tag="${5:-$1 ($2)}"
    local slug; slug=$(echo "$tag" | tr -c 'A-Za-z0-9_' '_' | sed 's/_*$//')
    echo "--- [$(ts)] $tag: $N shards"
    local pids=()
    for ((t=0; t<N; t++)); do
        local g=${GPUS[$(( t % ${#GPUS[@]} ))]}
        ( cd "$CV" && CUDA_VISIBLE_DEVICES=$g "$ENVP/bin/python" "$LAD/baselines/countvid/run_countvid.py" \
            --variant "$v" --worklist "$LAD/baselines/countvid/worklists/$v.tsv" \
            --exemplar-root "$exroot" \
            --mp4-root "$SSD/Data/mp4" --out-root "$out" --countvid-root "$CV" \
            --task-id "$t" --n-tasks "$N" --roles "$roles" \
            --dets-only --thresholds 0.5 \
            > "$LOGS/${slug}_shard${t}.log" 2>&1 ) &
        pids+=($!)
    done
    wait "${pids[@]}"
    echo "--- [$(ts)] $tag done: $(ls "$out/${v}_dets" 2>/dev/null | wc -l) dets files"
}

# the cve-test shards of the first runner are still going: let them finish, then print their marker
while pgrep -f "run_countvid.py --variant cve" >/dev/null; do sleep 120; done
echo "--- [$(ts)] cve (test) done: $(ls "$OUT/cve_dets" | wc -l) dets files"
run_variant text test
for k in 1 5; do
    until [ -f "$LAD/baselines/countvid/exemplars_k$k/cve/overview.png" ]; do sleep 60; done
    run_variant cve calib_cve574 "$LAD/baselines/countvid/exemplars_k$k" "$SSD/countvid_local_k$k" "cve-k$k (calib_cve574)"
done
run_variant adfg calib_adfg574,calib_adfg11k
run_variant adfg test
echo "=== [$(ts)] all variants done"
