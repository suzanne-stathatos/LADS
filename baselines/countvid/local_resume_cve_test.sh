#!/usr/bin/env bash
# Resume the CountGD cve TEST detection stage after the 2026-10-13 disk failure ($LADS_SCRATCH dropped;
# shard 0 died with 74 of its 150 clips undone, shards 1-3 had finished). run_countvid.py shards the worklist
# BEFORE skipping finished clips, so a plain relaunch would put all 74 clips on one shard (~15 h); this runs
# them from a reduced worklist (the 74 missing stems, same columns) over 4 shards, 2 per GPU, with the same
# arguments as local_run_dets2.sh's run_variant. Once the shards are up it starts local_run_dets2.sh, which
# waits for them (pgrep "run_countvid.py --variant cve"), prints the "cve (test) done" marker the chain
# reads, then continues with text / k1 / k5 / adfg. The chain is launched separately:
#   nohup bash baselines/countvid/local_resume_cve_test.sh >> results/baselines/countvid_local_dets.log 2>&1 &
#   nohup bash baselines/countvid/local_bytetrack_chain2.sh >> results/baselines/countvid_bytetrack_chain.log 2>&1 &
# (the pre-crash runner log, with its stale "done: 0 dets files" markers, was moved to
#  results/baselines/countvid_local_dets.log.crash-2026-10-13 so the chain does not skip stages).
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/envs.sh"
set -uo pipefail
export PYTHONNOUSERSITE=1
SSD=${LADS_SCRATCH}; ENVP=$HOME/miniconda3/envs/countvid; CV=$SSD/code/CountVid; LAD=${LADS_REPO}
OUT=$SSD/countvid_local; EX=$LAD/baselines/countvid/exemplars
WL=$LAD/baselines/countvid/worklists/cve_test_resume_2026-10-15.tsv
GPUS=(0 1); PER_GPU=${PER_GPU:-2}; N=$(( PER_GPU * ${#GPUS[@]} ))
export TMPDIR=$SSD/tmp; mkdir -p "$TMPDIR"
LOGS=$LAD/results/baselines/countvid_local_logs; mkdir -p "$LOGS"
ts() { date -u +%FT%TZ; }
ls "$SSD/Data/mp4/Channel" >/dev/null 2>&1 || { echo "--- [$(ts)] $SSD not readable; not resuming"; exit 3; }
echo "--- [$(ts)] cve (test) RESUME after disk failure: $(( $(wc -l < "$WL") - 1 )) clips, $N shards from $(basename "$WL")"
pids=()
for ((t=0; t<N; t++)); do
    g=${GPUS[$(( t % ${#GPUS[@]} ))]}
    ( cd "$CV" && CUDA_VISIBLE_DEVICES=$g "$ENVP/bin/python" "$LAD/baselines/countvid/run_countvid.py" \
        --variant cve --worklist "$WL" --exemplar-root "$EX" \
        --mp4-root "$SSD/Data/mp4" --out-root "$OUT" --countvid-root "$CV" \
        --task-id "$t" --n-tasks "$N" --roles test --dets-only --thresholds 0.5 \
        > "$LOGS/cve_test_resume_shard${t}.log" 2>&1 ) &
    pids+=($!)
done
until pgrep -f "run_countvid.py --variant cve" >/dev/null; do sleep 2; done
echo "--- [$(ts)] cve (test) resume shards up; starting local_run_dets2.sh (waits for them, then prints the done marker)"
nohup bash "$LAD/baselines/countvid/local_run_dets2.sh" >> "$LAD/results/baselines/countvid_local_dets.log" 2>&1 &
wait "${pids[@]}"
echo "--- [$(ts)] cve (test) resume shards finished: $(ls "$OUT/cve_dets" | wc -l) dets files"
