#!/usr/bin/env bash
# Full test run of the zero-shot VLM crossing counter on GPU ${GPU:-1} (one process; resumable, so
# re-running the same command after a crash finishes the remaining clips).
#   GPU=0 bash baselines/vlm/launch_test.sh [prompt_id=v1] [out_name=qwen3vl8b] [extra run_qwen_vl.py args]
# Prompt v3 (describe, then answer) NEEDS --max-new-tokens 256 as an extra arg: the 64-token default cuts
# the answer before the JSON and every chunk comes back unparsed (= 0 fish). Bitten 2026-11-02.
# Log: results/baselines/vlm_logs/<out_name>_test.log. Score when done:
#   PYTHONNOUSERSITE=1 ~/miniconda3/envs/sam3/bin/python baselines/vlm/score_vlm.py --out-name <out_name>
set -euo pipefail
cd "$(dirname "$0")/../.."
PROMPT="${1:-v1}"
OUT="${2:-qwen3vl8b}"
mkdir -p results/baselines/vlm_logs
LOG="results/baselines/vlm_logs/${OUT}_test.log"
if pgrep -f "run_qwen_vl.py.*--out-name ${OUT}\b" >/dev/null; then
    echo "a run_qwen_vl.py --out-name ${OUT} is already running" >&2
    exit 1
fi
echo "--- [$(date -u +%FT%TZ)] launch: prompt ${PROMPT}, out ${OUT}, extra: ${*:3}" >> "$LOG"
CUDA_VISIBLE_DEVICES="${GPU:-1}" PYTHONNOUSERSITE=1 nohup ~/miniconda3/envs/sam3/bin/python \
    baselines/vlm/run_qwen_vl.py --roles test --prompt "$PROMPT" --out-name "$OUT" "${@:3}" >> "$LOG" 2>&1 &
echo "started pid $! -> $LOG"
