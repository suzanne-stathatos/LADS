#!/usr/bin/env bash
# Watcher for submitted runs: any _submit_counter.sh arms given on the command line.
#
# What it does, per arm, every cycle:
#   * reads the LAST job recorded in results/hpc_logs/v3_jobs/<arm>.jobids
#   * asks sacct for its state (over the user's ControlMaster socket to the cluster login node)
#   * COMPLETED  -> pulls the run dir (scripts/hpc_experiments/pull_results.sh), then decides
#                   LANDED vs COLLAPSED from metrics.json:
#                     collapsed = test_nmae_overall_final > 0.80  OR  selected_epoch < 0.5
#                   (the 2026-09-18 collapsed seeds sat at nMAE 0.84-0.94 in a frozen basin with an
#                   early selected checkpoint; every healthy v3 arm is at 0.33-0.52)
#   * FAILED / TIMEOUT / OUT_OF_MEMORY / NODE_FAIL / CANCELLED / BOOT_FAIL / DEADLINE
#                -> saves the slurm log tail, then RELAUNCHES the arm with the next unused seed
#   * COLLAPSED  -> same relaunch
#   * at most MAX_RELAUNCH relaunches per arm, so a real bug cannot burn the queue
#   * when an arm lands, rebuilds the v3 result figures (figures/code/make_figures.py),
#     which also republishes the PDFs to the paper repository
#   * sacct unreachable (ssh down) -> "unknown", nothing is decided, retried next cycle
#
# State: results/hpc_logs/v3_jobs/<TAG>_watch.state   (TSV: utc  arm  seed  jobid  event  note)
# Log:   results/hpc_logs/v3_jobs/<TAG>_watch.log      (TAG = --tag, default "screen")
#
# Usage:
#   experiments/_watch_runs.sh --tag mytag --loop  ARM [ARM ...]   every INTERVAL_S until every arm
#                                                                     landed or gave up (run under nohup)
#   experiments/_watch_runs.sh --tag mytag --once  ARM [ARM ...]   one pass
#   experiments/_watch_runs.sh --tag mytag --report ARM [ARM ...]  state + ledgers, no actions
# A relaunch calls experiments/_submit_counter.sh ARM --seeds <next>. The run dir is looked up on the
# cluster by glob (*_v3_ARM_seedN), so 574-clip and 11k arms can share one watcher.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/envs.sh"
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
REMOTE="${LADS_HPC_HOST}"
PY=${LADS_CONDA_ENVS}/lads_env/bin/python
JOBDIR="results/hpc_logs/v3_jobs"
MODE=--once; TAG=screen; ARMS=(); MIN_JOB=""
while [ "$#" -gt 0 ]; do
    case "$1" in
        --once|--loop|--report) MODE="$1"; shift ;;
        --tag) TAG="$2"; shift 2 ;;
        --min-job) MIN_JOB="$2"; shift 2 ;;   # follow EVERY ledger job >= this id, not just the last
        *) ARMS+=("$1"); shift ;;
    esac
done
[ "${#ARMS[@]}" -gt 0 ] || { sed -n '2,32p' "$0"; exit 2; }
STATE="$JOBDIR/${TAG}_watch.state"
LOG="$JOBDIR/${TAG}_watch.log"
INTERVAL_S=${INTERVAL_S:-1800}
MAX_RELAUNCH=${MAX_RELAUNCH:-2}
NMAE_COLLAPSE=${NMAE_COLLAPSE:-0.80}
EPOCH_COLLAPSE=0.5


mkdir -p "$JOBDIR"; touch "$STATE" "$LOG"
now() { date -u '+%FT%TZ'; }
say() { echo "[$(now)] $*" | tee -a "$LOG"; }
record() { printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$(now)" "$1" "$2" "$3" "$4" "$5" >> "$STATE"; }
has_event() { awk -F '\t' -v a="$1" -v j="$2" -v e="$3" '$2==a && $4==j && $5==e {f=1} END{exit !f}' "$STATE"; }
n_relaunches() { awk -F '\t' -v a="$1" '$2==a && $5=="relaunched" {n++} END{print n+0}' "$STATE"; }
last_job() { awk -F '\t' -v a="$1" '$2==a {j=$1; s=$3} END{if (j) print j "\t" s}' "$JOBDIR/$1.jobids" 2>/dev/null; }
next_seed() { awk -F '\t' -v a="$1" '$2==a && $3+0>m {m=$3+0} END{print m+1}' "$JOBDIR/$1.jobids"; }

sacct_state() {   # job id -> State word, or "unknown"
    local st
    st=$(timeout 60 ssh -n -o BatchMode=yes "$REMOTE" "sacct -j $1 -X -n -o State" 2>/dev/null | awk 'NF{print $1; exit}')
    st=${st%%+*}          # "CANCELLED by 123" -> CANCELLED
    [ -n "$st" ] && echo "$st" || echo unknown
}

relaunch() {      # arm seed jobid reason
    local arm=$1 seed=$2 job=$3 reason=$4 n nxt
    n=$(n_relaunches "$arm")
    if [ "$n" -ge "$MAX_RELAUNCH" ]; then
        say "!! $arm seed $seed job $job: $reason -- relaunch budget ($MAX_RELAUNCH) exhausted, leaving it"
        record "$arm" "$seed" "$job" "gave_up" "$reason"
        return
    fi
    nxt=$(next_seed "$arm")
    say "$arm seed $seed job $job: $reason -> relaunching with seed $nxt (relaunch $((n+1))/$MAX_RELAUNCH)"
    if bash experiments/_submit_counter.sh "$arm" --seeds "$nxt" >> "$LOG" 2>&1; then
        record "$arm" "$seed" "$job" "relaunched" "$reason; new seed $nxt job $(last_job "$arm" | cut -f1)"
    else
        say "!! $arm: relaunch command failed (see log)"
        record "$arm" "$seed" "$job" "relaunch_failed" "$reason"
    fi
}

pull_and_judge() {   # arm seed jobid
    local arm=$1 seed=$2 job=$3 run verdict
    run=$(timeout 60 ssh -n -o BatchMode=yes "$REMOTE" \
          "ls -d ${LADS_HPC_ROOT}/kenai/lads_release/results/training_runs/*_v3_${arm}_seed${seed} 2>/dev/null | head -1" \
          2>/dev/null | xargs -r basename)
    if [ -z "$run" ]; then say "!! $arm seed $seed: no run dir on the cluster yet; retry next cycle"; return; fi
    say "$arm seed $seed job $job COMPLETED -> pulling $run"
    if ! bash scripts/hpc_experiments/pull_results.sh "$job" "$run" >> "$LOG" 2>&1 \
       || [ ! -f "results/training_runs/$run/metrics.json" ]; then
        say "!! $arm: pull did not produce results/training_runs/$run/metrics.json; will retry next cycle"
        return
    fi
    verdict=$($PY - "$run" "$NMAE_COLLAPSE" "$EPOCH_COLLAPSE" <<'PY'
import json, sys
run, nm, ep = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
m = json.load(open(f"results/training_runs/{run}/metrics.json"))
nmae = float(m.get("test_nmae_overall_final", float("nan")))
sel = float(m.get("selected_epoch", float("nan")))
bad = (nmae != nmae) or nmae > nm or sel < ep
print(("collapsed" if bad else "landed") + f"\tnMAE {nmae:.3f} selected_epoch {sel:.2f} nMANE {m.get('test_nmane_cfc26_final')}")
PY
)
    local kind=${verdict%%$'\t'*} note=${verdict#*$'\t'}
    if [ "$kind" = "landed" ]; then
        say "$arm seed $seed LANDED: $note"
        record "$arm" "$seed" "$job" "landed" "$note"
        # the notebooks read a mirror of the run dirs (results/analysis/hpc_runs), not training_runs
        [ -d "results/analysis/hpc_runs/$run" ] || cp -r "results/training_runs/$run" results/analysis/hpc_runs/
        ( $PY figures/code/make_figures.py >> "$LOG" 2>&1 && say "figures rebuilt + published" ) || say "!! figure rebuild failed (see log)"
    else
        record "$arm" "$seed" "$job" "collapsed" "$note"
        relaunch "$arm" "$seed" "$job" "collapsed ($note)"
    fi
}

jobs_to_watch() {   # arm -> "job<TAB>seed" lines: the last job, or every job >= MIN_JOB
    if [ -n "$MIN_JOB" ]; then
        awk -F '\t' -v a="$1" -v m="$MIN_JOB" '$2==a && $1+0>=m+0 {print $1 "\t" $3}' "$JOBDIR/$1.jobids" 2>/dev/null
    else
        last_job "$1"
    fi
}

one_pass() {
    local arm lj job seed st open=0
    for arm in "${ARMS[@]}"; do
      local any=0
      while IFS= read -r lj <&3; do
        [ -n "$lj" ] || continue; any=1
        job=${lj%%$'\t'*}; seed=${lj#*$'\t'}
        if has_event "$arm" "$job" landed || has_event "$arm" "$job" gave_up \
           || has_event "$arm" "$job" relaunched || has_event "$arm" "$job" relaunch_failed; then
            continue
        fi
        open=1
        st=$(sacct_state "$job")
        case "$st" in
            PENDING|RUNNING|REQUEUED|SUSPENDED|COMPLETING|RESIZING) say "$arm seed $seed job $job: $st" ;;
            COMPLETED) pull_and_judge "$arm" "$seed" "$job" ;;
            FAILED|TIMEOUT|OUT_OF_MEMORY|NODE_FAIL|CANCELLED|BOOT_FAIL|DEADLINE|PREEMPTED)
                bash scripts/hpc_experiments/pull_results.sh "$job" >> "$LOG" 2>&1 || true
                tail -n 15 "results/hpc_logs/lad_train_${job}.err" 2>/dev/null | sed 's/^/    | /' | tee -a "$LOG"
                record "$arm" "$seed" "$job" "failed" "$st"
                relaunch "$arm" "$seed" "$job" "$st" ;;
            unknown) say "$arm seed $seed job $job: sacct unreachable, deciding nothing" ;;
            *) say "$arm seed $seed job $job: unhandled state '$st', deciding nothing" ;;
        esac
      done 3< <(jobs_to_watch "$arm")
      [ "$any" -eq 1 ] || { say "$arm: no job recorded yet"; open=1; }
    done
    return $open
}

case "$MODE" in
    --report)
        echo "=== ledgers"; for a in "${ARMS[@]}"; do printf '%s: ' "$a"; cat "$JOBDIR/$a.jobids" 2>/dev/null | tr '\n' ' '; echo; done
        echo "=== state"; cat "$STATE" ;;
    --once) one_pass ;;
    --loop)
        say "watch loop started (interval ${INTERVAL_S}s, max ${MAX_RELAUNCH} relaunches/arm)"
        while :; do
            if one_pass; then say "every arm is landed or given up; watcher exiting"; break; fi
            sleep "$INTERVAL_S"
        done ;;
    *) sed -n '2,32p' "$0"; exit 2 ;;
esac
