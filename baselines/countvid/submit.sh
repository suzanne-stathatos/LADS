#!/usr/bin/env bash
# Ship baselines/ (code, exemplars, worklists) to the cluster and submit CountVid shards.
#
#   baselines/countvid/submit.sh --variant cve [--tasks 20] [--roles test] [--limit N] [--extra "..."]
#   baselines/countvid/submit.sh --pilot          # 2 test clips per variant -> countvid_pilot/
#   baselines/countvid/submit.sh --sync-only
#
# Results land in $LAD/results/baselines/countvid/<variant>/clips/<stem>.json on HPC;
# pull with baselines/countvid/pull.sh, then score with baselines/countvid/score.py.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/envs.sh"
set -euo pipefail
REMOTE="${LADS_HPC_HOST}"
LAD_REMOTE=${LADS_HPC_ROOT}/kenai/lads_release
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # baselines/

VARIANT=""; TASKS=20; ROLES=""; LIMIT=""; EXTRA=""; PILOT=0; SYNC_ONLY=0
while [ $# -gt 0 ]; do
    case "$1" in
        --variant) VARIANT="$2"; shift 2 ;;
        --tasks) TASKS="$2"; shift 2 ;;
        --roles) ROLES="$2"; shift 2 ;;
        --limit) LIMIT="$2"; shift 2 ;;
        --extra) EXTRA="$2"; shift 2 ;;
        --pilot) PILOT=1; shift ;;
        --sync-only) SYNC_ONLY=1; shift ;;
        *) echo "unknown arg $1" >&2; exit 2 ;;
    esac
done

ssh "$REMOTE" "mkdir -p $LAD_REMOTE/baselines ${LADS_HPC_ROOT}/kenai/slurm/logs"
rsync -rlt --no-perms --no-owner --no-group --exclude cache --exclude '__pycache__' \
    "$HERE/" "$REMOTE:$LAD_REMOTE/baselines/"
[ "$SYNC_ONLY" = 1 ] && { echo "synced"; exit 0; }

submit() {   # variant tasks roles limit extra out_name
    # EXTRA / ROLES may contain commas, which --export would split on: pass them via env
    ssh "$REMOTE" "cd $LAD_REMOTE && EXTRA='$5' ROLES='$3' sbatch --parsable --array=0-$(( $2 - 1 )) \
        --export=ALL,VARIANT=$1,N_TASKS=$2,LIMIT=$4,OUT_NAME=${6:-countvid} \
        baselines/countvid/countvid.sbatch"
}
if [ "$PILOT" = 1 ]; then
    # real settings, 2 test clips per variant, separate output root (never reused)
    for v in cve adfg text; do
        jid=$(submit "$v" 1 test 2 "" countvid_pilot)
        echo "pilot $v: job $jid -> results/baselines/countvid_pilot/$v"
    done
    exit 0
fi
[ -n "$VARIANT" ] || { echo "--variant required" >&2; exit 2; }
jid=$(submit "$VARIANT" "$TASKS" "$ROLES" "$LIMIT" "$EXTRA")
echo "$VARIANT: job $jid ($TASKS tasks${ROLES:+, roles $ROLES})"
mkdir -p "$HERE/countvid/jobs"
echo -e "$(date -u +%FT%TZ)\t$VARIANT\t$jid\t$TASKS\t$ROLES\t$EXTRA" >> "$HERE/countvid/jobs/jobs.tsv"
