#!/usr/bin/env bash
# Package + ship + submit one training run to the HPC cluster.
#
# Usage:
#   scripts/hpc_experiments/submit_train.sh <split.json> <run_args...>
#
# Example (the 10-train baseline):
#   scripts/hpc_experiments/submit_train.sh \
#       data/splits/10train_shared_100val.json \
#       --epochs 100 --lr 3e-4 --target-fps 5.0 --grad-clip 1.0 \
#       --fusion-type cross_attention --linear-log-mix 0.5:1.0 \
#       --mv-consistency-weight 0.1 --tv-weight 0.05 \
#       --plateau-patience 5 --plateau-factor 0.5 --min-lr 1e-6 \
#       --early-stop-patience 15 \
#       --run-suffix _two_submodels_cross_attn_countloss_logsched_mvcons_0.1_tv_0.05_10train_shared_100val
#
# What it does:
#   1. rsyncs code (scripts/, models/, dataset/, eval_count.py, data/splits/) to
#      $LAD_ROOT on HPC
#   2. rsyncs annotations CSV, kenai_samples/, and cm_err.json
#   3. rsyncs ONLY the ARIS JSONs for stems referenced by <split.json>
#      (23G total → ~120MB for a 110-stem split)
#   4. submits the sbatch job with RUN_ARGS set to the given args
#   5. echoes the job id + squeue/tail commands to monitor
#
# SYNC_ONLY=1 stops after step 3: the cluster then holds this checkout's code, splits and
# annotations, and nothing is submitted (the two arguments are still required; they are ignored).
#
# Prereqs (one-time):
#   scripts/hpc_experiments/setup_env.sh has been run on HPC to create the
#   vid2count conda env.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/envs.sh"
set -euo pipefail

if [ "$#" -lt 2 ]; then
    sed -n '/^# Usage:/,/^set -euo pipefail$/p' "$0" >&2
    exit 2
fi

SPLIT_REL="$1"; shift
RUN_ARGS="$*"

REMOTE="${LADS_HPC_HOST}"
LAD_ROOT_REMOTE="${LADS_HPC_ROOT}/kenai/lads_release"
DATA_ROOT_REMOTE="${LADS_HPC_ROOT}/kenai/lads_release_data"
LAD_ROOT_LOCAL="${LADS_REPO}"
DATA_ROOT_LOCAL_ARIS="${LADS_DATA}/aris_jsons"
DATA_ROOT_LOCAL_ANN="${LADS_DATA}/annotations"
SAMPLES_ROOT_LOCAL="${LADS_REPO}/results/kenai_samples"
LOG_REMOTE="${LADS_HPC_ROOT}/kenai/slurm/logs"

SPLIT_ABS="$LAD_ROOT_LOCAL/$SPLIT_REL"
[ -f "$SPLIT_ABS" ] || { echo "split not found: $SPLIT_ABS" >&2; exit 3; }

echo "=== [1/5] ensure remote dirs ==="
ssh "$REMOTE" "mkdir -p '$LAD_ROOT_REMOTE' '$DATA_ROOT_REMOTE/aris_jsons' \
                        '$DATA_ROOT_REMOTE/annotations' \
                        '$DATA_ROOT_REMOTE/kenai_samples' \
                        ${LADS_HPC_ROOT}/kenai/slurm/logs"

echo
echo "=== [2/5] rsync code ==="
# scripts/ ships only .py — no accidental log/cache uploads.
rsync -rlt --delete --no-perms --no-owner --no-group \
    --include='*.py' --include='*/' \
    --exclude='hpc_experiments' --exclude='*' \
    "$LAD_ROOT_LOCAL/scripts/" "$REMOTE:$LAD_ROOT_REMOTE/scripts/"
# hpc_experiments/ ships whole (contains .sh, .sbatch, .json, .txt too).
rsync -rlt --delete --no-perms --no-owner --no-group \
    --exclude='__pycache__' \
    "$LAD_ROOT_LOCAL/scripts/hpc_experiments/" \
    "$REMOTE:$LAD_ROOT_REMOTE/scripts/hpc_experiments/"
rsync -rlt --delete --no-perms --no-owner --no-group \
    --include='*.py' --include='*/' --exclude='__pycache__' --exclude='*' \
    "$LAD_ROOT_LOCAL/models/" "$REMOTE:$LAD_ROOT_REMOTE/models/"
rsync -rlt --no-perms --no-owner --no-group \
    "$LAD_ROOT_LOCAL/dataset/add_fcap_corrected_columns.py" \
    "$LAD_ROOT_LOCAL/eval_count.py" \
    "$REMOTE:$LAD_ROOT_REMOTE/" || true
# eval_count.py and paths.py sit at the repo root; every script imports paths.py.
rsync -lt --no-perms --no-owner --no-group \
    "$LAD_ROOT_LOCAL/eval_count.py" "$LAD_ROOT_LOCAL/paths.py" \
    "$REMOTE:$LAD_ROOT_REMOTE/"
ssh "$REMOTE" "mkdir -p '$LAD_ROOT_REMOTE/dataset'"
rsync -lt --no-perms --no-owner --no-group \
    "$LAD_ROOT_LOCAL/dataset/add_fcap_corrected_columns.py" \
    "$REMOTE:$LAD_ROOT_REMOTE/dataset/add_fcap_corrected_columns.py"
rsync -rlt --no-perms --no-owner --no-group \
    "$LAD_ROOT_LOCAL/data/splits/" \
    "$REMOTE:$LAD_ROOT_REMOTE/data/splits/"

echo
echo "=== [3/5] rsync small data ==="
rsync -lt --no-perms --no-owner --no-group \
    "$DATA_ROOT_LOCAL_ANN/Kenai_2021_Full_Season.csv" \
    "$REMOTE:$DATA_ROOT_REMOTE/annotations/Kenai_2021_Full_Season.csv"
rsync -rlt --no-perms --no-owner --no-group \
    --include='*.txt' --include='*/' --exclude='*' \
    "$SAMPLES_ROOT_LOCAL/" \
    "$REMOTE:$DATA_ROOT_REMOTE/kenai_samples/"

if [ "${SYNC_ONLY:-0}" = "1" ]; then
    echo; echo "SYNC_ONLY=1: code, splits and annotations are on $REMOTE:$LAD_ROOT_REMOTE; nothing submitted"
    exit 0
fi

echo
echo "=== [4/5] rsync ARIS JSONs + kymographs for split stems only ==="
# SKIP_DATA_SYNC=1 bypasses this step. Needed when the split's train/val stems
# do NOT live in the LAD trees below — e.g. the CFC26->LAD transfer split,
# whose train/val are CFC26 clips (staged separately under cfc26/) and whose
# `test` bucket is LAD. Without the skip, --files-from hits ~2.3k missing
# sources, rsync exits non-zero, and `set -e` aborts the submit.
# Only set it once you've confirmed the assets are already on HPC.
if [ "${SKIP_DATA_SYNC:-0}" = "1" ]; then
    echo "  SKIP_DATA_SYNC=1 — assuming ARIS JSONs + kymographs are already staged"
else
JSON_LIST="$(mktemp)"
KYMO_LIST="$(mktemp)"
trap 'rm -f "$JSON_LIST" "$KYMO_LIST"' EXIT
python3 - "$SPLIT_ABS" "$JSON_LIST" "$KYMO_LIST" <<'PY'
import json, sys
d = json.loads(open(sys.argv[1]).read())
# `test` ships too — the split's test bucket is what the reported number comes
# from, and the trainer evaluates it every epoch. Skip it only when test_source
# says the test clips live in the CFC26 tree, not the LAD one below.
# v2 splits carry a `cal` bucket (conformal holdout) — always LAD clips, and
# the trainer forward-passes it after training, so it ships too.
buckets = ["train", "val", "cal"]
if (d.get("test_source") or "lad") != "cfc26":
    buckets.append("test")
with open(sys.argv[2], "w") as jf, open(sys.argv[3], "w") as kf:
    for k in buckets:
        for r in d.get(k, []):
            stem = r["video_file"].rsplit(".", 1)[0]
            cam = r["camera"]
            jf.write(f"Kenai_{cam}_{stem}_expertgt.json\n")
            kf.write(f"{cam}/{stem}_xt.png\n")
            kf.write(f"{cam}/{stem}_yt.png\n")
PY
N_JSON=$(wc -l < "$JSON_LIST")
N_KYMO=$(wc -l < "$KYMO_LIST")
echo "  shipping $N_JSON ARIS JSONs"
rsync -lt --no-perms --no-owner --no-group \
    --files-from="$JSON_LIST" \
    "$DATA_ROOT_LOCAL_ARIS/" \
    "$REMOTE:$DATA_ROOT_REMOTE/aris_jsons/"
# Kymographs live in a DIFFERENT tree on HPC (processed/kymographs, next to
# the sbatch scripts) — separate rsync dst.
echo "  shipping $N_KYMO kymograph pngs"
rsync -Rlt --no-perms --no-owner --no-group \
    --files-from="$KYMO_LIST" \
    ${LADS_DATA}/kymographs/ \
    "$REMOTE:${LADS_HPC_ROOT}/kenai/processed/kymographs/"
fi

# cm_err.json ships alongside the code (already inside scripts/hpc_experiments/)
[ -f "$LAD_ROOT_LOCAL/scripts/hpc_experiments/cm_err.json" ] || {
    echo "cm_err.json missing — run precompute_cm_err.py first" >&2
    exit 4
}

echo
echo "=== [5/5] submit sbatch ==="
# Sanity: sbatch script sits under the code we just rsynced.
# Override with SBATCH_SCRIPT env var (basename under hpc_experiments/), e.g.
# SBATCH_SCRIPT=train_density_counter_long.sbatch for a 24h H200 job.
SBATCH_BASENAME="${SBATCH_SCRIPT:-train_density_counter.sbatch}"
SBATCH_REMOTE="$LAD_ROOT_REMOTE/scripts/hpc_experiments/$SBATCH_BASENAME"
# --export=RUN_ARGS bakes our args into the job env. --parsable makes sbatch
# print just the numeric job id. SBATCH_EXPORT_EXTRA appends additional
# env vars (comma-separated key=val pairs), e.g. CUDA_LAUNCH_BLOCKING=1 for
# a debug run that needs synchronous CUDA errors.
# The job reads its roots from the environment, so nothing in the .sbatch file needs editing.
EXPORT_STR="ALL,LADS_HPC_ROOT=${LADS_HPC_ROOT},RUN_ARGS='--split $SPLIT_REL $RUN_ARGS'"
if [ -n "${SBATCH_EXPORT_EXTRA:-}" ]; then
    EXPORT_STR="$EXPORT_STR,$SBATCH_EXPORT_EXTRA"
fi
# SBATCH_DEPENDENCY (optional): a Slurm --dependency spec, e.g.
# "afterany:123:456" to start only after those jobs finish. Used for
# deferred submissions ("run X after the current fleet drains").
DEP_ARG=""
if [ -n "${SBATCH_DEPENDENCY:-}" ]; then
    DEP_ARG="--dependency=$SBATCH_DEPENDENCY"
    echo "  (deferred: $DEP_ARG)"
fi
JOB_ID=$(ssh "$REMOTE" \
    "sbatch --parsable $DEP_ARG --output='$LOG_REMOTE/lad_train_%j.out' --error='$LOG_REMOTE/lad_train_%j.err' --export=$EXPORT_STR '$SBATCH_REMOTE'")
echo
echo "submitted job $JOB_ID"
echo
echo "monitor:"
echo "  ssh $REMOTE squeue -j $JOB_ID"
echo "  ssh $REMOTE tail -f ${LADS_HPC_ROOT}/kenai/slurm/logs/lad_train_${JOB_ID}.out"
echo
echo "when done, pull results to local:"
echo "  scripts/hpc_experiments/pull_results.sh $JOB_ID"
