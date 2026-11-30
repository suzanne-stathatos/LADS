#!/usr/bin/env bash
# Box budgets on the LADS test set: the detectors of experiments/box_budget.sh (1 / 5 / 10 / 20 / 50 /
# 100 boxes per track) run on the 597-clip LADS test set. Supp. Fig. 36, bottom row (S-OOD).
# The all-boxes point of that row is experiments/box_pipeline_on_lads.sh.
# Consumer: figures/code/fig_2018_to_2021_season.py.
#
# Nothing is trained. Checkpoints (experiments/box_budget.sh):
#   yolo_train/cfc26_kenai_3ch_yolov5s_boxbudget_<arm>_seed<S>/weights/best.pt
#
# How the pass is organised:
#   * outputs go to inference_results/<run>_on_v3test/
#   * the work list is per (detector, clip): a clip is inferred only by the detectors that lack it,
#     so a retry pass after a failure costs only the failures. Up to --passes passes are made.
#   * frames for chunk c+1 are built on the CPU while chunk c is on the GPU (two alternating
#     buffers, as in _box_pipeline_on_lads.sh); each chunk's frames are deleted after inference.
#   * per chunk, every (detector, part) item is run round-robin over the --gpus slots; repeat a
#     device to stack processes on it.
#   * --reuse-from TAG symlinks tracks an earlier pass (inference_results/<run>_on_<TAG>) already
#     produced for the same clip and checkpoint. Off by default.
#
# Then per detector: baselines/box_pipeline/eval_infer.py against the CVe columns of the live
# annotations CSV, the upstream-direction relabel
# (scripts/fix_box_counts_upstream_direction.py — baselines/box_pipeline/infer.py takes Up/Down
# from the ARIS sidecar, which disagrees with the annotation CSV on most
# RightNear/RightFar clips), and a check that every clip has a track file
# (a missing one scores as 0/0 and would silently move a rung).
#
# Usage:
#   experiments/box_budget_on_lads.sh [--arms crossing1,...,uniform100] [--seeds 1,2,3]
#       [--gpus 1,1,1,1] [--chunk 16] [--build-jobs 5] [--passes 2]
#       [--split data/splits/daysplit_seed42.json] [--test-tag v3test] [--reuse-from TAG]
#   Resumable: a clip that already has a track file for a detector is never re-run, so the
#   script can be stopped and relaunched (e.g. with more --gpus once a GPU frees up).
#   Detached launch (the script writes its own pid to inference_results/boxbudget_v3test_runner.pid):
#     setsid nohup experiments/box_budget_on_lads.sh >> inference_results/boxbudget_v3test_runner.log 2>&1 &
#
# Outputs:
#   inference_results/<run>_on_v3test/inference/<camera>/<stem>/FCe_<stem>.txt
#   inference_results/<run>_on_v3test/count_eval/per_clip_vs_cve.csv
#   inference_results/<run>_on_v3test/count_eval/per_clip_vs_cve_csv_direction.csv   <- score this one
#   inference_results/boxbudget_v3test_cfc26_metrics.csv   (pooled + per camera, per arm and seed)
#   inference_results/boxbudget_v3test_DONE                (written only when every detector has every clip)
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/envs.sh"
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

YOLO_ENV="${LADS_CONDA_ENVS}/fisheye-conda"     # yolov5 7.0.14 + fisheye
COUNTER_ENV="${LADS_CONDA_ENVS}/lads_env"   # frame builder, scorers
LAD_DATA_ROOT="${LADS_DATA}"
LAD_STAGE="${LADS_WORK}/lad_test_stage"              # aris_jsons + annotations csv
ANNOTATIONS_CSV="$LAD_STAGE/annotations/Kenai_2021_Full_Season.csv"
INFER_ROOT="$REPO_ROOT/inference_results"
YOLO_PROJECT="$REPO_ROOT/yolo_train"

SPLIT="data/splits/daysplit_seed42.json"
TEST_TAG="v3test"
REUSE_TAG=""
ARMS_CSV="crossing1,around5,uniform10,uniform20,uniform50,uniform100"; SEEDS_CSV="1,2,3"; GPUS_CSV="1,1,1,1"
CHUNK=16; BUILD_JOBS=5; PASSES=2
while [ "$#" -gt 0 ]; do
    case "$1" in
        --arm|--arms) ARMS_CSV="$2"; shift 2 ;;
        --seeds) SEEDS_CSV="$2"; shift 2 ;;
        --gpu|--gpus) GPUS_CSV="$2"; shift 2 ;;
        --chunk) CHUNK="$2"; shift 2 ;;
        --build-jobs) BUILD_JOBS="$2"; shift 2 ;;
        --passes) PASSES="$2"; shift 2 ;;
        --split) SPLIT="$2"; shift 2 ;;
        --test-tag) TEST_TAG="$2"; shift 2 ;;
        --reuse-from) REUSE_TAG="$2"; shift 2 ;;
        -h|--help) sed -n '/^# Usage:/,/^set -euo/p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown arg: $1" >&2; exit 2 ;;
    esac
done
[ -n "$TEST_TAG" ] || { echo "--test-tag must not be empty" >&2; exit 2; }
IFS=',' read -r -a ARMS <<< "$ARMS_CSV"
IFS=',' read -r -a SEEDS <<< "$SEEDS_CSV"
IFS=',' read -r -a GPUS <<< "$GPUS_CSV"
N_SLOTS=${#GPUS[@]}

run_name() { echo "cfc26_kenai_3ch_yolov5s_boxbudget_$1_seed$2"; }
out_dir() { echo "$INFER_ROOT/${1}_on_${TEST_TAG}"; }
RUNS=()
for A in "${ARMS[@]}"; do for S in "${SEEDS[@]}"; do RUNS+=("$(run_name "$A" "$S")"); done; done

STAGE="${LADS_WORK}/boxbudget_${TEST_TAG}_stage"           # NVMe; two chunk buffers live here briefly
LOG_DIR="$INFER_ROOT/boxbudget_${TEST_TAG}_logs"
FRAME_COUNTS="$INFER_ROOT/boxbudget_${TEST_TAG}_frame_counts.csv"
METRICS_CSV="$INFER_ROOT/boxbudget_${TEST_TAG}_cfc26_metrics.csv"
DONE_MARK="$INFER_ROOT/boxbudget_${TEST_TAG}_DONE"
PIDFILE="$INFER_ROOT/boxbudget_${TEST_TAG}_runner.pid"

ts() { date -u '+%FT%TZ'; }

[ -f "$SPLIT" ] || { echo "no such split: $SPLIT" >&2; exit 2; }
for RUN in "${RUNS[@]}"; do
    W="$YOLO_PROJECT/$RUN/weights/best.pt"
    [ -f "$W" ] || { echo "missing detector checkpoint: $W (train via experiments/_box_budget_core.sh)" >&2; exit 3; }
done
mountpoint -q ${LADS_SCRATCH} || { echo "${LADS_SCRATCH} not mounted — no mp4s to build frames from" >&2; exit 3; }
"$YOLO_ENV/bin/python" -c "import yolov5, fisheye" 2>/dev/null || { echo "detector env broken: $YOLO_ENV" >&2; exit 3; }
if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    echo "another box-budget ${TEST_TAG} runner is alive (pid $(cat "$PIDFILE")) — not starting a second one" >&2; exit 3
fi
echo $$ > "$PIDFILE"

# A frame build that outlives this script sits on ~25 GB of RAM per job with nothing to
# hand it to; anything still working for this stage goes when the script does.
on_exit() {
    local rc=$?
    trap - EXIT INT TERM
    if [ "$rc" -ne 0 ]; then
        pkill -f "build_cfc26order_frames.py .*$STAGE" 2>/dev/null || true
        pkill -f "baselines/box_pipeline/infer.py .*_on_${TEST_TAG}/inference" 2>/dev/null || true
    fi
    rm -f "${PIDFILE:?}"
    exit "$rc"
}
trap on_exit EXIT INT TERM

echo "=== [$(ts)] box-budget ${TEST_TAG} pass: ${#RUNS[@]} detectors (${ARMS_CSV} x seeds ${SEEDS_CSV}) split=$SPLIT reuse-from=${REUSE_TAG:-none} gpus=$GPUS_CSV chunk=$CHUNK build-jobs=$BUILD_JOBS passes=$PASSES ==="

echo "=== [0] stage aris_jsons + annotations for the $TEST_TAG bucket ==="
"$COUNTER_ENV/bin/python" setup/stage_lad_test_data.py \
    --split "$SPLIT" --split-key test --src "$LAD_DATA_ROOT" --dst "$LAD_STAGE"
# the live annotations CSV is the source of truth (it carries the 2026-09-09 label fix)
if ! cmp -s "$LAD_DATA_ROOT/annotations/Kenai_2021_Full_Season.csv" "$ANNOTATIONS_CSV"; then
    echo "--- staged annotations differ from the live CSV — refreshing the staged copy"
    cp "$LAD_DATA_ROOT/annotations/Kenai_2021_Full_Season.csv" "$ANNOTATIONS_CSV"
fi
mkdir -p "$STAGE" "$LOG_DIR"
CLIPS_ALL="$STAGE/test_clips.txt"
"$COUNTER_ENV/bin/python" - "$SPLIT" "$CLIPS_ALL" <<'PY'
import json, sys
split = json.loads(open(sys.argv[1]).read())
with open(sys.argv[2], "w") as f:
    for r in split["test"]:
        f.write(f"{r['camera']}/{r['video_file'].rsplit('.', 1)[0]}\n")
print(f"{len(split['test'])} test clips")
PY

echo "=== [0a] frame counts (WRAE weights) from the earlier passes over these clips ==="
touch "$FRAME_COUNTS"
for SRC in "$INFER_ROOT/v3_allboxes_frame_counts.csv" "$INFER_ROOT/boxbudget_frame_counts.csv" "$INFER_ROOT/v2_allboxes_frame_counts.csv"; do
    [ -f "$SRC" ] || continue
    "$COUNTER_ENV/bin/python" - "$CLIPS_ALL" "$FRAME_COUNTS" "$SRC" <<'PY'
import sys
clips = {l.strip() for l in open(sys.argv[1]) if l.strip()}
have = {"/".join(l.split(",")[:2]) for l in open(sys.argv[2]) if l.count(",") >= 2}
added = 0
with open(sys.argv[2], "a") as out:
    for l in open(sys.argv[3]):
        p = l.strip().split(",")
        if len(p) < 3:
            continue
        key = p[0] + "/" + p[1]
        if key in clips and key not in have:
            out.write(l.rstrip("\n") + "\n"); have.add(key); added += 1
print(f"  {sys.argv[3].rsplit('/', 1)[-1]}: +{added} rows ({len(have & clips)} of {len(clips)} clips covered)")
PY
done

if [ -n "$REUSE_TAG" ]; then
    echo "=== [0b] reuse tracks from *_on_${REUSE_TAG} where the buckets overlap ==="
    for RUN in "${RUNS[@]}"; do
        SRC="$INFER_ROOT/${RUN}_on_${REUSE_TAG}/inference"
        DST="$(out_dir "$RUN")/inference"
        [ -d "$SRC" ] || { echo "--- $RUN: no $SRC — nothing to reuse"; continue; }
        N=0
        while IFS=/ read -r CAM STEM; do
            [ -n "${STEM:-}" ] || continue
            [ -f "$SRC/$CAM/$STEM/FCe_$STEM.txt" ] || continue
            [ -e "$DST/$CAM/$STEM" ] && continue
            mkdir -p "$DST/$CAM"
            ln -s "$SRC/$CAM/$STEM" "$DST/$CAM/$STEM"
            N=$((N + 1))
        done < "$CLIPS_ALL"
        echo "--- $RUN: linked $N clips from $REUSE_TAG"
    done
fi

# Per-detector work lists: a clip is owed by a detector iff it has no track file for it.
# A dangling link is removed so infer's rmtree never meets a symlink.
CLIPS_TODO="$STAGE/test_clips_todo.txt"     # the union; it drives the frame builds
make_todo() {
    "$COUNTER_ENV/bin/python" - "$CLIPS_ALL" "$CLIPS_TODO" "$STAGE" "$INFER_ROOT" "$TEST_TAG" "${RUNS[@]}" <<'PY'
import os, sys
clips_all, clips_todo, stage, infer_root, tag = sys.argv[1:6]
runs = sys.argv[6:]
clips = [l.strip() for l in open(clips_all) if l.strip()]
union = set()
for run in runs:
    todo = []
    for clip in clips:
        cam, stem = clip.split("/", 1)
        d = os.path.join(infer_root, f"{run}_on_{tag}", "inference", cam, stem)
        if os.path.isfile(os.path.join(d, f"FCe_{stem}.txt")):
            continue
        if os.path.islink(d):
            os.unlink(d)
        todo.append(clip)
    with open(os.path.join(stage, f"todo_{run}.txt"), "w") as f:
        f.write("".join(c + "\n" for c in todo))
    print(f"  {run}: {len(todo)} clips to infer, {len(clips) - len(todo)} have tracks")
    union |= set(todo)
ordered = [c for c in clips if c in union]
with open(clips_todo, "w") as f:
    f.write("".join(c + "\n" for c in ordered))
print(f"  union: {len(ordered)} clips need frames")
PY
}

# Frames for chunk c live in buffer c%2, so chunk c+1 can be built while chunk c is on
# the GPU. Each build job holds a whole clip three times over (raw, bg-sub, L1): up to
# ~25 GB on the long clips, so --build-jobs is a memory budget, not a core count.
buf() { echo "$STAGE/frames_buf$(( $1 % 2 ))"; }
chunk_file() { echo "$STAGE/chunk_${1}.txt"; }

build_chunk() {   # chunk index -> frames in $(buf c); a clip that will not build is logged, not fatal
    local c="$1" dir file N CLIP
    local -a retry=()
    dir="$(buf "$c")"; file="$(chunk_file "$c")"
    sed -n "$((c * CHUNK + 1)),$(((c + 1) * CHUNK))p" "$CLIPS_TODO" > "$file"
    echo "--- [$(ts)] chunk $c/$N_CHUNKS: build CFC26-order frames from mp4 -> $dir ($BUILD_JOBS jobs)"
    rm -rf "${dir:?}"
    xargs -P "$BUILD_JOBS" -I{} "$COUNTER_ENV/bin/python" setup/build_cfc26order_frames.py \
        --mp4-root "$LAD_DATA_ROOT/mp4" --out-root "$dir" --clips {} < "$file" || true
    # a clip the kernel OOM-killed comes back empty: retry those serially
    while IFS= read -r CLIP; do
        [ -n "$CLIP" ] || continue
        N=$(find "$dir/$CLIP" -maxdepth 1 -name '*.jpg' 2>/dev/null | wc -l)
        [ "$N" -gt 0 ] || retry+=("$CLIP")
    done < "$file"
    if [ "${#retry[@]}" -gt 0 ]; then
        echo "--- [$(ts)] chunk $c: ${#retry[@]} clip(s) came back empty — retrying one at a time"
        for CLIP in "${retry[@]}"; do
            "$COUNTER_ENV/bin/python" setup/build_cfc26order_frames.py \
                --mp4-root "$LAD_DATA_ROOT/mp4" --out-root "$dir" --clips "$CLIP" || true
        done
    fi
    while IFS=/ read -r CAM STEM; do
        [ -n "${STEM:-}" ] || continue
        N=$(find "$dir/$CAM/$STEM" -maxdepth 1 -name '*.jpg' 2>/dev/null | wc -l)
        if [ "$N" -eq 0 ]; then
            echo "!! [$(ts)] chunk $c: no frames built for $CAM/$STEM — skipped this pass" >&2
            rm -rf "${dir:?}/${CAM:?}/${STEM:?}"
            continue
        fi
        grep -q "^$CAM,$STEM," "$FRAME_COUNTS" 2>/dev/null || echo "$CAM,$STEM,$N" >> "$FRAME_COUNTS"
    done < "$file"
    echo "--- [$(ts)] chunk $c/$N_CHUNKS: frames ready"
}

infer_item() {   # "RUN|K" gpu   (chunk index in $CUR_CHUNK)
    local RUN="${1%%|*}" K="${1##*|}" G="$2" c="$CUR_CHUNK"
    local split="$STAGE/chunk_${c}_${RUN}_${K}_split.json"
    [ -s "$split" ] || return 0        # this detector already has every clip of this part
    env CUDA_VISIBLE_DEVICES="$G" "$YOLO_ENV/bin/python" baselines/box_pipeline/infer.py \
        --checkpoint "$YOLO_PROJECT/$RUN/weights/best.pt" \
        --output "$(out_dir "$RUN")/inference" \
        --frames_root "$(buf "$c")" --aris_jsons "$LAD_STAGE/aris_jsons" \
        --split "$split" --split_key test \
        > "$LOG_DIR/chunk_${c}_${RUN}_${K}.log" 2>&1 \
        || echo "!! [$(ts)] chunk $c $RUN part $K: infer exited non-zero (see $LOG_DIR/chunk_${c}_${RUN}_${K}.log); its clips are retried next pass" >&2
    rm -f "${split:?}"
}

gpu_fanout() {   # fn item...  — round-robin over the --gpus slots, sequential within a slot
    local fn="$1"; shift
    local -a items=("$@") pids=()
    local gi j
    for gi in "${!GPUS[@]}"; do
        (
            for ((j = gi; j < ${#items[@]}; j += N_SLOTS)); do
                "$fn" "${items[$j]}" "${GPUS[$gi]}"
            done
        ) &
        pids+=("$!")
    done
    local p
    for p in "${pids[@]}"; do wait "$p" || true; done
}

infer_chunk() {   # chunk index: each detector's owed clips in this chunk, in N_SLOTS parts
    local c="$1" dir file RUN K
    local -a items=()
    dir="$(buf "$c")"; file="$(chunk_file "$c")"
    CUR_CHUNK="$c"
    "$COUNTER_ENV/bin/python" - "$SPLIT" "$file" "$dir" "$STAGE" "$c" "$N_SLOTS" "${RUNS[@]}" <<'PY'
import json, os, sys
split_path, chunk_file, frames_dir, stage, c, n_slots = sys.argv[1:7]
runs = sys.argv[7:]
n_slots = int(n_slots)
split = json.loads(open(split_path).read())
chunk = [l.strip() for l in open(chunk_file) if l.strip()]
built = [cl for cl in chunk if os.path.isdir(os.path.join(frames_dir, cl))]
rec = {(r["camera"], r["video_file"].rsplit(".", 1)[0]): r for r in split["test"]}
n_items = 0
for run in runs:
    owed = {l.strip() for l in open(os.path.join(stage, f"todo_{run}.txt")) if l.strip()}
    mine = [cl for cl in built if cl in owed]
    for k in range(n_slots):
        part = mine[k::n_slots]
        if not part:
            continue
        with open(os.path.join(stage, f"chunk_{c}_{run}_{k}_split.json"), "w") as f:
            json.dump({"test": [rec[tuple(cl.split("/", 1))] for cl in part]}, f)
        n_items += 1
print(f"    {len(built)}/{len(chunk)} clips have frames; {n_items} (detector, part) items to run")
PY
    for RUN in "${RUNS[@]}"; do for ((K = 0; K < N_SLOTS; K++)); do items+=("$RUN|$K"); done; done
    echo "--- [$(ts)] chunk $c/$N_CHUNKS: detect+track ${#RUNS[@]} detectors x $N_SLOTS parts over slots $GPUS_CSV"
    gpu_fanout infer_item "${items[@]}"
    rm -rf "${dir:?}"
    echo "--- [$(ts)] chunk $c/$N_CHUNKS: done"
}

for ((PASS = 1; PASS <= PASSES; PASS++)); do
    echo "=== [$(ts)] pass $PASS/$PASSES: work list ==="
    make_todo
    N_TODO=$(wc -l < "$CLIPS_TODO")
    [ "$N_TODO" -gt 0 ] || { echo "--- nothing owed"; break; }
    N_CHUNKS=$(( (N_TODO + CHUNK - 1) / CHUNK ))
    echo "=== [$(ts)] pass $PASS: $N_TODO clips in $N_CHUNKS chunks of <= $CHUNK ==="
    build_chunk 0
    for ((c = 0; c < N_CHUNKS; c++)); do
        BUILD_PID=""
        if [ "$((c + 1))" -lt "$N_CHUNKS" ]; then
            build_chunk "$((c + 1))" & BUILD_PID="$!"   # next chunk's frames while this one is on the GPU
        fi
        infer_chunk "$c"
        if [ -n "$BUILD_PID" ]; then
            wait "$BUILD_PID" || echo "!! chunk $((c + 1)): frame build reported a problem" >&2
        fi
    done
done

echo "=== [$(ts)] score vs CVe (${TEST_TAG}, $(wc -l < "$CLIPS_ALL") clips) + direction relabel ==="
MISSING_TOTAL=0
for RUN in "${RUNS[@]}"; do
    OUT="$(out_dir "$RUN")/count_eval"
    mkdir -p "$OUT"
    "$YOLO_ENV/bin/python" baselines/box_pipeline/eval_infer.py \
        --infer_dir "$(out_dir "$RUN")/inference" \
        --split "$SPLIT" --split_key test --annotations_csv "$ANNOTATIONS_CSV" \
        --gt_up_col total_upstream_count_CVE --gt_dn_col total_downstream_count_CVE \
        --frame_counts_csv "$FRAME_COUNTS" --out_csv "$OUT/per_clip_vs_cve.csv" \
        > "$OUT/count_eval.log" 2>&1 || { echo "!! $RUN: eval_infer failed — see $OUT/count_eval.log" >&2; exit 6; }
    "$COUNTER_ENV/bin/python" scripts/fix_box_counts_upstream_direction.py "$OUT/per_clip_vs_cve.csv"
    M=$("$COUNTER_ENV/bin/python" -c "import pandas as pd; d = pd.read_csv('$OUT/per_clip_vs_cve_csv_direction.csv'); print(int((~d.adfg_exists.astype(bool)).sum()))")
    echo "--- $RUN: $(( $(wc -l < "$OUT/per_clip_vs_cve_csv_direction.csv") - 1 )) clips scored, $M without a track file"
    MISSING_TOTAL=$((MISSING_TOTAL + M))
done

echo "=== [$(ts)] CFC26-literal nMNE / nMANE (pooled + per camera), per arm ==="
PARTS=()
for A in "${ARMS[@]}"; do
    FILES=()
    for S in "${SEEDS[@]}"; do FILES+=("$(out_dir "$(run_name "$A" "$S")")/count_eval/per_clip_vs_cve_csv_direction.csv"); done
    PART="$INFER_ROOT/boxbudget_${TEST_TAG}_cfc26_metrics_${A}.csv"
    "$COUNTER_ENV/bin/python" scripts/score_box_pipeline_cfc26.py --label "boxbudget_${A}_on_${TEST_TAG}" \
        --out-csv "$PART" "${FILES[@]}"
    PARTS+=("$PART")
done
"$COUNTER_ENV/bin/python" - "$METRICS_CSV" "${PARTS[@]}" <<'PY'
import re, sys
import pandas as pd
out, parts = sys.argv[1], sys.argv[2:]
frames = []
for p in parts:
    d = pd.read_csv(p)
    d.insert(0, "arm", re.search(r"_metrics_(\w+)\.csv$", p).group(1))
    frames.append(d)
pd.concat(frames, ignore_index=True).to_csv(out, index=False)
print(f"wrote {out}")
PY

if [ "$MISSING_TOTAL" -eq 0 ]; then
    echo "[$(ts)] box budget ${TEST_TAG}: ${#RUNS[@]} detectors x $(wc -l < "$CLIPS_ALL") clips, every clip has a track file" | tee -a "$DONE_MARK"
    echo "=== [$(ts)] box budget ${TEST_TAG} done — per-detector CSVs under $INFER_ROOT/*_on_${TEST_TAG}/count_eval/ ==="
else
    echo "!! [$(ts)] $MISSING_TOTAL (detector, clip) pairs still have no track file after $PASSES passes — NOT writing $DONE_MARK; relaunch this script to retry them" >&2
    exit 5
fi
