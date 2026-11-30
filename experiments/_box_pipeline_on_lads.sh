#!/usr/bin/env bash
# The detect-then-track baseline (YOLOv5 + ByteTrack, trained on CFC26 Kenai 2018 boxes), inference
# only, on the test clips of a LADS split. Shared pipeline; the paper's call is
# experiments/box_pipeline_on_lads.sh (--split data/splits/daysplit_seed42.json --tag v3_allboxes).
#
# Model (already trained, nothing here trains):
#   YOLOv5s, CFC26 Kenai 2018 3-channel frames + MOT boxes, the CFC26 paper's 2-epoch recipe,
#   imgsz 896, checkpoint selected on mAP@0.5 over the CFC26 Kenai validation clips. Weights:
#     yolo_train/cfc26_kenai_3ch_yolov5s_2ep_seed{1,2,3}/weights/best.pt
#   (trained by experiments/cfc26_all_boxes_detector.sh)
#
# Pipeline per clip: frames -> fisheye detection+tracking (baselines/box_pipeline/infer.py,
# yolov5 7.0.14 + fisheye tracker) -> center-line crossing counts scored
# against CVe (baselines/box_pipeline/eval_infer.py; count_tracks_eval.py is the alternate
# scorer over tracks.txt) -> direction relabel
# (scripts/fix_box_counts_upstream_direction.py; baselines/box_pipeline/infer.py takes Up/Down
# from the ARIS sidecar, which disagrees with the annotation CSV — and so
# with CVe — on most RightNear/RightFar clips) -> CFC26-literal nMNE/nMANE
# (scripts/score_box_pipeline_cfc26.py).
#
# CHANNEL ORDER: CFC26 trains on [L1, bg-sub, raw]; LAD raw_bs_l1 stores
# [raw, bg-sub, L1], so test frames are channel-reversed before inference
# (setup/swap_3ch_channel_order.py). The 100-clip stage of row 6c measured
# 108 GB — a 450-clip stage (~490 GB) cannot fit on the NVMe, so this runner
# stages in CHUNKS: build a chunk, run all seeds' inference on it, delete it.
# Two chunk buffers alternate, so chunk c+1 builds on the CPU while chunk c is
# on the GPU (the two cost about the same, so this nearly halves wall clock).
#
# Usage:
#   experiments/_box_pipeline_on_lads.sh [--split PATH] [--tag NAME]
#       [--reuse-from TAG] [--seeds 1,2,3] [--chunk 8] [--gpus 0,1] [--build-jobs 8]
#
#   --split       split JSON; its `test` key is the bucket (default daysplit_seed42)
#   --tag         names every output (default v3_allboxes): inference_results/<tag>_box_seed<S>,
#                 <tag>_frame_counts.csv, <tag>_logs/, $LADS_WORK/<tag>_stage
#   --reuse-from  another run's tag; clips this bucket shares with it are symlinked
#                 instead of re-inferred. Exact, not an approximation: frames are
#                 rebuilt deterministically from the same mp4 and the tracker is
#                 deterministic, so the same clip + same checkpoint = the same tracks.
#   --gpus        round-robin over seeds; repeat a device to stack seeds on it
#                 (e.g. --gpus 1,1,1 = all three seeds concurrently on GPU 1).
#
# Frames are built per chunk straight from each clip's mp4 (setup/build_cfc26order_frames.py,
# an in-RAM replica of the disk pipeline behind CVe-TE-100's frames), because only 100 LAD
# clips ever had native raw_bs_l1 frames and a whole bucket would not fit on disk. Each chunk's
# frames are deleted after inference; their frame counts are kept for WRAE weighting.
# Each build job holds a whole clip in RAM three times over (raw, bg-sub, L1): ~25 GB
# on the long clips, so --build-jobs is a memory budget, not a core count.
# Outputs:
#   inference_results/<tag>_box_seed{S}/inference/   (tracks per clip)
#   inference_results/<tag>_box_seed{S}/count_eval/per_clip_vs_cve.csv
#   inference_results/<tag>_box_seed{S}/count_eval/per_clip_vs_cve_csv_direction.csv  <- score this one
#   inference_results/<tag>_cfc26_metrics.csv        (pooled + per camera, seeds and mean)
# Resumable: chunks whose clips already have inference output are skipped.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/envs.sh"
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

SPLIT="data/splits/daysplit_seed42.json"
TAG="v3_allboxes"
REUSE_FROM=""
YOLO_ENV="${LADS_CONDA_ENVS}/fisheye-conda"
COUNTER_ENV="${LADS_CONDA_ENVS}/lads_env"
LAD_DATA_ROOT="${LADS_DATA}"
FRAMES_NATIVE="$LAD_DATA_ROOT/raw_bs_l1"            # [raw, bg-sub, L1]
LAD_STAGE="${LADS_WORK}/lad_test_stage"       # aris_jsons + annotations csv
ANNOTATIONS_CSV="$LAD_STAGE/annotations/Kenai_2021_Full_Season.csv"
INFER_ROOT="$REPO_ROOT/inference_results"

SEEDS_CSV="1,2,3"; CHUNK=8; GPUS_CSV=0; BUILD_JOBS=8
while [ "$#" -gt 0 ]; do
    case "$1" in
        --split) SPLIT="$2"; shift 2 ;;
        --tag) TAG="$2"; shift 2 ;;
        --reuse-from) REUSE_FROM="$2"; shift 2 ;;
        --seeds) SEEDS_CSV="$2"; shift 2 ;;
        --chunk) CHUNK="$2"; shift 2 ;;
        --gpu|--gpus) GPUS_CSV="$2"; shift 2 ;;
        --build-jobs) BUILD_JOBS="$2"; shift 2 ;;
        -h|--help) sed -n '/^# Usage:/,/^set -euo/p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown arg: $1" >&2; exit 2 ;;
    esac
done
IFS=',' read -r -a SEEDS <<< "$SEEDS_CSV"
IFS=',' read -r -a GPU_LIST <<< "$GPUS_CSV"

STAGE="${LADS_WORK}/${TAG}_stage"             # NVMe; two chunk buffers live here briefly
FRAME_COUNTS="$INFER_ROOT/${TAG}_frame_counts.csv"
LOG_DIR="$INFER_ROOT/${TAG}_logs"

[ -f "$SPLIT" ] || { echo "no such split: $SPLIT" >&2; exit 2; }
for S in "${SEEDS[@]}"; do
    W="yolo_train/cfc26_kenai_3ch_yolov5s_2ep_seed${S}/weights/best.pt"
    [ -f "$W" ] || { echo "missing detector checkpoint: $W (train via cfc26_all_boxes_detector.sh EXP 2)" >&2; exit 3; }
done
mountpoint -q ${LADS_SCRATCH} || { echo "${LADS_SCRATCH} not mounted — raw frames unavailable" >&2; exit 3; }

ts() { date -u '+%FT%TZ'; }
# A frame build that outlives this script would sit on 25 GB of RAM per job with
# nothing to hand it to (it happened: 12 jobs OOM-killed the runner, the survivors
# kept building). Anything still working for this tag goes when the script does.
on_exit() {
    local rc=$?
    trap - EXIT INT TERM
    if [ "$rc" -ne 0 ]; then
        pkill -f "build_cfc26order_frames.py .*$STAGE" 2>/dev/null || true
        pkill -f "baselines/box_pipeline/infer.py .*${TAG}_box_seed" 2>/dev/null || true
    fi
    exit "$rc"
}
trap on_exit EXIT INT TERM

echo "=== [$(ts)] box pipeline: tag=$TAG split=$SPLIT seeds=$SEEDS_CSV gpus=$GPUS_CSV chunk=$CHUNK ==="

echo "=== [0] stage aris_jsons + annotations for the $TAG test bucket ==="
"$COUNTER_ENV/bin/python" setup/stage_lad_test_data.py \
    --split "$SPLIT" --split-key test \
    --src "$LAD_DATA_ROOT" --dst "$LAD_STAGE"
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

# ---- reuse: symlink clips another run already inferred with the same checkpoints
if [ -n "$REUSE_FROM" ]; then
    echo "=== [0b] reuse inference from tag '$REUSE_FROM' where the buckets overlap ==="
    REUSE_FRAME_COUNTS="$INFER_ROOT/${REUSE_FROM}_frame_counts.csv"
    for S in "${SEEDS[@]}"; do
        SRC="$INFER_ROOT/${REUSE_FROM}_box_seed${S}/inference"
        DST="$INFER_ROOT/${TAG}_box_seed${S}/inference"
        [ -d "$SRC" ] || { echo "--- seed $S: no $SRC — nothing to reuse"; continue; }
        N=0
        while IFS=/ read -r CAM STEM; do
            [ -n "${STEM:-}" ] || continue
            [ -f "$SRC/$CAM/$STEM/FCe_$STEM.txt" ] || continue
            if [ -e "$DST/$CAM/$STEM" ]; then continue; fi
            mkdir -p "$DST/$CAM"
            ln -s "$SRC/$CAM/$STEM" "$DST/$CAM/$STEM"
            N=$((N + 1))
        done < "$CLIPS_ALL"
        echo "--- seed $S: linked $N clips from $REUSE_FROM"
    done
    if [ -f "$REUSE_FRAME_COUNTS" ]; then
        touch "$FRAME_COUNTS"
        while IFS=/ read -r CAM STEM; do
            [ -n "${STEM:-}" ] || continue
            if grep -q "^$CAM,$STEM," "$FRAME_COUNTS"; then continue; fi
            grep -m1 "^$CAM,$STEM," "$REUSE_FRAME_COUNTS" >> "$FRAME_COUNTS" || true
        done < "$CLIPS_ALL"
        echo "--- frame counts carried over: $(wc -l < "$FRAME_COUNTS") rows"
    fi
fi

# Work list: clips still missing tracks for at least one seed. baselines/box_pipeline/infer.py
# rmtree's an output dir it finds, which fails on a reuse symlink, so a clip
# that has to be re-inferred loses its links here.
CLIPS_TODO="$STAGE/test_clips_todo.txt"
"$COUNTER_ENV/bin/python" - "$CLIPS_ALL" "$CLIPS_TODO" "$INFER_ROOT" "$TAG" "$SEEDS_CSV" <<'PY'
import os, sys
clips_all, clips_todo, infer_root, tag, seeds_csv = sys.argv[1:6]
seeds = [s for s in seeds_csv.split(",") if s]
todo, done = [], 0
for line in open(clips_all):
    line = line.strip()
    if not line:
        continue
    cam, stem = line.split("/", 1)
    dirs = [os.path.join(infer_root, f"{tag}_box_seed{s}", "inference", cam, stem) for s in seeds]
    if all(os.path.exists(os.path.join(d, f"FCe_{stem}.txt")) for d in dirs):
        done += 1
        continue
    for d in dirs:
        if os.path.islink(d):
            os.unlink(d)
    todo.append(line)
open(clips_todo, "w").write("".join(l + "\n" for l in todo))
print(f"{len(todo)} clips to infer, {done} already have tracks for every seed")
PY

N_CHUNKS=$(( ($(wc -l < "$CLIPS_TODO") + CHUNK - 1) / CHUNK ))

# Frames for chunk c live in buffer c%2, so chunk c+1 can be built while chunk c
# is on the GPU. Each build job holds a whole clip's frames in RAM three times
# over (raw, bg-sub, L1) — 25 GB on the long 10-minute clips, not the ~4 GB a
# short one suggests — so --build-jobs is a memory budget: keep
# BUILD_JOBS * 25 GB clear of whatever else is on the box.
buf() { echo "$STAGE/frames_buf$(( $1 % 2 ))"; }
chunk_file() { echo "$STAGE/chunk_${1}.txt"; }

build_chunk() {   # chunk index -> frames in $(buf c), n_frames rows in $FRAME_COUNTS
    local c="$1" dir file N CLIP
    local -a retry=()
    dir="$(buf "$c")"; file="$(chunk_file "$c")"
    sed -n "$((c * CHUNK + 1)),$(((c + 1) * CHUNK))p" "$CLIPS_TODO" > "$file"
    echo "--- [$(ts)] chunk $c/$N_CHUNKS: build CFC26-order frames from mp4 -> $dir ($BUILD_JOBS jobs)"
    rm -rf "$dir"
    xargs -P "$BUILD_JOBS" -I{} "$COUNTER_ENV/bin/python" setup/build_cfc26order_frames.py \
        --mp4-root "$LAD_DATA_ROOT/mp4" --out-root "$dir" --clips {} < "$file" || true
    # a clip the kernel OOM-killed comes back empty: retry those serially before failing
    while IFS= read -r CLIP; do
        [ -n "$CLIP" ] || continue
        N=$(find "$dir/$CLIP" -maxdepth 1 -name '*.jpg' 2>/dev/null | wc -l)
        [ "$N" -gt 0 ] || retry+=("$CLIP")
    done < "$file"
    if [ "${#retry[@]}" -gt 0 ]; then
        echo "--- [$(ts)] chunk $c: ${#retry[@]} clip(s) came back empty — retrying one at a time"
        for CLIP in "${retry[@]}"; do
            "$COUNTER_ENV/bin/python" setup/build_cfc26order_frames.py \
                --mp4-root "$LAD_DATA_ROOT/mp4" --out-root "$dir" --clips "$CLIP"
        done
    fi
    while IFS=/ read -r CAM STEM; do
        [ -n "${STEM:-}" ] || continue
        N=$(find "$dir/$CAM/$STEM" -maxdepth 1 -name '*.jpg' 2>/dev/null | wc -l)
        [ "$N" -gt 0 ] || { echo "!! no frames built for $CAM/$STEM" >&2; return 4; }
        grep -q "^$CAM,$STEM," "$FRAME_COUNTS" 2>/dev/null || echo "$CAM,$STEM,$N" >> "$FRAME_COUNTS"
    done < "$file"
}

infer_chunk() {   # chunk index: every seed over the frames in $(buf c)
    local c="$1" dir file chunk_split S G i p
    local -a PIDS=()
    dir="$(buf "$c")"; file="$(chunk_file "$c")"; chunk_split="$STAGE/chunk_${c}_split.json"
    "$COUNTER_ENV/bin/python" - "$SPLIT" "$file" "$chunk_split" <<'CHUNKSPLIT'
import json, sys
split = json.loads(open(sys.argv[1]).read())
keep = {tuple(l.strip().split("/", 1)) for l in open(sys.argv[2]) if l.strip()}
test = [r for r in split["test"]
        if (r["camera"], r["video_file"].rsplit(".", 1)[0]) in keep]
json.dump({"test": test}, open(sys.argv[3], "w"))
CHUNKSPLIT
    # seeds in parallel, one per --gpus slot
    for i in "${!SEEDS[@]}"; do
        S="${SEEDS[$i]}"; G="${GPU_LIST[$(( i % ${#GPU_LIST[@]} ))]}"
        echo "--- [$(ts)] chunk $c/$N_CHUNKS: detect+track seed=$S on GPU $G"
        env CUDA_VISIBLE_DEVICES="$G" "$YOLO_ENV/bin/python" baselines/box_pipeline/infer.py \
            --checkpoint "yolo_train/cfc26_kenai_3ch_yolov5s_2ep_seed${S}/weights/best.pt" \
            --output "$INFER_ROOT/${TAG}_box_seed${S}/inference" \
            --frames_root "$dir" \
            --aris_jsons "$LAD_STAGE/aris_jsons" \
            --split "$chunk_split" \
            --split_key test > "$LOG_DIR/chunk_${c}_seed${S}.log" 2>&1 &
        PIDS+=("$!")
        if [ "${#PIDS[@]}" -eq "${#GPU_LIST[@]}" ]; then
            for p in "${PIDS[@]}"; do wait "$p"; done
            PIDS=()
        fi
    done
    for p in "${PIDS[@]}"; do wait "$p"; done
    rm -rf "$dir" "$chunk_split"
}

echo "=== chunked detect+track: $N_CHUNKS chunks of <= $CHUNK clips, seeds ${SEEDS_CSV} ==="
if [ "$N_CHUNKS" -gt 0 ]; then
    build_chunk 0
    for ((c = 0; c < N_CHUNKS; c++)); do
        BUILD_PID=""
        if [ "$((c + 1))" -lt "$N_CHUNKS" ]; then
            build_chunk "$((c + 1))" & BUILD_PID="$!"   # next chunk's frames while this one is on the GPU
        fi
        infer_chunk "$c"
        if [ -n "$BUILD_PID" ]; then
            wait "$BUILD_PID" || { echo "!! chunk $((c + 1)): frame build failed" >&2; exit 4; }
        fi
    done
fi

echo "=== [$(ts)] score vs CVe (per seed) + direction relabel ==="
for S in "${SEEDS[@]}"; do
    OUT="$INFER_ROOT/${TAG}_box_seed${S}/count_eval"
    mkdir -p "$OUT"
    "$YOLO_ENV/bin/python" baselines/box_pipeline/eval_infer.py \
        --infer_dir "$INFER_ROOT/${TAG}_box_seed${S}/inference" \
        --split "$SPLIT" --split_key test \
        --annotations_csv "$ANNOTATIONS_CSV" \
        --gt_up_col total_upstream_count_CVE \
        --gt_dn_col total_downstream_count_CVE \
        --frame_counts_csv "$FRAME_COUNTS" \
        --out_csv "$OUT/per_clip_vs_cve.csv"
    "$COUNTER_ENV/bin/python" scripts/fix_box_counts_upstream_direction.py "$OUT/per_clip_vs_cve.csv"
done

echo "=== [$(ts)] CFC26-literal nMNE / nMANE (pooled + per camera) ==="
"$COUNTER_ENV/bin/python" scripts/score_box_pipeline_cfc26.py \
    --out-csv "$INFER_ROOT/${TAG}_cfc26_metrics.csv" \
    "$INFER_ROOT/${TAG}"_box_seed*/count_eval/per_clip_vs_cve_csv_direction.csv

echo "=== [$(ts)] box pipeline ($TAG) done — per-seed CSVs under $INFER_ROOT/${TAG}_box_seed*/count_eval/ ==="
