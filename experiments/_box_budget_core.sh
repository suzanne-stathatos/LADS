#!/usr/bin/env bash
# Box budgets for the detect-then-track pipeline: how many boxes per track does it need?
# (Main text "Label value (boxes)"; Supp. Fig. 36.)
#
# Shared core of experiments/box_budget.sh, which runs it with --stage cfc26only. Arms:
#   crossing1   1 box / crossing track (the crossing frame)
#   around5     5 consecutive boxes / crossing track, the crossing frame third
#   uniform10 / uniform20 / uniform50 / uniform100   that many boxes / track, uniform in time, every track
# The full-label endpoint of the axis (every box) is the detector of experiments/cfc26_all_boxes_detector.sh,
# yolo_train/cfc26_kenai_3ch_yolov5s_2ep_seed{1,2,3}, already scored on both tests.
#
# Per arm and seed (the all-boxes detector's recipe, CFC26-paper detector: YOLOv5s, imgsz 896,
# batch 32, best.pt on mAP@0.5 over the arm's OWN val labels):
#   build     setup/build_cfc26_yolo_dataset_subsampled.py --arm <arm>
#             -> $LADS_WORK/yolo_datasets/cfc26_kenai_3ch_boxbudget_<arm>
#   train     setup/yolov5pypi_train.py, EPOCHS chosen so every arm sees the
#             same number of optimizer steps as the full-label 2-epoch run
#             (--steps, default 2 x ceil(144633/32) = 9040): a 2-epoch budget on
#             a 50x smaller label set would confound "fewer boxes" with "fewer
#             gradient steps".  Weights: yolo_train/cfc26_kenai_3ch_yolov5s_boxbudget_<arm>_seed<S>/weights/best.pt
#   cfc26test baselines/box_pipeline/cfc26_infer_count.py on the 247 CFC26 Kenai test clips (frames on
#             $LADS_AUX), scored vs crossings.csv
#             -> inference_results/<run>_on_CFC26test/per_clip_vs_crossings.csv
#   cve450    (not used by the paper) a chunked pass over an earlier 450-clip CVe test split: CFC26-order frames
#             built per chunk from mp4 (setup/build_cfc26order_frames.py), every run
#             inferred on the chunk, chunk deleted; scored with baselines/box_pipeline/eval_infer.py
#             and direction-corrected with scripts/fix_box_counts_upstream_direction.py
#             -> inference_results/<run>_on_v2CVE450/count_eval/per_clip_vs_cve_csv_direction.csv
#
# Usage:
#   experiments/_box_budget_core.sh --arm crossing1[,around5,uniform10]
#       [--stage build|train|cfc26test|cve450|cfc26only|all]   (default all;
#                cfc26only = build+train+cfc26test, the paper's stage set)
#       [--seeds 1,2,3] [--gpus 0,1] [--steps 9040]
#       [--chunk 32] [--build-jobs 6]                 (cve450 staging; cap build-jobs at ~6: ~26 GB RSS each)
#       [--wait-for-pattern '[s]am3_boxes_sliding_window']  (block cve450 until no such process runs)
#       [--dry-run]
# Every stage is resumable: runs whose outputs exist are skipped.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/envs.sh"
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

CFC26_ROOT="${CFC26_DATA}"
LAD_DATA_ROOT="${LADS_DATA}"
YOLO_ENV="${LADS_CONDA_ENVS}/fisheye-conda"     # yolov5 7.0.14 + fisheye
COUNTER_ENV="${LADS_CONDA_ENVS}/lads_env"   # frame builder, dataset builder
DATASETS="${LADS_WORK}/yolo_datasets"
FULL_MANIFEST="$DATASETS/cfc26_kenai_3ch/build_manifest.json"
YOLO_PROJECT="$REPO_ROOT/yolo_train"
YOLO_IMGSZ=896; YOLO_BATCH=32; YOLO_BASE_WEIGHTS="yolov5s.pt"
INFER_ROOT="$REPO_ROOT/inference_results"
SPLIT="data/splits/v2_daysplit_seed42.json"
STAGE_DIR="${LADS_WORK}/boxbudget_cve450_stage"
SWAPPED="$STAGE_DIR/frames_cfc26order"
LAD_STAGE="${LADS_WORK}/lad_test_stage"
ANNOTATIONS_CSV="$LAD_STAGE/annotations/Kenai_2021_Full_Season.csv"
FRAME_COUNTS="$INFER_ROOT/boxbudget_frame_counts.csv"
E3_FRAME_COUNTS="$INFER_ROOT/v2_allboxes_frame_counts.csv"

ARMS_CSV=""; STAGE="all"; SEEDS_CSV="1,2,3"; GPUS_CSV="0,1"; STEPS=""
CHUNK=32; BUILD_JOBS=6; WAIT_PATTERN=""; DRY_RUN=0
while [ "$#" -gt 0 ]; do
    case "$1" in
        --arm|--arms) ARMS_CSV="$2"; shift 2 ;;
        --stage) STAGE="$2"; shift 2 ;;
        --seeds) SEEDS_CSV="$2"; shift 2 ;;
        --gpu|--gpus) GPUS_CSV="$2"; shift 2 ;;
        --steps) STEPS="$2"; shift 2 ;;
        --chunk) CHUNK="$2"; shift 2 ;;
        --build-jobs) BUILD_JOBS="$2"; shift 2 ;;
        --wait-for-pattern) WAIT_PATTERN="$2"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) sed -n '/^# Usage:/,/^set -euo/p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown arg: $1" >&2; exit 2 ;;
    esac
done
[ -n "$ARMS_CSV" ] || { echo "--arm is required (crossing1|around5|uniform10, comma-separated)" >&2; exit 2; }
case "$STAGE" in build|train|cfc26test|cve450|cfc26only|all) ;;
    *) echo "bad --stage $STAGE" >&2; exit 2 ;; esac
IFS=',' read -r -a ARMS <<< "$ARMS_CSV"
IFS=',' read -r -a SEEDS <<< "$SEEDS_CSV"
IFS=',' read -r -a GPUS <<< "$GPUS_CSV"
for A in "${ARMS[@]}"; do
    case "$A" in crossing1|around5|uniform10|uniform20|uniform50|uniform100) ;;
        *) echo "unknown arm $A" >&2; exit 2 ;; esac
done

ts() { date -u '+%FT%TZ'; }
run() { if [ "$DRY_RUN" -eq 1 ]; then printf '  DRY-RUN $'; printf ' %q' "$@"; printf '\n'; else "$@"; fi; }
dataset_of() { echo "$DATASETS/cfc26_kenai_3ch_boxbudget_$1"; }
run_name() { echo "cfc26_kenai_3ch_yolov5s_boxbudget_$1_seed$2"; }
RUNS=()
for A in "${ARMS[@]}"; do for S in "${SEEDS[@]}"; do RUNS+=("$(run_name "$A" "$S")"); done; done

# steps budget = the full-label run's 2 epochs at batch 32
if [ -z "$STEPS" ]; then
    if [ -f "$FULL_MANIFEST" ]; then
        STEPS=$("$COUNTER_ENV/bin/python" -c "import json,math;n=json.load(open('$FULL_MANIFEST'))['splits']['train']['images'];print(2*math.ceil(n/$YOLO_BATCH))")
    else
        STEPS=9040
    fi
fi

wait_for_pattern() {
    [ -n "$WAIT_PATTERN" ] || return 0
    if pgrep -f "$WAIT_PATTERN" >/dev/null; then
        echo "--- [$(ts)] waiting for processes matching '$WAIT_PATTERN' to exit before $1 ..."
        while pgrep -f "$WAIT_PATTERN" >/dev/null; do sleep 300; done
        echo "--- [$(ts)] clear."
    fi
}

# Run `fn arg` for every arg, round-robin across GPUs, sequential within a GPU.
gpu_fanout() {
    local fn="$1"; shift
    local -a items=("$@") pids=()
    for gi in "${!GPUS[@]}"; do
        (
            for ((j = gi; j < ${#items[@]}; j += ${#GPUS[@]})); do
                "$fn" "${items[$j]}" "${GPUS[$gi]}"
            done
        ) &
        pids+=("$!")
    done
    local rc=0
    for p in "${pids[@]}"; do wait "$p" || rc=1; done
    return "$rc"
}

echo "=== [$(ts)] box budget: arms=${ARMS_CSV} seeds=${SEEDS_CSV} gpus=${GPUS_CSV} stage=${STAGE} steps=${STEPS} ==="
[ "$DRY_RUN" -eq 1 ] && echo "    [DRY-RUN] nothing below is executed"
mountpoint -q ${LADS_AUX} || { echo "${LADS_AUX} not mounted (CFC26 frames + MOT)" >&2; exit 3; }
"$YOLO_ENV/bin/python" -c "import yolov5, fisheye" 2>/dev/null || { echo "detector env broken: $YOLO_ENV" >&2; exit 3; }

# ---------------------------------------------------------------- build
stage_build() {
    for A in "${ARMS[@]}"; do
        echo "--- [$(ts)] build dataset for arm $A -> $(dataset_of "$A")"
        run "$COUNTER_ENV/bin/python" setup/build_cfc26_yolo_dataset_subsampled.py \
            --cfc26-root "$CFC26_ROOT" --arm "$A" --out-root "$(dataset_of "$A")" --jobs 8
    done
}

# ---------------------------------------------------------------- train
train_one() {   # run_name gpu
    local RUN="$1" G="$2"
    local A; A=$(echo "$RUN" | sed -E 's/.*_boxbudget_([a-z0-9]+)_seed[0-9]+$/\1/')
    local S; S=${RUN##*_seed}
    local DS; DS=$(dataset_of "$A")
    local W="$YOLO_PROJECT/$RUN/weights/best.pt"
    if [ -f "$W" ]; then echo "--- [$(ts)] $RUN: weights present, skip"; return 0; fi
    [ -f "$DS/build_manifest.json" ] || { echo "!! $RUN: dataset not built ($DS) — run --stage build" >&2; return 1; }
    local N_IMG EPOCHS
    N_IMG=$("$COUNTER_ENV/bin/python" -c "import json;print(json.load(open('$DS/build_manifest.json'))['splits']['train']['images'])")
    EPOCHS=$(( (STEPS + (N_IMG + YOLO_BATCH - 1) / YOLO_BATCH - 1) / ((N_IMG + YOLO_BATCH - 1) / YOLO_BATCH) ))
    mkdir -p "$YOLO_PROJECT/logs" "$YOLO_PROJECT/$RUN"
    echo "--- [$(ts)] $RUN: train on GPU $G — $N_IMG images, $EPOCHS epochs (~$STEPS steps @ batch $YOLO_BATCH)"
    # No CUDA_VISIBLE_DEVICES wrapper: yolov5's select_device() overwrites it
    # from --device (cfc26_all_boxes_detector.sh explains the trap).
    run "$YOLO_ENV/bin/python" setup/yolov5pypi_train.py \
        --data "$DS/data.yaml" --weights "$YOLO_BASE_WEIGHTS" \
        --epochs "$EPOCHS" --imgsz "$YOLO_IMGSZ" --batch-size "$YOLO_BATCH" \
        --project "$YOLO_PROJECT" --name "$RUN" --seed "$S" --device "$G" \
        --fitness mAP50 --exist-ok > "$YOLO_PROJECT/logs/$RUN.log" 2>&1 \
        || { echo "!! $RUN: training failed — see $YOLO_PROJECT/logs/$RUN.log" >&2; return 1; }
    [ "$DRY_RUN" -eq 1 ] || "$COUNTER_ENV/bin/python" - "$DS/build_manifest.json" "$YOLO_PROJECT/$RUN/boxbudget_budget.json" "$STEPS" "$EPOCHS" "$A" "$S" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
json.dump({"arm": sys.argv[5], "seed": int(sys.argv[6]), "steps_budget": int(sys.argv[3]),
           "epochs": int(sys.argv[4]), "batch": 32, "imgsz": 896,
           "train": m["splits"]["train"], "val": m["splits"]["val"],
           "selection": m["selection"], "val_selection": m["val_selection"]},
          open(sys.argv[2], "w"), indent=2)
PY
    echo "--- [$(ts)] $RUN: done"
}
stage_train() { gpu_fanout train_one "${RUNS[@]}"; }

# ---------------------------------------------------------------- cfc26test
cfc26test_one() {   # run_name gpu
    local RUN="$1" G="$2"
    local W="$YOLO_PROJECT/$RUN/weights/best.pt"
    local OUT="$INFER_ROOT/${RUN}_on_CFC26test"
    if [ -f "$OUT/per_clip_vs_crossings.csv" ]; then echo "--- [$(ts)] $RUN: CFC26 test scored, skip"; return 0; fi
    [ -f "$W" ] || { echo "!! $RUN: no weights at $W" >&2; return 1; }
    mkdir -p "$OUT"
    echo "--- [$(ts)] $RUN: CFC26 Kenai test detect+track on GPU $G -> $OUT"
    run env CUDA_VISIBLE_DEVICES="$G" "$YOLO_ENV/bin/python" baselines/box_pipeline/cfc26_infer_count.py \
        --checkpoint "$W" --output "$OUT" --split test > "$OUT/infer.log" 2>&1 \
        || { echo "!! $RUN: cfc26_infer_count failed — see $OUT/infer.log" >&2; return 1; }
    run "$YOLO_ENV/bin/python" baselines/box_pipeline/cfc26_eval_count.py --pred "$OUT/pred_counts.csv" \
        > "$OUT/count_eval.log" 2>&1 || { echo "!! $RUN: scoring failed" >&2; return 1; }
    [ "$DRY_RUN" -eq 1 ] || tail -n 12 "$OUT/count_eval.log"
}
stage_cfc26test() { gpu_fanout cfc26test_one "${RUNS[@]}"; }

# ---------------------------------------------------------------- cve450
cve450_infer_one() {   # run_name gpu   (uses $CHUNK_SPLIT, $CHUNK_ID, $SWAPPED from the caller)
    local RUN="$1" G="$2"
    run env CUDA_VISIBLE_DEVICES="$G" "$YOLO_ENV/bin/python" baselines/box_pipeline/infer.py \
        --checkpoint "$YOLO_PROJECT/$RUN/weights/best.pt" \
        --output "$INFER_ROOT/${RUN}_on_v2CVE450/inference" \
        --frames_root "$SWAPPED" --aris_jsons "$LAD_STAGE/aris_jsons" \
        --split "$CHUNK_SPLIT" --split_key test \
        > "$INFER_ROOT/boxbudget_cve450_logs/chunk_${CHUNK_ID}_${RUN}.log" 2>&1 \
        || { echo "!! $RUN chunk $CHUNK_ID: infer failed" >&2; return 1; }
}
stage_cve450() {
    mountpoint -q ${LADS_SCRATCH} || { echo "${LADS_SCRATCH} not mounted — no mp4s for the CVe-450 frames" >&2; exit 3; }
    for RUN in "${RUNS[@]}"; do
        [ -f "$YOLO_PROJECT/$RUN/weights/best.pt" ] || { echo "!! no weights for $RUN — train first" >&2; exit 3; }
    done
    echo "--- [$(ts)] stage aris_jsons + annotations for the v2 test bucket"
    run "$COUNTER_ENV/bin/python" setup/stage_lad_test_data.py \
        --split "$SPLIT" --split-key test --src "$LAD_DATA_ROOT" --dst "$LAD_STAGE"
    # the live annotations CSV is the source of truth (it carries the 2026-09-09 label fix)
    if ! cmp -s "$LAD_DATA_ROOT/annotations/Kenai_2021_Full_Season.csv" "$ANNOTATIONS_CSV"; then
        echo "--- staged annotations differ from the live CSV — refreshing the staged copy"
        run cp "$LAD_DATA_ROOT/annotations/Kenai_2021_Full_Season.csv" "$ANNOTATIONS_CSV"
    fi
    mkdir -p "$STAGE_DIR" "$INFER_ROOT/boxbudget_cve450_logs"
    [ -f "$FRAME_COUNTS" ] || { [ -f "$E3_FRAME_COUNTS" ] && cp "$E3_FRAME_COUNTS" "$FRAME_COUNTS"; } || true
    CLIPS_ALL="$STAGE_DIR/v2_test_clips.txt"
    "$COUNTER_ENV/bin/python" - "$SPLIT" "$CLIPS_ALL" <<'PY'
import json, sys
split = json.loads(open(sys.argv[1]).read())
with open(sys.argv[2], "w") as f:
    for r in split["test"]:
        f.write(f"{r['camera']}/{r['video_file'].rsplit('.', 1)[0]}\n")
print(f"{len(split['test'])} v2 test clips")
PY
    N_CHUNKS=$(( ($(wc -l < "$CLIPS_ALL") + CHUNK - 1) / CHUNK ))
    echo "--- [$(ts)] chunked detect+track: $N_CHUNKS chunks of <= $CHUNK clips x ${#RUNS[@]} runs on GPUs ${GPUS_CSV}"
    for ((c = 0; c < N_CHUNKS; c++)); do
        CHUNK_ID=$c
        CHUNK_FILE="$STAGE_DIR/chunk_${c}.txt"
        sed -n "$((c * CHUNK + 1)),$(((c + 1) * CHUNK))p" "$CLIPS_ALL" > "$CHUNK_FILE"
        ALL_DONE=1
        while IFS=/ read -r CAM STEM; do
            for RUN in "${RUNS[@]}"; do
                [ -e "$INFER_ROOT/${RUN}_on_v2CVE450/inference/$CAM/$STEM" ] || ALL_DONE=0
            done
        done < "$CHUNK_FILE"
        if [ "$ALL_DONE" -eq 1 ]; then echo "--- chunk $c/$N_CHUNKS already inferred for every run — skip"; continue; fi
        CHUNK_SPLIT="$STAGE_DIR/chunk_${c}_split.json"
        "$COUNTER_ENV/bin/python" - "$SPLIT" "$CHUNK_FILE" "$CHUNK_SPLIT" <<'PY'
import json, sys
split = json.loads(open(sys.argv[1]).read())
keep = {tuple(l.strip().split("/", 1)) for l in open(sys.argv[2]) if l.strip()}
json.dump({"test": [r for r in split["test"]
                    if (r["camera"], r["video_file"].rsplit(".", 1)[0]) in keep]}, open(sys.argv[3], "w"))
PY
        echo "--- [$(ts)] chunk $c/$N_CHUNKS: build CFC26-order frames from mp4 ($BUILD_JOBS jobs)"
        run rm -rf "$SWAPPED"
        run xargs -P "$BUILD_JOBS" -I{} "$COUNTER_ENV/bin/python" setup/build_cfc26order_frames.py \
            --mp4-root "$LAD_DATA_ROOT/mp4" --out-root "$SWAPPED" --clips {} < "$CHUNK_FILE"
        if [ "$DRY_RUN" -eq 0 ]; then
            while IFS=/ read -r CAM STEM; do
                N=$(find "$SWAPPED/$CAM/$STEM" -maxdepth 1 -name '*.jpg' 2>/dev/null | wc -l)
                [ "$N" -gt 0 ] || { echo "!! no frames built for $CAM/$STEM" >&2; exit 4; }
                grep -q "^$CAM,$STEM," "$FRAME_COUNTS" 2>/dev/null || echo "$CAM,$STEM,$N" >> "$FRAME_COUNTS"
            done < "$CHUNK_FILE"
        fi
        echo "--- [$(ts)] chunk $c/$N_CHUNKS: detect+track ${#RUNS[@]} runs"
        gpu_fanout cve450_infer_one "${RUNS[@]}" || exit 5
        run rm -rf "$SWAPPED" "$CHUNK_SPLIT"
    done
    echo "--- [$(ts)] score vs CVe (450 clips) + direction correction"
    for RUN in "${RUNS[@]}"; do
        OUT="$INFER_ROOT/${RUN}_on_v2CVE450/count_eval"
        mkdir -p "$OUT"
        run "$YOLO_ENV/bin/python" baselines/box_pipeline/eval_infer.py \
            --infer_dir "$INFER_ROOT/${RUN}_on_v2CVE450/inference" \
            --split "$SPLIT" --split_key test --annotations_csv "$ANNOTATIONS_CSV" \
            --gt_up_col total_upstream_count_CVE --gt_dn_col total_downstream_count_CVE \
            --frame_counts_csv "$FRAME_COUNTS" --out_csv "$OUT/per_clip_vs_cve.csv" \
            > "$OUT/count_eval.log" 2>&1 || { echo "!! $RUN: eval_infer failed" >&2; exit 6; }
        run "$COUNTER_ENV/bin/python" scripts/fix_box_counts_upstream_direction.py "$OUT/per_clip_vs_cve.csv"
    done
}

case "$STAGE" in
    build) stage_build ;;
    train) stage_train ;;
    cfc26test) stage_cfc26test ;;
    cfc26only) stage_build; stage_train; stage_cfc26test ;;   # CFC26 Kenai only, no CVe-450
    cve450) wait_for_pattern cve450; stage_cve450 ;;
    all) stage_build; stage_train; stage_cfc26test; wait_for_pattern cve450; stage_cve450 ;;
esac
echo "=== [$(ts)] box budget done (stage=$STAGE, arms=$ARMS_CSV) ==="
echo "    plot: $COUNTER_ENV/bin/python plots/cfc26_analysis/plot_nmne_vs_boxes.py"
