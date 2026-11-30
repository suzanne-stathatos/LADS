#!/usr/bin/env bash
# The all-boxes detector: YOLOv5s trained on every box of CFC26 Kenai (2018), three seeds, two
# epochs (the CFC26 paper's recipe). It is the detector of the "YOLOv5 + ByteTrack" row of Fig. 4 /
# Tab. 7 and the "all" point of Fig. 36. Runs locally on one GPU.
#
#   train : the 951 CFC26 Kenai training clips, 3-channel frames + MOT boxes
#   val   : the 221 CFC26 Kenai validation clips, checkpoint selected on mAP@0.5
#   out   : yolo_train/cfc26_kenai_3ch_yolov5s_2ep_seed<S>/weights/best.pt
#
# experiments/box_pipeline_on_lads.sh then runs these checkpoints on the LADS test set, and
# experiments/box_budget.sh trains the same detector on fewer boxes per track.
#
# Usage:
#   bash experiments/cfc26_all_boxes_detector.sh [options]
#     --seeds 1,2,3   seeds                                        (default: 1,2,3)
#     --gpu N         GPU to train on                              (default: 0)
#     --skip-build    reuse the YOLO dataset; skip seeds whose weights exist
#     --dry-run       preflight + print every command, run nothing
#
# Log: results/local_logs/cfc26_all_boxes_detector.log
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/envs.sh"
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# ---- config -----------------------------------------------------------------
CFC26_ROOT="${CFC26_DATA}"
# Must be a symlink-capable fs -- the dataset is ~170k symlinks and $CFC26_ROOT
# is exFAT, which supports none. Deliberately on the internal NVMe, not on a USB
# volume: two SanDisk Extreme 55DDs on this box surprise-disconnected under load
# within 24h (sda 2026-08-11 19:32, sdc 2026-08-12 10:21, both
# "device not accepting address" -> ext4 journal abort / exFAT read-only).
# The dataset is only ~170k symlinks + ~35MB of labels, so keeping it local
# removes one USB dependency from the run for almost no disk cost. The frames it
# points AT still live on $CFC26_ROOT (USB) -- unavoidable, that is where they
# are -- but there is no reason to stack a second flaky volume on top.
YOLO_DATASET="${LADS_WORK}/yolo_datasets/cfc26_kenai_3ch"
YOLO_ENV="${LADS_CONDA_ENVS}/fisheye-conda"   # has yolov5 7.0.14 + fisheye
YOLO_PROJECT="${REPO_ROOT}/yolo_train"
YOLO_EPOCHS=2                       # CFC26 paper recipe
YOLO_IMGSZ=896
YOLO_BATCH=32
YOLO_BASE_WEIGHTS="yolov5s.pt"
OUT_DIR="${REPO_ROOT}/results/local_logs"

# ---- args -------------------------------------------------------------------
SEEDS_ARG="1,2,3"
GPU=0
SKIP_BUILD=0
DRY_RUN=0
while [ "$#" -gt 0 ]; do
    case "$1" in
        --seeds) SEEDS_ARG="$2"; shift 2 ;;
        --seeds=*) SEEDS_ARG="${1#--seeds=}"; shift ;;
        --gpu) GPU="$2"; shift 2 ;;
        --skip-build) SKIP_BUILD=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) sed -n '/^# Usage:/,/^# Log:/p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown arg: $1" >&2; exit 2 ;;
    esac
done
IFS=',' read -r -a SEEDS <<< "$SEEDS_ARG"

mkdir -p "$OUT_DIR"
ts() { date -u '+%FT%TZ'; }
if [ "$DRY_RUN" -eq 1 ]; then MODE="[DRY-RUN] "; else MODE=""; fi

# `run` is the single choke point for --dry-run: every side-effecting command in
# this script goes through it, so a dry run is guaranteed to mutate nothing.
run() {
    if [ "$DRY_RUN" -eq 1 ]; then
        printf '  DRY-RUN $'; printf ' %q' "$@"; printf '\n'
    else
        "$@"
    fi
}

# =============================================================================
# PREFLIGHT — fail loudly and completely before anything expensive starts.
# =============================================================================
echo "=== [$(ts)] preflight ==="
FATAL=0
fail() { echo "  [FATAL] $*"; FATAL=1; }
ok()   { echo "  [ok]    $*"; }

# --- the CFC26 dataset --------------------------------------------------------
if [ ! -d "$CFC26_ROOT/splits" ]; then
    fail "no CFC26 dataset at $CFC26_ROOT (set CFC26_DATA)"
else
    N_TR=$(cat "$CFC26_ROOT"/splits/kenai-*-stratum*/train.txt 2>/dev/null | grep -cv '^\s*$' || echo 0)
    N_VA=$(cat "$CFC26_ROOT"/splits/kenai-*-stratum*/val.txt   2>/dev/null | grep -cv '^\s*$' || echo 0)
    [ "$N_TR" = "951" ] || fail "CFC26 Kenai train union is $N_TR clips, expected 951"
    [ "$N_VA" = "221" ] || fail "CFC26 Kenai val union is $N_VA clips, expected 221"
    [ "$N_TR" = "951" ] && [ "$N_VA" = "221" ] && ok "CFC26 Kenai: 951 train / 221 val clips"
    [ -d "$CFC26_ROOT/frames/3_channel" ] || fail "missing $CFC26_ROOT/frames/3_channel"
    [ -d "$CFC26_ROOT/mot" ] || fail "missing $CFC26_ROOT/mot"
fi

# --- env ----------------------------------------------------------------------
"$YOLO_ENV/bin/python" -c "import yolov5, fisheye, torch; assert torch.cuda.is_available()" 2>/dev/null \
    && ok "detector env ok (fisheye-conda, yolov5+fisheye+cuda)" || fail "detector env broken: $YOLO_ENV"
# The YOLO dataset is ~170k symlinks, so the target fs must support them.
# Report the REAL errno: this probe once swallowed an ENOENT (the parent's
# whole volume had silently unmounted) and reported it as "does not support
# symlinks (exFAT?)", which sends you looking at filesystem type when the
# actual problem is a drive that fell off the bus.
YD_PARENT="$(dirname "$YOLO_DATASET")"
mkdir -p "$YD_PARENT" 2>/dev/null || true
if [ ! -d "$YD_PARENT" ]; then
    fail "$YD_PARENT does not exist and could not be created — is its volume mounted?"
else
    LN_ERR=$(ln -s /etc/hostname "$YD_PARENT/.__symlink_probe" 2>&1) && LN_RC=0 || LN_RC=$?
    if [ "$LN_RC" -eq 0 ]; then
        rm -f "$YD_PARENT/.__symlink_probe"; ok "$YD_PARENT supports symlinks"
    else
        fail "cannot create a symlink in $YD_PARENT: ${LN_ERR#ln: }"
        YD_REAL="$(readlink -f "$YD_PARENT" 2>/dev/null)"
        [ -n "$YD_REAL" ] && [ "$YD_REAL" != "$YD_PARENT" ] && \
            fail "  -> resolves to $YD_REAL (a parent component is a symlink)"
        case "$LN_ERR" in
            *"Operation not permitted"*) fail "  -> exFAT/FAT cannot store symlinks; pick an ext4 path" ;;
            *"Read-only file system"*)   fail "  -> volume remounted read-only (I/O errors?); check journalctl -k" ;;
            *"No such file"*)            fail "  -> parent vanished mid-check; its volume likely just unmounted" ;;
        esac
    fi
fi

# --- GPU ----------------------------------------------------------------------
if ! command -v nvidia-smi >/dev/null 2>&1; then
    fail "nvidia-smi not found"
else
    N_GPU=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
    ok "$N_GPU GPU(s) visible"
    [ "$GPU" -lt "$N_GPU" ] || fail "--gpu $GPU out of range"
fi

if [ "$FATAL" -ne 0 ]; then
    echo
    echo "=== preflight FAILED — nothing was run ==="
    exit 1
fi
echo "=== preflight passed ==="
echo

# =============================================================================
# 1. the YOLO dataset: CFC26 Kenai 3-channel frames + MOT boxes
# =============================================================================
train_all() {
    if [ "$SKIP_BUILD" -eq 1 ]; then
        echo "--- 1. --skip-build: reusing $YOLO_DATASET"
    else
        echo "--- 1. building YOLO dataset from CFC26 kenai splits + MOT gt"
        run "$YOLO_ENV/bin/python" setup/build_cfc26_yolo_dataset.py \
            --cfc26-root "$CFC26_ROOT" \
            --out-root "$YOLO_DATASET" \
            --jobs 8
    fi


    # =========================================================================
    # 2. per seed: train
    # =========================================================================
    for SEED in "${SEEDS[@]}"; do
        RUN_NAME="cfc26_kenai_3ch_yolov5s_${YOLO_EPOCHS}ep_seed${SEED}"
        WEIGHTS="$YOLO_PROJECT/$RUN_NAME/weights/best.pt"

        echo
        echo "--- [$(ts)] 2. train detector seed=$SEED on GPU $GPU ($RUN_NAME)"
        if [ -f "$WEIGHTS" ] && [ "$SKIP_BUILD" -eq 1 ]; then
            echo "    weights present, --skip-build: $WEIGHTS"
        else
            # yolov5pypi_train.py patches torch>=2.6 weights_only and numpy>=2
            # np.trapz before calling yolov5.train.main -- both crash otherwise.
            # --fitness mAP50 reweights yolov5's checkpoint-selection fitness
            # from its default [0, 0, 0.1, 0.9] over [P, R, mAP50, mAP50-95]
            # (effectively mAP50-95) to [0, 0, 1, 0], so best.pt is the best
            # mAP@0.5 epoch on the 221-clip val.
            # NO `env CUDA_VISIBLE_DEVICES=` wrapper here, unlike most
            # launchers: yolov5's select_device() does
            # os.environ['CUDA_VISIBLE_DEVICES'] = device (torch_utils.py:117),
            # which OVERWRITES whatever we set and silently drags training onto
            # the wrong card. Pass the physical index as --device and let yolov5
            # set the variable itself. (/proc/PID/environ still shows the
            # exec-time value, so this hides from the obvious check.)
            run "$YOLO_ENV/bin/python" setup/yolov5pypi_train.py \
                    --data "$YOLO_DATASET/data.yaml" \
                    --weights "$YOLO_BASE_WEIGHTS" \
                    --epochs "$YOLO_EPOCHS" \
                    --imgsz "$YOLO_IMGSZ" \
                    --batch-size "$YOLO_BATCH" \
                    --project "$YOLO_PROJECT" \
                    --name "$RUN_NAME" \
                    --seed "$SEED" \
                    --device "$GPU" \
                    --fitness mAP50 \
                    --exist-ok
        fi
    done
    echo "=== ${MODE}[$(ts)] done — weights under $YOLO_PROJECT/cfc26_kenai_3ch_yolov5s_${YOLO_EPOCHS}ep_seed*/weights/best.pt ==="
}

train_all 2>&1 | tee "$OUT_DIR/cfc26_all_boxes_detector.log"
exit "${PIPESTATUS[0]}"
