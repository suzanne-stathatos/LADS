#!/usr/bin/env bash
# Build CFC26-channel-order frames for LAD clips by running the REAL five-stage
# pipeline (dataset/prepare_3ch_val.sh + setup/swap_3ch_channel_order.py) one
# clip at a time in a scratch dir, keeping only the final frames.
#
# Why not the in-memory replica (setup/build_cfc26order_frames.py): it produces
# visibly different pixels (mean |diff| ~4/255) and, on the one clip tested,
# a different detection (0/0 vs the reference 1/1). Frames that reach the
# detector must come off the same pipeline as CVe-TE-100's, or the TE-533 column
# measures preprocessing as much as test-set composition.
#
# Per clip this writes ~20 GB to $WORK (raw + bs + l1 + 3ch), then deletes it,
# keeping only ~156 MB of swapped frames in $OUT. Point WORK at node-local disk.
#
# Usage:
#   CLIP_LIST=clips.txt MP4_ROOT=... OUT=... WORK=... PY=python \
#     bash setup/build_lad_frames_faithful.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

CLIP_LIST="${CLIP_LIST:?set CLIP_LIST (one Camera/stem per line)}"
MP4_ROOT="${MP4_ROOT:?set MP4_ROOT}"
OUT="${OUT:?set OUT (final CFC26-order frames)}"
WORK="${WORK:-/tmp/lad_frames_work.$$}"
PY="${PY:-python}"

mkdir -p "$OUT" "$WORK"

while IFS= read -r rel; do
    [ -z "$rel" ] && continue
    cam="${rel%%/*}"; stem="${rel##*/}"
    if [ -d "$OUT/$cam/$stem" ] && [ "$(find "$OUT/$cam/$stem" -name '*.jpg' | wc -l)" -gt 0 ]; then
        echo "  skip $rel (already built)"; continue
    fi
    mp4="$MP4_ROOT/$cam/$stem.mp4"
    if [ ! -f "$mp4" ]; then echo "  MISSING mp4 $rel" >&2; continue; fi

    W="$WORK/$stem"; rm -rf "$W"; mkdir -p "$W/raw/$cam" "$W/bs" "$W/l1" "$W/3ch/$cam"
    echo "$rel" > "$W/clips.txt"
    echo "$stem" > "$W/clip_stem.txt"

    # stage 1: raw frames, exactly as prepare_3ch_val.sh extracts them
    mkdir -p "$W/raw/$rel"
    ffmpeg -nostdin -y -loglevel error -i "$mp4" -q:v 2 "$W/raw/$rel/%06d.jpg"

    # stages 2-3: background subtraction, then L1 diff of it. The lean driver
    # does the same arithmetic streaming over uint8 -- the stock scripts build a
    # float32 stack per clip and OOM past 96 GB on the larger cameras.
    "$PY" setup/bs_l1_frames_lean.py \
        --raw-clip-dir "$W/raw/$rel" --bs-out "$W/bs/$rel" --l1-out "$W/l1/$rel"

    # stage 4: concat [raw, bs, l1]
    "$PY" setup/make_3_ch_images.py \
        --channel1 "$W/raw/$cam" --channel2 "$W/bs/$cam" --channel3 "$W/l1/$cam" \
        --added_imgs "$W/3ch/$cam" --clip-list "$W/clip_stem.txt"

    # stage 5: reverse to CFC26 order [l1, bs, raw]
    "$PY" setup/swap_3ch_channel_order.py --src "$W/3ch" --dst "$OUT"

    n=$(find "$OUT/$cam/$stem" -name '*.jpg' 2>/dev/null | wc -l)
    rm -rf "$W"
    echo "  built $rel  $n frames"
done < "$CLIP_LIST"
