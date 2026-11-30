#!/usr/bin/env bash
# Fetch the LADS dataset and wire it into this checkout.
#
#   setup/download_data.sh                  # CVe-574 training set: metadata + xt/yt images of train-574, cal, val, test (~11 GB)
#   setup/download_data.sh --set adfg11k    # ADFG-11k training set: metadata + xt/yt images of all train clips, cal, val, test (~45 GB)
#   setup/download_data.sh --set all        # every clip and every modality, videos included (~3.0 TB)
#   setup/download_data.sh --link-only      # the dataset is already extracted at $LADS_DATA
#   add --keep-tars to keep the downloaded tar files after they are unpacked
#
# The dataset record names its folders for people (raw-mp4s/, xt-images/, sonar_headers/, ...). This code reads
# them under its own names, so after unpacking the script adds links inside $LADS_DATA:
#   mp4         -> raw-mp4s
#   bayes_mp4   -> posterior-mp4s
#   aris_jsons  -> sonar_headers
#   kymographs/<Camera>/<stem>_{xt,yt}.png -> the files of xt-images/ and yt-images/ (one link per file)
# annotations/Kenai_2021_Full_Season.csv, splits/ and adfg_marks/ ship under the names the code uses.
# Then it links the dataset into this checkout:
#   data/splits            -> $LADS_DATA/splits
#   results/kenai_samples  -> $LADS_DATA/adfg_marks   (the ADFG review mark files; the split builders,
#                             the F-cap label columns and three dataset figures read them)
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$REPO/envs.sh"

# TODO(release): the CaltechDATA record id, once the dataset record is published.
RECORD="${LADS_RECORD:-TODO-record-id}"
BASE="https://data.caltech.edu/records/$RECORD/files"

SET=cve574; LINK_ONLY=0; KEEP_TARS=0
while [ $# -gt 0 ]; do
    case "$1" in
        --set) SET="$2"; shift 2 ;;
        --link-only) LINK_ONLY=1; shift ;;
        --keep-tars) KEEP_TARS=1; shift ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

if [ "$LINK_ONLY" = 0 ]; then
    if [ "$RECORD" = "TODO-record-id" ]; then
        echo "Set LADS_RECORD to the CaltechDATA record id, or place the dataset at \$LADS_DATA ($LADS_DATA) and use --link-only." >&2
        exit 1
    fi
    case "$SET" in
        cve574)  MODS="xt-images yt-images";                         SETS="train_cve_adfg_fully_annotated_574 cal val test" ;;
        adfg11k) MODS="xt-images yt-images";                         SETS="train_adfg_11k cal val test" ;;
        all)     MODS="xt-images yt-images posterior-mp4s raw-mp4s"; SETS="train_adfg_11k cal val test unassigned" ;;
        *) echo "--set must be cve574, adfg11k or all" >&2; exit 2 ;;
    esac
    FILES="MD5s.csv metadata.tar annotations.tar"
    for m in $MODS; do for s in $SETS; do FILES="$FILES ${m}_${s}.tar"; done; done
    mkdir -p "$LADS_DATA" && cd "$LADS_DATA"
    for f in $FILES; do wget -c -O "$f" "$BASE/$f?download=1"; done
    # MD5s.csv is file,md5,bytes with a header line; check only what was fetched
    awk -F, 'NR > 1 { print $2 "  " $1 }' MD5s.csv | md5sum -c --ignore-missing --quiet
    for f in $FILES; do
        case "$f" in *.tar) tar -xf "$f"; [ "$KEEP_TARS" = 1 ] || rm "$f" ;; esac
    done
fi

cd "$LADS_DATA"
LADS_DATA="$(pwd -P)"                       # absolute, so the per-file links below resolve from anywhere
for need in annotations/Kenai_2021_Full_Season.csv splits adfg_marks sonar_headers; do
    [ -e "$need" ] || { echo "missing: $LADS_DATA/$need (is metadata.tar unpacked here?)" >&2; exit 1; }
done
# folder links: relative, and never replace something that is already there
link() { if [ -e "$1" ] && [ ! -e "$2" ]; then ln -s "$1" "$2"; fi; }
link sonar_headers aris_jsons
link raw-mp4s mp4
link posterior-mp4s bayes_mp4
# kymographs/ holds the xt and the yt image of a clip side by side: one link per file into the two folders
for m in xt-images yt-images; do
    if [ -d "$m" ]; then
        mkdir -p kymographs
        cp -rsf "$LADS_DATA/$m/." kymographs/
    fi
done

mkdir -p "$REPO/data" "$REPO/results"
ln -sfn "$LADS_DATA/splits" "$REPO/data/splits"
ln -sfn "$LADS_DATA/adfg_marks" "$REPO/results/kenai_samples"
echo "linked data/splits and results/kenai_samples; dataset view ready at $LADS_DATA"
