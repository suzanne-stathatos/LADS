#!/usr/bin/env bash
# Backbone and fusion ablation: Supp. "Does the architecture change the conclusions?"
# (Tab. 9, Fig. 34). Six variants of the architecture, each retrained
# on the same eight (training set, loss) cells as the paper's CNN, one seed (1).
#
#   variant   what replaces the CNN + cross-attention
#   vit1m     per-view ViT, width 128, 4 blocks (1.0M)
#   vit21m    per-view ViT-S, width 384, 12 blocks (22M), from scratch
#   dino      the same ViT-S initialised from DINOv2 ViT-S/14, branches at 0.1x the head's learning rate
#   cnx21m    per-view isotropic ConvNeXt, width 384, 18 blocks (22M)
#   concat    the CNN, channel concatenation instead of cross-attention
#   early     the CNN, one branch reading xt and yt stacked along height (no multi-view term)
#
#   cell      cve574_count adfg574_count adfg11k_count      count loss
#             cve574_count_time adfg574_count_time adfg11k_count_time      count + time loss
#             adfg574_interval adfg11k_interval                         count + interval loss
#
# Arms are backbone_<variant>_<cell>, and backbone_dino_<cell> for the DINOv2 variant. The CNN entries
# of the table are the paper's own runs (experiments/crosscount_*.sh). The dino variant needs
# models/weights/dinov2_vits14_pretrain.pth on the cluster (submit_train.sh ships *.py only).
# Table and figure: python figures/code/fig_backbone_ablation.py
#
# Usage: experiments/backbone_fusion_ablation.sh [--variants vit1m,dino,...] [--cells cve574_count,...]
#                                                [--seeds N,M,...] [--force]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VARIANTS="vit1m,vit21m,dino,cnx21m,concat,early"
CELLS="cve574_count,adfg574_count,adfg11k_count,cve574_count_time,adfg574_count_time,adfg11k_count_time,adfg574_interval,adfg11k_interval"
PASS=()
while [ "$#" -gt 0 ]; do
    case "$1" in
        --variants) VARIANTS="$2"; shift 2 ;;
        --cells) CELLS="$2"; shift 2 ;;
        *) PASS+=("$1"); shift ;;
    esac
done
IFS=',' read -r -a VS <<< "$VARIANTS"
IFS=',' read -r -a CS <<< "$CELLS"
for v in "${VS[@]}"; do
    for c in "${CS[@]}"; do
        bash "$HERE/_submit_counter.sh" "backbone_${v}_${c}" ${PASS[@]+"${PASS[@]}"}
    done
done
