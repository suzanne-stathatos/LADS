#!/usr/bin/env bash
# Training labels vs. error: Supp. "Training labels vs. upstream error" (Fig. 38,
# Tab. 12). Three nested training sets, scored on the same 597-clip test set:
#
#   CVe-574                        574 clips      cve574_count                 (experiments/crosscount_count.sh)
#   + non-F-cap ADFG clips         8,057 clips    nofcap8k_count       (this launcher)
#   ADFG-11k (all)                 10,568 clips   adfg11k_count_tailfill  (experiments/crosscount_count.sh)
#
# The 8,057-clip split is data/splits/tier_full_nofcap.json (setup/splits/build_nofcap.py).
# Figure: python figures/code/fig_label_budget.py --pair --stem label_budget_pair --no-cfc26
#
# Usage: experiments/label_budget.sh [--seeds N,M,...] [--force]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
run() { bash "$HERE/_submit_counter.sh" "$@"; }
run nofcap8k_count "$@"
