#!/usr/bin/env bash
# CrossCount with the count loss on the three training sets: the "count" bars of Fig. 5 and the
# CrossCount rows of Fig. 4 and Tab. 7.
#
#   CVe-574    exact CVe counts                    cve574_count (--prior-init)
#   ADFG-574   TailFill count on F-cap clips       adfg574_count_tailfill (--prior-init)
#   ADFG-11k   TailFill count on F-cap clips       adfg11k_count_tailfill
#
# --variants also trains the other F-cap labels of the count-loss block of Tab. 6, on
# ADFG-574 and ADFG-11k:
#   T/t_F count on F-cap clips                     adfg574_count_ttf (--prior-init), adfg11k_count_ttf
#   count up to t_F                                adfg574_count_to_tf, adfg11k_count_to_tf
#   count up to t_F, later large fish as a floor   adfg574_count_to_tf_largefloor, adfg11k_count_to_tf_largefloor
#   T/t_F count, linear over log error             adfg574_count_ttf_linear, adfg11k_count_ttf_linear
#
# Usage: experiments/crosscount_count.sh [--variants] [--seeds N,M,...] [--force]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VARIANTS=0; PASS=()
for a in "$@"; do case "$a" in --variants) VARIANTS=1 ;; *) PASS+=("$a") ;; esac; done
run() { bash "$HERE/_submit_counter.sh" "$@" ${PASS[@]+"${PASS[@]}"}; }
run cve574_count --prior-init
run adfg574_count_tailfill --prior-init
run adfg11k_count_tailfill
if [ "$VARIANTS" -eq 1 ]; then
    run adfg574_count_ttf --prior-init
    run adfg11k_count_ttf
    for arm in adfg574_count_to_tf adfg11k_count_to_tf adfg574_count_to_tf_largefloor \
               adfg11k_count_to_tf_largefloor adfg574_count_ttf_linear adfg11k_count_ttf_linear; do
        run "$arm"
    done
fi
