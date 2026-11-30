#!/usr/bin/env bash
# CrossCount with the count + xyt loss: the "count+xyt" bars of Fig. 5 and the count + xyt block of
# Tab. 6. The xyt loss adds where each fish crossed to the time loss; on ADFG F-cap clips
# it stops at t_F.
#
#   CVe-574    exact CVe counts                    cve574_count_xyt (--prior-init)
#   ADFG-574   whole-clip TailFill count           adfg574_count_xyt_tailfill (--prior-init)
#   ADFG-11k   whole-clip TailFill count           adfg11k_count_xyt_tailfill   (the paper's best nMAE)
#
# --variants also trains the two other ADFG rows of the block:
#   whole-clip T/t_F count                         adfg574_count_xyt_ttf (--prior-init), adfg11k_count_xyt_ttf
#   count and xyt loss up to t_F                   adfg574_count_xyt_to_tf (--prior-init), adfg11k_count_xyt_to_tf
# The mass-sampled count + xyt row is in experiments/mass_sampling.sh.
#
# Usage: experiments/crosscount_count_xyt.sh [--variants] [--seeds N,M,...] [--force]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VARIANTS=0; PASS=()
for a in "$@"; do case "$a" in --variants) VARIANTS=1 ;; *) PASS+=("$a") ;; esac; done
run() { bash "$HERE/_submit_counter.sh" "$@" ${PASS[@]+"${PASS[@]}"}; }
run cve574_count_xyt --prior-init
run adfg574_count_xyt_tailfill --prior-init
run adfg11k_count_xyt_tailfill
if [ "$VARIANTS" -eq 1 ]; then
    run adfg574_count_xyt_ttf --prior-init
    run adfg11k_count_xyt_ttf
    run adfg574_count_xyt_to_tf --prior-init
    run adfg11k_count_xyt_to_tf
fi
