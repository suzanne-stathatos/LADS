#!/usr/bin/env bash
# CrossCount with the count + time loss: the "count+time" bars of Fig. 5 and the count + time block
# of Tab. 6. The time loss is a per-frame loss on the click times; on ADFG F-cap clips it
# stops at t_F.
#
#   CVe-574    exact CVe counts                    cve574_count_time (--prior-init)
#   ADFG-574   whole-clip TailFill count           adfg574_count_time_tailfill (--prior-init)
#   ADFG-11k   whole-clip TailFill count           adfg11k_count_time_tailfill
#
# --variants also trains the two other ADFG rows of the block:
#   whole-clip T/t_F count                         adfg574_count_time_ttf (--prior-init), adfg11k_count_time_ttf
#   count and time loss up to t_F                  adfg574_count_time_to_tf (--prior-init), adfg11k_count_time_to_tf
#
# Usage: experiments/crosscount_count_time.sh [--variants] [--seeds N,M,...] [--force]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VARIANTS=0; PASS=()
for a in "$@"; do case "$a" in --variants) VARIANTS=1 ;; *) PASS+=("$a") ;; esac; done
run() { bash "$HERE/_submit_counter.sh" "$@" ${PASS[@]+"${PASS[@]}"}; }
run cve574_count_time --prior-init
run adfg574_count_time_tailfill --prior-init
run adfg11k_count_time_tailfill
if [ "$VARIANTS" -eq 1 ]; then
    run adfg574_count_time_ttf --prior-init
    run adfg11k_count_time_ttf
    run adfg574_count_time_to_tf --prior-init
    run adfg11k_count_time_to_tf
fi
