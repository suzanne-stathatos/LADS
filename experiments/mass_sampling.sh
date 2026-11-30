#!/usr/bin/env bash
# Mass sampling: training clips are drawn with probability proportional to sqrt(1 + count).
# Supp. "Sampling during training" (Tab. 10) and the "dense clips sampled more often" rows
# of Tab. 6. The uniform-sampling rows are the arms of experiments/crosscount_count.sh.
#
#   CVe-574    count loss                          cve574_count_mass (--prior-init)
#   ADFG-574   count loss, TailFill count          adfg574_count_tailfill_mass (--prior-init)
#   ADFG-11k   count loss, TailFill count          adfg11k_count_tailfill_mass
#   ADFG-11k   count + xyt loss, TailFill count    adfg11k_count_xyt_tailfill_mass
#
# Usage: experiments/mass_sampling.sh [--seeds N,M,...] [--force]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
run() { bash "$HERE/_submit_counter.sh" "$@"; }
run cve574_count_mass --prior-init "$@"
run adfg574_count_tailfill_mass --prior-init "$@"
run adfg11k_count_tailfill_mass "$@"
run adfg11k_count_xyt_tailfill_mass "$@"
