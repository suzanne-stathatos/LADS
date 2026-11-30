#!/usr/bin/env bash
# CrossCount with the count + interval loss: on F-cap clips a hinge that is zero inside a band
# replaces the count loss. The "count+interval" bars of Fig. 5, the interval block of
# Tab. 6, and Supp. "F-cap estimates: comparing four approaches" (Tab. 3).
# There is no CVe-574 arm: CVe counts are exact and have no band.
#
#   Fig. 5: flat-prior lower edge, clustered 95% upper edge
#     ADFG-574   adfg574_interval_flat_clustered95 (--prior-init)
#     ADFG-11k   adfg11k_interval_flat_clustered95
#
# --variants also trains every other band, ADFG-574 arm first where there is one:
#   clustered (TailFill) band                      adfg574_interval_clustered, adfg11k_interval_clustered
#   Bernoulli band, MLE prior                      adfg574_interval_bernoulli_mle, adfg11k_interval_bernoulli_mle
#   conformal band                                 adfg574_interval_conformal (--prior-init), adfg11k_interval_conformal
#   flat-prior lower, clustered 99.99% upper edge  adfg11k_interval_flat_clustered9999
#   flat-prior Bernoulli band                      adfg11k_interval_bernoulli_flat
#   flat-prior lower edge, MLE-prior upper edge    adfg11k_interval_flat_mle95
#   conformal, effective-mark direction prior      adfg11k_interval_conformal_neff
#   conformal, hinge added to the T/t_F count loss adfg11k_interval_conformal_additive
#   conformal, negative-binomial likelihood        adfg11k_interval_conformal_negbin
# The two no-interval rows of Tab. 3 are in experiments/crosscount_count.sh.
#
# Usage: experiments/crosscount_count_interval.sh [--variants] [--seeds N,M,...] [--force]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VARIANTS=0; PASS=()
for a in "$@"; do case "$a" in --variants) VARIANTS=1 ;; *) PASS+=("$a") ;; esac; done
run() { bash "$HERE/_submit_counter.sh" "$@" ${PASS[@]+"${PASS[@]}"}; }
run adfg574_interval_flat_clustered95 --prior-init
run adfg11k_interval_flat_clustered95
if [ "$VARIANTS" -eq 1 ]; then
    run adfg574_interval_clustered
    run adfg11k_interval_clustered --seeds 1,2,3
    run adfg574_interval_bernoulli_mle
    run adfg11k_interval_bernoulli_mle --seeds 1,2,3
    run adfg574_interval_conformal --prior-init
    for arm in adfg11k_interval_conformal adfg11k_interval_flat_clustered9999 adfg11k_interval_bernoulli_flat adfg11k_interval_flat_mle95 \
               adfg11k_interval_conformal_neff adfg11k_interval_conformal_additive adfg11k_interval_conformal_negbin; do
        run "$arm"
    done
fi
