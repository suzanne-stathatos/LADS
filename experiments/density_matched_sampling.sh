#!/usr/bin/env bash
# Density-matched sampling: the ADFG-11k counter trained on clips drawn so that their fish-per-minute
# histogram equals that of CFC26 Kenai's 951 training clips. Supp. "Matching CFC26's density in
# training" (Fig. 37).
#
#   density-matched sampling       adfg11k_count_tailfill_densitymatch   (this launcher)
#   uniform sampling               adfg11k_count_tailfill              (experiments/crosscount_count.sh)
#   mass sampling                  adfg11k_count_tailfill_mass           (experiments/mass_sampling.sh)
#
# The reference histogram is data/splits/cfc26kenai_density_ref.json
# (setup/splits/build_cfc26_density_ref.py; needs CFC26_DATA). Once the three counters have trained,
# experiments/cross_season_2021_to_2018.sh scores them on the CFC26 Kenai test set, and
# figures/code/fig_cfc26_density_match.py draws the figure.
#
# Usage: experiments/density_matched_sampling.sh [--seeds N,M,...] [--force]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
run() { bash "$HERE/_submit_counter.sh" "$@"; }
ROOT="$(cd "$HERE/.." && pwd)"
[ -f "$ROOT/data/splits/cfc26kenai_density_ref.json" ] || {
    echo "missing data/splits/cfc26kenai_density_ref.json: run python setup/splits/build_cfc26_density_ref.py" >&2; exit 3; }
run adfg11k_count_tailfill_densitymatch "$@"
