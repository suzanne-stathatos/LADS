#!/usr/bin/env bash
# Calibration-budget sweep, step 2: rebuild the F-cap band on every ADFG-11k band-tier train clip from
# pi(lambda) fitted on x CVe calibration clips (results/analysis/calib_budget/pi_fits.json, the chosen draw;
# scripts/calibration_budget_pi.py), one split per x:
#     data/splits/tier_full_thomas_cal<x>.json   = tier_full + tlo/thi/tmed/tmean (+ t99*, t_nacc, t_mc_*)
# x = 0 is the Poisson band (pi = 0 at every rate: LAD_PI_CONST=0). The band machinery is the paper's,
# setup/splits/build_v2_ci_thomas.py -> latex/bands/make_clustered_bands.py, with only pi(lambda) overridden
# through the LAD_PI_LOGIT / LAD_PI_CONST environment variables that module reads.
# All sizes build in parallel (~25 min each, CPU only). Logs: results/analysis/calib_budget/logs/build_cal<x>.log
#
# Usage: experiments/calibration_budget_build_splits.sh [x x ...]      default: 0 + every training size in pi_fits.json
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/envs.sh"
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
PY=${LADS_CONDA_ENVS}/lads_env/bin/python
AN=results/analysis/calib_budget
FITS="$AN/pi_fits.json"
[ -f "$FITS" ] || { echo "missing $FITS: run scripts/calibration_budget_pi.py first" >&2; exit 2; }
if [ "$#" -gt 0 ]; then SIZES=("$@"); else
    read -r -a SIZES <<< "$($PY -c "import json; d=json.load(open('$FITS')); print('0 ' + ' '.join(str(x) for x in d['train_sizes']))")"
fi
mkdir -p "$AN/logs"
PIDS=()
for X in "${SIZES[@]}"; do
    OUT="data/splits/tier_full_thomas_cal${X}.json"
    if [ -f "$OUT" ]; then echo "exists: $OUT (delete it to rebuild)"; continue; fi
    if [ "$X" = "0" ]; then
        ENV=(LAD_PI_CONST=0 LAD_PI_SOURCE="calibration budget x=0: pi = 0 at every rate (independent arrivals, Poisson band); no CVe calibration clips")
    else
        read -r B0 B1 NFIT RULE <<< "$($PY -c "
import json; d=json.load(open('$FITS'))['by_x']['$X']; print(d['B0'], d['B1'], d['n_fit'], d['rule'].replace(' ', '_'))")"
        ENV=(LAD_PI_LOGIT="${B0},${B1}" LAD_PI_SOURCE="calibration budget x=${X}: logit pi = ${B0} + ${B1} log lam fitted on ${X} CVe calibration clips (${NFIT} with >= 2 fish; ${RULE}; results/analysis/calib_budget/pi_fits.json draw)")
    fi
    echo "building cal${X}: ${ENV[0]}"
    env "${ENV[@]}" nohup "$PY" setup/splits/build_v2_ci_thomas.py \
        --base data/splits/tier_full.json --out "$OUT" --analysis-dir "$AN/ci_thomas_cal${X}" \
        > "$AN/logs/build_cal${X}.log" 2>&1 &
    PIDS+=("$!")
done
echo "started ${#PIDS[@]} builders: ${PIDS[*]}"
echo "wait with:  while pgrep -f build_v2_ci_thomas.py >/dev/null; do sleep 60; done; tail -n 3 $AN/logs/build_cal*.log"
