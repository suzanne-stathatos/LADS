#!/usr/bin/env bash
# Pull CountVid per-clip outputs from the cluster into results/baselines/countvid*/.
#   baselines/countvid/pull.sh [countvid|countvid_pilot]
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/envs.sh"
set -euo pipefail
NAME="${1:-countvid}"
REMOTE="${LADS_HPC_HOST}"
LAD_REMOTE=${LADS_HPC_ROOT}/kenai/lads_release
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
mkdir -p "$ROOT/results/baselines/$NAME"
rsync -rlt --no-perms --no-owner --no-group \
    "$REMOTE:$LAD_REMOTE/results/baselines/$NAME/" "$ROOT/results/baselines/$NAME/"
for v in cve adfg text; do
    d="$ROOT/results/baselines/$NAME/$v/clips"
    [ -d "$d" ] && echo "$v: $(ls "$d" | wc -l) clips"
done
