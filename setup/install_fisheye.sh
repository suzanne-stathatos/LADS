#!/usr/bin/env bash
# Install the vendored `fisheye` detection + tracking package (third_party/fisheye) into the ACTIVE
# Python environment. The box pipelines import it: baselines/box_pipeline/infer.py, baselines/box_pipeline/cfc26_infer_count.py,
# baselines/countvid/track_dets.py, and through them the all-boxes and box-budget launchers and the
# detect-track-count baselines. The counter (scripts/train_density_counter.py) and the figure scripts
# do not need it. The launchers expect the environment to be named `fisheye-conda`.
#
#   conda activate fisheye-conda && setup/install_fisheye.sh
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python -m pip install -e "$REPO/third_party/fisheye"
python -c "import fisheye; print('fisheye installed from', fisheye.__file__)"
