#!/usr/bin/env bash
# One-time CountVid install on the LOCAL machine (2x RTX A6000), for the CountGD detection
# pass (run_countvid.py --dets-only) that feeds track_dets.py while the HPC arrays queue.
# Mirrors hpc_setup.sh + build_ops.sbatch with local paths:
#   * env on the root disk (the SSD is exFAT: no symlinks, conda fails there); code, checkpoints,
#     frames and detections on the SSD $LADS_SCRATCH/{code,tmp,countvid_local}
#   * torch 2.5.1 + cu124 wheels, matching the system nvcc 12.4 (HPC used cu121 + CUDA 12.2)
#   * GroundingDINO ops built for sm_86 (A6000) with the system gcc 11.4
#
#   nohup bash baselines/countvid/local_setup.sh > /tmp/claude-1000/countvid_local_setup.log 2>&1 &
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/envs.sh"
set -euo pipefail
export PYTHONNOUSERSITE=1   # ~/.local has a broken CUDA-11 torch for python3.10 that would shadow the env's
SSD=${LADS_SCRATCH}
CODE=$SSD/code
ENVP=$HOME/miniconda3/envs/countvid   # root disk: the SSD is exFAT (no symlinks), conda cannot build an env there
COUNTVID_COMMIT=690ca3e
export TMPDIR=$SSD/tmp; mkdir -p "$TMPDIR" "$CODE" "$SSD/envs"
export PIP_CACHE_DIR=$SSD/tmp/pip-cache

source "$HOME/miniconda3/etc/profile.d/conda.sh"
cd "$CODE"
[ -d CountVid ] || git clone https://github.com/niki-amini-naieni/CountVid.git
git -C CountVid checkout -q "$COUNTVID_COMMIT"
[ -d sam2 ] || git clone https://github.com/facebookresearch/sam2.git

[ -x "$ENVP/bin/python" ] || conda create -y -n countvid python=3.10
conda activate "$ENVP"
echo "=== [$(date +%T)] torch"
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
echo "=== [$(date +%T)] CountVid requirements"
grep -vE '^(torch|torchvision)==' CountVid/requirements.txt > "$TMPDIR/countvid_req.txt"
pip install -r "$TMPDIR/countvid_req.txt" gdown
echo "=== [$(date +%T)] sam2"
SAM2_BUILD_CUDA=0 pip install -e sam2

echo "=== [$(date +%T)] GroundingDINO ops (sm_86)"
export CC=/usr/bin/gcc CXX=/usr/bin/g++ TORCH_CUDA_ARCH_LIST="8.6" CUDA_HOME=/usr
cd CountVid/models/GroundingDINO/ops
python setup.py build install
python test.py
python -c "import torch, MultiScaleDeformableAttention; print('ops import ok')"

echo "=== [$(date +%T)] checkpoints"
cd "$CODE/CountVid"
mkdir -p checkpoints
[ -d checkpoints/bert-base-uncased ] || python download_bert.py
[ -f checkpoints/countgd_box.pth ] || gdown 1bw-YIS-Il5efGgUqGVisIZ8ekrhhf_FD -O checkpoints/countgd_box.pth   # newer gdown: no --id
[ -f checkpoints/sam2.1_hiera_large.pt ] || wget -q -P checkpoints \
    https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
ls -la checkpoints
python -c "import torch, sam2; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'ok')"
echo "=== [$(date +%T)] CountVid local setup done: $ENVP  $CODE/CountVid"
