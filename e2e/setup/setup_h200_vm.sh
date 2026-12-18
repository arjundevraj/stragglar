#!/bin/bash
# Recreate the e2e environment on a fresh Ubuntu 24.04 H200 VM (driver 580 / CUDA 13.0).
# Layout the harness expects: /workspace/straggler-allreduce -> this repo, /workspace/torchtitan, venv /workspace/venvs/tt,
# caches under /workspace/cache. Run as root.
set -x
REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
apt-get install -y -q cuda-nvcc-13-0 cuda-cudart-dev-13-0 python3.12-dev "libnccl-dev=2.30.7-1+cuda13.3"
pip install --break-system-packages pandas matplotlib          # paper_data plot scripts (system python)
mkdir -p /workspace/venvs /workspace/cache/inductor /workspace/cache/triton /workspace/cache/tmp
[ -e /workspace/straggler-allreduce ] || ln -s "$REPO" /workspace/straggler-allreduce
export PATH=/usr/local/cuda-13.0/bin:$PATH CUDA_HOME=/usr/local/cuda-13.0
python3.12 -m venv /workspace/venvs/tt && . /workspace/venvs/tt/bin/activate
pip install -q --upgrade pip
pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130
[ -d /workspace/torchtitan ] || git clone https://github.com/pytorch/torchtitan.git /workspace/torchtitan
(cd /workspace/torchtitan && git checkout 56a721b649a9f2e343d9e67deef6958b53acb2dd && pip install -e .)
pip install torchao==0.18.0 tyro==1.0.16 ninja==1.13.2 huggingface_hub datasets "numpy<3" matplotlib pandas
python -c "import torch; print('torch', torch.__version__, torch.version.cuda, 'nccl', torch.cuda.nccl.version())"
echo SETUP_ENV_DONE
