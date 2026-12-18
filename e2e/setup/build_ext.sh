#!/bin/bash
# Build the LEAP torch extension (H200: sm_90): bash build_ext.sh implementation/torch_ext
# then the 8-GPU correctness tests (test_cp_bypass.py, test_bf16.py for LEAP and Ring) must pass.
set -e
cd "${1:?extension dir}"
export CUDA_HOME=/usr/local/cuda-13.0 PATH=/usr/local/cuda-13.0/bin:$PATH NCCL_NVLS_ENABLE=0
STRAGGLAR_ARCH=${STRAGGLAR_ARCH:-sm_90} /workspace/venvs/tt/bin/python setup.py build_ext --inplace
TR=/workspace/venvs/tt/bin/torchrun
$TR --nproc_per_node=8 test_cp_bypass.py 2>&1 | grep -E "CP_BYPASS_TEST|FAIL"
$TR --nproc_per_node=8 test_bf16.py 2>&1 | grep -E "CASES|FAIL"
ALGO=ring $TR --nproc_per_node=8 test_bf16.py 2>&1 | grep -E "CASES|FAIL"
