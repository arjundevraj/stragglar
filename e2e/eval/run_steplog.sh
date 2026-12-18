#!/bin/bash
# One Table 2 run with the per-step logger. usage: run_steplog.sh <name> <config> <steps> <flat|ovl> <ring|stragglar> [policy_file] [profile_freq]
name=$1; cfg=$2; steps=$3; mode=$4; v=$5; pol=$6; prof=${7:-1000}
cd /workspace/torchtitan
export PYTHONPATH=/workspace/straggler-allreduce/e2e NCCL_NVLS_ENABLE=0 STRAGGLAR_CHANNELS=64 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR=/workspace/cache/inductor TRITON_CACHE_DIR=/workspace/cache/triton TMPDIR=/workspace/cache/tmp
export STRAGGLAR_EXT_DIR=${STRAGGLAR_EXT_DIR:-/workspace/straggler-allreduce/implementation/torch_ext}
export STRAGGLAR_VARLEN_QUANT=512 STRAGGLAR_VARLEN=empirical:/workspace/straggler-allreduce/e2e/straggler_study/sharegpt_lengths.json,2,4096
OUT=/workspace/straggler-allreduce/e2e/eval/$name; mkdir -p $OUT
[ "$mode" = flat ] && export STRAGGLAR_FLAT=1
case $v in ring) S=1; A=ring ;; stragglar) S=1; A=stragglar ;; esac
if [ -n "$pol" ]; then
  export STRAGGLAR_POLICY=$pol
fi
echo "=== $name/$v start $(date)"
STRAGGLAR=$S STRAGGLAR_ALGO=$A STRAGGLAR_STEPLOG=$OUT/$v.steplog timeout 2400 /workspace/venvs/tt/bin/torchrun --nproc_per_node=8 -m torchtitan.train \
  --module recipes --config $cfg --training.steps $steps --dump_folder $OUT/$v \
  --profiler.enable_profiling --profiler.profile_freq $prof --profiler.profiler_warmup 0 --profiler.profiler_active 1 --debug.seed 1 > $OUT/$v.log 2>&1
echo "=== $name/$v done rc=$? $(date)"
pkill -9 -f "torchtitan.train" 2>/dev/null; sleep 2
