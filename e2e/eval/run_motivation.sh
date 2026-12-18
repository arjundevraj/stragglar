#!/bin/bash
# Fig. 3: straggler delay of every gradient AllReduce in plain torchtitan DDP (NCCL, no LEAP), 50 steps per model.
#   MACHINE=A100 bash run_motivation.sh   # Llama-3.2-3B, Qwen3-4B  (paper: DGX A100)
#   MACHINE=H200 bash run_motivation.sh   # Llama-3-8B,  Qwen3-8B   (paper: DGX H200)
# Output: e2e/eval/motivation_<machine>/<model>_ar_delays.json (the format of paper_data/motivation/).
cd /workspace/torchtitan
export PYTHONPATH=/workspace/straggler-allreduce/e2e NCCL_NVLS_ENABLE=0
export TORCHINDUCTOR_CACHE_DIR=/workspace/cache/inductor TRITON_CACHE_DIR=/workspace/cache/triton TMPDIR=/workspace/cache/tmp
mkdir -p /workspace/cache/inductor /workspace/cache/triton /workspace/cache/tmp
unset STRAGGLAR STRAGGLAR_FLAT STRAGGLAR_VARLEN STRAGGLAR_STEPLOG STRAGGLAR_POLICY
MACHINE=${MACHINE:-A100}
M=/workspace/straggler-allreduce/e2e/eval/motivation_$(echo $MACHINE | tr A-Z a-z); mkdir -p $M
T=/workspace/venvs/tt/bin; X=/workspace/straggler-allreduce/e2e/straggler_study/tools/ar_delays.py
if [ "$MACHINE" = H200 ]; then MODELS="llama3_8b_t8k:llama3_8b_ddp8_fp32_t8k qwen3_8b_t8k:qwen3_8b_ddp8_fp32_t8k"
else MODELS="llama3_3b_t8k:llama3_3b_ddp8_fp32_t8k qwen3_4b_t8k:qwen3_4b_ddp8_fp32_t8k"; fi
for spec in $MODELS; do
  IFS=: read name cfg <<< "$spec"; rm -rf $M/$name $M/${name}_ar_delays.json $M/$name.done
  echo "=== $name start $(date)"
  ( while [ ! -f $M/$name.done ]; do
      [ -d $M/$name/profiling/traces ] && $T/python $X $M/$name/profiling/traces $M/${name}_ar_delays.json 64 --delete >> $M/${name}_extract.log 2>&1
      sleep 20; done ) &
  WPID=$!
  timeout 5400 $T/torchrun --nproc_per_node=8 -m torchtitan.train --module recipes --config $cfg --training.steps 50 \
    --dump_folder $M/$name --profiler.enable_profiling --profiler.profile_freq 1 --profiler.profiler_warmup 0 \
    --profiler.profiler_active 1 --debug.seed 1 > $M/$name.log 2>&1
  echo "=== $name done rc=$? $(date)"; pkill -9 -f torchtitan.train 2>/dev/null; sleep 2
  touch $M/$name.done; wait $WPID 2>/dev/null
  $T/python $X $M/$name/profiling/traces $M/${name}_ar_delays.json 64 --final | tee -a $M/${name}_extract.log
  rm -rf $M/$name/profiling/traces
done
echo "MOTIVATION_DONE -> $M   (plot: python3 paper_data/scripts/motivation_cdf.py, after copying the json files to paper_data/motivation/)"
