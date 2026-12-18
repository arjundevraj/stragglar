#!/bin/bash
# Table 2: Ring vs LEAP, 4 models x {bulk, overlapped} AllReduce, 50 steps each (overlapped LEAP runs use
# eval/policy_last_ring.txt), plus two 16-step LEAP runs for the control-plane latency.
# Then run eval/collect_e2e_eval.sh.
cd /workspace/straggler-allreduce/e2e; pkill -9 -f torchtitan.train 2>/dev/null; sleep 2
export STRAGGLAR_EXT_DIR=/workspace/straggler-allreduce/implementation/torch_ext
POL=/workspace/straggler-allreduce/e2e/eval/policy_last_ring.txt
MODELS="llama3_8b:llama3_8b_ddp8_fp32_t4k qwen3_8b:qwen3_8b_ddp8_fp32_t4k llama3_3b:llama3_3b_ddp8_fp32_t4k qwen3_4b:qwen3_4b_ddp8_fp32_t4k"
for spec in $MODELS; do
  IFS=: read m cfg <<< "$spec"; n=st_bulk_$m
  eval/run_steplog.sh $n $cfg 50 flat ring
  eval/run_steplog.sh $n $cfg 50 flat stragglar
  echo "=== $n SETA_DONE"
done
for spec in $MODELS; do
  IFS=: read m cfg <<< "$spec"; n=st_ovl_$m; mkdir -p eval/$n; cp $POL eval/$n/policy.txt
  eval/run_steplog.sh $n $cfg 50 ovl ring
  eval/run_steplog.sh $n $cfg 50 ovl stragglar $POL
  echo "=== $n SETB_DONE"
done
n=cp_st_bulk_llama3_8b
eval/run_steplog.sh $n llama3_8b_ddp8_fp32_t4k 16 flat stragglar
n=cp_st_ovl_llama3_8b; mkdir -p eval/$n; cp $POL eval/$n/policy.txt
eval/run_steplog.sh $n llama3_8b_ddp8_fp32_t4k 16 ovl stragglar $POL
