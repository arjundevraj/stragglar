#!/bin/bash
# Fig. 9: 7-rank NCCL ReduceScatter time (code/reducescatter.cu) on the 8-GPU node. Run from paper_data/scripts after
#   nvcc -O3 -std=c++17 -arch=sm_90a -o ../../code/reducescatter ../../code/reducescatter.cu -lnccl   (A100: -arch=sm_80)
# Plot: RS_CSV=../reducescatter/rs_profiling_rerun.csv python3 reducescatter_plot.py H200   (or A100)

STRAGGLAR_EXTRA=(1060864 4214784 16801792 67121152 268455936 1073766400 2147504128 4294979584)
NUM_ITERS=50
OUTPUT_FILE="../reducescatter/rs_profiling_rerun.csv"
BINARY="../../code/reducescatter"

echo "buffer_size_bytes,iteration,runtime_ms,bw_gbs" > "$OUTPUT_FILE"

for extra in "${STRAGGLAR_EXTRA[@]}"; do
    echo "Running for buffer size $extra..."
    "$BINARY" "$extra" "$NUM_ITERS" >> "$OUTPUT_FILE"
done
