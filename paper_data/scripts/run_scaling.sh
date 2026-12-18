#!/bin/bash
# Fig. 13 (b): 4-GPU AllReduce on one Perlmutter node (code/legacy_nccl/allreduce_4GPU.cu), straggler delay 9.455 ms.
# Fig. 13 (a), optimistic: set DELAY=-1 and OUTPUT_FILE="../perlmutter_4gpu_rerun/4gpu_scaling.csv".
# Run from paper_data/scripts after
#   mkdir -p ../perlmutter_4gpu_rerun
#   nvcc -O3 -std=c++17 -arch=sm_80 -o ../../code/legacy_nccl/allreduce ../../code/legacy_nccl/allreduce_4GPU.cu -lnccl
# Plot: DATA_DIR=../perlmutter_4gpu_rerun python3 combined_4gpu_plot.py

BUFFER_SIZES=(262144 1048576 4194304 16777216 67108864 134217728 268435456 536870912 1073741824)
STRAGGLAR_EXTRA=(264192 1050624 4196352 16779264 67110912 134218752 268437504 536871936 1073743872)

ALGORITHMS=("ring" "rhd" "stragglar" "direct")
NUM_ITERS=50
DELAY=9.455 
OUTPUT_FILE="../perlmutter_4gpu_rerun/4gpu_scaling_with_delay.csv"
BINARY="../../code/legacy_nccl/allreduce"

echo "algorithm,buffer_size_bytes,iteration,delay,runtime_ms,bw_gbs" > "$OUTPUT_FILE"

for alg in "${ALGORITHMS[@]}"; do
  for idx in "${!BUFFER_SIZES[@]}"; do
    size=${BUFFER_SIZES[idx]}
    extra=${STRAGGLAR_EXTRA[idx]}

    echo "Running $alg on size $size ..."

    if [[ $alg == "stragglar" ]]; then
      "$BINARY" "$extra" "$alg" "$NUM_ITERS" "$DELAY"
    else
      "$BINARY" "$size" "$alg" "$NUM_ITERS" "$DELAY"
    fi | grep -E '^[a-z]+,[0-9]+,[0-9]+,-?[0-9]+\.[0-9]+,[0-9]+\.[0-9]+,[0-9]+\.[0-9]+$' >> "$OUTPUT_FILE"

  done
done
