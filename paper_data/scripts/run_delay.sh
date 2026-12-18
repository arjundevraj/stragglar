#!/bin/bash
# Fig. 13 (c): 4-GPU AllReduce at 1 GiB on one Perlmutter node, straggler delay swept over LATENCIES (ms).
# Run from paper_data/scripts after the mkdir and nvcc steps in run_scaling.sh.

LATENCIES=(0 2 4 6 8 10 12 14 16 18 20)

ALGORITHMS=("ring" "rhd" "stragglar" "direct")
NUM_ITERS=50
BUFFER_SIZE=1073741824
BUFFER_SIZE_STRAGGLAR=1073743872
OUTPUT_FILE="../perlmutter_4gpu_rerun/4gpu_delay_1GiB.csv"
BINARY="../../code/legacy_nccl/allreduce"

echo "algorithm,buffer_size_bytes,iteration,delay,runtime_ms,bw_gbs" > "$OUTPUT_FILE"

for alg in "${ALGORITHMS[@]}"; do
  for idx in "${!LATENCIES[@]}"; do
    amt=${LATENCIES[idx]}

    echo "Running $alg for delay $amt ms ..."

    if [[ $alg == "stragglar" ]]; then
      "$BINARY" "$BUFFER_SIZE_STRAGGLAR" "$alg" "$NUM_ITERS" "$amt"
    else
      "$BINARY" "$BUFFER_SIZE" "$alg" "$NUM_ITERS" "$amt"
    fi | grep -E '^[a-z]+,[0-9]+,[0-9]+,[0-9]+\.[0-9]+,[0-9]+\.[0-9]+,[0-9]+\.[0-9]+$' >> "$OUTPUT_FILE"
  done
done
