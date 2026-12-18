#!/bin/bash
# App. E, Fig. 12: channel-count sensitivity microbenchmark on the DGX A100. Every algorithm is run at each channel
# count in CHANNEL_LIST, in the optimistic setting (--delay ideal: all pre-work hidden).
# At each channel count the rest of the grid (SL x K x L x transport) is tuned per algorithm
# as in run_ar_benchmark.sh; a channel = one thread block.
#
#   MACHINE=A100 bash run_channel_sweep.sh     # code/lazy,      sm_80
#   MACHINE=A100 DELAY=avg bash run_channel_sweep.sh   # same sweep at the machine's measured mean straggler delay
#                                              # (10.68 ms; or DELAY=<ms>), so pre-work
#                                              # that does not fit is exposed -> 8gpu_channels_with_delay.csv
#
# Output: ../ar_benchmarks/$RUN/8gpu_channels.csv (algorithm,buffer_size_bytes,channels,iteration,
# runtime_ms) + raw/ logs; plot with channel_sweep_plot.py.
# Env: MACHINE, RUN, OUT_DIR, CHANNEL_LIST, SIZES, ALGS, ITERS, ARCH, CODE, CUDA_BIN.
set -e
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
MACHINE=${MACHINE:-A100}
case "$MACHINE" in
  A100) CODE=${CODE:-$REPO/code/lazy};      ARCH=${ARCH:-sm_80};  AVG_DELAY=10.68 ;;
  H200) CODE=${CODE:-$REPO/code/lazy-h200}; ARCH=${ARCH:-sm_90a}; AVG_DELAY=5.97 ;;
  *) echo "MACHINE must be A100 or H200" >&2; exit 2 ;;
esac
RUN=${RUN:-rerun-$MACHINE-channels}
OUT_DIR=${OUT_DIR:-$REPO/paper_data/ar_benchmarks/$RUN}
CHANNEL_LIST=${CHANNEL_LIST:-"24 32 48 64"}
SIZES=${SIZES:-268435456,1073741824,2147483648}
ALGS=${ALGS:-ring,rhd,allpairs,direct,direct_sag,stragglar}
ITERS=${ITERS:-50}
DELAY=${DELAY:-ideal}                      # ideal (optimistic: all pre-work hidden) | avg | <ms>
[ "$DELAY" = avg ] && DELAY=$AVG_DELAY
if [ "$DELAY" = ideal ]; then TAG=""; else TAG="_with_delay"; fi
CUDA_BIN=${CUDA_BIN:-/usr/local/cuda-13.0/bin}
[ -d "$CUDA_BIN" ] && export PATH=$CUDA_BIN:$PATH
export NCCL_NVLS_ENABLE=${NCCL_NVLS_ENABLE:-0}

mkdir -p "$OUT_DIR/raw"
printf 'sizes=%s\nchannel_list=%s\nalgs=%s\niters=%s\nmachine=%s\n' \
  "$SIZES" "$CHANNEL_LIST" "$ALGS" "$ITERS" "$MACHINE" > "$OUT_DIR/config.txt"
if [ -f "$OUT_DIR/8gpu_channels.csv" ] || [ "$DELAY" = ideal ]; then echo "delay_optimistic=ideal" >> "$OUT_DIR/config.txt"; fi
if [ "$DELAY" != ideal ]; then echo "delay_with_delay=$DELAY" >> "$OUT_DIR/config.txt"
elif [ -f "$OUT_DIR/8gpu_channels_with_delay.csv" ]; then echo "delay_with_delay=$AVG_DELAY" >> "$OUT_DIR/config.txt"; fi
cd "$CODE"
nvcc -O3 -std=c++17 -arch="$ARCH" -o lazy_bench bench.cu -lnccl
echo "=== built $CODE/lazy_bench ($ARCH) -> $OUT_DIR"

out="$OUT_DIR/8gpu_channels$TAG.csv"
echo "algorithm,buffer_size_bytes,channels,iteration,runtime_ms" > "$out"
for c in $CHANNEL_LIST; do
  ./lazy_bench --C "$c" --algs "$ALGS" --sizes "$SIZES" --iters "$ITERS" --warmup 2 --tune-iters 3 \
    --SL 131072,262144 --K 4,8 --L 1,4,16,64 --transport 0,1 --delay "$DELAY" \
    --out "$OUT_DIR/raw/channels${TAG}_C$c.csv" 2> "$OUT_DIR/raw/channels${TAG}_C$c.log"
  python3 - "$OUT_DIR/raw/channels${TAG}_C$c.csv" "$c" >> "$out" <<'PY'
import csv, sys
for r in csv.DictReader(open(sys.argv[1])):
    assert int(r["C"]) == int(sys.argv[2]) and int(r["bad_elems"]) == 0, r
    print(f'{r["algorithm"]},{r["req_bytes"]},{r["C"]},{int(r["iter"]) + 1},{float(r["exposed_ms"]):.4f}')
PY
  echo "=== delay=$DELAY C=$c done $(date)"
done
echo "CHANNELS_DONE (delay=$DELAY) -> $OUT_DIR"
