#!/bin/bash
# Fig. 8 (and Fig. 14 with MODE=multinode): 8-GPU AllReduce microbenchmark with the CUDA executor.
# Run on the 8-GPU node itself; output goes to a NEW directory. For the paper's runs (ar_benchmarks/a100-8gpu,
# ar_benchmarks/h200-8gpu) set CHANNELS=48 (A100) or 64 (H200), SIZES=1048576,...,2147483648, SIZE=2147483648 and
# DELAYS="0 2.5 5 7.5 10 12.5 15 17.5 20".
#
#   MACHINE=A100 bash run_ar_benchmark.sh        # code/lazy,      sm_80,  avg delay 10.68 ms
#   MACHINE=H200 bash run_ar_benchmark.sh        # code/lazy-h200, sm_90a, avg delay  5.97 ms
#   ... run_ar_benchmark.sh scaling|delay        # one phase only
#   MODE=multinode ITERS=5 bash run_ar_benchmark.sh all   # App. H: 4 hosts x 2 L40, MSCCL++ (see code/multinode/README.md)
#
# Phases (each iteration is verified element-wise by lazy_bench):
#   scaling -> 8gpu_scaling.csv             optimistic case: the delay hides LEAP's ReduceScatter (delay col = -1)
#              8gpu_scaling_with_delay.csv  straggler arrives DELAY ms late; runtime measured from its arrival
#   delay   -> 8gpu_delay_<SIZE>.csv        SIZE bytes, delay swept over DELAYS; runtime includes the delay
# Env overrides: RUN / OUT_DIR, DELAY, DELAYS, SIZE, SIZES, ALGS, ITERS, CHANNELS, ARCH, CODE, CUDA_BIN.
# Plot: python3 ar_benchmark_plots.py <OUT_DIR> <out.pdf>; compare: python3 check_claims.py --a100/--h200 <OUT_DIR>
set -e

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
PHASE=${1:-all}

# MODE=multinode: build, run over SSH on the 4 hosts and convert (code/multinode/README.md).
MODE=${MODE:-single-node}
if [[ "$MODE" == multinode ]]; then
  OUT_DIR=${OUT_DIR:-$REPO/paper_data/ar_benchmarks/rerun-multinode}
  bash "$REPO/code/multinode/build.sh"
  python3 "$REPO/code/multinode/run.py" --phase "$PHASE" --output "$OUT_DIR" \
    --iterations "${ITERS:-50}" --channels "${CHANNELS:-4}" --delay "${DELAY:-10.68}" \
    --algs "${ALGS:-stragglar,ring,rhd,direct,allpairs}" \
    --sizes "${SIZES:-262144,1048576,4194304,16777216,67108864,268435456,1073741824,2147483648,3221225472,4294967296}"
  exec python3 "$REPO/code/multinode/analyze.py" "$OUT_DIR"
fi
[[ "$MODE" == single-node ]] || { echo "Unknown MODE=$MODE" >&2; exit 2; }

MACHINE=${MACHINE:-A100}
case "$MACHINE" in
  A100)
    CODE=${CODE:-$REPO/code/lazy}
    ARCH=${ARCH:-sm_80}
    DELAY=${DELAY:-10.68}
    RUN=${RUN:-rerun-A100}
    CHANNELS=${CHANNELS:-24}
    ;;
  H200)
    CODE=${CODE:-$REPO/code/lazy-h200}
    ARCH=${ARCH:-sm_90a}
    DELAY=${DELAY:-5.97}
    RUN=${RUN:-rerun-H200}
    CHANNELS=${CHANNELS:-}
    ;;
  *)
    echo "MACHINE must be A100 or H200 (got '$MACHINE'); set CODE/ARCH/DELAY/RUN by hand for anything else" >&2
    exit 2
    ;;
esac

OUT_DIR=${OUT_DIR:-$REPO/paper_data/ar_benchmarks/$RUN}
ALGS=${ALGS:-null,ring,rhd,allpairs,direct,direct_sag,stragglar}
ITERS=${ITERS:-50}
IDEAL=${IDEAL:-ideal}   # ideal: the delay hides every algorithm's pre-work
SIZE=${SIZE:-4294967296}
DELAYS=${DELAYS:-"0 5 10 15 20 25 30 35 40"}
SIZES=${SIZES:-1048576,4194304,16777216,67108864,268435456,1073741824,2147483648,3221225472,4294967296}
DELAY_TAG=${DELAY_TAG:-$((SIZE >> 30))GiB}   # names the delay-sweep file; ar_benchmark_plots.py reads it from config.txt
CUDA_BIN=${CUDA_BIN:-/usr/local/cuda-13.0/bin}
[ -d "$CUDA_BIN" ] && export PATH=$CUDA_BIN:$PATH
export NCCL_NVLS_ENABLE=${NCCL_NVLS_ENABLE:-0}

CFLAG=(); [ -n "$CHANNELS" ] && CFLAG=(--C "$CHANNELS")
TO_CSV="$HERE/lazy_to_scaling_csv.py"

mkdir -p "$OUT_DIR/raw"
printf 'sizes=%s\ndelay_tag=%s\nideal=%s\nchannels=%s\n' "$SIZES" "$DELAY_TAG" "$IDEAL" "${CHANNELS:-compile-time}" > "$OUT_DIR/config.txt"
cd "$CODE"
nvcc -O3 -std=c++17 -arch="$ARCH" -o lazy_bench bench.cu -lnccl
echo "=== built $CODE/lazy_bench ($ARCH); MACHINE=$MACHINE DELAY=$DELAY -> $OUT_DIR"

scaling() {  # <raw name> <--delay argument> <delay column> <output csv>
  ./lazy_bench "${CFLAG[@]}" --algs "$ALGS" --sizes "$SIZES" --iters "$ITERS" \
    --warmup 2 --tune-iters 3 --SL 131072,262144 --K 4,8 --L 1,4,16,64 --transport 0,1 \
    --delay "$2" --out "$OUT_DIR/raw/$1.csv" 2> "$OUT_DIR/raw/$1.log"
  python3 "$TO_CSV" "$OUT_DIR/raw/$1.csv" "$3" > "$OUT_DIR/$4"
}

delay_sweep() {
  local out="$OUT_DIR/8gpu_delay_$DELAY_TAG.csv" log="$OUT_DIR/raw/delay_$DELAY_TAG.log" d
  echo "algorithm,buffer_size_bytes,iteration,delay,runtime_ms,bw_gbs" > "$out"
  : > "$log"
  for d in $DELAYS; do
    echo "===== delay $d ms =====" >> "$log"
    ./lazy_bench "${CFLAG[@]}" --algs "$ALGS" --sizes "$SIZE" --delay "$d" \
      --iters "$ITERS" --warmup 2 --tune-iters 3 \
      --SL 131072,262144 --K 4,8 --L 4,64 --transport 0,1 \
      --out "$OUT_DIR/raw/delay_${DELAY_TAG}_d${d}.csv" 2>> "$log"
    python3 "$TO_CSV" "$OUT_DIR/raw/delay_${DELAY_TAG}_d${d}.csv" "$d" --total --no-header >> "$out"
  done
}

if [ "$PHASE" = all ] || [ "$PHASE" = scaling ]; then
  scaling scaling "$IDEAL" -1 8gpu_scaling.csv
  scaling scaling_with_delay "$DELAY" "$DELAY" 8gpu_scaling_with_delay.csv
  echo "=== scaling done $(date)"
fi
if [ "$PHASE" = all ] || [ "$PHASE" = delay ]; then
  delay_sweep
  echo "=== delay sweep done $(date)"
fi
echo "${MACHINE}_DONE -> $OUT_DIR"
