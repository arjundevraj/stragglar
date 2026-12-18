#!/bin/bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
MSCCLPP_ROOT=${MSCCLPP_ROOT:?set MSCCLPP_ROOT to an MSCCL++ checkout built in its build/ directory}
mkdir -p "$ROOT/code/multinode/build"
nvcc -DAR_MULTINODE=1 -DAR_NR=8 -O3 -std=c++17 -arch=sm_89 \
 -I "$MSCCLPP_ROOT/include" -I "$MSCCLPP_ROOT/build/include" \
 "$ROOT/code/multinode/bench.cu" -L "$MSCCLPP_ROOT/build/lib" -lmscclpp \
 -Xlinker -rpath -Xlinker "$MSCCLPP_ROOT/build/lib" -Xcompiler -pthread \
 -o "$ROOT/code/multinode/build/multinode_bench.new"
if ldd "$ROOT/code/multinode/build/multinode_bench.new" | grep -qi nccl; then
 echo 'Unexpected NCCL dependency' >&2; exit 1
fi
"$ROOT/code/multinode/build/multinode_bench.new" --check-schedules
mv "$ROOT/code/multinode/build/multinode_bench.new" "$ROOT/code/multinode/build/multinode_bench"
