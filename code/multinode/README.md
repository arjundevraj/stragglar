# Multi-node benchmark (Fig. 14)

Needs 4 hosts × 2 GPUs with RDMA NICs in a full host mesh, MSCCL++ v0.10.0 built at `$MSCCLPP_ROOT`, and
passwordless SSH between the hosts.

| File | Purpose |
|---|---|
| `bench.cu` | benchmark; checks every result element-wise |
| `transport.hpp`, `local_staging.hpp` | MSCCL++ connections; same-host staging |
| `build.sh` | builds `build/multinode_bench` |
| `run.py` | launches the 8 ranks over SSH |
| `analyze.py`, `combine.py` | convert a run to the plotting CSVs; merge suites |

```bash
export MSCCLPP_ROOT=/path/to/mscclpp MULTINODE_HOSTS=h0,h1,h2,h3 MULTINODE_BOOTSTRAP_ADDR=<IP of h0>
bash code/multinode/build.sh
python3 code/multinode/run.py --phase smoke --output out/multinode-smoke
python3 code/multinode/run.py --phase all --iterations 5 --output out/multinode
python3 code/multinode/analyze.py out/multinode
```

Paper data: `paper_data/ar_benchmarks/multinode-8gpu/combined-1gib-delay/`
(`python3 paper_data/scripts/ar_benchmark_plots.py multinode-8gpu/combined-1gib-delay out/fig14.pdf`).
