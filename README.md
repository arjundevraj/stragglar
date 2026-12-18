# StragglAR/LEAP: Near-Optimal AllReduce under Temporal Asymmetry

This repo contains the StragglAR/LEAP schedule synthesizer, the CUDA executor for StragglAR/LEAP and the
baselines, the PyTorch/torchtitan integration with the control plane, the benchmark drivers, and the measured data
with the scripts that produce the paper's figures and tables. The GPU experiments need 8-GPU NVLink nodes; their
data is included, and everything else runs on a CPU.

## Layout

```
getting_started.sh        CPU-only check of the artifact
code/
  synthesizer_pow2.py     schedule synthesis, n a power of two
  synthesizer_nonpow2.py  schedule synthesis, even n
  lazy/, lazy-h200/       CUDA executor and microbenchmark, A100 (sm_80) and H200 (sm_90a) builds
  reducescatter.cu        ReduceScatter timing (Fig. 9)
  legacy_nccl/            4-GPU executor (Fig. 13)
  multinode/, mscclpp/    multi-node executor (Fig. 14)
implementation/
  torch_ext/              PyTorch extension with the single-node control plane (Table 2)
  torch_ext_multinode/    same, with the multi-node control plane
e2e/                      torchtitan integration and training runs (Table 2, Fig. 3)
tools/                    schedule checkers
paper_data/               measured data, plotting and analysis scripts, the paper's figure PDFs
```

Names in code and data:

| Paper | Code | Data |
|---|---|---|
| LEAP | `stragglar` | `js` |
| Broadcast | `direct` | `direct` |
| Pipelined Broadcast | `direct_sag` | `direct_sag` |
| MSCCL AllPairs | `allpairs` | `allpairs` |
| Ring, RHD | `ring`, `rhd` | `ring`, `rhd` |

## Getting Started Instructions

Requirements: Python 3 and a C++17 compiler; no GPU.

```bash
pip install -r requirements.txt
bash getting_started.sh
```

Each step prints `PASS` or `FAIL`, and the run ends with `ALL CHECKS PASSED`. Logs go to `out/`.

| Step | Checks |
|---|---|
| `schedcheck_a100`, `schedcheck_h200` | The executor's schedules are correct AllReduces, deadlock-free, and LEAP has the paper's structure for every straggler position |
| `synthesizer` | Synthesized schedules are correct; powers of two take n + log₂n − 2 rounds |
| `e2e_simulation` | Recomputes the α-β inputs of Figs. 15–16 |
| `table2` | Recomputes Table 2 and the control-plane latency |
| `raw_data` | Regenerates the plotted microbenchmark CSVs from the raw executor output |
| `paper_claims` | Recomputes the numbers quoted in the text |
| `figures` | Regenerates all data figures into `out/figures/` (paper versions: `paper_data/figures/`) |

## Detailed Instructions

### From the included data (no GPU)

```bash
bash paper_data/scripts/make_figures.sh      # all figures -> out/figures/
python3 paper_data/scripts/table2.py         # Table 2
python3 paper_data/scripts/check_claims.py   # numbers in the text
python3 paper_data/scripts/check_raw.py      # microbenchmark CSVs from raw/
python3 tools/verify_schedule.py --all       # schedules, Figs. 6b and 11
```

`paper_data/README.md` maps each figure and table to its data and script.

### GPU experiments

New runs write to new directories.

| Experiment | Command | Hardware |
|---|---|---|
| Microbenchmark (Fig. 8) | `MACHINE=A100 bash paper_data/scripts/run_ar_benchmark.sh` (or `MACHINE=H200`); the paper's settings are in the script's header | 8-GPU NVSwitch node |
| Channel sweep (Fig. 12) | `MACHINE=A100 bash paper_data/scripts/run_channel_sweep.sh` | 8-GPU NVSwitch node |
| ReduceScatter (Fig. 9) | `cd paper_data/scripts && bash rs-profiler.sh` (build command in the script) | 8-GPU node |
| 4-GPU node (Fig. 13) | `cd paper_data/scripts && bash run_scaling.sh && bash run_delay.sh` (setup in `run_scaling.sh`) | 4 NVLink-connected A100s |
| Multi-node (Fig. 14) | see `code/multinode/README.md` | 4 hosts × 2 GPUs, RDMA NICs |
| Training (Table 2, Fig. 3) | see `e2e/README.md` | 8×H200 (Fig. 3 also 8×A100) |

Compare a new microbenchmark run with the paper:
`python3 paper_data/scripts/check_claims.py --a100 <dir> --h200 <dir>`, and plot it with
`python3 paper_data/scripts/ar_benchmark_plots.py <dir> out/run.pdf`.

The executor runs 8 ranks with the n = 8 schedules in `code/lazy/schedules.h` (n = 4 in `code/legacy_nccl`).

## License

MIT; see `LICENSE`.
