# paper_data

| Folder | Paper | Script (`scripts/`) |
|---|---|---|
| `motivation/` | Fig. 3 | `motivation_cdf.py` |
| — (analytical) | Figs. 6a, 10 | `analysis_plots.py`, `scaling_sim.py` |
| `synthesis_times/` | Figs. 6b, 11 | `synthesis_time_plot.py` |
| `ar_benchmarks/a100-8gpu/`, `h200-8gpu/` | Fig. 8 | `ar_benchmark_plots.py` |
| `reducescatter/` | Fig. 9 | `reducescatter_plot.py` |
| `ar_benchmarks/a100-8gpu-channels/` | Fig. 12 | `channel_sweep_plot.py` |
| `perlmutter_4gpu/` | Fig. 13 | `combined_4gpu_plot.py` |
| `ar_benchmarks/multinode-8gpu/combined-1gib-delay/` | Fig. 14 | `ar_benchmark_plots.py` |
| `e2e_simulation/` | Figs. 15, 16 | `e2e_simulation.py`, `e2e_sim_plot.py` |
| `e2e_training/`, `control_plane_latency/` | Table 2, Sec. 7.2 | `table2.py` |
| `figures/` | the paper's figure PDFs | |

- `make_figures.sh` regenerates every figure into `out/figures/`.
- `check_claims.py` and `table2.py` recompute the numbers in the text.
- `check_raw.py` regenerates the plotted microbenchmark CSVs from `raw/`.

Microbenchmark CSVs have the columns `algorithm, buffer_size_bytes, iteration, delay, runtime_ms, bw_gbs`
(`delay = -1`: the delay hides all pre-work); the channel-sweep CSVs have
`algorithm, buffer_size_bytes, channels, iteration, runtime_ms`, and the ReduceScatter CSVs
`buffer_size_bytes, iteration, runtime_ms, bw_gbs`. `raw/` holds the executor's output. Step logs
(`*.steplog/rank<r>.json`) hold per-step and per-AllReduce timings of each rank. In `e2e_simulation/`, `inputs/` are
FlexNet's communication tasks, `outputs{,_v2}/` the α-β times from `e2e_simulation.py`, and `sim-results{,_v2}/`
FlexNet's iteration times (FlexNet is external).
