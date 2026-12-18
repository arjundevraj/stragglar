#!/bin/bash
# Regenerate every data figure in the paper from paper_data/ (CPU only).
# Output: $FIG_DIR (default out/figures), with the same file names as the paper's PDFs in paper_data/figures/.
set -e
S=$(cd "$(dirname "$0")" && pwd)
export FIG_DIR=${FIG_DIR:-$(cd "$S/../.." && pwd)/out/figures}
mkdir -p "$FIG_DIR"
run() { echo "  $*"; python3 "$S/$@" > "$FIG_DIR/.log_$1.txt" 2>&1 || { cat "$FIG_DIR/.log_$1.txt"; exit 1; }; }
run motivation_cdf.py                                                                   # Fig. 3
run analysis_plots.py                                                                   # Fig. 6a, 10c
run synthesis_time_plot.py                                                              # Fig. 6b, 11
run ar_benchmark_plots.py a100-8gpu "$FIG_DIR/combined_8gpu_results_A100.pdf"                     # Fig. 8 top
run ar_benchmark_plots.py h200-8gpu "$FIG_DIR/combined_8gpu_results_H200.pdf"                     # Fig. 8 bottom
run reducescatter_plot.py H200 A100                                                     # Fig. 9
run scaling_sim.py                                                                      # Fig. 10a, 10b
run channel_sweep_plot.py a100-8gpu-channels                                            # Fig. 12
run combined_4gpu_plot.py                                                               # Fig. 13
run ar_benchmark_plots.py multinode-8gpu/combined-1gib-delay "$FIG_DIR/combined_8gpu_results_multinode.pdf" # Fig. 14
run e2e_sim_plot.py                                                                     # Fig. 15, 16
rm -f "$FIG_DIR"/.log_*.txt
missing=0
for f in "$S"/../figures/*.pdf; do [ -f "$FIG_DIR/$(basename "$f")" ] || { echo "MISSING $(basename "$f")"; missing=1; }; done
[ $missing = 0 ] && echo "$(ls "$S"/../figures/*.pdf | wc -l | tr -d ' ') figures written to $FIG_DIR"
exit $missing
