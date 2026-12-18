"""simulation_e2e_all_delays{,_v2}: FlexNet-simulated BERT iteration time vs number of GPUs, one panel per
per-AllReduce straggler delay.

  simulation_e2e_all_delays.pdf    <- ../e2e_simulation/sim-results     (alpha = 3 us)
  simulation_e2e_all_delays_v2.pdf <- ../e2e_simulation/sim-results_v2  (alpha = 0.7 us)

Usage: python3 e2e_sim_plot.py
"""
import os
import re
from collections import defaultdict

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator

H = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(H, "..", "e2e_simulation")
FIG_DIR = os.environ.get("FIG_DIR", os.path.join(H, "..", "..", "out", "figures"))
os.makedirs(FIG_DIR, exist_ok=True)

# Label and color mappings
labels = {
    'rhd': 'RH/D',
    'ring': 'Ring',
    'stragglar': 'LEAP',
}
colors = {
    'rhd':    '#F2C14E',
    'ring':   '#90BE6D',
    'stragglar': 'dodgerblue',
}

# Delay mapping for subplot titles
delay_mapping = {
    "0-0": "0 ms per AR call",
    "0-5": "0.5 ms per AR call",
    "1-0": "1 ms per AR call",
}

delay_patterns = ["0-0", "0-5", "1-0"]
algorithms = ["ring", "rhd", "stragglar"]
xticks = [8, 16, 32, 64]


def plot(log_folder, out_name):
    plt.rcdefaults()

    # Collect runtime results
    results = defaultdict(lambda: defaultdict(list))
    for filename in sorted(os.listdir(log_folder)):
        match = re.fullmatch(r'simulation_(\d+)\.log', filename)
        if not match:
            continue
        num_gpus = int(match.group(1))
        with open(os.path.join(log_folder, filename)) as f:
            for line in f:
                if "RUNTIME" in line:
                    match = re.search(r'RUNTIME ([\d.]+).*time_([a-z]+)_d(\d+-\d+)\.log', line)
                    if match and match.group(3) in delay_patterns:
                        results[match.group(3)][match.group(2)].append((num_gpus, float(match.group(1))))

    # Plotting
    fig, axes = plt.subplots(1, len(delay_patterns), figsize=(18, 6), sharey=True)

    for i, delay in enumerate(delay_patterns):
        ax = axes[i]
        for algo in algorithms:
            data = sorted(results[delay][algo])
            if not data:
                continue
            x, y = zip(*data)
            ax.plot(x, y, marker='o', lw=3, markersize=8,
                    label=labels.get(algo, algo),
                    color=colors.get(algo, 'black'))

        ax.set_title(f"Delay = {delay_mapping[delay]}", fontsize=24)
        ax.set_xlabel("Number of GPUs", fontsize=22)
        ax.set_ylabel("Iteration Time (ms)" if i == 0 else "", fontsize=22)

        # Use fixed log-scale ticks
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator(xticks))
        ax.xaxis.set_major_formatter(FixedFormatter([str(t) for t in xticks]))
        ax.xaxis.set_minor_locator(FixedLocator([]))  # Remove minor ticks

        ax.tick_params(axis='x', labelsize=20)
        ax.tick_params(axis='y', labelsize=20)
        ax.grid(True)

    # Shared legend
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc='upper center', ncol=len(legend_labels), fontsize=22, frameon=False)

    plt.tight_layout(rect=[0, 0, 1, 0.9])
    out = os.path.join(FIG_DIR, out_name)
    plt.savefig(out, format='pdf', bbox_inches='tight')
    plt.close(fig)
    print(f"wrote {out}")


plot(os.path.join(DATA_DIR, "sim-results"), "simulation_e2e_all_delays.pdf")
plot(os.path.join(DATA_DIR, "sim-results_v2"), "simulation_e2e_all_delays_v2.pdf")
