"""Fig. 9 (rs_H200, rs_A100): 7-rank ReduceScatter time vs buffer size, with the ideal-delay region shaded and the
mean straggler delay measured in Sec. 3 (5.97 ms on H200, Qwen3-8B; 10.68 ms on A100, Qwen3-4B) as a dashed line.

Data: ../reducescatter/rs_profiling_{H200,A100}.csv (or RS_CSV=<file>, e.g. a rerun from rs-profiler.sh).

Usage: python3 reducescatter_plot.py [H200|A100 ...]   (default: both)
"""
import os
import sys

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import pandas as pd

H = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(H, "..", "reducescatter")
FIG_DIR = os.environ.get("FIG_DIR", os.path.join(H, "..", "..", "out", "figures"))
os.makedirs(FIG_DIR, exist_ok=True)

AVG_DELAY_MS = {"H200": 5.97, "A100": 10.68}
Y_LIM_MS = (0.05, 32)  # same axis on every machine

# === Canonical buffer sizes and labels ===
canonical_sizes = [
    1 * 1024 * 1024, 4 * 1024 * 1024,
    16 * 1024 * 1024, 64 * 1024 * 1024,
    256 * 1024 * 1024, 1024 * 1024 * 1024,
    2 * 1024 * 1024 * 1024, 4 * 1024 * 1024 * 1024
]
canonical_labels = [
    '1 MiB', '', '16 MiB', '',
    '256 MiB', '', '', '4 GiB'
]


# === Helper to map sizes to canonical bins ===
def map_to_canonical(size):
    return min(canonical_sizes, key=lambda x: abs(x - size))


def plot(machine):
    delay = AVG_DELAY_MS[machine]
    plt.rcdefaults()

    # === Load and process the data ===
    df = pd.read_csv(os.environ.get("RS_CSV") or os.path.join(DATA_DIR, f"rs_profiling_{machine}.csv"))
    df['canonical_size'] = df['buffer_size_bytes'].apply(map_to_canonical)

    # === Group by canonical size ===
    grouped = df.groupby('canonical_size')['runtime_ms'].agg(['mean', 'sem']).reset_index()

    # === Extract data for plotting ===
    x_vals, y_vals, y_errs = [], [], []
    for cs in canonical_sizes:
        row = grouped[grouped['canonical_size'] == cs]
        if not row.empty:
            x_vals.append(cs)
            y_vals.append(row['mean'].values[0])
            y_errs.append(row['sem'].values[0])

    y_upper = Y_LIM_MS[1]  # shade up to the (shared) top of the axis

    # === Plot ===
    plt.rcParams.update({'font.size': 14})
    plt.figure(figsize=(5.5, 3.7))

    c = '#F28482'
    # Fill above the RS line
    plt.fill_between(x_vals, y_vals, y_upper, color=c, alpha=0.15, label='Above RS')

    # add text for the shaded area in the middle of it
    plt.text(0.5 * x_vals[1], y_upper * 0.05, 'Ideal delay',
             fontsize=17, color=c, fontweight='demibold')

    # Plot RS line with error bars
    plt.errorbar(x_vals, y_vals, yerr=y_errs, fmt='-o',
                 capsize=5, linewidth=3.5, color=c, label='ReduceScatter')

    # Add average delay line
    plt.axhline(y=delay, color='black', linestyle='--', linewidth=2)
    plt.text(x_vals[0], delay * 1.1, 'Avg. Delay in Experiments',
             fontsize=15, color='black')

    # Scales and ticks
    plt.xscale('log', base=2)
    plt.yscale('log', base=2)
    plt.ylim(*Y_LIM_MS)
    plt.xticks(ticks=canonical_sizes, labels=canonical_labels)
    plt.gca().yaxis.set_major_formatter(ticker.FuncFormatter(lambda y, _: f"{y:.2f} ms"))

    # Labels and save
    plt.xlabel('Buffer Size', fontsize=18)
    plt.ylabel('Time (ms)', fontsize=18)
    plt.grid(True, linestyle='--', linewidth=1)
    plt.tight_layout()
    out = os.path.join(FIG_DIR, f"rs_{machine}.pdf")
    plt.savefig(out, bbox_inches='tight')
    plt.close()
    print(f"wrote {out}")


if sys.argv[1:2] in (["-h"], ["--help"]) or not set(sys.argv[1:]) <= {"H200", "A100"}: sys.exit(__doc__)
for m in sys.argv[1:] or ["H200", "A100"]:
    plot(m)
