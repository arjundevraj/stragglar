"""combined_4gpu_results: AllReduce microbenchmark on a 4-GPU Perlmutter node (3 panels).

  (a) bandwidth per buffer size, optimistic case, (b) with the 9.455 ms average-case straggler delay,
  (c) time vs straggler delay at 1 GiB, with the critical delay against Ring.

Data: ../perlmutter_4gpu/.

Usage: python3 combined_4gpu_plot.py
"""
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.gridspec as gridspec

H = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get('DATA_DIR', os.path.join(H, '..', 'perlmutter_4gpu'))
FIG_DIR = os.environ.get('FIG_DIR', os.path.join(H, "..", "..", "out", "figures"))
os.makedirs(FIG_DIR, exist_ok=True)

df1 = pd.read_csv(os.path.join(DATA_DIR, '4gpu_scaling.csv'))
df2 = pd.read_csv(os.path.join(DATA_DIR, '4gpu_scaling_with_delay.csv'))
df3 = pd.read_csv(os.path.join(DATA_DIR, '4gpu_delay_1GiB.csv'))
from common import algo_name  # noqa: E402
for _d in (df1, df2, df3):
    _d['algorithm'] = _d['algorithm'].map(algo_name)
canonical_sizes = [
    256 * 1024, 1 * 1024 * 1024, 4 * 1024 * 1024,
    16 * 1024 * 1024, 64 * 1024 * 1024, 256 * 1024 * 1024,
    512 * 1024 * 1024, 1024 * 1024 * 1024,
]
canonical_labels = [
    '256 KiB', '1 MiB', '4 MiB', '16 MiB',
    '64 MiB', '256 MiB', '512 MiB', '1 GiB'
]

# --- Setup ---
labels = {
    'stragglar': 'LEAP',
    'rhd': 'RHD',
    'ring': 'Ring',
    'direct': 'Broadcast'
}

colors = {
    'stragglar':     'dodgerblue',
    'rhd':    '#F2C14E',
    'ring':   '#90BE6D',
    'direct': '#F28482'
}

algorithms = ['stragglar', 'rhd', 'ring', 'direct']

bar_width = 0.2
x = np.arange(len(canonical_sizes))

plt.rcParams.update({'font.size': 17})
fig = plt.figure(figsize=(20, 5))
gs = gridspec.GridSpec(1, 3, width_ratios=[2.2, 2.2, 1.6])
axes = [plt.subplot(gs[i]) for i in range(3)]

# --- First subplot: 4GPU scaling ---
df1['canonical_size'] = df1['buffer_size_bytes'].apply(lambda size: min(canonical_sizes, key=lambda x: abs(x - size)))
grouped1 = df1.groupby(['algorithm', 'canonical_size'])['bw_gbs'].agg(['mean', 'sem']).reset_index()

for i, alg in enumerate(algorithms):
    subdf = grouped1[grouped1['algorithm'] == alg]
    y_vals, y_errs = [], []
    for cs in canonical_sizes:
        row = subdf[subdf['canonical_size'] == cs]
        y_vals.append(row['mean'].values[0] if not row.empty else 0)
        if alg in ['ring', 'stragglar']:
            print(f"{alg}, Buffer Size: {cs}, Mean Bandwidth: {row['mean'].values[0] if not row.empty else 0}, Runtime: {cs / (row['mean'].values[0] * 1024**3) * 1000}")
        y_errs.append(row['sem'].values[0] if not row.empty else 0)
    x_pos = x - 0.3 + i * bar_width
    axes[0].bar(x_pos, y_vals, yerr=y_errs, capsize=2,
                width=bar_width, label=labels[alg], color=colors[alg])
axes[0].set_xticks(x)
axes[0].set_xticklabels(canonical_labels, rotation=30, ha='right')
axes[0].set_xlabel('Buffer Size', fontsize=22)
axes[0].set_ylabel('Alg. Bandwidth (GiB/s)', fontsize=22)
axes[0].set_title('(a) Bandwidth Scaling: Optimistic Case', fontsize=22)

# --- Second subplot: 4GPU scaling with delay ---
df2['canonical_size'] = df2['buffer_size_bytes'].apply(lambda size: min(canonical_sizes, key=lambda x: abs(x - size)))
grouped2 = df2.groupby(['algorithm', 'canonical_size'])['bw_gbs'].agg(['mean', 'sem']).reset_index()

for i, alg in enumerate(algorithms):
    subdf = grouped2[grouped2['algorithm'] == alg]
    y_vals, y_errs = [], []
    for cs in canonical_sizes:
        row = subdf[subdf['canonical_size'] == cs]
        y_vals.append(row['mean'].values[0] if not row.empty else 0)
        y_errs.append(row['sem'].values[0] if not row.empty else 0)
    x_pos = x - 0.3 + i * bar_width
    axes[1].bar(x_pos, y_vals, yerr=y_errs, capsize=2,
                width=bar_width, label=labels[alg], color=colors[alg])
axes[1].set_xticks(x)
axes[1].set_xticklabels(canonical_labels, rotation=30, ha='right')
axes[1].set_xlabel('Buffer Size', fontsize=22)
axes[1].set_ylabel('Alg. Bandwidth (GB/s)', fontsize=22)
axes[1].set_title('(b) Bandwidth Scaling: Average Case', fontsize=22)

# --- Third subplot: delay vs runtime ---
grouped3 = df3.groupby(['algorithm', 'delay'])['runtime_ms'].agg(['mean', 'sem']).reset_index()

for alg in ['stragglar', 'rhd', 'ring', 'direct']:
    subdf = grouped3[grouped3['algorithm'] == alg]
    axes[2].errorbar(subdf['delay'], subdf['mean'], yerr=subdf['sem'],
                     label=labels[alg], marker='o', lw=3, capsize=2, color=colors[alg])

# Find intersection point between 'stragglar' and 'ring'
stragglar_data = grouped3[grouped3['algorithm'] == 'stragglar']
ring_data = grouped3[grouped3['algorithm'] == 'ring']
intersection_delay = None

for delay in stragglar_data['delay']:
    stragglar_mean = stragglar_data[stragglar_data['delay'] == delay]['mean'].values[0]
    if delay in ring_data['delay'].values:
        ring_mean = ring_data[ring_data['delay'] == delay]['mean'].values[0]
        if stragglar_mean > ring_mean:
            # Find the next delay point for interpolation
            next_delay = stragglar_data[stragglar_data['delay'] > delay]['delay'].min()
            if next_delay in ring_data['delay'].values:
                next_stragglar_mean = stragglar_data[stragglar_data['delay'] == next_delay]['mean'].values[0]
                next_ring_mean = ring_data[ring_data['delay'] == next_delay]['mean'].values[0]
                
                # Linear interpolation to find intersection
                slope_stragglar = (next_stragglar_mean - stragglar_mean) / (next_delay - delay)
                slope_ring = (next_ring_mean - ring_mean) / (next_delay - delay)
                intersection_delay = delay + (ring_mean - stragglar_mean) / (slope_stragglar - slope_ring)
            break

print(f"critical delay vs Ring: {intersection_delay} ms")

if intersection_delay is not None:
    axes[2].axvline(intersection_delay, color='gray', linestyle='--', lw=2.5)
    axes[2].text(intersection_delay + 0.5, 44.5, 'Critical delay', fontsize=16, color='black')

axes[2].set_yticks([20, 30, 40, 50])
axes[2].set_xlabel('Straggler Delay (ms)', fontsize=22)
axes[2].set_ylabel('Time (ms)', fontsize=22)
axes[2].set_title('(c) Impact of Straggler Delay', fontsize=22)

# --- Shared legend ---
handles, legend_labels = axes[0].get_legend_handles_labels()
fig.legend(handles, legend_labels, loc='upper center', bbox_to_anchor=(0.53, 1.03),
           ncol=4, frameon=False, fontsize=24)

plt.tight_layout(rect=[0, 0, 1, 0.95])  # leave space for the legend
plt.savefig(os.path.join(FIG_DIR, 'combined_4gpu_results.pdf'), bbox_inches='tight', format='pdf')
print('wrote', os.path.join(FIG_DIR, 'combined_4gpu_results.pdf'))
