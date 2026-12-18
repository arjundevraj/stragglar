"""scaling_pow2 / scaling_nonpow2: alpha-beta model speedup over Ring vs number of ranks (1 GiB buffer),
with LEAP's ideal (full ReduceScatter overlap) and worst (no overlap) cases bounding the shaded band.

No input data.

Usage: python3 scaling_sim.py
"""
import os

import matplotlib.pyplot as plt
import numpy as np

H = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.environ.get("FIG_DIR", os.path.join(H, "..", "..", "out", "figures"))
os.makedirs(FIG_DIR, exist_ok=True)

colors = {
    'stragglar':     'dodgerblue',
    'rhd':    '#F2C14E',
    'ring':   '#90BE6D',
    'direct': '#F28482',
    'allpairs':  '#B0A8A0'
}

markers = {
    'stragglar': 'o',        # circle
    'allpairs': 's',  # square
    'rhd': '^',       # triangle
    'ring': 'D',      # diamond
    'direct': 'v'     # upside-down triangle
}

# === Alpha-beta model parameters ===
a = 3 / 1000                      # alpha (ms)
b = 1000 / (450 * 1024 ** 3)      # beta (ms/byte)
s = 1 * 1024**3                   # buffer size in bytes (1 GiB)
SAR_cofficients = {192: 208, 96: 108, 48: 57, 24: 27, 12: 15, 6: 7}


# === Cost models (powers of two use the closed forms) ===
def ring_cost(n, a, b, s):
    return (2 * (n - 1)) * a + ((2 * (n - 1)) / n) * s * b


def rhd_cost(n, a, b, s):
    return (2 * np.log2(n)) * a + ((2 * (n - 1)) / n) * s * b


def direct_cost(n, a, b, s):
    return np.log2(n) * a + np.log2(n) * s * b


def msccl_cost(n, a, b, s):
    return 2 * a + ((2 * (n - 1)) / n) * s * b


def stragglar_best_cost(n, a, b, s):
    if n in SAR_cofficients:
        c = SAR_cofficients[n]
        return c * a + (c / (n - 1)) * s * b
    # Full overlap of RS during straggler delay
    return ((n - 2 + np.log2(n)) * a
            + ((n - 2 + np.log2(n)) / (n - 1)) * s * b)


def stragglar_worst_cost(n, a, b, s):
    # No overlap: (n-2)a + ((n-2)/(n-1)) s b extra on top of best
    base = stragglar_best_cost(n, a, b, s)
    return ((n - 2) * a
            + ((n - 2) / (n - 1)) * s * b
            + base)


# === Compute speedups over Ring ===
def speedups_over_ring(N):
    sp = {k: [] for k in ['ring', 'rhd', 'direct', 'allpairs', 'stragglar_best', 'stragglar_worst']}
    for n in N:
        r = ring_cost(n, a, b, s)
        sp['ring'].append(1.0)          # ring vs ring
        sp['rhd'].append(r / rhd_cost(n, a, b, s))
        sp['direct'].append(r / direct_cost(n, a, b, s))
        sp['allpairs'].append(r / msccl_cost(n, a, b, s))
        sp['stragglar_best'].append(r / stragglar_best_cost(n, a, b, s))
        sp['stragglar_worst'].append(r / stragglar_worst_cost(n, a, b, s))
    return sp


def plot(N, out_name):
    plt.rcdefaults()
    sp = speedups_over_ring(N)

    plt.figure(figsize=(7, 4))
    plt.xscale('log', base=2)
    plt.rcParams.update({'font.size': 18})

    # LEAP best (solid) and worst (dashed), same color, fill band between
    plt.plot(N, sp['stragglar_best'],
             label='LEAP (ideal)', color=colors['stragglar'],
             marker=markers['stragglar'], lw=3)

    plt.plot(N, sp['stragglar_worst'],
             label='LEAP (worst)', color=colors['stragglar'],
             linestyle='--', marker='o', lw=3, ms=6, markerfacecolor='none')

    plt.fill_between(N, sp['stragglar_worst'], sp['stragglar_best'],
                     alpha=0.13, color=colors['stragglar'])

    # Other algorithms
    plt.plot(N, sp['allpairs'],
             label='MSCCL', color=colors['allpairs'],
             marker=markers['allpairs'], lw=3)

    plt.plot(N, sp['rhd'],
             label='RH/D', color=colors['rhd'],
             marker=markers['rhd'], lw=3)

    plt.plot(N, sp['ring'],
             label='Ring', color='black',
             lw=3.2)

    plt.plot(N, sp['direct'],
             label='Broadcast', color=colors['direct'],
             marker=markers['direct'], lw=3)

    # Axes, ticks, labels
    plt.xticks(N, labels=N, fontsize=18)
    plt.tick_params(axis='y', labelsize=18)
    plt.xlabel(r'Number of Ranks ($n$)', fontsize=22)
    plt.ylabel('Speedup over Ring', fontsize=22)
    plt.ylim(0, 2)

    # Legend above, centered
    plt.legend(
        frameon=False,
        fontsize=18,
        ncol=3,
        loc='upper center',
        bbox_to_anchor=(0.5, 1.3)
    )

    out = os.path.join(FIG_DIR, out_name)
    plt.savefig(out, bbox_inches='tight', format='pdf')
    plt.close()
    print(f"wrote {out}")


plot([8, 16, 32, 64, 128, 256], 'scaling_pow2.pdf')
plot([6, 12, 24, 48, 96, 192], 'scaling_nonpow2.pdf')
