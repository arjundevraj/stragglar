#!/usr/bin/env python3
"""Closed-form analysis figures (no data, no GPU):

  Fig. 6a  critical_delay_ratio.pdf   worst-case beta optimality gap of LEAP, (log2 n / n) / (2(n-1)/n), in %
                                      (Eq. 5's bandwidth term relative to the bandwidth-optimal 2(n-1)/n S beta)
  Fig. 10c critical_delay.pdf         critical delay (ms) = T-_LEAP (Eq. 3) - T_Ring, for a 1 GiB buffer,
                                      alpha = 3 us, beta = 1 / (450 GiB/s)

Prints the plotted values. Paper text: 1.57% at n = 256 (Sec. 5.2, Fig. 6a); the critical delay approaches 0 as n
grows (Sec. 7.3, Fig. 10c).
Usage: python3 analysis_plots.py      (FIG_DIR=... to write elsewhere; default ../../out/figures)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

H = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.environ.get("FIG_DIR", os.path.join(H, "..", "..", "out", "figures"))
os.makedirs(FIG_DIR, exist_ok=True)

a = 3 / 1000                      # alpha (ms)
b = 1000 / (450 * 1024 ** 3)      # beta (ms/byte)
s = 1 * 1024 ** 3                 # buffer size in bytes (1 GiB)
powers_of_two = [8, 16, 32, 64, 128, 256]


def leap_worst_cost(n, a, b, s):
    """Eq. 3: (n-1)-rank Ring ReduceScatter + LEAP schedule, fully exposed (no straggler delay)."""
    return ((n - 2) * a) + ((n - 2 + np.log2(n)) * a) + (((n - 2 + np.log2(n)) / (n - 1)) * s * b) + ((n - 2) / (n - 1)) * s * b


def ring_cost(n, a, b, s):
    return (2 * (n - 1)) * a + ((2 * (n - 1)) / n) * s * b


# Fig. 10c: critical delay
crit = [leap_worst_cost(n, a, b, s) - ring_cost(n, a, b, s) for n in powers_of_two]
plt.figure(figsize=(7, 4))
plt.rcParams.update({'font.size': 18})
plt.bar([str(x) for x in powers_of_two], crit, color='dodgerblue')
plt.xlabel(r'Number of ranks ($n$)', fontsize=20)
plt.ylabel('Critical delay (ms)', fontsize=20)
out = os.path.join(FIG_DIR, 'critical_delay.pdf')
plt.savefig(out, format='pdf', bbox_inches='tight'); plt.close()
print("Fig. 10c critical delay (ms), 1 GiB:", ", ".join(f"n={n}: {c:.3f}" for n, c in zip(powers_of_two, crit)))
print("wrote", out)

# Fig. 6a: worst-case beta optimality gap
gap = [100 * (np.log2(n) / n) / (2 * (n - 1) / n) for n in powers_of_two]
plt.figure(figsize=(7, 4.5))
plt.rcParams.update({'font.size': 18})
plt.plot(powers_of_two, gap, lw=4, color='dodgerblue', marker='o', markersize=8)
plt.xlabel(r'Number of ranks ($n$)', fontsize=18)
plt.ylabel(r'Worst-case $\beta$ optimality gap (%)', fontsize=16.5)
plt.yticks([0, 5, 10, 15, 20])
out = os.path.join(FIG_DIR, 'critical_delay_ratio.pdf')
plt.savefig(out, format='pdf', bbox_inches='tight'); plt.close()
print("Fig. 6a worst-case beta optimality gap (%):", ", ".join(f"n={n}: {g:.2f}" for n, g in zip(powers_of_two, gap)))
print("wrote", out)
