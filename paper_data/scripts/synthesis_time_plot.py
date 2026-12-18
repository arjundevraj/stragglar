#!/usr/bin/env python3
"""Schedule-synthesis runtime figures:

  Fig. 6b  solution_time_pow2.pdf     n = 8 .. 256
  Fig. 11  solution_time_nonpow2.pdf  n = 6 .. 192

Default: plot the timings recorded for the paper (../synthesis_times/paper_times.csv). To plot your own measurements,
first run
  python3 tools/verify_schedule.py --all --csv out/synthesis_times.csv
and then
  python3 paper_data/scripts/synthesis_time_plot.py out/synthesis_times.csv
The paper reports about 1 s for n = 256 and 2.14 minutes for n = 192 (Figs. 6b, 11).
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.environ.get("FIG_DIR", os.path.join(H, "..", "..", "out", "figures"))
os.makedirs(FIG_DIR, exist_ok=True)

# Default: the timings recorded for the paper. Columns n, kind, seconds (the format verify_schedule.py --csv writes).
if sys.argv[1:2] in (["-h"], ["--help"]): sys.exit(__doc__)
src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(H, "..", "synthesis_times", "paper_times.csv")
if not os.path.isfile(src): sys.exit(f"not found: {src}\n" + __doc__)
rows = list(csv.DictReader(open(src)))
data = {k: ([int(r["n"]) for r in rows if r["kind"] == k], [float(r["seconds"]) for r in rows if r["kind"] == k])
        for k in ("pow2", "nonpow2")}
data = {k: v for k, v in data.items() if v[0]}
source = "recorded for the paper" if len(sys.argv) == 1 else src

for kind, fname, fs in (("pow2", "solution_time_pow2.pdf", 19), ("nonpow2", "solution_time_nonpow2.pdf", 19)):
    if kind not in data:
        continue
    xs, ys = data[kind]
    plt.figure(figsize=(7, 4.5))
    plt.rcParams.update({'font.size': 18})
    plt.bar([str(x) for x in xs], ys, color='dodgerblue')
    plt.xlabel(r'Number of ranks ($n$)', fontsize=fs)
    plt.ylabel('Runtime (s)', fontsize=fs)
    plt.yscale('log')
    out = os.path.join(FIG_DIR, fname)
    plt.savefig(out, format='pdf', bbox_inches='tight'); plt.close()
    print(f"{kind} ({source}): " + ", ".join(f"n={x}: {y:.4g} s" for x, y in zip(xs, ys)))
    print("wrote", out)
