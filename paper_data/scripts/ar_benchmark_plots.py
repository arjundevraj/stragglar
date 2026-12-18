"""Fig. 8 (DGX A100 and H200) and Fig. 14 (L40 cluster): the three AllReduce microbenchmark panels of one run.

  (a) bandwidth per buffer size, optimistic case (the straggler's delay hides LEAP's 7-rank ReduceScatter and the
      Broadcast baselines' 7-rank AllReduce),
  (b) the same with the machine's mean straggler delay from Sec. 3, so pre-work that does not fit is exposed,
  (c) time vs straggler delay at a fixed buffer size, including the delay itself.

Panels (a)/(b) read runtimes that exclude the delay (timed from the straggler's arrival); panel (c) reads the file
whose runtimes include it. The run's config.txt names the machine and the panel (c) file (delay_tag).

Usage: python3 ar_benchmark_plots.py <run directory under ../ar_benchmarks> <out.pdf>
"""
import os
import sys

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import algo_name

H = os.path.dirname(os.path.abspath(__file__))
BENCH_ROOT = os.path.join(H, "..", "ar_benchmarks")

if len(sys.argv) != 3:
    sys.exit(__doc__)
run, OUT = sys.argv[1], sys.argv[2]
DATA = run if os.path.isdir(run) else os.path.join(BENCH_ROOT, run)
with open(os.path.join(DATA, "config.txt")) as f:
    config = dict(line.strip().split("=", 1) for line in f if "=" in line)
world_size = int(config.get("world_size", 8))
if config.get("remote_transport") == "PortChannel/MSCCL++-RDMA":
    caption, tag = "NVIDIA L40 cluster (4 servers x 2 GPU / server), full mesh", "multinode-L40"
else:
    name = os.path.basename(os.path.normpath(DATA))
    tag = config.get("machine") or next((m for m in ("A100", "H200") if m in name.upper()), name)
    caption = f"NVIDIA DGX {tag}"
os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)

GiB = 1024 ** 3

df1 = pd.read_csv(f"{DATA}/{world_size}gpu_scaling.csv")
df2 = pd.read_csv(f"{DATA}/{world_size}gpu_scaling_with_delay.csv")
delay_tag = config["delay_tag"]
df3 = pd.read_csv(f"{DATA}/{world_size}gpu_delay_{delay_tag}.csv")
for _d in (df1, df2, df3):
    _d["algorithm"] = _d["algorithm"].map(algo_name)

canonical_sizes = [256 << 10, 1 << 20, 4 << 20, 16 << 20, 64 << 20, 256 << 20, 1 << 30, 2 << 30]
canonical_labels = ["256 KiB", "1 MiB", "4 MiB", "16 MiB", "64 MiB", "256 MiB", "1 GiB", "2 GiB"]

# Plot only measured sizes.
present_sizes = set(df1["buffer_size_bytes"]) & set(df2["buffer_size_bytes"])
canonical_sizes, canonical_labels = map(list, zip(*[(n, label) for n, label in zip(canonical_sizes, canonical_labels)
                                                     if n in present_sizes]))

labels = {"stragglar": "Leap (Ours)", "rhd": "RHD", "ring": "Ring", "direct": "Broadcast",
          "direct_sag": "Pipelined Broadcast", "allpairs": "MSCCL AllPairs"}
colors = {"stragglar": "dodgerblue", "rhd": "#F2C14E", "ring": "#90BE6D", "direct": "#F28482", "direct_sag": "#B5838D",
          "allpairs": "#B0A8A0"}
algorithms = ["stragglar", "allpairs", "rhd", "ring", "direct", "direct_sag"]
available = set(df1["algorithm"]) | set(df2["algorithm"]) | set(df3["algorithm"])
algorithms = [alg for alg in algorithms if alg in available]

bar_width = 0.13
x = np.arange(len(canonical_sizes))
plt.rcParams.update({"font.size": 17})
fig = plt.figure(figsize=(20, 5))
gs = gridspec.GridSpec(1, 3, width_ratios=[2.2, 2.2, 1.6])
axes = [plt.subplot(gs[i]) for i in range(3)]


def bandwidth_panel(ax, df, title):
    df = df[(df["runtime_ms"] > 0) & df["buffer_size_bytes"].isin(canonical_sizes)].copy()
    # Times are measured from the straggler's arrival.
    df["bw_gibs"] = df["buffer_size_bytes"] / (df["runtime_ms"] / 1000.0) / GiB
    df["canonical_size"] = df["buffer_size_bytes"].apply(
        lambda size: min(canonical_sizes, key=lambda c: abs(c - size)))
    grouped = df.groupby(["algorithm", "canonical_size"])["bw_gibs"].agg(["mean", "sem"]).reset_index()
    for i, alg in enumerate(algorithms):
        sub = grouped[grouped["algorithm"] == alg]
        y = [sub[sub["canonical_size"] == c]["mean"].values[0] if not sub[sub["canonical_size"] == c].empty else 0
             for c in canonical_sizes]
        e = [sub[sub["canonical_size"] == c]["sem"].values[0] if not sub[sub["canonical_size"] == c].empty else 0
             for c in canonical_sizes]
        # centre the group of len(algorithms) bars on the tick
        ax.bar(x + (i - (len(algorithms) - 1) / 2) * bar_width, y, yerr=e, capsize=2, width=bar_width,
               label=labels[alg], color=colors[alg])
    ax.set_xticks(x)
    ax.set_xticklabels(canonical_labels, rotation=30, ha="right")
    ax.set_xlabel("Buffer Size", fontsize=22)
    ax.set_ylabel("Alg. Bandwidth (GiB/s)", fontsize=22)
    ax.set_title(title, fontsize=22)


# The H200 figure sits under the A100 one in the paper: continue its panel letters and
# drop the legend, which the A100 figure already carries.
second_row = tag == "H200"
p1, p2, p3 = ("(d)", "(e)", "(f)") if second_row else ("(a)", "(b)", "(c)")
bandwidth_panel(axes[0], df1, f"{p1} Bandwidth Scaling: Optimistic Case")
bandwidth_panel(axes[1], df2, f"{p2} Bandwidth Scaling: Average Case")

# --- (c) time vs straggler delay at the configured size (includes the delay) ---
grouped3 = df3.groupby(["algorithm", "delay"])["runtime_ms"].agg(["mean", "sem"]).reset_index()
for alg in algorithms:
    sub = grouped3[grouped3["algorithm"] == alg]
    if sub.empty:
        continue
    axes[2].errorbar(sub["delay"], sub["mean"], yerr=sub["sem"], label=labels[alg],
                     marker="o", lw=3, capsize=2, color=colors[alg])

# Critical delay: where LEAP overtakes the best baseline.
stragglar = grouped3[grouped3["algorithm"] == "stragglar"].set_index("delay")["mean"]
baseline_algs = [a for a in algorithms if a != "stragglar"]  # plotted baselines only
base = (grouped3[grouped3["algorithm"].isin(baseline_algs)].groupby("delay")["mean"].min())
crossing = None
common = sorted(set(stragglar.index) & set(base.index))
for lo, hi in zip(common, common[1:]):
    gap_lo, gap_hi = stragglar[lo] - base[lo], stragglar[hi] - base[hi]
    if gap_lo > 0 >= gap_hi:  # LEAP goes from behind to ahead in this interval
        crossing = lo + gap_lo / (gap_lo - gap_hi) * (hi - lo)
        break
if crossing is not None:
    axes[2].axvline(crossing, color="black", linestyle=":" if tag == "multinode-L40" else "--", lw=2)
    # Place the label at the height furthest from every curve.
    lo_y, hi_y = axes[2].get_ylim()
    x_text = crossing + 0.8
    near = [np.interp(x_text, sub["delay"], sub["mean"])
            for alg in algorithms
            for sub in [grouped3[grouped3["algorithm"] == alg].sort_values("delay")] if not sub.empty]
    # Candidate heights 0.75-0.95 of the axis; clearance includes the top spine.
    def clearance(f):
        y = lo_y + f * (hi_y - lo_y)
        return min([abs(y - c) for c in near] + [hi_y - y]) / (hi_y - lo_y)
    frac = max((0.75 + 0.01 * k for k in range(0, 21)), key=lambda f: (clearance(f), -f))
    axes[2].text(x_text, lo_y + frac * (hi_y - lo_y), f"Critical delay\n≈ {crossing:.1f} ms" if tag == "multinode-L40" else "Critical delay",
                 fontsize=16, color="black", ha="left", va="center")
    print(f"critical delay: {crossing:.2f} ms")
elif len(common) and all(stragglar[d] <= base[d] for d in common):
    print("LEAP is ahead of every baseline at every measured delay")
else:
    print("no crossing between LEAP and the best baseline in the measured range")

axes[2].set_xlabel("Straggler Delay (ms)", fontsize=22)
axes[2].set_ylabel("Time (ms)", fontsize=22)
axes[2].set_title(f"{p3} Straggler Delay ({delay_tag})", fontsize=22)

handles, legend_labels = axes[0].get_legend_handles_labels()
if not second_row:
    fig.legend(handles, legend_labels, loc="upper center", bbox_to_anchor=(0.53, 1.15),
               ncol=len(algorithms), frameon=False, fontsize=24)
fig.text(0.53, 0.99, caption, ha="center", va="top", fontsize=29)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(OUT, bbox_inches="tight", format="pdf")
print(f"wrote {OUT}")
png_out = os.path.splitext(OUT)[0] + ".png"
plt.savefig(png_out, bbox_inches="tight", dpi=200)
print(f"wrote {png_out}")
