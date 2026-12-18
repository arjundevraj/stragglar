"""App. E, Fig. 12: channel-count sensitivity on the DGX A100, from run_channel_sweep.sh.

Two figures, one per CSV the run has: 8gpu_channels.csv (optimistic: all pre-work hidden) ->
channel_sweep_<machine>_optimistic.pdf, 8gpu_channels_with_delay.csv (the machine's mean straggler
delay, pre-work that does not fit is exposed) -> channel_sweep_<machine>_avg_delay.pdf.
Each: one bandwidth-vs-channels panel per buffer size (every algorithm at the SAME channel count).

Points are the mean over the iterations with standard-error bars (as in ar_benchmark_plots.py).
Also prints the table behind the figure: mean time per (size, algorithm, channels), each
algorithm's spread over the channel range, and LEAP's speedups.

Usage: python3 channel_sweep_plot.py [run_dir_or_name] [out_prefix]
"""
import os
import sys

import matplotlib.pyplot as plt
import pandas as pd

from common import algo_name

RUN = "a100-8gpu-channels"

H = os.path.dirname(os.path.abspath(__file__))
if sys.argv[1:2] in (["-h"], ["--help"]): sys.exit(__doc__)
run = sys.argv[1] if len(sys.argv) > 1 else RUN
DATA = run if os.path.isdir(run) else os.path.join(H, "..", "ar_benchmarks", run)
if not os.path.isfile(os.path.join(DATA, "config.txt")): sys.exit(f"no run at {DATA}\n" + __doc__)
name = os.path.basename(os.path.normpath(DATA))
config = dict(line.strip().split("=", 1) for line in open(os.path.join(DATA, "config.txt")) if "=" in line)
machine = config.get("machine", "A100")
PREFIX = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.environ.get("FIG_DIR", os.path.join(H, "..", "..", "out", "figures")), f"channel_sweep_{machine}")

# same labels / colours as ar_benchmark_plots.py
labels = {"stragglar": "Leap (Ours)", "rhd": "RHD", "ring": "Ring", "direct": "Broadcast",
          "direct_sag": "Pipelined Broadcast", "allpairs": "MSCCL AllPairs"}
colors = {"stragglar": "dodgerblue", "rhd": "#F2C14E", "ring": "#90BE6D", "direct": "#F28482", "direct_sag": "#C0504D",
          "allpairs": "#B0A8A0"}
algorithms = ["stragglar", "allpairs", "rhd", "ring", "direct", "direct_sag"]
GiB = 1024 ** 3

plt.rcParams.update({"font.size": 15})


def plot_case(csv_name, case, OUT):
    df = pd.read_csv(os.path.join(DATA, csv_name))
    df["algorithm"] = df["algorithm"].map(algo_name)
    algs = [a for a in algorithms if a in set(df["algorithm"])]
    sizes = sorted(df["buffer_size_bytes"].unique())
    chans = sorted(df["channels"].unique())
    xpos = {c: i for i, c in enumerate(chans)}  # categorical x: the counts are not evenly spaced
    g = df.groupby(["buffer_size_bytes", "algorithm", "channels"])["runtime_ms"]
    med = g.mean().unstack("channels")  # mean time per point
    sem = g.sem().unstack("channels")

    def size_label(n):
        return f"{n // GiB} GiB" if n >= GiB else f"{n >> 20} MiB"

    ncols = len(sizes)
    fig, axes = plt.subplots(1, ncols, figsize=(5.2 * ncols, 4.6))
    for ax, n in zip(axes, sizes):
        for alg in algs:
            t, e = med.loc[(n, alg)], sem.loc[(n, alg)]
            bw = n / (t.values / 1e3) / GiB
            ax.errorbar([xpos[c] for c in t.index], bw, yerr=bw * e.values / t.values, marker="o", lw=2.5,
                        color=colors[alg], label=labels[alg], capsize=3, ecolor="black", elinewidth=1)
        ax.set_title(f"{size_label(n)}", fontsize=19)
        ax.set_ylabel("Alg. Bandwidth (GiB/s)", fontsize=18)
        ax.set_ylim(bottom=0)

    for ax in axes:
        ax.set_xticks(range(len(chans)))
        ax.set_xticklabels(chans)
        ax.set_xlabel("Channels (all algorithms)", fontsize=18)

    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=len(algs), frameon=False,
               fontsize=17)
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
    plt.savefig(OUT, bbox_inches="tight", format="pdf")
    plt.savefig(os.path.splitext(OUT)[0] + ".png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"wrote {OUT}")

    # ---- the table behind the figure
    pd.set_option("display.width", 200)
    for n in sizes:
        t = med.loc[n].loc[algs]
        print(f"\n## [{case}] {size_label(n)}: mean time (ms) per channel count; spread = (max - min) / min over the channel range")
        out = t.round(3).copy()
        out["best C"] = t.idxmin(axis=1)
        out["spread"] = ((t.max(axis=1) / t.min(axis=1) - 1) * 100).round(1).astype(str) + "%"
        out.index = [labels[a] for a in out.index]
        print(out.to_string())
        sp = (t.drop(index="stragglar") / t.loc["stragglar"]).round(3)
        sp.loc["best baseline"] = (t.drop(index="stragglar").min() / t.loc["stragglar"]).round(3)
        sp.index = [labels.get(a, a) for a in sp.index]
        print("LEAP speedup over:")
        print(sp.to_string())


for csv_name, case, tag in (("8gpu_channels.csv", "optimistic", "optimistic"),
                            ("8gpu_channels_with_delay.csv", f"avg. delay {config.get('delay_with_delay', '?')} ms", "avg_delay")):
    path = os.path.join(DATA, csv_name)
    if os.path.isfile(path) and sum(1 for _ in open(path)) > 1:  # skip a sweep that has not produced rows yet
        plot_case(csv_name, case, f"{PREFIX}_{tag}.pdf")
