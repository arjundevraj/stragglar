"""CDF of the straggler delay per gradient AllReduce in plain torchtitan DDP (NCCL, no interventions).
d = second-shortest minus shortest of the 8 ranks' AllReduce kernel durations (the shortest = last arriver).
All four runs (2 models x 2 machines) go on one axes.
Usage: python motivation_cdf.py [out_pdf]   (reads ../motivation/*_ar_delays.json; steps 1-3 excluded)"""
import glob, json, os, sys, statistics as st
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.environ.get("FIG_DIR", os.path.join(H, "..", "..", "out", "figures")), "motivation_delay_cdf.pdf")
NAMES = {"llama3_8b_t8k": "Llama-3-8B", "qwen3_8b_t8k": "Qwen3-8B", "llama3_3b_t8k": "Llama-3.2-3B", "qwen3_4b_t8k": "Qwen3-4B"}
PLATFORM = {"llama3_8b_t8k": "H200", "qwen3_8b_t8k": "H200",
            "llama3_3b_t8k": "A100", "qwen3_4b_t8k": "A100"}
# One curve per model-machine pair, in the palette of ar_benchmark_plots.py.
ORDER = ["llama3_8b_t8k", "qwen3_8b_t8k", "llama3_3b_t8k", "qwen3_4b_t8k"]
COLORS = {"llama3_8b_t8k": "dodgerblue", "qwen3_8b_t8k": "#F28482",
          "llama3_3b_t8k": "#90BE6D", "qwen3_4b_t8k": "#F2C14E"}
plt.rcParams.update({"font.size": 17})
fig, ax = plt.subplots(figsize=(7.5, 4.6))
files = {os.path.basename(f).replace("_ar_delays.json", ""): f for f in glob.glob(os.path.join(H, "..", "motivation", "*_ar_delays.json"))}
for key in [k for k in ORDER if k in files] + sorted(k for k in files if k not in ORDER):
    J = json.load(open(files[key]))
    calls = [c for s, cs in J["steps"].items() if int(s) > 3 for c in cs]
    d = sorted(c["d_ms"] for c in calls)
    plat = PLATFORM.get(key, "")
    ax.plot(d, [(i + 1) / len(d) for i in range(len(d))], lw=3,
            color=COLORS.get(key, "#6D6875"),
            label=f"{NAMES.get(key, key)} ({plat})" if plat else NAMES.get(key, key))
    print(f"{key} [{plat}]: n={len(d)} mean {st.mean(d):.2f} median {st.median(d):.2f} p90 {d[int(0.9*len(d))]:.2f} max {d[-1]:.1f} ms")
ax.set_xlim(0, 30); ax.set_ylim(0, 1)
ax.set_xlabel("Straggler Delay (ms)", fontsize=22); ax.set_ylabel("CDF", fontsize=22)
ax.grid(alpha=0.3); ax.legend(fontsize=16, frameon=False, loc="lower right")
fig.tight_layout(); os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True); fig.savefig(out); print("wrote", out)
