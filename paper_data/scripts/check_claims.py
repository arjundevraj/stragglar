#!/usr/bin/env python3
"""Recompute the paper's quantitative claims from the committed data and compare them with the text.

Each line prints: the claim, where it is in the paper, the value
recomputed from paper_data/, and OK / DIFF. Table 2 and the control-plane latency are checked by table2.py, the
analytical model behind App. I by e2e_simulation.py --check, and the schedule properties by tools/verify_schedule.py
and tools/schedcheck/build.sh.

Pass a different run directory to check a fresh GPU measurement against the paper, e.g.
  python3 check_claims.py --a100 ../ar_benchmarks/<your A100 run> --h200 ../ar_benchmarks/<your H200 run>
(only the Fig. 8 claims are then recomputed from your data).
Usage: python3 check_claims.py [--a100 DIR] [--h200 DIR]
"""
import argparse
import glob
import json
import os
import statistics as st
import sys

import numpy as np
import pandas as pd

from common import algo_name


def read_csv(path):
    df = pd.read_csv(path)
    df["algorithm"] = df["algorithm"].map(algo_name)
    return df

H = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(H, "..")
GiB, MiB = 1024 ** 3, 1024 ** 2
CANON = [256 << 10, 1 << 20, 4 << 20, 16 << 20, 64 << 20, 256 << 20, 512 << 20, 1 << 30, 2 << 30, 3 << 30, 4 << 30]
results = []


def claim(text, where, value, ok, fmt="{}"):
    ok = bool(ok)
    results.append(ok)
    tag = "  OK  " if ok else " DIFF "
    shown = fmt.format(value) if not isinstance(value, str) or "{}" in fmt else value
    print(f"[{tag}] {where:<14} {text}: {shown}")


def canon(df, col="buffer_size_bytes"):
    df = df.copy()
    df["size"] = df[col].apply(lambda s: min(CANON, key=lambda c: abs(c - s)))
    return df


def means(df):
    return canon(df[df["runtime_ms"] > 0]).groupby(["algorithm", "size"])["runtime_ms"].mean().unstack(0)


def critical_delay(df3, baselines):
    g = df3.groupby(["algorithm", "delay"])["runtime_ms"].mean()
    stragglar = g["stragglar"]
    base = pd.concat([g[a] for a in baselines if a in g.index.get_level_values(0)], axis=1).min(axis=1)
    common = sorted(set(stragglar.index) & set(base.index))
    for lo, hi in zip(common, common[1:]):
        a, b = stragglar[lo] - base[lo], stragglar[hi] - base[hi]
        if a > 0 >= b:
            return lo + a / (a - b) * (hi - lo)
    return float("nan")


# ------------------------------------------------------------------ Fig. 3 (Sec. 1, Sec. 3.1, Sec. 7.1)
def fig3():
    d = {}
    for f in glob.glob(os.path.join(D, "motivation", "*_ar_delays.json")):
        J = json.load(open(f))
        d[os.path.basename(f).replace("_t8k_ar_delays.json", "")] = sorted(
            c["d_ms"] for s, cs in J["steps"].items() if int(s) > 3 for c in cs)
    claim("mean straggler delay, Qwen3-8B on DGX H200 (used as the 'average case' delay)", "Sec.7.1 Fig.8e",
          st.mean(d["qwen3_8b"]), round(st.mean(d["qwen3_8b"]), 2) == 5.97, "{:.2f} ms (paper: 5.97 ms)")
    claim("mean straggler delay, Qwen3-4B on DGX A100 (used as the 'average case' delay)", "Sec.7.1 Fig.8b",
          st.mean(d["qwen3_4b"]), round(st.mean(d["qwen3_4b"]), 2) == 10.68, "{:.2f} ms (paper: 10.68 ms)")
    a100 = d["llama3_3b"] + d["qwen3_4b"]
    above = sum(x > 7 for x in a100) / len(a100)
    claim("fraction of DGX A100 AllReduce calls with a straggler delay above 7 ms", "Sec.1, Sec.3.1", above,
          0.45 <= above <= 0.6, "{:.2f} (paper: 'half of the iterations ... above 7 ms')")
    for k, plat in (("llama3_8b", "H200"), ("qwen3_8b", "H200"), ("llama3_3b", "A100"), ("qwen3_4b", "A100")):
        print(f"           {k} ({plat}): {len(d[k])} AllReduce calls, median {st.median(d[k]):.2f} ms, mean {st.mean(d[k]):.2f} ms")


# ------------------------------------------------------------------ Fig. 8 (Sec. 7.1)
def fig8(run, machine, paper_speedup, paper_crit):
    R = os.path.join(D, "ar_benchmarks", run) if not os.path.isabs(run) and not os.path.isdir(run) else run
    cfg = dict(l.strip().split("=", 1) for l in open(os.path.join(R, "config.txt")) if "=" in l)
    m = means(read_csv(os.path.join(R, "8gpu_scaling.csv")))
    sp = m.loc[2 * GiB, "ring"] / m.loc[2 * GiB, "stragglar"]
    claim(f"LEAP speedup over Ring at 2 GiB, optimistic case, DGX {machine}", "Sec.7.1 Fig.8", sp,
          abs(sp - paper_speedup) <= 0.02, f"{{:.2f}}x (paper: {paper_speedup}x)")
    best = min(("ring", "rhd", "allpairs"), key=lambda a: m.loc[2 * GiB, a])
    claim(f"best bandwidth-optimal baseline (Ring / RHD / AllPairs) at 2 GiB, DGX {machine}", "Sec.7.1 Fig.8", best,
          best == "ring", "{} (paper: Ring, 'the best bandwidth-optimal algorithm at large buffers')")
    pb = m.loc[2 * GiB, "direct_sag"] / m.loc[2 * GiB, "stragglar"]
    claim(f"Pipelined Broadcast time / LEAP time at 2 GiB, optimistic case, DGX {machine}", "Sec.7.1 Fig.8", pb,
          (pb > 1.05) if machine == "A100" else (abs(pb - 1) < 0.03), "{:.3f} (paper: ties LEAP on the H200, "
          "underperforms on the A100)")
    md = means(read_csv(os.path.join(R, "8gpu_scaling_with_delay.csv")))
    spd = md.loc[2 * GiB, "ring"] / md.loc[2 * GiB, "stragglar"]
    claim(f"LEAP speedup over Ring at 2 GiB, average-case delay, DGX {machine}", "Sec.7.1 Fig.8", spd,
          spd > 1.2, "{:.3f}x (paper: average case 'closely matching' the optimistic one)")
    df3 = read_csv(os.path.join(R, f"8gpu_delay_{cfg.get('delay_tag', '2GiB')}.csv"))
    cd = critical_delay(df3, ["allpairs", "rhd", "ring", "direct", "direct_sag"])
    claim(f"critical delay at {cfg.get('delay_tag', '2GiB')}, DGX {machine} (vs every plotted baseline)", "Sec.7.1 Fig.8",
          cd, abs(cd - paper_crit) <= 0.05, f"{{:.2f}} ms (paper: {paper_crit} ms)")


# ------------------------------------------------------------------ Fig. 10 (Sec. 7.3)
def fig10():
    a, b, s = 3 / 1000, 1000 / (450 * GiB), GiB  # ms, ms/byte, bytes
    n = 256
    ring = 2 * (n - 1) * a + 2 * (n - 1) / n * s * b
    best = (n - 2 + np.log2(n)) * a + (n - 2 + np.log2(n)) / (n - 1) * s * b
    worst = (2 * (n - 2) + np.log2(n)) * a + (2 * (n - 2) + np.log2(n)) / (n - 1) * s * b
    claim("alpha-beta speedup over Ring at n = 256, 1 GiB, ideal case", "Sec.7.3 Fig.10a", ring / best,
          1.85 <= ring / best < 2, "{:.3f}x (paper: 'nearly a 2x speedup')")
    claim("... and in the worst case (no delay)", "Sec.7.3 Fig.10a", ring / worst,
          ring / worst >= 0.98, "{:.3f}x (paper: 'no worse even without stragglers')")


# ------------------------------------------------------------------ Fig. 12 (App. E)
def fig12():
    R = os.path.join(D, "ar_benchmarks", "a100-8gpu-channels")
    for fname, case in (("8gpu_channels.csv", "optimistic"), ("8gpu_channels_with_delay.csv", "average")):
        g = read_csv(os.path.join(R, fname)).groupby(["channels", "buffer_size_bytes", "algorithm"])["runtime_ms"].mean()
        wins, sag = [], []
        for (c, size), sub in g.groupby(level=[0, 1]):
            sub = sub.droplevel([0, 1])
            others = sub.drop("stragglar")
            if case == "average" and size >= GiB:
                wins.append(sub["stragglar"] < others.min())
            if case == "optimistic":
                sag.append((c, size // MiB, sub["direct_sag"] < sub["stragglar"]))
        if case == "average":
            claim("average case: LEAP beats every baseline at every channel count for 1 and 2 GiB", "App.E Fig.12b",
                  f"{sum(wins)}/{len(wins)} (channel, size) points", all(wins))
        else:
            ahead = sorted((int(c), int(sz)) for c, sz, w in sag if w)
            claim("optimistic case: where Pipelined Broadcast beats LEAP (channels, MiB)", "App.E Fig.12a",
                  str(ahead), ahead == [(24, 256), (24, 2048)],
                  "{} (paper: only 256 MB and 2 GB at C=24)")


# ------------------------------------------------------------------ Fig. 14 (App. H)
def fig14():
    R = os.path.join(D, "ar_benchmarks", "multinode-8gpu", "combined-1gib-delay")
    m = means(read_csv(os.path.join(R, "8gpu_scaling.csv")))
    plotted = list(m.index)
    sp = [m.loc[s].drop("stragglar").min() / m.loc[s, "stragglar"] for s in plotted]
    claim("optimistic: LEAP speedup over the fastest baseline across plotted sizes (256 KiB - 2 GiB)", "App.H Fig.14a",
          f"{min(sp):.3f}-{max(sp):.3f}x", abs(min(sp) - 1.319) < 0.002 and abs(max(sp) - 1.442) < 0.002,
          "{} (paper: 1.319-1.442x)")
    bw = {a: 2 * GiB / (m.loc[2 * GiB, a] / 1000) / GiB for a in ("stragglar", "allpairs", "rhd", "ring")}
    paper = {"stragglar": 3.83, "allpairs": 2.88, "rhd": 1.98, "ring": 1.83}
    claim("algorithmic bandwidth at 2 GiB, LEAP / AllPairs / RHD / Ring", "App.H Fig.14a",
          " / ".join(f"{bw[a]:.2f}" for a in paper), all(abs(bw[a] - paper[a]) <= 0.02 for a in paper),
          "{} GiB/s (paper: 3.83 / 2.88 / 1.98 / 1.83)")
    md = means(read_csv(os.path.join(R, "8gpu_scaling_with_delay.csv")))
    small = [s for s in md.index if s <= 16 * MiB]
    spd = [md.loc[s].drop("stragglar").min() / md.loc[s, "stragglar"] for s in small]
    claim("10.68 ms delay: speedup over the fastest baseline up to 16 MiB", "App.H Fig.14b",
          f"{min(spd):.3f}-{max(spd):.3f}x", abs(min(spd) - 1.325) < 0.002 and abs(max(spd) - 1.380) < 0.002,
          "{} (paper: 1.325-1.380x)")
    rel = [md.loc[s, "stragglar"] / md.loc[s, "rhd"] - 1 for s in (GiB, 2 * GiB)]
    claim("10.68 ms delay: LEAP vs RHD runtime at 1 and 2 GiB", "App.H Fig.14b",
          " / ".join(f"{100 * r:+.1f}%" for r in rel), all(r <= 0.014 for r in rel), "{} (paper: within 1.4%)")
    df3 = read_csv(os.path.join(R, "8gpu_delay_1GiB.csv"))
    cd = critical_delay(df3, ["allpairs", "rhd", "ring"])
    claim("1 GiB delay sweep: critical delay", "App.H Fig.14c", cd, abs(cd - 6.8) < 0.05, "{:.2f} ms (paper: 6.8 ms)")
    stragglar = df3[df3["algorithm"] == "stragglar"].groupby("delay")["runtime_ms"].mean()
    claim("1 GiB delay sweep: LEAP total time over 0-50 ms", "App.H Fig.14c", f"{stragglar.min():.0f}-{stragglar.max():.0f} ms",
          490 <= stragglar.min() and stragglar.max() <= 530, "{} (paper: 'approximately 510 ms')")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a100", default="a100-8gpu", help="A100 run directory (default: the paper's)")
    ap.add_argument("--h200", default="h200-8gpu", help="H200 run directory (default: the paper's)")
    a = ap.parse_args()
    print("== Fig. 3: temporal asymmetry in torchtitan DDP training")
    fig3()
    print("== Fig. 8: 8-GPU AllReduce microbenchmark")
    fig8(a.a100, "A100", 1.27, 4.87)
    fig8(a.h200, "H200", 1.32, 2.57)
    print("== Fig. 10: alpha-beta scaling")
    fig10()
    print("== Fig. 12: channel-count sensitivity (DGX A100)")
    fig12()
    print("== Fig. 14: 8x L40 over a scale-out network")
    fig14()
    ok = sum(results)
    bad = len(results) - ok
    print(f"\n{ok} OK, {bad} DIFF")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
