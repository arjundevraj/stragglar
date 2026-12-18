#!/usr/bin/env python3
"""Appendix I (Figs. 15, 16): the analytical alpha-beta step of the end-to-end BERT-large training simulation.

FlexNet (not included) emits, per GPU count n, the
communication tasks of one training iteration: paper_data/e2e_simulation/inputs/comms_<n>.log, one task per line,
`AR;<bytes>;<ranks>` (AllReduce) or `L2L;<bytes>;...;<src>;<dst>` (point-to-point). This script assigns each task
its alpha-beta time (ms) for a given AllReduce algorithm and straggler delay, writing `<task>|<time_ms>` lines.
FlexNet then replays the task graph with those times; its iteration times are in e2e_simulation/sim-results{,_v2}/
and are plotted by e2e_sim_plot.py.

  outputs/     alpha = 3 us   (Fig. 15, simulation_e2e_all_delays.pdf)
  outputs_v2/  alpha = 0.7 us (Fig. 16, simulation_e2e_all_delays_v2.pdf)
  beta = 1 / (450 GiB/s) (DGX H200 P2P bandwidth); delays 0, 0.5, 1, 2, 5 ms per AllReduce call.

Usage:
  python3 e2e_simulation.py 8 stragglar --delay 0.5 --alpha-us 0.7          # one file, to out/e2e_simulation/
  python3 e2e_simulation.py --check                                         # recompute every committed output file
                                                                             # and compare with it (no FlexNet needed)
Algorithm names: ring, rhd, stragglar (= LEAP).
"""
import argparse
import glob
import os
import re
import sys

import numpy as np

H = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(H, "..", "e2e_simulation")
BETA = 1000 / (450 * 1024 ** 3)  # ms per byte


def calculate_value_ar(buffer_size, alpha, beta, n, algorithm, delay):
    if algorithm == "ring":
        return delay + (2 * (n - 1)) * alpha + ((2 * (n - 1)) / n) * buffer_size * beta
    elif algorithm == "rhd":
        return delay + (2 * np.log2(n)) * alpha + ((2 * (n - 1)) / n) * buffer_size * beta
    elif algorithm == "stragglar":  # LEAP: the precondition ReduceScatter overlaps the delay, the rest is exposed
        # precondition charged as an n-rank ReduceScatter: (n-1)alpha + (n-1)/n S beta
        rs_time = ((n - 1)) * alpha + ((n - 1) / n) * buffer_size * beta
        return delay + max(rs_time - delay, 0) + (n - 2 + np.log2(n)) * alpha + ((n - 2 + np.log2(n)) / (n - 1)) * buffer_size * beta
    else:
        raise ValueError(f"Unknown AR algorithm: {algorithm}")


def calculate_value_l2l(buffer_size, alpha, beta, parts):
    if parts[-1] == parts[-2]:
        return 0.0
    return alpha + buffer_size * beta


def process_lines(lines, alpha, beta, n, algorithm, delay):
    out = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        parts = line.split(';')
        tag = parts[0]
        buffer_size = int(parts[1])
        if tag == "AR":
            result = calculate_value_ar(buffer_size, alpha, beta, n, algorithm, delay)
        elif tag == "L2L":
            result = calculate_value_l2l(buffer_size, alpha, beta, parts)
        else:
            continue  # Unknown tag
        out.append(f"{line}|{result:.15f}")
    return out


def check():
    """Recompute every committed outputs{,_v2}/time_<alg>_n<n>_d<delay>.log and compare value by value."""
    bad = total = 0
    for sub, alpha_us in (("outputs", 3.0), ("outputs_v2", 0.7)):
        for f in sorted(glob.glob(os.path.join(D, sub, "time_*.log"))):
            m = re.match(r"time_(\w+?)_n(\d+)_d(\d+)[-.](\d+)\.log$", os.path.basename(f))
            alg, n, delay = m.group(1), int(m.group(2)), float(f"{m.group(3)}.{m.group(4)}")
            got = process_lines(open(os.path.join(D, "inputs", f"comms_{n}.log")), alpha_us / 1000, BETA, n, alg, delay)
            ref = [l.strip() for l in open(f) if l.strip()]
            total += 1
            same = len(got) == len(ref) and all(
                a.rsplit("|", 1)[0] == b.rsplit("|", 1)[0] and abs(float(a.rsplit("|", 1)[1]) - float(b.rsplit("|", 1)[1])) < 1e-9
                for a, b in zip(got, ref))
            if not same:
                bad += 1
                print(f"MISMATCH {sub}/{os.path.basename(f)} (alpha = {alpha_us} us)")
    print(f"{total - bad}/{total} files match")
    return 1 if bad else 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("n", type=int, nargs="?", help="Number of GPUs (8, 16, 32, 64)")
    p.add_argument("algorithm", nargs="?", choices=["ring", "rhd", "stragglar"], help="AllReduce algorithm")
    p.add_argument("--delay", type=float, default=0.0, help="straggler delay per AllReduce call, in ms (default 0)")
    p.add_argument("--alpha-us", type=float, default=0.7, help="alpha in microseconds (default 0.7; Fig. 15 uses 3)")
    p.add_argument("--out-dir", default=os.path.join(H, "..", "..", "out", "e2e_simulation"), help="output directory")
    p.add_argument("--check", action="store_true", help="recompute and compare every committed output file")
    a = p.parse_args()
    if a.check:
        sys.exit(check())
    if a.n is None or a.algorithm is None:
        p.error("give n and algorithm, or --check")
    os.makedirs(a.out_dir, exist_ok=True)
    out = os.path.join(a.out_dir, f"time_{a.algorithm}_n{a.n}_d{str(a.delay).replace('.', '-')}.log")
    lines = process_lines(open(os.path.join(D, "inputs", f"comms_{a.n}.log")), a.alpha_us / 1000, BETA, a.n, a.algorithm, a.delay)
    open(out, "w").write("\n".join(lines) + "\n")
    print("wrote", out)
