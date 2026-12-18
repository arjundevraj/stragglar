#!/usr/bin/env python3
"""Table 2 (Sec. 7.2) and the control-plane latency in its text, from the per-rank step logs.

Data: ../e2e_training/sl_{bulk,ovl}_<model>/{ring,stragglar}.steplog  (8x H200, 50 steps; steps 1-3 are warmup and excluded)
      ../control_plane_latency/cp_{bulk,ovl}_llama3_8b/stragglar.steplog  (control-plane timing runs)

Definitions:
  per collective, the exposed time = the shortest per-rank kernel duration, i.e. that of the last rank to arrive
  (it runs from that rank's arrival to completion); its straggler delay d = 2nd-shortest - shortest duration.
  Comm.   speedup of the summed exposed AllReduce time, ring / LEAP - 1, over all evaluated steps.
  E2E     speedup of the summed step time (critical rank), ring / LEAP - 1.
  *       only steps in which > 50% of the ring run's AllReduce calls had d >= the run's threshold
          (thresholds.json: 0.62 x the ReduceScatter time of the AllReduce, LEAP's break-even delay against Ring on the H200;
          the file gives the formula).
  GPU hrs. saved/day = 8 GPUs x 24 h x E2E* (E2E* rounded to 0.1%).
Control-plane latency (Sec. 7.2): kernel_decision_wait_us of the second-slowest (7th-arriving) rank, i.e. the time
from writing its arrival to reading the published decision, over the LEAP calls of the two control-plane runs.

Usage: python3 table2.py         (prints the table with the paper's values beside it; exit 1 on a mismatch)
"""
import glob
import json
import os
import sys

import numpy as np

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
from common import load_steplog, per_call, per_step, steplog_dir  # noqa: E402

E2E = os.path.join(H, "..", os.environ.get("E2E_DIR", "e2e_training"))
CP = os.path.join(H, "..", os.environ.get("CP_DIR", "control_plane_latency"))

# Table 2 as printed in the paper: Comm., Comm.*, E2E, E2E*, GPU hrs. saved/day
PAPER = {
    ("Llama3-3B", "bulk"): (8.8, 29.7, 1.6, 4.2, 8.1), ("Llama3-3B", "overlap"): (3.7, 9.6, 1.7, 2.0, 3.8),
    ("Llama3-8B", "bulk"): (8.0, 26.8, 1.5, 4.3, 8.3), ("Llama3-8B", "overlap"): (11.1, 18.5, 1.9, 2.4, 4.6),
    ("Qwen3-4B", "bulk"): (15.1, 30.9, 2.3, 3.9, 7.5), ("Qwen3-4B", "overlap"): (17.1, 26.5, 1.2, 1.8, 3.5),
    ("Qwen3-8B", "bulk"): (8.2, 29.0, 1.4, 4.3, 8.3), ("Qwen3-8B", "overlap"): (18.3, 27.9, 2.0, 2.6, 5.0),
}
RUN = {"Llama3-3B": "llama3_3b", "Llama3-8B": "llama3_8b", "Qwen3-4B": "qwen3_4b", "Qwen3-8B": "qwen3_8b"}
MODE = {"bulk": "bulk", "overlap": "ovl"}


def speedup(ring, leap):
    return (ring / leap - 1) * 100


def row(run, thr):
    R = load_steplog(os.path.join(E2E, run, "ring.steplog"))
    L = load_steplog(steplog_dir(os.path.join(E2E, run), "stragglar"))
    PR, PL, CR, CL = per_step(R), per_step(L), per_call(R), per_call(L)
    steps = sorted(set(PR) & set(PL))

    def exposed(C, S):
        return sum(c["post"] for (s, _), c in C.items() if s in S)

    def frac_over(s):
        cs = [c for (ss, _), c in CR.items() if ss == s]
        return sum(c["d"] >= thr for c in cs) / len(cs)

    star = {s for s in steps if frac_over(s) > 0.5}
    all_ = set(steps)
    comm = speedup(exposed(CR, all_), exposed(CL, all_))
    comm_s = speedup(exposed(CR, star), exposed(CL, star))
    e2e = speedup(sum(PR[s]["step_ms"] for s in steps), sum(PL[s]["step_ms"] for s in steps))
    e2e_s = speedup(sum(PR[s]["step_ms"] for s in star), sum(PL[s]["step_ms"] for s in star))
    return (comm, comm_s, e2e, e2e_s, 8 * 24 * round(e2e_s, 1) / 100), len(star), len(steps)


def control_plane():
    v = []
    for d in sorted(steplog_dir(r, "stragglar") for r in glob.glob(os.path.join(CP, "cp_*"))):
        for c in per_call(load_steplog(d)).values():
            r = c["rows"][c["seventh"]]
            if r.get("control_plane") and r.get("kernel_decision_wait_us") is not None:
                v.append(r["kernel_decision_wait_us"])
    return np.array(v)


def main():
    thr = json.load(open(os.path.join(E2E, "thresholds.json")))
    bad = 0
    print("| Model | Mode | Comm. | Comm.* | E2E | E2E* | GPU hrs. saved/day | * steps | paper (same columns) | match |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for (model, mode), paper in PAPER.items():
        run = f"sl_{MODE[mode]}_{RUN[model]}"
        vals, n_star, n = row(run, thr[run])
        ok = all(round(v, 1) == p for v, p in zip(vals, paper))
        bad += not ok
        print(f"| {model} | {mode} | " + " | ".join(f"{v:.1f}" for v in vals) +
              f" | {n_star}/{n} | " + " / ".join(f"{p}" for p in paper) + f" | {'yes' if ok else 'NO'} |")
    lat = control_plane()
    p50, p95 = np.percentile(lat, 50), np.percentile(lat, 95)
    ok = round(p50, 1) == 2.9 and round(p95, 1) == 7.8
    bad += not ok
    print(f"\nControl-plane latency (7th-arriving rank, {len(lat)} LEAP calls): p50 = {p50:.2f} us, p95 = {p95:.2f} us "
          f"(paper: 2.9 us and 7.8 us) -> {'OK' if ok else 'DIFF'}")
    print(f"\n{len(PAPER) + 1 - bad} OK, {bad} DIFF")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
