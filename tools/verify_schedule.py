#!/usr/bin/env python3
"""Generate LEAP schedules with the paper's schedule generator and verify them independently.

For each n, this runs the generator (code/synthesizer_pow2.py for powers of two, code/synthesizer_nonpow2.py for
even non-powers of two; LEAP has no schedules for odd n, see App. B), records the synthesis time (Fig. 6b, Fig. 11),
and then re-simulates the schedule from scratch, independently of the generator's own bookkeeping, checking:

  * precondition (Sec. 4.2): rank g < n-1 holds partially reduced chunk c_g (all ranks but the straggler);
    the straggler sigma = n-1 holds no reduced chunk;
  * every round is a matching: each rank takes part in at most one transfer per round;
  * round r (r = 0..n-2) pairs rank r with the straggler on chunk c_r, which is the only way a chunk becomes
    fully reduced (Alg. 1, line 6);
  * every other transfer sends a chunk the sender already holds fully reduced;
  * postcondition: every rank, the straggler included, ends with all n-1 chunks fully reduced (AllReduce);
  * powers of two: the schedule has exactly n + log2(n) - 2 rounds (Theorem 1).

It also reports the bandwidth cost on the critical path after the straggler arrives, rounds/(n-1) * S*beta,
against the bandwidth-optimal 2(n-1)/n * S*beta (Eq. 2 / Table 1).

Usage:
  python3 tools/verify_schedule.py                       # n = 4..256 (pow2) and 6..96 (non-pow2)
  python3 tools/verify_schedule.py 8 16 12               # specific n
  python3 tools/verify_schedule.py --all                 # also n = 192
  python3 tools/verify_schedule.py --print 8             # print the n = 8 schedule round by round
  python3 tools/verify_schedule.py --csv out/synthesis_times.csv   # timings for paper_data/scripts/synthesis_time_plot.py
Exit status is non-zero if any check fails.
"""
import argparse
import csv
import importlib
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))

POW2 = [4, 8, 16, 32, 64, 128, 256]  # n = 4 is the Perlmutter node (App. G)
NONPOW2 = [6, 12, 24, 48, 96]          # Fig. 11 also has 192: pass --all


def is_pow2(n):
    return n > 0 and n & (n - 1) == 0


def generate(n):
    """Run the paper's generator; returns (list of rounds of matching objects, seconds)."""
    if n < 4 or n % 2:
        raise ValueError(f"n={n}: LEAP provides schedules for even n >= 4 only (paper, App. B)")
    mod = importlib.import_module("synthesizer_pow2" if is_pow2(n) else "synthesizer_nonpow2")
    gpus = [mod.GPU(i, n) for i in range(n)]
    t0 = time.perf_counter()
    sched = mod.construct_schedule(gpus, print_result=False)
    return sched, time.perf_counter() - t0


def to_transfers(sched):
    """Matching objects -> per round, a list of (kind, a, b, chunk_a_sends, chunk_b_sends)."""
    out = []
    for rnd in sched:
        tr = []
        for m in rnd:
            name = type(m).__name__
            if name == "StragglerMatching":
                tr.append(("straggler", m.gpu.rank, m.straggler_gpu.rank, m.chunk_id, m.chunk_id))
            elif name == "OneWayMatching":
                tr.append(("oneway", m.send_gpu.rank, m.recv_gpu.rank, m.chunk_id, None))
            elif name == "TwoWayMatching":
                tr.append(("twoway", m.gpu1.rank, m.gpu2.rank, m.chunk_id1, m.chunk_id2))
            else:
                raise TypeError(f"unknown matching type {name}")
        out.append(tr)
    return out


def verify(n, rounds):
    """Independent simulation. Returns a list of error strings (empty = correct)."""
    errs = []
    sigma = n - 1
    partial = {g: {g} for g in range(n - 1)}    # chunks a rank holds reduced over the n-1 early ranks only
    full = {r: set() for r in range(n)}         # chunks a rank holds reduced over all n ranks
    for r, tr in enumerate(rounds):
        busy = set()
        for kind, a, b, ca, cb in tr:
            for x in (a, b):
                if x in busy:
                    errs.append(f"round {r}: rank {x} is in two transfers")
                busy.add(x)
        sends = []   # apply after checking, so a rank cannot forward what it receives in the same round
        for kind, a, b, ca, cb in tr:
            if kind == "straggler":
                if b != sigma or ca != r or a != r:
                    errs.append(f"round {r}: straggler pairing is ({a}, {b}, c{ca}); Alg. 1 expects ({r}, {sigma}, c{r})")
                if ca not in partial.get(a, set()):
                    errs.append(f"round {r}: rank {a} does not hold partially reduced c{ca}")
                sends.append((a, ca)); sends.append((b, ca))
            else:
                if ca not in full[a]:
                    errs.append(f"round {r}: rank {a} sends c{ca} before holding it fully reduced")
                sends.append((b, ca))
                if kind == "twoway":
                    if cb not in full[b]:
                        errs.append(f"round {r}: rank {b} sends c{cb} before holding it fully reduced")
                    sends.append((a, cb))
        for dst, c in sends:
            full[dst].add(c)
    for r in range(n - 1):
        if r >= len(rounds) or not any(k == "straggler" and a == r for k, a, *_ in rounds[r]):
            errs.append(f"chunk c{r} is never reduced with the straggler's data in round {r}")
    want = set(range(n - 1))
    missing = [r for r in range(n) if full[r] != want]
    if missing:
        errs.append(f"postcondition fails: ranks {missing[:8]} do not hold all {n - 1} fully reduced chunks")
    if is_pow2(n) and len(rounds) != n + int(math.log2(n)) - 2:
        errs.append(f"{len(rounds)} rounds, Theorem 1 says n + log2(n) - 2 = {n + int(math.log2(n)) - 2}")
    return errs


def print_schedule(n, rounds):
    print(f"LEAP schedule, n = {n}, straggler = rank {n - 1}, chunks c0..c{n - 2} (each S/(n-1) bytes)")
    print("precondition: rank g < n-1 holds c_g reduced over ranks 0..n-2 (the overlapped ReduceScatter)")
    for r, tr in enumerate(rounds):
        parts = []
        for kind, a, b, ca, cb in tr:
            if kind == "straggler":
                parts.append(f"{a}<->{b} c{ca} (reduce with straggler)")
            elif kind == "oneway":
                parts.append(f"{a}->{b} c{ca}")
            else:
                parts.append(f"{a}->{b} c{ca}, {b}->{a} c{cb}")
        print(f"  round {r}: " + " | ".join(parts))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("n", nargs="*", type=int, help="cluster sizes (default: 4..256 and 6..96)")
    ap.add_argument("--all", action="store_true", help="also n = 192 (Fig. 11's largest point)")
    ap.add_argument("--print", dest="show", type=int, metavar="N", help="print the schedule for one n and exit")
    ap.add_argument("--csv", help="write n, kind, seconds for n >= 6 (the sizes in Figs. 6b and 11) to this CSV")
    args = ap.parse_args()

    if args.show:
        try:
            sched, _ = generate(args.show)
        except ValueError as e:
            print(e); return 1
        rounds = to_transfers(sched)
        print_schedule(args.show, rounds)
        errs = verify(args.show, rounds)
        print("verified: correct AllReduce" if not errs else "\n".join(errs))
        return 1 if errs else 0

    ns = args.n or (POW2 + NONPOW2 + ([192] if args.all else []))
    rows, failed = [], 0
    print(f"{'n':>5} {'kind':>8} {'rounds':>7} {'n+log2n-2':>10} {'BW cost/(S*beta)':>17} {'BW-optimal':>11} {'time (s)':>10}  check")
    for n in ns:
        try:
            sched, secs = generate(n)
        except ValueError as e:
            print(f"{n:>5}  skipped: {e}"); failed += 1; continue
        rounds = to_transfers(sched)
        errs = verify(n, rounds)
        failed += bool(errs)
        bound = n - 2 + math.ceil(math.log2(n))
        kind = "pow2" if is_pow2(n) else "nonpow2"
        status = "OK" if not errs else "FAIL: " + "; ".join(errs[:3])
        print(f"{n:>5} {kind:>8} {len(rounds):>7} {bound:>10} {len(rounds) / (n - 1):>17.4f} {2 * (n - 1) / n:>11.4f} {secs:>10.4f}  {status}")
        if n >= 6:
            rows.append(dict(n=n, kind=kind, seconds=secs))
    if args.csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["n", "kind", "seconds"])
            w.writeheader(); w.writerows(rows)
        print(f"wrote {args.csv}")
    print(f"\n{len(ns) - failed} OK, {failed} FAIL")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
