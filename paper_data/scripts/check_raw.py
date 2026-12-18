"""Regenerate every plotted microbenchmark CSV (Figs. 8, 12, 14) from the executor's raw output and check that it
matches the committed file byte for byte. The raw files also record that every measured iteration passed the
element-wise result check (bad_elems = 0 / verified = 1).

Usage: python3 check_raw.py
"""
import csv
import glob
import os
import re
import subprocess
import sys

H = os.path.dirname(os.path.abspath(__file__))
B = os.path.join(H, "..", "ar_benchmarks")
TO_CSV = os.path.join(H, "lazy_to_scaling_csv.py")
failed = checks = 0


def convert(*args):
    return subprocess.run([sys.executable, TO_CSV, *args], check=True, capture_output=True, text=True).stdout


def compare(name, text, path):
    global failed, checks
    ok = open(path).read() == text
    failed += not ok
    checks += 1
    print(f"[{'  OK  ' if ok else ' DIFF '}] {name}: {os.path.relpath(path, B)}")


def delay_of(raw):  # the run's fixed straggler delay, as recorded in its raw rows
    return next(r["delay_ms"] for r in csv.DictReader(open(raw)) if r["algorithm"] != "null")


def by_number(paths, pattern):
    return sorted(paths, key=lambda p: float(re.search(pattern, os.path.basename(p)).group(1)))


def verified(paths, column, good):
    global failed, checks
    checks += 1
    bad = sum(r[column] != good for p in paths for r in csv.DictReader(open(p)) if r["algorithm"] != "null")
    failed += bad > 0
    print(f"[{'  OK  ' if not bad else ' FAIL '}] result check of every iteration ({len(paths)} raw files)")


print("== Fig. 8: DGX A100 and H200")
for run in ("a100-8gpu", "h200-8gpu"):
    R = os.path.join(B, run)
    compare(run, convert(f"{R}/raw/scaling.csv", "-1"), f"{R}/8gpu_scaling.csv")
    raw = f"{R}/raw/scaling_with_delay.csv"
    compare(run, convert(raw, delay_of(raw)), f"{R}/8gpu_scaling_with_delay.csv")
    sweep = by_number(glob.glob(f"{R}/raw/delay_2GiB_d*.csv"), r"_d([\d.]+)\.csv$")
    text = "algorithm,buffer_size_bytes,iteration,delay,runtime_ms,bw_gbs\n" + "".join(
        convert(p, re.search(r"_d([\d.]+)\.csv$", p).group(1), "--total", "--no-header") for p in sweep)
    compare(run, text, f"{R}/8gpu_delay_2GiB.csv")
    verified(glob.glob(f"{R}/raw/*.csv"), "bad_elems", "0")

print("== Fig. 12: DGX A100 channel sweep")
R = os.path.join(B, "a100-8gpu-channels")
for tag in ("", "_with_delay"):
    files = by_number(glob.glob(f"{R}/raw/channels{tag}_C*.csv"), r"_C(\d+)\.csv$")
    text = "algorithm,buffer_size_bytes,channels,iteration,runtime_ms\n" + "".join(
        convert(p, "--channels", "--no-header") for p in files)
    compare("channels", text, f"{R}/8gpu_channels{tag}.csv")
verified(glob.glob(f"{R}/raw/*.csv"), "bad_elems", "0")

print("== Fig. 14: L40 cluster")
R = os.path.join(B, "multinode-8gpu", "combined-1gib-delay")
compare("multinode", convert(f"{R}/scaling/raw.csv", "-1"), f"{R}/8gpu_scaling.csv")
raw = f"{R}/scaling_with_delay/raw.csv"
compare("multinode", convert(raw, delay_of(raw)), f"{R}/8gpu_scaling_with_delay.csv")
case_delay = lambda p: re.search(r"delay_1GiB_d(\d+)", p).group(1)  # noqa: E731
cases = sorted(glob.glob(f"{R}/delay_1GiB_d*/raw.csv"), key=lambda p: int(case_delay(p)))
text = "algorithm,buffer_size_bytes,iteration,delay,runtime_ms,bw_gbs\n" + "".join(
    convert(p, case_delay(p), "--total", "--no-header") for p in cases)
compare("multinode", text, f"{R}/8gpu_delay_1GiB.csv")
verified(glob.glob(f"{R}/*/raw.csv"), "verified", "1")

print(f"\n{checks - failed} OK, {failed} DIFF")
sys.exit(1 if failed else 0)
