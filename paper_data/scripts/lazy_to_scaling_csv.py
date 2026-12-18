"""Convert an executor CSV (raw/, or a multinode case's raw.csv) to the CSV format the plot scripts read.

  python3 lazy_to_scaling_csv.py in.csv DELAY [--total] [--no-header] > out.csv
      algorithm,buffer_size_bytes,iteration,delay,runtime_ms,bw_gbs        (8gpu_*.csv)
  python3 lazy_to_scaling_csv.py in.csv --channels [--no-header] > out.csv
      algorithm,buffer_size_bytes,channels,iteration,runtime_ms            (8gpu_channels*.csv)

check_raw.py uses this to regenerate every plotted CSV from the raw files.
"""
import argparse
import csv
import sys

ap = argparse.ArgumentParser()
ap.add_argument("csv")
ap.add_argument("delay", type=float, nargs="?", help="delay to record; -1 for the optimistic runs")
ap.add_argument("--total", action="store_true", help="runtime_ms includes the delay")
ap.add_argument("--channels", action="store_true", help="channel-sweep format (Fig. 12)")
ap.add_argument("--no-header", action="store_true", help="omit the header row (for appending)")
a = ap.parse_args()
if (a.delay is None) != a.channels:
    ap.error("give DELAY, or --channels")

rows = [r for r in csv.DictReader(open(a.csv)) if r["algorithm"] != "null"]  # null: harness overhead, not an AllReduce
if a.channels:
    if not a.no_header:
        print("algorithm,buffer_size_bytes,channels,iteration,runtime_ms")
    for r in rows:
        if int(r["bad_elems"]) != 0:
            sys.exit(f"wrong result in {a.csv}: {r}")
        print(f'{r["algorithm"]},{r["req_bytes"]},{r["C"]},{int(r["iter"]) + 1},{float(r["exposed_ms"]):.4f}')
    sys.exit(0)

if not a.no_header:
    print("algorithm,buffer_size_bytes,iteration,delay,runtime_ms,bw_gbs")
add = a.delay if a.total and a.delay > 0 else 0.0
for r in rows:
    size, exposed = int(r["req_bytes"]), float(r["exposed_ms"])
    runtime = float(r["total_ms"]) if a.total and r.get("total_ms") else exposed + add
    print(f"{r['algorithm']},{size},{int(r['iter']) + 1},{a.delay:.3f},{runtime:.3f},"
          f"{size / exposed / 1e6:.3f}")
