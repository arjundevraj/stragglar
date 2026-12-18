"""Per-collective, per-rank AllReduce kernel durations from torch profiler traces (plain NCCL run).

Usage: ar_delays.py <traces_root> <out.json> [min_mib=64]
For every iteration_<k>/rank<r>_trace.json.gz: take the NCCL AllReduce kernels (ncclDevKernel_AllReduce*)
in launch order; keep those with >= min_mib MiB payload when the trace carries NCCL metadata
("In msg nelems"), else those longer than 1 ms; match by index across the 8 ranks.
Output JSON: {"steps": {step: [{"idx": i, "name":..., "nelems":..., "dur_ms": [8 values, rank order],
              "d_ms": 2nd-shortest - shortest, "last_rank": argmin}, ...]}}
"""
import glob, gzip, json, os, sys, time
if len(sys.argv) < 3:
    sys.exit(__doc__)
root, out = sys.argv[1], sys.argv[2]; min_mib = float(sys.argv[3]) if len(sys.argv) > 3 else 64.0
delete = "--delete" in sys.argv          # streaming: merge into an existing out.json and remove each processed iteration dir
final = "--final" in sys.argv            # final pass: merge into out.json, process everything left (no recency skip), no delete
res = {}
if (delete or final) and os.path.exists(out):
    res = {int(k): v for k, v in json.load(open(out))["steps"].items()}
for it in sorted(glob.glob(os.path.join(root, "iteration_*")), key=lambda p: int(p.rsplit("_", 1)[1])):
    step = int(it.rsplit("_", 1)[1]); per_rank = []
    if step in res: continue
    files = [os.path.join(it, f"rank{r}_trace.json.gz") for r in range(8)]
    if delete and (not all(os.path.exists(f) for f in files) or time.time() - max(os.path.getmtime(f) for f in files) < 15):
        continue                          # still being written
    for r in range(8):
        f = files[r]
        if not os.path.exists(f): break
        ev = json.load(gzip.open(f, "rt"))["traceEvents"]
        ks = sorted([e for e in ev if e.get("cat") == "kernel" and e["name"].startswith("ncclDevKernel_AllReduce")], key=lambda e: e["ts"])
        rows = []
        for e in ks:
            a = e.get("args", {}); ne = a.get("In msg nelems") or a.get("in msg nelems")
            dt = a.get("dtype") or ""
            if ne is not None:
                esz = 4 if "float" in str(dt).lower() and "16" not in str(dt) else (2 if "16" in str(dt) else 4)
                if ne * esz < min_mib * 2**20: continue
            elif e["dur"] < 1000: continue
            rows.append((e["name"], ne, e["dur"] / 1000.0))
        per_rank.append(rows)
    if len(per_rank) != 8: continue
    n = min(len(x) for x in per_rank)
    if len({len(x) for x in per_rank}) != 1:
        print(f"step {step}: unequal AR counts across ranks {[len(x) for x in per_rank]}, truncating to {n}")
    calls = []
    for i in range(n):
        durs = [per_rank[r][i][2] for r in range(8)]; s = sorted(durs)
        calls.append({"idx": i, "name": per_rank[0][i][0], "nelems": per_rank[0][i][1], "dur_ms": durs,
                      "d_ms": s[1] - s[0], "last_rank": durs.index(s[0])})
    res[step] = calls
    if delete:
        import shutil; shutil.rmtree(it, ignore_errors=True)
json.dump({"root": root, "min_mib": min_mib, "steps": res}, open(out, "w"))
import statistics as st
allc = [c for s, cs in res.items() for c in cs if s > 3]
if allc: print(f"{len(res)} steps, {len(allc)} collectives (steps>3): d median {st.median(c['d_ms'] for c in allc):.3f} ms, "
      f"p90 {sorted(c['d_ms'] for c in allc)[int(0.9*len(allc))]:.3f}, AR dur median {st.median(min(c['dur_ms']) for c in allc):.2f} ms -> {out}")
