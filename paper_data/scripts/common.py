"""Shared loader for the per-rank step logs (rank0..7.json written by STRAGGLAR_STEPLOG)."""
import glob, json, os

# In the CSV algorithm columns and step-log headers LEAP is labelled "js"; the code calls it "stragglar".
LEGACY_NAMES = {"js": "stragglar"}


def algo_name(name):
    return LEGACY_NAMES.get(name, name)


def steplog_dir(run_dir, variant):
    """<run_dir>/<variant>.steplog"""
    return os.path.join(run_dir, f"{variant}.steplog")


def load_steplog(d):
    """-> dict(ranks=[8 dicts], steps={step: [8 per-rank step records]}, calls={(step,pos): [8 per-rank call records, rank order]})"""
    fs = sorted(glob.glob(os.path.join(d, "rank*.json")))
    if len(fs) != 8:
        return None
    ranks = [json.load(open(f)) for f in fs]
    steps, calls = {}, {}
    for r in ranks:
        for s in r["steps"]:
            if "error" not in s:
                steps.setdefault(s["step"], []).append(s)
        for c in r["calls"]:
            if "error" not in c:
                calls.setdefault((c["step"], c["pos_from_end"]), []).append(c)
    return dict(ranks=ranks, steps=steps, calls=calls)


def per_step(L, skip=3):
    """critical-rank (max over ranks) step and backward times per step; backward = loss.backward start -> gradients reduced"""
    out = {}
    for s, rows in L["steps"].items():
        if len(rows) == 8 and s > skip:
            out[s] = dict(step_ms=max(r["gpu_step_ms"] for r in rows), bwd_ms=max(r["bwd_to_reduced_ms"] for r in rows),
                          wall_ms=max(r["wall_ms"] for r in rows))
    return out


def per_call(L, skip=3):
    """per collective: window d (2nd-shortest - shortest duration across ranks), last arriver, control-plane decision, slot"""
    out = {}
    for (s, pos), rows in L["calls"].items():
        if len(rows) != 8 or s <= skip:
            continue
        order = sorted(range(8), key=lambda i: rows[i]["dur_ms"])
        rec = dict(d=rows[order[1]]["dur_ms"] - rows[order[0]]["dur_ms"], last=order[0], seventh=order[1],
                   decision=next((r["decision"] for r in rows if r.get("decision") is not None), None),
                   slot=rows[0]["slot"], post=rows[order[0]]["dur_ms"], rows=rows)
        out[(s, pos)] = rec
    return out
