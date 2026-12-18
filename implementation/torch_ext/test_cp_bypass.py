"""8-GPU gate: Ring bypasses the control plane; LEAP uses it.

Run: torchrun --nproc_per_node=8 test_cp_bypass.py
Checks that a Ring-only run starts no control plane; that adding a LEAP slot starts it and LEAP calls are decided
correctly (published id == induced straggler) while interleaved Ring calls still bypass it; and that both stay exact vs
NCCL. Every assertion is reduced over ranks with MIN, so any rank failing fails all.
"""
import os, sys, time
import torch
import torch.distributed as dist
from torch.distributed import ReduceOp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stragglar_torch as st
import stragglar_hook as hook
from stragglar_setup import setup


def check(cond, msg, dev, g, rank):
    flag = torch.tensor([1 if cond else 0], device=dev)
    dist.all_reduce(flag, op=ReduceOp.MIN, group=g)
    ok = bool(flag.item())
    if rank == 0:
        print(f"  {'PASS' if ok else 'FAIL'}: {msg}", flush=True)
    return ok


def main():
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    g = dist.group.WORLD
    ok = True

    # ---- 1. ring-only run: no control plane at all -------------------------
    cfg = setup(g, algo="ring")
    hook.install(g, algo="ring", min_bytes=1 << 20, pieces=0,
                         n_threads=cfg["n_threads"])
    ok &= check(not st.control_plane_running(),
                "ring-only run: control-plane thread NOT started", dev, g, rank)
    n = (64 << 20) // 4 // 32 * 32          # 64 MiB, aligned to ring's 8 units x float4
    torch.manual_seed(1234 + rank)
    for i in range(6):
        x = torch.randint(0, 32, (n,), device=dev, dtype=torch.float32)
        ref = x.clone()
        hook.uninstall()
        dist.all_reduce(ref, op=ReduceOp.SUM, group=g)
        hook.install(g, algo="ring", min_bytes=1 << 20, pieces=0, n_threads=cfg["n_threads"])
        got = x.clone()
        dist.barrier(g)
        if rank == i % world:
            time.sleep(0.02)                 # a straggler, so the early ranks wait in-kernel
        dist.all_reduce(got, op=ReduceOp.SUM, group=g)
        torch.cuda.synchronize()
        ok &= check(int((got != ref).sum().item()) == 0 and not st.last_call_used_cp(),
                    f"ring call {i} exact vs NCCL and bypassed the control plane", dev, g, rank)
    ok &= check(st.read_ready_flag() == 0, "ring calls never wrote the readiness flag", dev, g, rank)
    ok &= check(sum(st.control_plane_stats()) == 0, "control-plane stats stay all-zero", dev, g, rank)
    ok &= check(st.decision_at(st.current_call()) == -1, "no decision exists for a ring call", dev, g, rank)

    # ---- 2. add a LEAP slot: control plane starts; ring still bypasses --
    hook.build_slot(1, "stragglar")
    ok &= check(st.control_plane_running(), "adding a stragglar slot starts the control plane", dev, g, rank)
    n_lcm = (64 << 20) // 4 // 224 * 224    # divisible by both 28 and 32
    decisions = []
    for i in range(12):
        slot = 1 if i % 3 != 2 else 0        # stragglar, stragglar, ring, stragglar, stragglar, ring, ...
        hook.set_slot(slot)
        x = torch.randint(0, 32, (n_lcm,), device=dev, dtype=torch.float32)
        ref = x.clone()
        hook.uninstall()
        dist.all_reduce(ref, op=ReduceOp.SUM, group=g)
        hook.install(g, algo="ring", min_bytes=1 << 20, pieces=0, n_threads=cfg["n_threads"])
        hook.set_slot(slot)
        got = x.clone()
        straggler = (3 * i + 1) % world
        dist.barrier(g)
        if rank == straggler:
            time.sleep(0.03)
        dist.all_reduce(got, op=ReduceOp.SUM, group=g)
        torch.cuda.synchronize()
        cid = st.current_call()
        used = st.last_call_used_cp()
        exact = int((got != ref).sum().item()) == 0
        if slot == 1:
            ok &= check(exact and used, f"stragglar call {i} (id {cid}) exact and went through the control plane", dev, g, rank)
            # decisions are visible once every rank's control-plane thread handled the call
            deadline = time.time() + 5
            while st.decision_at(cid) < 0 and time.time() < deadline:
                time.sleep(0.001)
            d = st.decision_at(cid)
            decisions.append((i, cid, d, straggler))
            ok &= check(d == straggler, f"    decision for id {cid} == induced straggler {straggler} (got {d})", dev, g, rank)
        else:
            ok &= check(exact and not used and st.decision_at(cid) == -1,
                        f"ring call {i} (id {cid}) exact, bypassed, no decision", dev, g, rank)
    stats = st.control_plane_stats()
    n_stragglar_calls = sum(1 for i in range(12) if i % 3 != 2)
    ok &= check(sum(stats[:4]) == n_stragglar_calls,
                f"control plane handled exactly the {n_stragglar_calls} stragglar calls (modes {stats[:4]})", dev, g, rank)
    ok &= check(stats[1] == 0 and stats[2] == 0, "no all-ready / timeout defaults", dev, g, rank)

    if rank == 0:
        print("\nCP_BYPASS_TEST " + ("PASS" if ok else "FAIL"), flush=True)
    dist.barrier(g)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
