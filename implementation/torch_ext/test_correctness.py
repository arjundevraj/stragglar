"""8-GPU correctness gate for LEAP, exercising all 8 straggler schedules.

Run: torchrun --nproc_per_node=8 test_correctness.py

Each round makes a different rank arrive last, so each of the 8 LEAP schedules runs once; each result must equal
NCCL's exactly and must come from the LEAP path.
"""
import os, sys, time
import torch
import torch.distributed as dist
from torch.distributed import ReduceOp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stragglar_hook as hook
from stragglar_setup import setup

UNIT_ALIGN = 28


def main():
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    g = dist.group.WORLD

    cfg = setup(g)          # tuned defaults
    hook.install(g, min_bytes=1 << 20, pieces=0,
                         n_threads=cfg["n_threads"])
    if rank == 0:
        print(f"setup complete: {world} ranks", flush=True)

    n = (4 << 20) // 4 // UNIT_ALIGN * UNIT_ALIGN
    all_ok = True
    for s_id in range(world):
        torch.manual_seed(999 + rank)
        x = torch.randint(0, 32, (n,), device=dev, dtype=torch.float32)

        ref = x.clone()
        hook.uninstall()                       # reference via plain NCCL
        dist.all_reduce(ref, op=ReduceOp.SUM, group=g)
        hook.install(g, min_bytes=1 << 20, pieces=0, n_threads=cfg["n_threads"])

        got = x.clone()
        before = hook.stats()[0]
        dist.barrier(g)
        if rank == s_id:                       # induce the straggler
            time.sleep(0.05)
        dist.all_reduce(got, op=ReduceOp.SUM, group=g)
        torch.cuda.synchronize()
        took_path = hook.stats()[0] > before

        # Not taking the LEAP path counts as a failure.
        bad = int((got != ref).sum().item())
        flag = torch.tensor([0 if (bad or not took_path) else 1], device=dev)
        dist.all_reduce(flag, op=ReduceOp.MIN, group=g)
        if rank == 0:
            verdict = ("exact match (stragglar path)" if flag.item()
                       else ("fell back to NCCL"
                             if not took_path else "MISMATCH"))
            print(f"  straggler={s_id}: {verdict}", flush=True)
        all_ok &= bool(flag.item())
        dist.barrier(g)

    if rank == 0:
        nst, nfb = hook.stats()
        print(f"\nstragglar path taken {nst}x, fallback {nfb}x")
        print("ALL 8 SCHEDULES MATCH NCCL" if all_ok else "MISMATCH",
              flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
