"""8-GPU bf16 correctness gate: all 8 straggler schedules, stragglar and ring.

Pass: the bf16 error against an fp32 NCCL reference is at most 2x NCCL's own bf16 error; fp32 matches NCCL exactly.
Run: torchrun --nproc_per_node=8 test_bf16.py
"""
import os, sys, time
import torch
import torch.distributed as dist
from torch.distributed import ReduceOp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stragglar_hook as hook
from stragglar_setup import setup


def main():
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    g = dist.group.WORLD
    all_ok = True
    algo = os.environ.get("ALGO", "stragglar")          # run once per algorithm: ALGO=stragglar|ring
    if True:
        cfg = setup(g, algo=algo)
        hook.install(g, algo=algo, min_bytes=1 << 20, pieces=0, n_threads=cfg["n_threads"])
        align = hook._ALIGN[0]
        mib = int(os.environ.get("SIZE_MIB", "0"))
        cases = ((torch.float32, (8 << 20) // 4), (torch.bfloat16, (64 << 20) // 2)) if not mib else \
                ((torch.float32, (mib << 20) // 4), (torch.bfloat16, (mib << 20) // 2))
        for dtype, n_elems in cases:
            n = n_elems // (align * 2) * (align * 2) + int(os.environ.get("TAIL_EXTRA", "0")) * (1 if dtype is torch.float32 else 2)
            for s_id in range(world):
                torch.manual_seed(1234 + rank + 100 * s_id)
                if dtype is torch.float32:
                    x = torch.randint(0, 32, (n,), device=dev, dtype=torch.float32)
                else:
                    x = (torch.randn(n, device=dev, dtype=torch.float32) * 4).to(torch.bfloat16)
                ref32 = x.float().clone()
                ref_nccl = x.clone()
                hook.uninstall()
                dist.all_reduce(ref32, op=ReduceOp.SUM, group=g)
                dist.all_reduce(ref_nccl, op=ReduceOp.SUM, group=g)
                hook.install(g, algo=algo, min_bytes=1 << 20, pieces=0, n_threads=512)
                got = x.clone()
                before = hook.stats()[0]
                dist.barrier(g)
                if rank == s_id:
                    time.sleep(0.05)
                dist.all_reduce(got, op=ReduceOp.SUM, group=g)
                torch.cuda.synchronize()
                took = hook.stats()[0] > before
                if dtype is torch.float32:
                    ok = took and bool((got == ref32).all().item())
                    e_ours = e_nccl = 0.0
                else:
                    e_ours = (got.float() - ref32).abs().mean().item()
                    e_nccl = (ref_nccl.float() - ref32).abs().mean().item()
                    ok = took and e_ours <= 2.0 * e_nccl + 1e-6
                flag = torch.tensor([1 if ok else 0], device=dev)
                dist.all_reduce(flag, op=ReduceOp.MIN, group=g)
                if rank == 0:
                    print(f"  {algo:<4} {str(dtype)[6:]:<9} straggler={s_id}: "
                          f"{'OK' if flag.item() else 'FAIL'}  path={took}  "
                          f"err ours {e_ours:.3e} nccl-bf16 {e_nccl:.3e}", flush=True)
                all_ok &= bool(flag.item())
                dist.barrier(g)
    if rank == 0:
        print("ALL BF16/FP32 CASES PASS" if all_ok else "FAILURES PRESENT", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
