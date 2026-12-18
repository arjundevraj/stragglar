"""One-time per-rank setup: peer-visible FIFO/flags, shared control block, counters.

At transport 0 the executor only touches peers' FIFOs and head/tail flags, so one SymmetricMemory allocation (identical
layout on every rank) is all the peer-visible memory it needs:
    [0, fifo_bytes)              FIFO: [dst_peer][channel][K][SL] floats
    [fifo_bytes, +flag_bytes)    head flags: [src][channel] u64, written by src
    [.., +flag_bytes)            tail flags: [dst][channel] u64, credits
"""
from __future__ import annotations

import atexit
import ctypes
import mmap
import os

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

import stragglar_torch as _st

NR = 8
FLAG_STRIDE = 8          # u64s between flags, matches lazy_kernels.cuh
_KEEP = []               # keeps the shared mapping alive until detach_control_block()


def _shm_control_block(group, name="/stragglar_cb"):
    """Create/open a shared-memory ControlBlock shared by all ranks on the NODE.
    The mapping is also registered with the CUDA driver (attach_control_block), so
    it must be page-aligned and a whole number of pages.
    One block per node. STRAGGLAR_CP_NODES > 1 emulates several nodes on one
    machine (rank // ranks_per_node = node); each node's first rank creates its block."""
    nbytes = (_st.control_block_bytes() + 4095) // 4096 * 4096
    rank = dist.get_rank(group); world = dist.get_world_size(group)
    nodes = max(1, int(os.environ.get("STRAGGLAR_CP_NODES", "1")))
    assert world % nodes == 0, f"world {world} not divisible by STRAGGLAR_CP_NODES={nodes}"
    node = rank // (world // nodes)
    path = f"/dev/shm{name}_node{node}"
    if rank % (world // nodes) == 0:
        # zero-fill: ready[]/decision[] must start at 0 (call ids start at 1).
        with open(path, "wb") as f:
            f.write(b"\0" * nbytes)
    dist.barrier(group)
    f = open(path, "r+b")
    mm = mmap.mmap(f.fileno(), nbytes, mmap.MAP_SHARED,
                   mmap.PROT_READ | mmap.PROT_WRITE)
    addr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
    return mm, f, addr, nbytes


# Defaults tuned on 8x H200.
# FIFO size: NR * channels * fifo_depth * slice_len floats (2 GiB here).
def setup(group, *, channels=64, slice_len=131072, fifo_depth=8, algo="stragglar",
          n_threads=512, cp_slots=64):
    # `algo` selects the schedule only: "stragglar" (LEAP) or a baseline ("ring", "rhd", "allpairs") on the same executor.
    """Allocate everything the kernel needs and hand the pointers to C++."""
    rank = dist.get_rank(group)
    world = dist.get_world_size(group)
    assert world == NR, f"stragglar is built for {NR} ranks, got {world}"

    # 1. Peer-visible FIFO + flags in one symmetric allocation.
    group_name = group.group_name if hasattr(group, "group_name") else str(group)
    symm_mem.enable_symm_mem_for_group(group_name)
    fifo_floats = NR * channels * fifo_depth * slice_len
    flag_u64 = NR * channels * FLAG_STRIDE
    total_floats = fifo_floats + 2 * flag_u64 * 2      # u64 = 2 floats
    total_floats += NR * 2 * 32 + NR * 2 * FLAG_STRIDE * 2   # remainder data + flags (tail_allreduce)
    buf = symm_mem.empty(total_floats, dtype=torch.float32, device=f"cuda:{torch.cuda.current_device()}")
    buf.zero_()
    hdl = symm_mem.rendezvous(buf, group_name)
    peer_ptrs = [hdl.buffer_ptrs[i] for i in range(world)]

    # 2. shared control block + per-rank counters + pinned readiness flag
    mm, fh, cb_addr, cb_bytes = _shm_control_block(group)
    _KEEP.append((mm, fh))
    _st.attach_control_block(cb_addr, cb_bytes)
    counters = _st.alloc_counters(channels)
    ready_flag_dev = _st.alloc_ready_flag()

    # 3. schedules (8 straggler variants, validated at transport 0)
    _st.build_schedules(algo, rank, world, n_threads // 32)
    _st.configure_buffers(peer_ptrs, counters, channels, fifo_depth, slice_len)

    # 4. Control plane: one decider thread per node (rank 0's process), used only by LEAP schedules.
    if _st.has_straggler_role(0):
        _st.start_control_plane(cp_slots)
    atexit.register(_st.detach_control_block)   # stops the decider and unregisters the mapping


    return dict(symm_buf=buf, handle=hdl, mm=mm, fh=fh, cb_addr=cb_addr, cp_slots=cp_slots,
                counters=counters, ready_flag=ready_flag_dev,
                channels=channels, slice_len=slice_len, fifo_depth=fifo_depth,
                n_threads=n_threads)
