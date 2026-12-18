"""Route torchtitan's DDP gradient AllReduce through LEAP.

Replaces ``dist.all_reduce``, which FSDP2's ``foreach_reduce`` uses for the gradient reduction.
The kernel reduces the whole buffer in one launch, including the < 28 floats past the last whole unit (7 float4s).
"""
from __future__ import annotations

import torch
import torch.distributed as dist
from torch.distributed import ReduceOp

import stragglar_torch as _st

# Alignment, set from the built schedule at install(): 28 for LEAP (7 units x float4), 32 for 8-unit baselines.
UNIT_ALIGN = 28
_ALIGN = [28, 28]        # per schedule slot, filled in by install()/build_slot()
_orig_all_reduce = None
_state = None


class _State:
    def __init__(self, group, min_bytes):
        self.group = group
        self.min_bytes = min_bytes
        self.rank = dist.get_rank(group)
        self.world = dist.get_world_size(group)
        self.enabled = False
        self.n_stragglar = 0
        self.n_fallback = 0
        self.slot = 0          # which schedule set the NEXT call uses


def _completed_work():
    """Completed Work, returned when async_op=True."""
    fut = torch.futures.Future()
    fut.set_result(None)
    return fut


def _stragglar_all_reduce(tensor, op=ReduceOp.SUM, group=None, async_op=False):
    s = _state
    nbytes = tensor.numel() * tensor.element_size()
    use = (
        s is not None
        and s.enabled
        and group is s.group
        and tensor.is_cuda
        and tensor.is_contiguous()
        and tensor.dtype in (torch.float32, torch.bfloat16)
        and nbytes >= s.min_bytes
        and not async_op
    )
    if not use:
        if s is not None:
            s.n_fallback += 1
        return _orig_all_reduce(tensor, op=op, group=group, async_op=async_op)

    flat = tensor.view(-1)
    n = flat.numel()
    # bf16 needs an even element count.
    if tensor.dtype is torch.bfloat16 and n % 2:
        s.n_fallback += 1
        return _orig_all_reduce(tensor, op=op, group=group, async_op=async_op)

    # --- LEAP -----------------------------------------------------------
    # One launch: the kernel announces its arrival and reads the straggler from the decision ring.
    prefix = flat
    _st.allreduce(prefix, s.pieces, s.n_threads, s.lmul, -1, s.slot)

    # The kernel computes SUM; FSDP may have asked for AVG.
    if op == ReduceOp.AVG:
        flat.div_(s.world)

    s.n_stragglar += 1
    return _completed_work() if async_op else None


def install(replicate_group, *, algo="stragglar", min_bytes=32 << 20, pieces=0, lmul=4,
            n_threads=512):
    """Patch dist.all_reduce and build the 8 straggler schedules for this rank.

    channels / slice_len / fifo_depth are arguments of setup().
    """
    global _orig_all_reduce, _state
    if _orig_all_reduce is not None:
        return _state
    global UNIT_ALIGN
    _state = _State(replicate_group, min_bytes)
    _st.build_schedules(algo, _state.rank, _state.world, n_threads // 32, 0)
    UNIT_ALIGN = _ALIGN[0] = _st.unit_align(0)
    _state.algo = algo
    _state.slot = 0
    _state.n_threads = n_threads
    _state.pieces = pieces        # <= 0 -> derived per call from the buffer size
    _state.lmul = lmul
    _state.n_threads = n_threads
    _orig_all_reduce = dist.all_reduce
    dist.all_reduce = _stragglar_all_reduce
    _state.enabled = True
    return _state


def uninstall():
    global _orig_all_reduce
    if _orig_all_reduce is not None:
        dist.all_reduce = _orig_all_reduce
        _orig_all_reduce = None


def build_slot(slot, algo, cp_slots=64):
    """Build a second schedule set, so different calls can use different algorithms.

    Adding a LEAP slot starts the control plane if it is not running; baseline slots bypass it.
    """
    s = _state
    _st.build_schedules(algo, s.rank, s.world, s.n_threads // 32, slot)
    _ALIGN[slot] = _st.unit_align(slot)
    if _st.has_straggler_role(slot) and not _st.control_plane_running():
        _st.start_control_plane(cp_slots)
    return _ALIGN[slot]


def set_slot(slot):
    """Select the schedule set for subsequent calls."""
    if _state is not None:
        _state.slot = slot


def stats():
    return (0, 0) if _state is None else (_state.n_stragglar, _state.n_fallback)

