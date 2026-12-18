"""LEAP AllReduce in a torchtitan run (Sec. 7.2, Table 2).

STRAGGLAR=1 replaces the DDP gradient AllReduce with the executor in implementation/torch_ext: dist.all_reduce
is patched with a trampoline that runs setup() on the first DDP gradient reduction.

Environment variables (all optional):
  STRAGGLAR_ALGO       schedule: stragglar (LEAP) | ring | rhd   (default stragglar)
  STRAGGLAR_MIN_MIB    smallest bucket to intercept              (default 64)
  STRAGGLAR_CHANNELS   thread blocks per rank                    (default 64)
  STRAGGLAR_SLICE      slice_len floats                          (default 131072)
  STRAGGLAR_FIFO       fifo depth K                              (default 8)
  STRAGGLAR_FLAT=1     bulk mode: one post-backward AllReduce over a flat fp32 gradient buffer
  STRAGGLAR_POLICY     overlapped mode: schedule per bucket position from the end of the step,
                       one line per position (line 0 unused): 0 = STRAGGLAR_ALGO, 1 = ring
  STRAGGLAR_STEPLOG    directory for the per-step, per-rank timing dump (rank<k>.json)
  STRAGGLAR_VARLEN     empirical:<lengths.json>,K,cap: per-rank token counts from K sampled sequence lengths
"""
from __future__ import annotations

import os
import sys

_EXT = os.environ.get("STRAGGLAR_EXT_DIR", "/workspace/straggler-allreduce/implementation/torch_ext")
if _EXT not in sys.path:
    sys.path.insert(0, _EXT)

_state = {"installed": False, "tried": False, "calls": 0, "skipped": 0, "bytes": {},
          "dropped": 0, "flushes": 0}

# Bulk mode: every parameter's .grad is a view into one flat fp32 buffer, FSDP2 accumulates its
# per-group reduce output into it, the in-backward per-bucket all_reduce is dropped, and the
# gradient is reduced by one in-place collective over the flat buffer followed by /world.
_FLAT = os.environ.get("STRAGGLAR_FLAT", "0") not in ("0", "", "no", "false")
_STEPLOG = os.environ.get("STRAGGLAR_STEPLOG", "")
_sl_steps = []        # dicts per step (events inside)
_sl_calls = []        # (step, pos_from_end, slot, ev0, ev1, call_id, decision)
_sl_cur = {"step": 0, "bwd0": None, "bwd1": None, "red": None}
_flat_buf = None
_flat_views = []       # (param, offset, numel)
_POLICY = None
if os.environ.get("STRAGGLAR_POLICY"):
    _POLICY = [int(x) for x in open(os.environ["STRAGGLAR_POLICY"]).read().split()]
_step_idx = 0
_step_total = 0
_step_no = 0
_DROP_MIN = 1 << 20          # bytes; separates gradient buckets from the scalar loss / grad-norm reductions
_in_flush = False            # true during the flush's own reduction


def stats():
    return dict(_state)


def _enabled() -> bool:
    return os.environ.get("STRAGGLAR", "0") not in ("0", "", "no", "false")


def install_trampoline():
    # Bulk mode drops the in-backward reduction for both schedules; without STRAGGLAR=1 the
    # trampoline only drops and never installs the executor.
    if not _enabled() and not _FLAT:
        return
    import torch
    import torch.distributed as dist
    from torch.distributed import ReduceOp

    orig = dist.all_reduce
    min_bytes = int(os.environ.get("STRAGGLAR_MIN_MIB", "64")) << 20

    def trampoline(tensor, op=ReduceOp.SUM, group=None, async_op=False, **kw):
        # Bulk mode: drop FSDP's per-bucket reduction; _flush reduces the gradient.
        if (_FLAT and not _in_flush and not async_op and torch.is_tensor(tensor)
                and tensor.is_cuda and tensor.dtype is torch.float32
                and tensor.numel() * 4 >= _DROP_MIN and group is not None):
            _state["dropped"] += 1
            return None
        qualifies = (
            not _state["tried"]
            and group is not None
            and not async_op
            and torch.is_tensor(tensor)
            and tensor.is_cuda
            and tensor.is_contiguous()
            and tensor.dtype is torch.float32
            and tensor.numel() * 4 >= min_bytes
        )
        if qualifies and _enabled():
            try:
                if dist.get_world_size(group) == 8:
                    _state["tried"] = True
                    _do_install(group)
                    _state["installed"] = True
                    return dist.all_reduce(tensor, op=op, group=group,
                                           async_op=async_op, **kw)
            except Exception as e:
                _state["tried"] = True
                _state["error"] = repr(e)
                print(f"[stragglar] install failed, using NCCL: {e!r}",
                      flush=True)
        nb = tensor.numel() * tensor.element_size() if torch.is_tensor(tensor) else 0
        _state["bytes"][nb] = _state["bytes"].get(nb, 0) + 1
        _state["skipped"] += 1
        return orig(tensor, op=op, group=group, async_op=async_op, **kw)

    dist.all_reduce = trampoline
    print("[stragglar] trampoline armed "
          f"(min bucket {min_bytes >> 20} MiB)", flush=True)


def _do_install(group):
    import torch.distributed as dist
    import stragglar_hook as hook
    from stragglar_setup import setup

    algo = os.environ.get("STRAGGLAR_ALGO", "stragglar")
    C = int(os.environ.get("STRAGGLAR_CHANNELS", "64"))
    SL = int(os.environ.get("STRAGGLAR_SLICE", "131072"))
    K = int(os.environ.get("STRAGGLAR_FIFO", "8"))
    min_bytes = int(os.environ.get("STRAGGLAR_MIN_MIB", "64")) << 20

    cfg = setup(group, channels=C, slice_len=SL, fifo_depth=K, algo=algo)
    st = hook.install(group, algo=algo, min_bytes=min_bytes, pieces=0,
                      n_threads=cfg["n_threads"])
    globals()["_cfg"] = cfg          # keep the symmetric buffer alive
    globals()["_hookstate"] = st

    # hook.install() replaced dist.all_reduce; re-wrap so the bulk-mode drop stays outermost.
    if _FLAT:
        hooked = dist.all_reduce

        def drop_then_hook(tensor, *a, **kw):
            import torch
            if (not _in_flush and torch.is_tensor(tensor) and tensor.is_cuda
                    and tensor.dtype is torch.float32
                    and tensor.numel() * 4 >= _DROP_MIN
                    and kw.get("group", a[1] if len(a) > 1 else None) is not None
                    and not kw.get("async_op", False)):
                _state["dropped"] += 1
                return None
            return hooked(tensor, *a, **kw)

        dist.all_reduce = drop_then_hook

    if _POLICY is not None or (_STEPLOG and not _FLAT):
        hooked2 = dist.all_reduce
        import torch

        def tail_select(tensor, *a, **kw):
            global _step_idx
            grp = kw.get("group", a[1] if len(a) > 1 else None)
            is_bucket = (torch.is_tensor(tensor) and tensor.is_cuda
                         and tensor.dtype is torch.float32
                         and tensor.is_contiguous()
                         and tensor.numel() * 4 >= min_bytes
                         and grp is not None
                         and not kw.get("async_op", False))
            if not is_bucket:
                return hooked2(tensor, *a, **kw)
            idx = _step_idx
            _step_idx += 1
            total = _step_total or 34
            pos_from_end = total - idx          # 1 = last AR of the step
            if _POLICY is not None:
                slot = _POLICY[pos_from_end] if 0 < pos_from_end < len(_POLICY) else 1
            else:
                slot = 0
            hook.set_slot(slot)
            ev = (torch.cuda.Event(True), torch.cuda.Event(True))
            ev[0].record()
            r = hooked2(tensor, *a, **kw)
            ev[1].record()
            if _STEPLOG:
                cid, cp = _call_ident()
                _sl_calls.append([_step_no + 1, pos_from_end, slot, ev[0], ev[1], cid, None, None, cp])
            return r

        dist.all_reduce = tail_select
        a1 = hook.build_slot(1, "ring")
        if dist.get_rank(group) == 0 and _POLICY is not None:
            print(f"[stragglar] policy: {algo} on {_POLICY.count(0)} of "
                  f"{len(_POLICY) - 1} bucket positions, ring elsewhere (align {algo} {hook.UNIT_ALIGN}, ring {a1})", flush=True)

    if dist.get_rank(group) == 0:
        print(f"[stragglar] installed: algo={algo} C={C} SL={SL} K={K} "
              f"min={min_bytes >> 20}MiB align={hook.UNIT_ALIGN}", flush=True)


def _reduce_one(t, group, world, slot=0):
    """One in-place SUM collective (no division)."""
    global _in_flush
    import torch.distributed as dist
    from torch.distributed import ReduceOp
    _in_flush = True
    try:
        dist.all_reduce(t, op=ReduceOp.SUM, group=group)
    finally:
        _in_flush = False


def _call_ident():
    """(call_id, went_through_control_plane) of the executor call just issued. Only LEAP-schedule
    calls go through the control plane."""
    try:
        import stragglar_torch as _stx
        return int(_stx.current_call()), bool(_stx.last_call_used_cp())
    except Exception:
        return -1, False


def _flush_flat():
    """Bulk mode: one in-place collective over the whole flat gradient, then /world."""
    import torch
    import torch.distributed as dist
    group = dist.group.WORLD
    world = dist.get_world_size(group)
    t = _flat_buf
    slot = 0
    if _STEPLOG:
        ev = (torch.cuda.Event(True), torch.cuda.Event(True))
        ev[0].record()
    _reduce_one(t, group, world, slot=slot)
    if _STEPLOG:
        ev[1].record()
    if _STEPLOG:
        cid, cp = _call_ident()
        _sl_calls.append([_state["flushes"] + 1, 1, slot, ev[0], ev[1], cid, None, None, cp])
    t.div_(world)
    if _state["flushes"] == 0 and dist.get_rank(group) == 0:
        print(f"[stragglar] FLAT flush: one collective of {t.numel() * 4 / 2**30:.2f} GiB "
              f"over {len(_flat_views)} tensors", flush=True)
    _state["flushes"] += 1


def _flat_assign(container):
    """Assign every parameter's .grad as a view into the flat buffer (allocated on first use), and
    zero the buffer. Replaces optimizer.zero_grad()."""
    global _flat_buf, _flat_views
    import torch
    from torch.distributed.tensor import DTensor
    params = [p for opt in container.optimizers for grp in opt.param_groups for p in grp["params"]]
    if _flat_buf is None:
        off = 0
        plan = []
        for p in params:
            loc = p._local_tensor if isinstance(p, DTensor) else p
            assert loc.dtype is torch.float32, f"FLAT mode expects fp32 params, got {loc.dtype}"
            n = loc.numel()
            plan.append((p, off, n))
            off += (n + 31) // 32 * 32          # 128-byte aligned views
        off = (off + 27) // 28 * 28              # total is a multiple of 28 floats
        dev = (params[0]._local_tensor if isinstance(params[0], DTensor) else params[0]).device
        _flat_buf = torch.zeros(off, dtype=torch.float32, device=dev)
        _flat_views = plan
        print(f"[stragglar] FLAT grad buffer: {off * 4 / 2**30:.2f} GiB for {len(plan)} params",
              flush=True)
    else:
        _flat_buf.zero_()
    for p, o, n in _flat_views:
        if isinstance(p, DTensor):
            loc = _flat_buf[o:o + n].view(p._local_tensor.shape)
            g = DTensor.from_local(loc, device_mesh=p.device_mesh, placements=p.placements,
                                   run_check=False, shape=p.shape, stride=p.stride())
        else:
            g = _flat_buf[o:o + n].view(p.shape)
        p.grad = g


def install_steplog():
    """Per-step, per-rank timing dump (STRAGGLAR_STEPLOG). Installed last so its wrappers are
    outermost."""
    if not _STEPLOG:
        return
    import time, json, atexit
    import torch
    from torchtitan.trainer import Trainer
    from torchtitan.distributed import utils as dist_utils
    os.makedirs(_STEPLOG, exist_ok=True)
    orig_step = Trainer.train_step
    orig_bwd = torch.Tensor.backward
    orig_clip = dist_utils.clip_grad_norm_

    def _fill_decisions():
        try:
            import stragglar_torch as _stx
        except Exception:
            return
        has_t = hasattr(_stx, "cp_call_times")
        for rec in _sl_calls:
            if rec[6] is None and rec[5] > 0 and (len(rec) < 9 or rec[8]):
                d = int(_stx.decision_at(rec[5]))
                if d >= 0:
                    rec[6] = d
                    if has_t:
                        t = list(_stx.cp_call_times(rec[5]))
                        if len(rec) == 7:
                            rec.append(t)           # [t_arr, t_seen, t_pub, how, k_t0, k_t1] (ns)
                        else:
                            rec[7] = t

    def train_step(self, data_iterator):
        _fill_decisions()                       # decisions of the previous step's calls
        st = torch.cuda.current_stream()
        rec = {"step": self.step, "wall0": time.perf_counter(), "e0": torch.cuda.Event(True)}
        rec["e0"].record(st)
        _sl_cur.update(step=self.step, bwd0=None, bwd1=None, red=None)
        try:
            return orig_step(self, data_iterator)
        finally:
            rec["e1"] = torch.cuda.Event(True); rec["e1"].record(st)
            rec["wall1"] = time.perf_counter()
            rec["bwd0"], rec["bwd1"], rec["red"] = _sl_cur["bwd0"], _sl_cur["bwd1"], _sl_cur["red"]
            _sl_steps.append(rec)

    def backward(self, *a, **kw):
        st = torch.cuda.current_stream()
        if _sl_cur["bwd0"] is None:
            _sl_cur["bwd0"] = torch.cuda.Event(True); _sl_cur["bwd0"].record(st)
        try:
            return orig_bwd(self, *a, **kw)
        finally:
            _sl_cur["bwd1"] = torch.cuda.Event(True); _sl_cur["bwd1"].record(st)

    def clip(parameters, *a, **kw):
        r = orig_clip(parameters, *a, **kw)
        _sl_cur["red"] = torch.cuda.Event(True); _sl_cur["red"].record(torch.cuda.current_stream())
        return r

    Trainer.train_step = train_step
    torch.Tensor.backward = backward
    dist_utils.clip_grad_norm_ = clip

    def dump():
        import resource
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        _fill_decisions()
        rank = int(os.environ.get("RANK", "0"))
        el = lambda a, b: (a.elapsed_time(b) if a is not None and b is not None else None)
        steps = []
        for r in _sl_steps:
            try:
                steps.append({"step": r["step"], "wall_ms": (r["wall1"] - r["wall0"]) * 1e3,
                              "gpu_step_ms": el(r["e0"], r["e1"]), "fwd_ms": el(r["e0"], r["bwd0"]),
                              "bwd_ms": el(r["bwd0"], r["bwd1"]), "bwd_to_reduced_ms": el(r["bwd0"], r["red"]),
                              "reduce_ms": el(r["bwd1"], r["red"]), "opt_ms": el(r["red"], r["e1"])})
            except Exception as e:
                steps.append({"step": r["step"], "error": repr(e)})
        calls = []
        for rec in _sl_calls:
            step, pos, slot, e0, e1, cid, dec = rec[:7]
            try:
                c = {"step": step, "pos_from_end": pos, "slot": slot, "dur_ms": e0.elapsed_time(e1),
                     "call_id": cid, "decision": dec,
                     # False = Ring schedule, bypassed the control plane (no decision)
                     "control_plane": (rec[8] if len(rec) > 8 else None)}
                if len(rec) > 7 and rec[7]:
                    t = rec[7]
                    c.update(cp_t_arrival_ns=t[0], cp_t_seen_n1_ns=t[1], cp_t_publish_ns=t[2], cp_how=t[3],
                             kernel_decision_wait_us=(t[5] - t[4]) / 1e3 if t[5] >= t[4] > 0 else None,
                             cp_publish_latency_us=((t[2] - t[1]) / 1e3 if t[1] and t[2] >= t[1] else None))
                calls.append(c)
            except Exception as e:
                calls.append({"step": step, "pos_from_end": pos, "slot": slot, "error": repr(e)})
        cp = None
        try:
            import stragglar_torch as _stx
            v = list(_stx.control_plane_stats())
            cp = {"witnessed": v[0], "all_ready_default": v[1], "timeout_default": v[2], "already_published": v[3],
                  "straggler_id_counts": v[4:]}
        except Exception:
            pass
        ru = resource.getrusage(resource.RUSAGE_SELF)
        out = {"rank": rank, "mode": "flat" if _FLAT else "overlapped", "algo": os.environ.get("STRAGGLAR_ALGO"),
               "stragglar": _enabled(), "policy": _POLICY,
               "varlen": os.environ.get("STRAGGLAR_VARLEN"), "steps": steps, "calls": calls,
               "control_plane": cp, "cpu_user_s": ru.ru_utime, "cpu_sys_s": ru.ru_stime}
        with open(os.path.join(_STEPLOG, f"rank{rank}.json"), "w") as f:
            json.dump(out, f)
        if rank == 0:
            print(f"[stragglar] STEPLOG: {len(steps)} steps, {len(calls)} calls -> {_STEPLOG}", flush=True)

    atexit.register(dump)
    print(f"[stragglar] STEPLOG armed -> {_STEPLOG}", flush=True)


def install_flat():
    if not _FLAT:
        return
    from torchtitan.components.optimizer.optimizer import OptimizersContainer

    def zero_grad(self, set_to_none=True):
        _flat_assign(self)

    OptimizersContainer.zero_grad = zero_grad

    # Run FSDP2's reduce path on the compute stream, so each group's transient reduce buffers are
    # freed in stream order.
    import torch
    from torch.distributed.fsdp._fully_shard import _fsdp_param_group as _pg
    orig_lazy = _pg.FSDPCommContext.lazy_init

    def lazy_init(self, device):
        orig_lazy(self, device)
        cur = torch.cuda.current_stream(device)
        self.reduce_scatter_stream = cur
        self.all_reduce_stream = cur

    _pg.FSDPCommContext.lazy_init = lazy_init

    # Release each group's all-reduce input after its accumulate into the flat buffer.
    orig_pb = _pg.FSDPParamGroup.post_backward

    def post_backward(self, *a, **kw):
        r = orig_pb(self, *a, **kw)
        self._all_reduce_state = None
        return r

    _pg.FSDPParamGroup.post_backward = post_backward
    print("[stragglar] FLAT mode: one exposed post-backward AllReduce over a flat "
          "gradient buffer (grads pre-assigned as views; in-backward reductions dropped)",
          flush=True)


def _flush(params):
    """Reduce the gradient (bulk mode)."""
    return _flush_flat()


def _step_boundary():
    """Called once per step (from clip_grad_norm_): roll the AllReduce counter."""
    global _step_idx, _step_total
    _step_total = _step_idx
    _step_idx = 0
    global _step_no
    _step_no += 1


def install_bulk():
    """Patch clip_grad_norm_: end-of-step marker, and the bulk-mode flush."""
    if not _FLAT and _POLICY is None and not _STEPLOG:
        return
    if not _FLAT:
        from torchtitan.distributed import utils as dist_utils
        orig0 = dist_utils.clip_grad_norm_

        def mark(parameters, *a, **kw):
            _step_boundary()
            return orig0(parameters, *a, **kw)

        dist_utils.clip_grad_norm_ = mark
        return
    from torchtitan.distributed import utils as dist_utils
    orig = dist_utils.clip_grad_norm_

    def patched(parameters, *a, **kw):
        ps = list(parameters)
        _flush(ps)
        return orig(ps, *a, **kw)

    dist_utils.clip_grad_norm_ = patched


def report():
    if not _enabled() and not _FLAT:
        return
    try:
        import stragglar_hook as hook
        used, fell_back = hook.stats()
    except Exception:
        used, fell_back = 0, 0
    buckets = ", ".join(f"{b >> 20}MiB x{n}" for b, n in
                        sorted(_state["bytes"].items(), reverse=True)[:8])
    try:
        import stragglar_torch as _stx
        if not _stx.control_plane_running() and sum(_stx.control_plane_stats()) == 0:
            print("[stragglar] control plane: not started (no LEAP schedule; "
                  "Ring calls bypass it)", flush=True)
            raise StopIteration
        v = _stx.control_plane_stats()
        how, ids = v[:4], v[4:]
        tot = sum(how) or 1
        print(f"[stragglar] control plane: decided up to call "
              f"{_stx.control_plane_progress()}", flush=True)
        print(f"[stragglar]   witnessed n-1:            {how[0]} "
              f"({100*how[0]/tot:.1f}%)", flush=True)
        print(f"[stragglar]   all ready -> default:     {how[1]} "
              f"({100*how[1]/tot:.1f}%)", flush=True)
        print(f"[stragglar]   timeout   -> default:     {how[2]}", flush=True)
        print(f"[stragglar]   already published by a peer: {how[3]}", flush=True)
        print(f"[stragglar]   straggler id chosen: {ids}", flush=True)
    except StopIteration:
        pass
    except Exception as e:
        print(f"[stragglar] control-plane stats unavailable: {e!r}", flush=True)
    if _FLAT:
        print(f"[stragglar] FLAT: dropped {_state['dropped']} in-backward "
              f"reductions, {_state['flushes']} flushes", flush=True)
    print(f"[stragglar] path {used}x, fallback {fell_back}x, "
          f"pre-install {_state['skipped']}x | buckets: {buckets}", flush=True)


import atexit
atexit.register(lambda: report() if _enabled() else None)


# STRAGGLAR_VARLEN=empirical:<lengths.json>,K,cap: per-rank token imbalance. Each step, rank r's
# microbatch is K sequence lengths sampled from the JSON list (seeded by step and rank, so identical
# across runs), each truncated to `cap` tokens; every rank keeps T * (its total / the largest total)
# tokens of its packed sequence.
def install_varlen():
    spec = os.environ.get("STRAGGLAR_VARLEN", "")
    if not spec:
        return
    import random
    import torch
    from torchtitan.trainer import Trainer
    rank = int(os.environ.get("RANK", "0"))
    orig = Trainer.batch_generator
    import json
    parts = spec.split(":")[1].split(",")
    path = parts[0]; K = int(parts[1]) if len(parts) > 1 else 8; cap = int(parts[2]) if len(parts) > 2 else 4096
    lens = [min(x, cap) for x in json.load(open(path)) if x > 0]
    def frac(step):
        tot = [sum(rng.choice(lens) for rng in [random.Random(1000003 * step + r)] for _ in range(K)) for r in range(8)]
        return tot[rank] / max(tot)

    def patched(self, data_iterable):
        step = 0
        for input_dict in orig(self, data_iterable):
            step += 1
            T = input_dict["input"].shape[-1]
            f = frac(step)
            q = int(os.environ.get("STRAGGLAR_VARLEN_QUANT", "128"))   # token-count granularity
            Tp = max(q, int(T * f) // q * q)
            for k, v in list(input_dict.items()):
                if torch.is_tensor(v) and v.dim() >= 1 and v.shape[-1] == T:
                    input_dict[k] = v[..., :Tp].contiguous()
            if step <= 3 and rank == 0:
                print(f"[stragglar] varlen: step {step} rank0 keeps {Tp}/{T} tokens (f={f:.3f}); keys {list(input_dict.keys())}", flush=True)
            yield input_dict

    Trainer.batch_generator = patched
    print(f"[stragglar] varlen batching ON: {spec}", flush=True)
