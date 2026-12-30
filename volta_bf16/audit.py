"""L3 Coverage Auditor: TorchDispatchMode profiler for unhandled BF16 CUDA compute ops.

Do NOT use TorchDispatchMode on the hot path for acceleration. Use it strictly offline
to discover which BF16 CUDA compute ops (e.g., convolution, embedding_dense_backward,
_scaled_dot_product_attention_math, scatter_add_) are NOT intercepted by volta-bf16
and how much GPU time they consume on real workloads.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch.utils._python_dispatch import TorchDispatchMode

# Ops intercepted by volta-bf16 at the ATen CUDA or SDPA layer
_HANDLED_OPS = {
    "aten::mm",
    "aten::mm.out",
    "aten::addmm",
    "aten::addmm.out",
    "aten::bmm",
    "aten::bmm.out",
    "aten::baddbmm",
    "aten::baddbmm.out",
    "aten::_scaled_dot_product_efficient_attention",
    "aten::_scaled_dot_product_efficient_attention_backward",
    "volta_bf16::quantize_rows",
    "volta_bf16::quantize_rows_folded",
    "volta_bf16::quantize_cols",
    "volta_bf16::epilogue_ldexp",
    "volta_bf16::head_amax",
    "volta_bf16::head_scale_cast",
    "volta_bf16::sdpa_check_sticky",
}

# Pure view / metadata / cheap memory-layout ops that are not compute bottlenecks
_TRIVIAL_OPS = {
    "aten::view",
    "aten::reshape",
    "aten::_unsafe_view",
    "aten::transpose.int",
    "aten::t",
    "aten::permute",
    "aten::slice.Tensor",
    "aten::select.int",
    "aten::unsqueeze",
    "aten::squeeze.dim",
    "aten::expand",
    "aten::as_strided",
    "aten::contiguous",
    "aten::detach",
    "aten::alias",
    "aten::empty.memory_format",
    "aten::empty_strided",
    "aten::zeros_like",
    "aten::ones_like",
    "aten::copy_",
    "aten::clone",
    "aten::_to_copy",
}


def _has_bf16_cuda_tensor(obj: Any) -> bool:
    if isinstance(obj, torch.Tensor):
        return obj.is_cuda and obj.dtype == torch.bfloat16
    if isinstance(obj, (list, tuple)):
        return any(_has_bf16_cuda_tensor(x) for x in obj)
    if isinstance(obj, dict):
        return any(_has_bf16_cuda_tensor(x) for x in obj.values())
    return False


@dataclass
class OpRecord:
    op_name: str
    calls: int = 0
    total_ms: float = 0.0
    handled: bool = False


class CoverageAuditor(TorchDispatchMode):
    """Context manager recording GPU time of all BF16 CUDA ops, highlighting unhandled ones."""

    def __init__(self, *, time_ops: bool = True, include_trivial: bool = False) -> None:
        super().__init__()
        self.time_ops = time_ops
        self.include_trivial = include_trivial
        self._records: dict[str, OpRecord] = {}
        self._pending_events: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []

    def _op_name(self, func: Any) -> str:
        name = getattr(func, "_name", None) or str(func)
        if name.endswith(".default"):
            name = name[:-8]
        return name

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if not (_has_bf16_cuda_tensor(args) or _has_bf16_cuda_tensor(kwargs)):
            return func(*args, **kwargs)

        op = self._op_name(func)
        if not self.include_trivial and op in _TRIVIAL_OPS:
            return func(*args, **kwargs)

        rec = self._records.get(op)
        if rec is None:
            rec = OpRecord(op_name=op, handled=(op in _HANDLED_OPS))
            self._records[op] = rec
        rec.calls += 1

        if self.time_ops and torch.cuda.is_available():
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            out = func(*args, **kwargs)
            ev1.record()
            self._pending_events.append((op, ev0, ev1))
            return out
        return func(*args, **kwargs)

    def finalize(self) -> None:
        if self._pending_events:
            torch.cuda.synchronize()
            for op, ev0, ev1 in self._pending_events:
                self._records[op].total_ms += ev0.elapsed_time(ev1)
            self._pending_events.clear()

    def unhandled(self) -> list[OpRecord]:
        self.finalize()
        items = [r for r in self._records.values() if not r.handled]
        items.sort(key=lambda r: (-r.total_ms, -r.calls, r.op_name))
        return items

    def handled(self) -> list[OpRecord]:
        self.finalize()
        items = [r for r in self._records.values() if r.handled]
        items.sort(key=lambda r: (-r.total_ms, -r.calls, r.op_name))
        return items

    def summary(self, top_k: int = 20) -> str:
        self.finalize()
        h_list = self.handled()
        u_list = self.unhandled()
        h_ms = sum(r.total_ms for r in h_list)
        u_ms = sum(r.total_ms for r in u_list)
        lines = [
            f"volta-bf16 Coverage Audit: handled={h_ms:.2f} ms ({len(h_list)} ops), "
            f"unhandled={u_ms:.2f} ms ({len(u_list)} ops)",
            "",
            "Top unhandled BF16 CUDA ops:",
            f"  {'Op':<50} {'Calls':>7} {'GPU ms':>10}",
        ]
        for r in u_list[:top_k]:
            lines.append(f"  {r.op_name:<50} {r.calls:>7} {r.total_ms:>10.3f}")
        if not u_list:
            lines.append("  (none)")
        return "\n".join(lines)


def audit(*, time_ops: bool = True, include_trivial: bool = False) -> CoverageAuditor:
    """Return a CoverageAuditor context manager."""
    return CoverageAuditor(time_ops=time_ops, include_trivial=include_trivial)
