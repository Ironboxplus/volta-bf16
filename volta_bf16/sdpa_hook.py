"""SDPA interception hook for volta-bf16.

Design note (verified across PyTorch 2.8+cu128 on sm_70 and PyTorch 2.14+cu130 on sm_75):
  PyTorch's CompositeImplicitAutograd `aten::scaled_dot_product_attention` dispatches backend
  selection via an internal C++ path rather than invoking `TORCH_LIBRARY_IMPL(aten, CUDA)`
  overrides of `aten::_fused_sdp_choice`, and `torch 2.8` vs `torch 2.14` also diverge on
  whether Memory-Efficient Attention accepts `enable_gqa=True` directly (returning MATH=0 on
  torch 2.8 vs EFFICIENT=2 on torch 2.14).

  Wrapping `torch.nn.functional.scaled_dot_product_attention` is 100% consistent across both
  PyTorch versions, handles positional and keyword (`query=`, `key=`, `value=`) arguments,
  supports `enable_gqa=True` uniformly, respects `torch.autocast("cuda", dtype=torch.bfloat16)`,
  honors `with sdpa_kernel(SDPBackend.MATH):` (via `mem_efficient_sdp_enabled()`), and preserves
  per-call-site zero-sync sticky downgrade state.
"""

from __future__ import annotations

import sys

import torch
import torch.nn.functional as F

from .attention import sdpa as _scaled_sdpa
from .config import get_config

_ORIG_SDPA = F.scaled_dot_product_attention
_INSTALLED = False


def _device_supported(dev: torch.device) -> bool:
    if get_config().force_all_gpus:
        return True
    major, _ = torch.cuda.get_device_capability(dev)
    return major == 7


def _is_bf16_sdpa_candidate(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[bool, bool]:
    """Return (should_intercept, needs_autocast_cast)."""
    if not (isinstance(q, torch.Tensor) and isinstance(k, torch.Tensor) and isinstance(v, torch.Tensor)):
        return False, False
    if not (q.is_cuda and k.is_cuda and v.is_cuda):
        return False, False
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        return False, False
    if q.shape[-1] == 0 or q.shape[-2] == 0 or k.shape[-2] == 0:
        return False, False
    if q.shape[-1] != k.shape[-1] or k.shape[-2] != v.shape[-2]:
        return False, False
    if q.shape[1] % k.shape[1] != 0:
        return False, False
    if not _device_supported(q.device):
        return False, False
    # Respect explicit `with sdpa_kernel(SDPBackend.MATH):`
    if not torch.backends.cuda.mem_efficient_sdp_enabled():
        return False, False
    if q.dtype == torch.bfloat16 and k.dtype == torch.bfloat16 and v.dtype == torch.bfloat16:
        return True, False
    if (
        torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") == torch.bfloat16
        and q.dtype in (torch.float32, torch.bfloat16)
        and k.dtype in (torch.float32, torch.bfloat16)
        and v.dtype in (torch.float32, torch.bfloat16)
    ):
        return True, True
    return False, False


def _callsite_key(q: torch.Tensor, k: torch.Tensor) -> tuple:
    try:
        frame = sys._getframe(2)
        code = frame.f_code
        return (code.co_filename, frame.f_lineno, q.shape[1], k.shape[1], q.shape[3])
    except Exception:
        return ("unknown", q.shape[1], k.shape[1], q.shape[3])


def _hooked_sdpa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float | None = None,
    enable_gqa: bool = False,
) -> torch.Tensor:
    ok, cast_bf16 = _is_bf16_sdpa_candidate(query, key, value)
    if not ok:
        kwargs = {"attn_mask": attn_mask, "dropout_p": dropout_p, "is_causal": is_causal, "scale": scale}
        if enable_gqa:
            kwargs["enable_gqa"] = enable_gqa
        return _ORIG_SDPA(query, key, value, **kwargs)

    # PyTorch rejects setting both attn_mask and is_causal=True
    if attn_mask is not None and is_causal:
        return _ORIG_SDPA(
            query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
            is_causal=is_causal, scale=scale, enable_gqa=enable_gqa,
        )

    if cast_bf16:
        query = query.to(torch.bfloat16)
        key = key.to(torch.bfloat16)
        value = value.to(torch.bfloat16)

    key_id = _callsite_key(query, key)
    return _scaled_sdpa(
        query,
        key,
        value,
        attn_mask=attn_mask,
        dropout_p=dropout_p,
        is_causal=is_causal,
        scale=scale,
        enable_gqa=enable_gqa,
        callsite_key=key_id,
    )


def install_sdpa_hook() -> None:
    global _INSTALLED
    if not _INSTALLED:
        F.scaled_dot_product_attention = _hooked_sdpa
        _INSTALLED = True


def uninstall_sdpa_hook() -> None:
    global _INSTALLED
    if _INSTALLED:
        F.scaled_dot_product_attention = _ORIG_SDPA
        _INSTALLED = False


def is_sdpa_hook_installed() -> bool:
    return _INSTALLED
