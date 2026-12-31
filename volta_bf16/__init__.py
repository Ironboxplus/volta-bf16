"""volta-bf16: Fast BF16 training & inference on Volta (sm_70) and Turing (sm_75) GPUs.

Uses C++ ATen CUDA dispatch overrides (`mm`, `addmm`, `bmm`, `baddbmm` + `.out` variants)
backed by exact signed integer-exponent `ldexpf` scaling, direct `cublasGemmEx(16F->32F)`,
N-chunked FP32 workspace, static admission weight cache with contraction-axis folding,
small-M BF16xBF16 FP32-FMA skinny GEMM, and zero-sync scaled Memory-Efficient SDPA.
"""

from __future__ import annotations

import contextlib
import warnings
from typing import Iterator

import torch

from . import _ext
from .attention import get_sdpa_stats, reset_sdpa_downgrades, reset_sdpa_stats, sdpa
from .audit import CoverageAuditor, audit
from .config import Config, get_config, reload_config, set_config
from .ops import (
    audit_groups_ro,
    compute_chunk_plan,
    convert_groups_inplace,
    epilogue_act_mul_pack_f32,
    epilogue_ldexp,
    epilogue_ldexp_f32,
    fused_act_mul_pack,
    fused_add_rmsnorm_pack,
    fused_rmsnorm_pack,
    pack_rows_audit,
    pack_rows_inplace_audit,
    pack_tensor_audit,
    pack_tensor_inplace_audit,
    quantize_cols,
    quantize_rows,
    quantize_rows_folded,
    quantize_rows_inplace,
    unpack_fp16_embedding,
)
from .sdpa_hook import install_sdpa_hook, is_sdpa_hook_installed, uninstall_sdpa_hook
from .sitecustomize_hook import install_pth, maybe_enable, uninstall_pth

__version__ = "0.2.0"

_ENABLED = False


def is_supported_gpu(device: int | torch.device | None = None) -> bool:
    """Return True if the GPU has FP16-only Tensor Cores (Volta sm_70 or Turing sm_75)."""
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(device)
    return major == 7


def _sync_cpp_config(cfg: Config | None = None) -> None:
    if not _ext.is_loaded():
        return
    c = cfg or get_config()
    mod = _ext.ext()
    mod.set_force_all_gpus(bool(c.force_all_gpus))
    mod.set_config(
        int(c.cache_mb),
        int(c.chunk_mb),
        int(c.min_m),
        int(c.skinny_max_m),
        int(c.narrow_dim),
        int(c.gemm_mode_code),
    )


def enable(
    *,
    force: bool | None = None,
    cache_mb: int | None = None,
    chunk_mb: int | None = None,
    min_m: int | None = None,
    skinny_max_m: int | None = None,
    narrow_dim: int | None = None,
    gemm: str | None = None,
) -> bool:
    """Enable volta-bf16 globally (C++ ATen CUDA GEMM overrides + scaled SDPA hook)."""
    global _ENABLED
    cfg = get_config()
    if force is not None:
        cfg.force_all_gpus = bool(force)
    if cache_mb is not None:
        cfg.cache_mb = int(cache_mb)
    if chunk_mb is not None:
        cfg.chunk_mb = int(chunk_mb)
    if min_m is not None:
        cfg.min_m = int(min_m)
    if skinny_max_m is not None:
        cfg.skinny_max_m = int(skinny_max_m)
    if narrow_dim is not None:
        cfg.narrow_dim = int(narrow_dim)
    if gemm is not None:
        cfg.gemm = gemm

    if not torch.cuda.is_available():
        warnings.warn("volta_bf16.enable(): CUDA is not available; remaining disabled.", stacklevel=2)
        return False
    if not (cfg.force_all_gpus or is_supported_gpu()):
        warnings.warn(
            "volta_bf16.enable(): current GPU is not sm_7x (pass force=True or VOLTA_BF16_FORCE=1 to override).",
            stacklevel=2,
        )
        return False

    if _ext.available():
        mod = _ext.ext()
        _sync_cpp_config(cfg)
        mod.set_enabled(True)
    install_sdpa_hook()
    _ENABLED = True
    return True


def disable() -> None:
    """Disable volta-bf16 globally with zero overhead passthrough."""
    global _ENABLED
    if _ext.is_loaded():
        _ext.ext().set_enabled(False)
    uninstall_sdpa_hook()
    _ENABLED = False


def is_enabled() -> bool:
    return _ENABLED


@contextlib.contextmanager
def enabled(**kwargs) -> Iterator[None]:
    """Scoped context manager that enables volta-bf16 and restores prior state on exit."""
    prev = is_enabled()
    prev_cfg = Config(**get_config().__dict__)
    try:
        enable(**kwargs)
        yield
    finally:
        set_config(prev_cfg)
        if prev:
            _sync_cpp_config(prev_cfg)
            if _ext.is_loaded():
                _ext.ext().set_enabled(True)
            install_sdpa_hook()
        else:
            disable()


# Ergonomic alias
patch = enabled


def stats() -> dict[str, int]:
    """Return combined C++ GEMM/cache counters and SDPA counters."""
    out: dict[str, int] = {}
    if _ext.is_loaded():
        out.update(_ext.ext().get_stats())
    out.update(get_sdpa_stats())
    return out


def reset_stats() -> None:
    if _ext.is_loaded():
        _ext.ext().reset_stats()
    reset_sdpa_stats()


def clear_cache() -> None:
    if _ext.is_loaded():
        _ext.ext().clear_cache()


def cache_info(device: int | None = None) -> dict[str, int]:
    if not _ext.is_loaded():
        return {"entries": 0, "used_bytes": 0, "budget_bytes": 0, "ephemeral_bytes": 0}
    dev = torch.cuda.current_device() if device is None else int(device)
    return dict(_ext.ext().cache_info(dev))


__all__ = [
    "Config",
    "CoverageAuditor",
    "__version__",
    "audit",
    "audit_groups_ro",
    "cache_info",
    "clear_cache",
    "compute_chunk_plan",
    "convert_groups_inplace",
    "disable",
    "enable",
    "enabled",
    "epilogue_act_mul_pack_f32",
    "epilogue_ldexp",
    "epilogue_ldexp_f32",
    "fused_act_mul_pack",
    "fused_add_rmsnorm_pack",
    "fused_rmsnorm_pack",
    "get_config",
    "install_pth",
    "is_enabled",
    "is_sdpa_hook_installed",
    "is_supported_gpu",
    "maybe_enable",
    "pack_rows_audit",
    "pack_rows_inplace_audit",
    "pack_tensor_audit",
    "pack_tensor_inplace_audit",
    "patch",
    "quantize_cols",
    "quantize_rows",
    "quantize_rows_folded",
    "quantize_rows_inplace",
    "reload_config",
    "reset_sdpa_downgrades",
    "reset_stats",
    "sdpa",
    "set_config",
    "stats",
    "uninstall_pth",
    "unpack_fp16_embedding",
]
