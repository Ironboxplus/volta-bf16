"""Runtime configuration for volta-bf16 (Plan v2)."""

from __future__ import annotations

import os
from dataclasses import dataclass

# Target exponent for dynamic power-of-two scaling: scaled amax lands in [2^14, 2^15).
TARGET_EXP = 15
# One-sided SDPA Q*K exponent sum limit before FP16 overflow risk (2^30 ~ 1.07e9).
SDPA_QK_EXP_SUM_LIMIT = 30
# Balanced V scaling exponents: inference avoids T5-style subnormals; training balances dO * V & dV headroom.
SDPA_V_EXP_INFER = 13
SDPA_V_EXP_TRAIN = 6


def _env_bool(name: str, default: bool) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() not in ("0", "false", "no", "off", "")


def _env_int(name: str, default: int) -> int:
    val = os.environ.get(name)
    if val is None or not val.strip():
        return default
    return int(val.strip())


def _env_str(name: str, default: str) -> str:
    val = os.environ.get(name)
    if val is None or not val.strip():
        return default
    return val.strip().lower()


def _parse_cache_mb(raw: str | None) -> int:
    """Parse VOLTA_BF16_CACHE_MB: 'auto' -> -1, '0' -> 0, positive int -> MiB budget."""
    if raw is None or not raw.strip():
        return -1
    s = raw.strip().lower()
    if s == "auto":
        return -1
    v = int(s)
    if v < -1:
        raise ValueError(f"VOLTA_BF16_CACHE_MB must be 'auto', 0, or >0, got {raw!r}")
    return v


@dataclass
class Config:
    # Auto-enable on supported sm_7x GPUs via sitecustomize / .pth hook
    auto_enable: bool = False
    # Force activation even on non-sm_7x GPUs (useful for cross-architecture verification)
    force_all_gpus: bool = False
    # Static admission weight cache budget in MiB (-1 = auto, 0 = disabled, >0 = MiB)
    cache_mb: int = -1
    # Maximum FP32 GEMM scratch workspace per chunk in MiB (caps lm_head VRAM peak)
    chunk_mb: int = 128
    # Minimum M to intercept (M < min_m passes through to native at::cuda::<op>)
    min_m: int = 2
    # Upper bound M for zero-quantization BF16xBF16 FP32-FMA skinny GEMM (empirically optimal <= 8 on V100)
    skinny_max_m: int = 8
    # Ultra-narrow dimension threshold (min(M, N, K) < narrow_dim uses FP32 SGEMM, e.g. LoRA)
    narrow_dim: int = 64
    # GEMM implementation: "auto" | "cublas" | "sm75_fused"
    gemm: str = "auto"
    # Check SDPA backward gradients for FP16 overflow and retry / fallback to FP32 mem-eff
    attn_check: bool = True
    # Optional synchronous pre-check on SDPA forward (default False = zero-sync sticky async downgrade)
    attn_sync_guard: bool = False
    # Emit one-time warning when imported on sm_7x without enabling acceleration
    warn_disabled: bool = True

    @property
    def gemm_mode_code(self) -> int:
        if self.gemm == "cublas":
            return 1
        if self.gemm == "sm75_fused":
            return 2
        return 0

    @classmethod
    def from_env(cls) -> Config:
        gemm = _env_str("VOLTA_BF16_GEMM", "auto")
        if gemm not in ("auto", "cublas", "sm75_fused"):
            raise ValueError(f"VOLTA_BF16_GEMM must be auto|cublas|sm75_fused, got {gemm!r}")
        chunk_mb = max(16, _env_int("VOLTA_BF16_CHUNK_MB", 128))
        return cls(
            auto_enable=_env_bool("VOLTA_BF16", False),
            force_all_gpus=_env_bool("VOLTA_BF16_FORCE", False),
            cache_mb=_parse_cache_mb(os.environ.get("VOLTA_BF16_CACHE_MB")),
            chunk_mb=chunk_mb,
            min_m=max(1, _env_int("VOLTA_BF16_MIN_M", 2)),
            skinny_max_m=max(0, _env_int("VOLTA_BF16_SKINNY_MAX_M", 8)),
            narrow_dim=max(0, _env_int("VOLTA_BF16_NARROW_DIM", 64)),
            gemm=gemm,
            attn_check=_env_bool("VOLTA_BF16_ATTN_CHECK", True),
            attn_sync_guard=_env_bool("VOLTA_BF16_ATTN_SYNC_GUARD", False),
            warn_disabled=_env_bool("VOLTA_BF16_WARN_DISABLED", True),
        )


_CONFIG: Config | None = None


def get_config() -> Config:
    global _CONFIG
    if _CONFIG is None:
        _CONFIG = Config.from_env()
    return _CONFIG


def set_config(cfg: Config) -> Config:
    global _CONFIG
    _CONFIG = cfg
    return _CONFIG


def reload_config() -> Config:
    global _CONFIG
    _CONFIG = Config.from_env()
    return _CONFIG
