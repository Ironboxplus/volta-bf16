"""Pure CPU unit tests for volta-bf16 Plan v2 math, chunking, config, and gencode logic."""

from __future__ import annotations

import math

import pytest
import torch

from volta_bf16._ext import gencode_flags
from volta_bf16.config import Config, reload_config
from volta_bf16.ops import (
    compute_chunk_plan,
    epilogue_ldexp_ref,
    quantize_cols_ref,
    quantize_rows_folded_ref,
    quantize_rows_ref,
    scaled_matmul_ref,
)


def test_quantize_rows_exact_roundtrip_normal():
    torch.manual_seed(0)
    x = torch.randn(32, 128, dtype=torch.bfloat16)
    y16, ea = quantize_rows_ref(x, target_exp=15)
    assert y16.dtype == torch.float16
    assert ea.dtype == torch.int16
    recon = torch.ldexp(y16.double(), ea.to(torch.int32)[:, None]).float().to(torch.bfloat16)
    assert torch.equal(recon, x)


def test_quantize_rows_subnormals_and_extreme_normals():
    # BF16 smallest subnormal = 2^-133, normal min = 2^-126, max finite = 3.38953139e38 (~2^128)
    bf16_max = torch.tensor(torch.finfo(torch.bfloat16).max, dtype=torch.bfloat16)
    bf16_sub_min = torch.tensor(2.0**-133, dtype=torch.bfloat16)
    bf16_sub_mid = torch.tensor(2.0**-129, dtype=torch.bfloat16)
    bf16_large = torch.tensor(2.0**126, dtype=torch.bfloat16)

    x = torch.stack(
        [
            bf16_sub_min.repeat(16),
            bf16_sub_mid.repeat(16),
            bf16_large.repeat(16),
            bf16_max.repeat(16),
            torch.zeros(16, dtype=torch.bfloat16),
        ],
        dim=0,
    )
    y16, ea = quantize_rows_ref(x, target_exp=15)
    # No clamping, no overflow to Inf, no flush to 0 for subnormals!
    assert torch.isfinite(y16).all()
    assert (y16[0] == 16384.0).all()  # 2^-133 * 2^147 = 2^14
    assert int(ea[0]) == -147
    assert (y16[3] == 32640.0).all()  # max bf16 * 2^-113 = 32640 < 65504
    assert int(ea[3]) == 113
    assert int(ea[4]) == 0

    recon = torch.ldexp(y16.double(), ea.to(torch.int32)[:, None]).float().to(torch.bfloat16)
    assert torch.equal(recon, x)


def test_subnormal_times_huge_exact_recovery():
    # 2^-133 * (2^127) = 2^-6 = 0.015625 per element; sum over K=16 = 0.25!
    # Old float-scale clamping flushed subnormal rows to 0; int16 + ldexp recovers exact 0.25.
    a = torch.full((4, 16), 2.0**-133, dtype=torch.bfloat16)
    b = torch.full((16, 4), 2.0**127, dtype=torch.bfloat16)
    out = scaled_matmul_ref(a, b)
    expected = torch.full((4, 4), 0.25, dtype=torch.bfloat16)
    assert torch.equal(out, expected)


def test_finite_only_amax_preserves_nan_and_inf():
    x = torch.tensor(
        [
            [1.0, 2.0, float("inf"), 4.0],
            [1.0, float("nan"), -3.0, 0.5],
            [float("inf"), float("-inf"), float("nan"), float("inf")],
        ],
        dtype=torch.bfloat16,
    )
    y16, ea = quantize_rows_ref(x, target_exp=15)
    # Row 0: finite max is 4.0 -> finite elems scaled cleanly, inf stays inf
    assert torch.isinf(y16[0, 2]) and y16[0, 2] > 0
    assert torch.isfinite(y16[0, 0]) and torch.isfinite(y16[0, 1]) and torch.isfinite(y16[0, 3])
    # Row 1: finite max is 3.0 -> NaN stays NaN, finite elems exact
    assert torch.isnan(y16[1, 1])
    assert torch.isfinite(y16[1, 0]) and torch.isfinite(y16[1, 2]) and torch.isfinite(y16[1, 3])
    # Row 2: all non-finite -> ea == 0, non-finites preserved
    assert int(ea[2]) == 0
    assert torch.isinf(y16[2, 0]) and torch.isinf(y16[2, 1]) and torch.isnan(y16[2, 2])


def test_contraction_axis_folding_extreme_exponents_no_fp32_overflow():
    # dY ~ 2^100 and ew = +100 -> naive float product 2^200 overflows FP32 to Inf!
    # Integer max_exp folding computes net shift without ever overflowing FP32.
    dy = torch.full((4, 16), 2.0**100, dtype=torch.bfloat16)
    ew = torch.full((16,), 100, dtype=torch.int16)
    y16, edy = quantize_rows_folded_ref(dy, ew, target_exp=15)
    assert torch.isfinite(y16).all()
    assert (y16 == 16384.0).all()
    assert (edy == 186).all()  # 101 + 100 - 15 = 186

    # Also test extreme negative folding: dY ~ 2^-120, ew = -100 -> true scale 2^-220 (no FP32 underflow!)
    dy_small = torch.full((4, 16), 2.0**-120, dtype=torch.bfloat16)
    ew_small = torch.full((16,), -100, dtype=torch.int16)
    y16_s, edy_s = quantize_rows_folded_ref(dy_small, ew_small, target_exp=15)
    assert torch.isfinite(y16_s).all()
    assert (y16_s == 16384.0).all()
    assert (edy_s == -234).all()  # -119 - 100 - 15 = -234

    # Verify folded GEMM matches direct matmul on normal random inputs
    torch.manual_seed(42)
    dy_r = torch.randn(8, 64, dtype=torch.bfloat16)
    w_r = torch.randn(64, 32, dtype=torch.bfloat16)
    w16, ew_r = quantize_rows_ref(w_r, target_exp=15)
    dy16, edy_r = quantize_rows_folded_ref(dy_r, ew_r, target_exp=15)
    dx_folded = epilogue_ldexp_ref(dy16.float() @ w16.float(), edy_r, eb=None)
    dx_ref = (dy_r.float() @ w_r.float()).bfloat16()
    assert torch.allclose(dx_folded.float(), dx_ref.float(), rtol=2e-2, atol=2e-2)


def test_quantize_cols_with_row_exp_folding():
    torch.manual_seed(7)
    x = torch.randn(32, 48, dtype=torch.bfloat16)
    row_exp = torch.randint(-6, 7, (32,), dtype=torch.int16)
    y16, ec = quantize_cols_ref(x, target_exp=15, row_exp=row_exp)
    assert y16.shape == x.shape and y16.dtype == torch.float16
    assert ec.shape == (48,) and ec.dtype == torch.int16
    recon = torch.ldexp(y16.double(), ec.to(torch.int32)[None, :] - row_exp.to(torch.int32)[:, None]).float().bfloat16()
    assert torch.equal(recon, x)


def test_epilogue_alpha_beta_zero_ignores_nan_bias():
    c = torch.ones((4, 8), dtype=torch.float32) * 3.0
    ea = torch.zeros((4,), dtype=torch.int16)
    eb = torch.zeros((8,), dtype=torch.int16)
    nan_bias = torch.full((8,), float("nan"), dtype=torch.bfloat16)
    out = epilogue_ldexp_ref(c, ea, eb, bias=nan_bias, alpha=0.5, beta=0.0)
    assert torch.isfinite(out).all()
    assert torch.allclose(out.float(), torch.full((4, 8), 1.5))


def test_chunk_plan_caps_lm_head_scratch():
    # lm_head M=4096, N=152064 -> unchunked FP32 is 2.49 GB; 128 MB chunk plan must cap <= 128 MB!
    mc, nc = compute_chunk_plan(4096, 152064, chunk_mb=128)
    assert mc == 4096
    assert nc % 128 == 0
    assert mc * nc * 4 <= 128 * 1024 * 1024
    assert math.ceil(152064 / nc) > 1

    # Giant M=1_000_000, N=2048 must also cap <= 128 MB
    mc2, nc2 = compute_chunk_plan(1_000_000, 2048, chunk_mb=128)
    assert mc2 * nc2 * 4 <= 128 * 1024 * 1024


def test_config_from_env(monkeypatch):
    try:
        monkeypatch.setenv("VOLTA_BF16", "1")
        monkeypatch.setenv("VOLTA_BF16_CACHE_MB", "auto")
        monkeypatch.setenv("VOLTA_BF16_CHUNK_MB", "64")
        monkeypatch.setenv("VOLTA_BF16_MIN_M", "4")
        monkeypatch.setenv("VOLTA_BF16_SKINNY_MAX_M", "16")
        monkeypatch.setenv("VOLTA_BF16_NARROW_DIM", "32")
        monkeypatch.setenv("VOLTA_BF16_GEMM", "cublas")
        monkeypatch.setenv("VOLTA_BF16_ATTN_CHECK", "0")
        cfg = reload_config()
        assert cfg.auto_enable is True
        assert cfg.cache_mb == -1
        assert cfg.chunk_mb == 64
        assert cfg.min_m == 4
        assert cfg.skinny_max_m == 16
        assert cfg.narrow_dim == 32
        assert cfg.gemm == "cublas"
        assert cfg.gemm_mode_code == 1
        assert cfg.attn_check is False

        monkeypatch.setenv("VOLTA_BF16_CACHE_MB", "512")
        assert Config.from_env().cache_mb == 512

        monkeypatch.setenv("VOLTA_BF16_GEMM", "invalid_mode")
        with pytest.raises(ValueError):
            Config.from_env()
    finally:
        monkeypatch.undo()
        reload_config()


def test_gencode_flags_cuda12_vs_cuda13():
    f12 = " ".join(gencode_flags(12))
    assert "sm_70" in f12 and "sm_75" in f12
    f13 = " ".join(gencode_flags(13))
    assert "sm_70" not in f13 and "sm_75" in f13
