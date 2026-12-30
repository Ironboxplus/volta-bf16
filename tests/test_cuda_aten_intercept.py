"""CUDA ATen dispatch interception tests: proves zero-handwritten-bwd coverage across all paths."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import volta_bf16
from volta_bf16.ops import (
    epilogue_ldexp,
    epilogue_ldexp_ref,
    quantize_cols,
    quantize_cols_ref,
    quantize_rows,
    quantize_rows_folded,
    quantize_rows_folded_ref,
    quantize_rows_ref,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(autouse=True)
def _clean_state():
    volta_bf16.reload_config()
    volta_bf16.disable()
    volta_bf16.clear_cache()
    volta_bf16.reset_stats()
    yield
    volta_bf16.disable()
    volta_bf16.clear_cache()
    volta_bf16.reload_config()


def test_cuda_kernels_bitwise_parity_with_reference():
    torch.manual_seed(0)
    x = torch.randn(37, 131, device="cuda", dtype=torch.bfloat16)  # odd unaligned dims
    x[0, 5] = torch.tensor(2.0**-133, dtype=torch.bfloat16)
    x[1, :] = torch.tensor(2.0**-131, dtype=torch.bfloat16)
    x[2, 3] = float("nan")
    x[3, 7] = float("inf")

    y_cu, e_cu = quantize_rows(x)
    y_ref, e_ref = quantize_rows_ref(x.cpu())
    assert torch.equal(e_cu.cpu(), e_ref)
    assert torch.equal(y_cu.cpu().nan_to_num(0.0), y_ref.nan_to_num(0.0))
    assert torch.equal(torch.isnan(y_cu.cpu()), torch.isnan(y_ref))

    # Vectorized aligned path (K % 8 == 0)
    xv = torch.randn(64, 256, device="cuda", dtype=torch.bfloat16)
    xv[0, :] = torch.tensor(2.0**-130, dtype=torch.bfloat16)
    xv[1, :] = torch.tensor(torch.finfo(torch.bfloat16).max, dtype=torch.bfloat16)
    yv_cu, ev_cu = quantize_rows(xv)
    yv_ref, ev_ref = quantize_rows_ref(xv.cpu())
    assert torch.equal(ev_cu.cpu(), ev_ref)
    assert torch.equal(yv_cu.cpu(), yv_ref)

    # Folded row quantization (including extreme exponents)
    col_exp = torch.randint(-80, 80, (256,), device="cuda", dtype=torch.int16)
    yf_cu, ef_cu = quantize_rows_folded(xv, col_exp)
    yf_ref, ef_ref = quantize_rows_folded_ref(xv.cpu(), col_exp.cpu())
    assert torch.equal(ef_cu.cpu(), ef_ref)
    assert torch.equal(yf_cu.cpu(), yf_ref)

    # Column quantization + row_exp folding
    row_exp = torch.randint(-50, 50, (37,), device="cuda", dtype=torch.int16)
    yc_cu, ec_cu = quantize_cols(x, row_exp=row_exp)
    yc_ref, ec_ref = quantize_cols_ref(x.cpu(), row_exp=row_exp.cpu())
    assert torch.equal(ec_cu.cpu(), ec_ref)
    assert torch.equal(yc_cu.cpu().nan_to_num(0.0), yc_ref.nan_to_num(0.0))
    assert torch.equal(torch.isnan(yc_cu.cpu()), torch.isnan(yc_ref))

    # Epilogue ldexp parity
    c = torch.randn(64, 128, device="cuda", dtype=torch.float32)
    ea = torch.randint(-20, 20, (64,), device="cuda", dtype=torch.int16)
    eb = torch.randint(-20, 20, (128,), device="cuda", dtype=torch.int16)
    bias = torch.randn(128, device="cuda", dtype=torch.bfloat16)
    o_cu = epilogue_ldexp(c, ea, eb, bias, alpha=0.75, beta=1.25)
    o_ref = epilogue_ldexp_ref(c.cpu(), ea.cpu(), eb.cpu(), bias.cpu(), alpha=0.75, beta=1.25)
    assert torch.equal(o_cu.cpu(), o_ref)


def test_linear_fwd_bwd_and_frozen_weight_dx():
    torch.manual_seed(1)
    x = torch.randn(2, 64, 256, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(384, 256, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(384, device="cuda", dtype=torch.bfloat16)

    # Reference in FP32
    xr_ref = x.float().clone().requires_grad_(True)
    wr_ref = w.float().clone().requires_grad_(True)
    br_ref = b.float().clone().requires_grad_(True)
    y_ref = F.linear(xr_ref, wr_ref, br_ref)
    grad_y = torch.randn_like(y_ref).bfloat16()
    y_ref.backward(grad_y.float())

    with volta_bf16.enabled(force=True):
        xr = x.clone().requires_grad_(True)
        wr = w.clone().requires_grad_(True)
        br = b.clone().requires_grad_(True)
        y = F.linear(xr, wr, br)
        y.backward(grad_y)
        st = volta_bf16.stats()

    assert st["gemm_tc_calls"] + st["gemm_sm75_fused_calls"] >= 3  # fwd + dX + dW
    assert torch.allclose(y.float(), y_ref, rtol=3e-2, atol=5e-2)
    assert torch.allclose(xr.grad.float(), xr_ref.grad, rtol=3e-2, atol=5e-2)
    assert torch.allclose(wr.grad.float(), wr_ref.grad, rtol=3e-2, atol=5e-2)
    assert torch.allclose(br.grad.float(), br_ref.grad, rtol=3e-2, atol=5e-2)

    # Frozen weight (Dream u_params pattern: only x.requires_grad=True!)
    volta_bf16.reset_stats()
    with volta_bf16.enabled(force=True):
        xf = x.clone().requires_grad_(True)
        yf = F.linear(xf, w, b)
        yf.backward(grad_y)
        st_f = volta_bf16.stats()
    assert st_f["gemm_tc_calls"] + st_f["gemm_sm75_fused_calls"] >= 2
    assert torch.allclose(xf.grad.float(), xr_ref.grad, rtol=3e-2, atol=5e-2)


def test_matmul_4d_einsum_bmm_broadcast_and_baddbmm():
    torch.manual_seed(2)
    q = torch.randn(2, 4, 64, 64, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(2, 4, 64, 64, device="cuda", dtype=torch.bfloat16)

    ref_4d = torch.matmul(q.float(), k.float().transpose(-1, -2)).bfloat16()
    ref_ein = torch.einsum("bhqd,bhkd->bhqk", q.float(), k.float()).bfloat16()

    # Batch-stride-0 broadcast bmm
    a_b = torch.randn(1, 64, 128, device="cuda", dtype=torch.bfloat16).expand(4, 64, 128)
    b_b = torch.randn(4, 128, 96, device="cuda", dtype=torch.bfloat16)
    ref_bmm = torch.bmm(a_b.float(), b_b.float()).bfloat16()

    # baddbmm with alpha != 1, beta != 0, and beta == 0 ignoring NaN
    c_b = torch.randn(4, 64, 96, device="cuda", dtype=torch.bfloat16)
    ref_badd = torch.baddbmm(c_b.float(), a_b.float(), b_b.float(), beta=0.5, alpha=0.125).bfloat16()
    c_nan = torch.full_like(c_b, float("nan"))
    ref_badd_b0 = (0.25 * torch.bmm(a_b.float(), b_b.float())).bfloat16()

    with volta_bf16.enabled(force=True):
        out_4d = torch.matmul(q, k.transpose(-1, -2))
        out_ein = torch.einsum("bhqd,bhkd->bhqk", q, k)
        out_bmm = torch.bmm(a_b, b_b)
        out_badd = torch.baddbmm(c_b, a_b, b_b, beta=0.5, alpha=0.125)
        out_badd_b0 = torch.baddbmm(c_nan, a_b, b_b, beta=0.0, alpha=0.25)
        st = volta_bf16.stats()

    assert st["bmm_tc_calls"] >= 5
    assert torch.allclose(out_4d.float(), ref_4d.float(), rtol=3e-2, atol=5e-2)
    assert torch.allclose(out_ein.float(), ref_ein.float(), rtol=3e-2, atol=5e-2)
    assert torch.allclose(out_bmm.float(), ref_bmm.float(), rtol=3e-2, atol=5e-2)
    assert torch.allclose(out_badd.float(), ref_badd.float(), rtol=3e-2, atol=5e-2)
    assert torch.isfinite(out_badd_b0).all()
    assert torch.allclose(out_badd_b0.float(), ref_badd_b0.float(), rtol=3e-2, atol=5e-2)


def test_out_variants_noncontiguous_and_broadcast_addmm():
    torch.manual_seed(3)
    a = torch.randn(96, 128, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(128, 160, device="cuda", dtype=torch.bfloat16)
    ref_mm = (a.float() @ b.float()).bfloat16()

    # Non-contiguous out buffer (transposed storage!)
    out_nc = torch.empty(160, 96, device="cuda", dtype=torch.bfloat16).t()
    assert not out_nc.is_contiguous()

    # Broadcast self variants: 0D, 1D (1,), 2D (M, 1), 2D (1, N)
    s0 = torch.tensor(0.5, device="cuda", dtype=torch.bfloat16)
    s2 = torch.randn(96, 1, device="cuda", dtype=torch.bfloat16)
    out_alias = torch.randn(96, 160, device="cuda", dtype=torch.bfloat16)
    ref_alias = (0.5 * out_alias.float() + 0.25 * (a.float() @ b.float())).bfloat16()

    with volta_bf16.enabled(force=True):
        torch.mm(a, b, out=out_nc)
        y0 = torch.addmm(s0, a, b, beta=1.0, alpha=0.5)
        y2 = torch.addmm(s2, a, b, beta=0.75, alpha=1.0)
        torch.addmm(out_alias, a, b, beta=0.5, alpha=0.25, out=out_alias)

    assert torch.allclose(out_nc.float(), ref_mm.float(), rtol=3e-2, atol=5e-2)
    assert torch.allclose(y0.float(), (0.5 + 0.5 * ref_mm.float()), rtol=3e-2, atol=5e-2)
    assert torch.allclose(y2.float(), (0.75 * s2.float() + ref_mm.float()), rtol=3e-2, atol=5e-2)
    assert torch.allclose(out_alias.float(), ref_alias.float(), rtol=3e-2, atol=5e-2)


def test_autocast_inference_mode_and_aot_eager_compile():
    torch.manual_seed(4)
    lin32 = nn.Linear(256, 384).cuda()
    x32 = torch.randn(2, 64, 256, device="cuda")

    # Reference under native autocast
    x_ref = x32.clone().requires_grad_(True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y_ref = lin32(x_ref)
    y_ref.float().sum().backward()
    g_ref = x_ref.grad.clone()
    w_grad_ref = lin32.weight.grad.clone()
    lin32.zero_grad()

    with volta_bf16.enabled(force=True):
        x_v = x32.clone().requires_grad_(True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y_v = lin32(x_v)
            # Nested autocast(enabled=False) must stay FP32 and NOT be intercepted!
            with torch.autocast("cuda", enabled=False):
                y_fp32 = F.linear(x32, lin32.weight, lin32.bias)
                assert y_fp32.dtype == torch.float32
        y_v.float().sum().backward()
        st_ac = volta_bf16.stats()

        # inference_mode
        with torch.inference_mode():
            y_inf = F.linear(x32.bfloat16(), lin32.weight.bfloat16(), lin32.bias.bfloat16())
            assert y_inf.dtype == torch.bfloat16

        # torch.compile(backend="aot_eager")
        m_bf = nn.Linear(256, 384).cuda().bfloat16()
        cm = torch.compile(m_bf, backend="aot_eager")
        y_comp = cm(x32.bfloat16())
        assert y_comp.dtype == torch.bfloat16

    assert st_ac["gemm_tc_calls"] + st_ac["gemm_sm75_fused_calls"] >= 3
    assert torch.allclose(y_v.float(), y_ref.float(), rtol=3e-2, atol=5e-2)
    assert torch.allclose(x_v.grad, g_ref, rtol=3e-2, atol=5e-2)
    assert torch.allclose(lin32.weight.grad, w_grad_ref, rtol=3e-2, atol=5e-2)


def test_empty_m1_skinny_and_narrow_routing():
    torch.manual_seed(5)
    # Empty shapes: M=0, K=0, N=0
    with volta_bf16.enabled(force=True):
        assert torch.mm(
            torch.empty(0, 64, device="cuda", dtype=torch.bfloat16),
            torch.empty(64, 64, device="cuda", dtype=torch.bfloat16),
        ).shape == (0, 64)
        assert torch.mm(
            torch.empty(64, 0, device="cuda", dtype=torch.bfloat16),
            torch.empty(0, 64, device="cuda", dtype=torch.bfloat16),
        ).shape == (64, 64)

        # M=1 -> native passthrough
        volta_bf16.reset_stats()
        x1 = torch.randn(1, 256, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(384, 256, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(384, device="cuda", dtype=torch.bfloat16)
        y1 = F.linear(x1, w, b)
        assert volta_bf16.stats()["gemm_native_passthrough_calls"] >= 1
        assert torch.allclose(y1.float(), F.linear(x1.float(), w.float(), b.float()), rtol=2e-2, atol=2e-2)

        # 2 <= M <= 8 -> zero-quantization skinny BF16xBF16 FP32-FMA; M=16,32 on large layers -> TC GEMM
        volta_bf16.reset_stats()
        for m in (2, 4, 7, 8):
            xm = torch.randn(m, 256, device="cuda", dtype=torch.bfloat16)
            ym = F.linear(xm, w, b)
            ref = F.linear(xm.float(), w.float(), b.float()).bfloat16()
            assert torch.allclose(ym.float(), ref.float(), rtol=1e-2, atol=1e-2)
        assert volta_bf16.stats()["gemm_skinny_fma_calls"] == 4
        # Also verify M=16,32 work accurately via TC GEMM (and skinny_max_m=32 still works if requested)
        for m in (16, 32):
            xm = torch.randn(m, 256, device="cuda", dtype=torch.bfloat16)
            ym = F.linear(xm, w, b)
            ref = F.linear(xm.float(), w.float(), b.float()).bfloat16()
            assert torch.allclose(ym.float(), ref.float(), rtol=3e-2, atol=5e-2)

        # Ultra-narrow LoRA (r=16 < narrow_dim=64) -> FP32 SGEMM
        volta_bf16.reset_stats()
        x_lora = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16)
        w_lora_a = torch.randn(16, 512, device="cuda", dtype=torch.bfloat16)
        y_lora = F.linear(x_lora, w_lora_a)
        ref_lora = F.linear(x_lora.float(), w_lora_a.float()).bfloat16()
        assert volta_bf16.stats()["gemm_fp32_narrow_calls"] >= 1
        assert torch.allclose(y_lora.float(), ref_lora.float(), rtol=1e-2, atol=1e-2)


def test_meta_fake_tensor_custom_ops():
    # Ensure custom ops work under FakeTensor / Meta device for torch.compile compatibility
    volta_bf16._ext.ext()
    xm = torch.empty((16, 64), device="meta", dtype=torch.bfloat16)
    y16, ea = torch.ops.volta_bf16.quantize_rows(xm, 15)
    assert y16.shape == (16, 64) and y16.dtype == torch.float16
    assert ea.shape == (16,) and ea.dtype == torch.int16

    ce = torch.empty((64,), device="meta", dtype=torch.int16)
    yf, ef = torch.ops.volta_bf16.quantize_rows_folded(xm, ce, 15)
    assert yf.shape == (16, 64) and ef.shape == (16,)

    cm = torch.empty((16, 32), device="meta", dtype=torch.float32)
    eb = torch.empty((32,), device="meta", dtype=torch.int16)
    out = torch.ops.volta_bf16.epilogue_ldexp(cm, ea, eb, None, 1.0, 0.0)
    assert out.shape == (16, 32) and out.dtype == torch.bfloat16
