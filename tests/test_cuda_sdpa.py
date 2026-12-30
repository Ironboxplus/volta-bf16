"""CUDA SDPA tests: masks, Dream padding rows, GQA, sticky FP32 downgrade, V outliers, & bwd retry."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

import volta_bf16

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(autouse=True)
def _clean_state():
    volta_bf16.disable()
    volta_bf16.reset_stats()
    volta_bf16.reset_sdpa_downgrades()
    yield
    volta_bf16.disable()
    volta_bf16.reset_sdpa_downgrades()


def _ref_sdpa_fp32(q, k, v, attn_mask=None, is_causal=False, scale=None, enable_gqa=False):
    qf, kf, vf = q.float(), k.float(), v.float()
    if enable_gqa and qf.shape[1] != kf.shape[1]:
        g = qf.shape[1] // kf.shape[1]
        kf = kf.repeat_interleave(g, dim=1)
        vf = vf.repeat_interleave(g, dim=1)
    mf = None if attn_mask is None else (attn_mask if attn_mask.dtype == torch.bool else attn_mask.float())
    with sdpa_kernel(SDPBackend.MATH):
        return F.scaled_dot_product_attention(qf, kf, vf, attn_mask=mf, is_causal=is_causal, scale=scale)


@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("Sq,Sk,D", [(64, 64, 64), (50, 73, 128)])
def test_sdpa_fwd_bwd_causal_and_bidirectional(is_causal, Sq, Sk, D):
    if is_causal and Sq != Sk:
        pytest.skip("causal rectangular check covered separately")
    torch.manual_seed(0)
    B, H = 2, 8
    q = torch.randn(B, H, Sq, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(B, H, Sk, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(B, H, Sk, D, device="cuda", dtype=torch.bfloat16)
    dout = torch.randn(B, H, Sq, D, device="cuda", dtype=torch.bfloat16)

    qr, kr, vr = q.float().requires_grad_(True), k.float().requires_grad_(True), v.float().requires_grad_(True)
    ref = _ref_sdpa_fp32(qr, kr, vr, is_causal=is_causal)
    ref.backward(dout.float())

    with volta_bf16.enabled(force=True):
        qv, kv, vv = q.clone().requires_grad_(True), k.clone().requires_grad_(True), v.clone().requires_grad_(True)
        out = F.scaled_dot_product_attention(qv, kv, vv, is_causal=is_causal)
        out.backward(dout)
        st = volta_bf16.stats()

    assert st["sdpa_fp16_fwd"] >= 1
    assert st["sdpa_fp16_bwd"] >= 1
    assert torch.allclose(out.float(), ref, rtol=2e-2, atol=2e-2)
    assert torch.allclose(qv.grad.float(), qr.grad, rtol=3e-2, atol=3e-2)
    assert torch.allclose(kv.grad.float(), kr.grad, rtol=3e-2, atol=3e-2)
    assert torch.allclose(vv.grad.float(), vr.grad, rtol=3e-2, atol=3e-2)


def test_sdpa_gqa_kwargs_autocast_and_forced_math_respect():
    torch.manual_seed(1)
    B, Hq, Hkv, S, D = 2, 8, 2, 64, 64
    q = torch.randn(B, Hq, S, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(B, Hkv, S, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(B, Hkv, S, D, device="cuda", dtype=torch.bfloat16)
    dout = torch.randn_like(q)

    qr, kr, vr = q.float().requires_grad_(True), k.float().requires_grad_(True), v.float().requires_grad_(True)
    ref = _ref_sdpa_fp32(qr, kr, vr, is_causal=True, enable_gqa=True)
    ref.backward(dout.float())

    with volta_bf16.enabled(force=True):
        # Keyword arguments + GQA fwd+bwd
        qv, kv, vv = q.clone().requires_grad_(True), k.clone().requires_grad_(True), v.clone().requires_grad_(True)
        out = F.scaled_dot_product_attention(query=qv, key=kv, value=vv, is_causal=True, enable_gqa=True)
        out.backward(dout)
        assert torch.allclose(out.float(), ref, rtol=2e-2, atol=2e-2)
        assert torch.allclose(kv.grad.float(), kr.grad, rtol=3e-2, atol=3e-2)
        assert torch.allclose(vv.grad.float(), vr.grad, rtol=3e-2, atol=3e-2)

        # Autocast(bf16) on FP32 Q/K/V
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out_ac = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=True, enable_gqa=True)
        assert out_ac.dtype == torch.bfloat16
        assert torch.allclose(out_ac.float(), ref, rtol=2e-2, atol=2e-2)

        # Explicit sdpa_kernel(MATH) must NOT be hijacked by volta_bf16!
        volta_bf16.reset_stats()
        with sdpa_kernel(SDPBackend.MATH):
            _ = F.scaled_dot_product_attention(q, k.repeat_interleave(4, dim=1), v.repeat_interleave(4, dim=1))
        assert volta_bf16.stats()["sdpa_fp16_fwd"] == 0


@pytest.mark.parametrize("mask_kind", ["bool", "neg_inf", "finfo_bf16_min"])
def test_dream_fully_masked_padding_rows(mask_kind):
    torch.manual_seed(2)
    B, H, S, D = 2, 4, 64, 64
    q = torch.randn(B, H, S, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(B, H, S, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(B, H, S, D, device="cuda", dtype=torch.bfloat16)

    valid = torch.ones(B, S, dtype=torch.bool, device="cuda")
    valid[:, -16:] = False  # Dream-style padded query/key positions
    m_bool = valid[:, None, None, :] & valid[:, None, :, None]  # (B, 1, S, S), padded rows fully masked!
    if mask_kind == "bool":
        mask = m_bool
    elif mask_kind == "neg_inf":
        mask = torch.zeros(m_bool.shape, device="cuda", dtype=torch.bfloat16).masked_fill(~m_bool, float("-inf"))
    else:
        mask = torch.zeros(m_bool.shape, device="cuda", dtype=torch.bfloat16).masked_fill(
            ~m_bool, torch.finfo(torch.bfloat16).min
        )

    ref_valid = _ref_sdpa_fp32(q[:, :, :-16], k[:, :, :-16], v[:, :, :-16])
    with volta_bf16.enabled(force=True):
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

    valid_rows = out[:, :, :-16]
    pad_rows = out[:, :, -16:]
    assert not torch.isnan(valid_rows).any()
    assert not torch.isnan(pad_rows).any()
    assert torch.allclose(valid_rows.float(), ref_valid, rtol=2e-2, atol=2e-2)


def test_sdpa_learnable_additive_mask_and_zero_q_huge_k():
    torch.manual_seed(3)
    B, H, S, D = 2, 4, 48, 64
    q = torch.randn(B, H, S, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(B, H, S, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(B, H, S, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    bias = (torch.randn(1, H, S, S, device="cuda", dtype=torch.bfloat16) * 0.2).requires_grad_(True)

    qr, kr, vr, br = q.detach().float().requires_grad_(True), k.detach().float().requires_grad_(True), v.detach().float().requires_grad_(True), bias.detach().float().requires_grad_(True)
    ref = _ref_sdpa_fp32(qr, kr, vr, attn_mask=br)
    dout = torch.randn_like(q)
    ref.backward(dout.float())

    with volta_bf16.enabled(force=True):
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        out.backward(dout)
    assert torch.allclose(out.float(), ref, rtol=2e-2, atol=2e-2)
    assert bias.grad is not None
    assert torch.allclose(bias.grad.float(), br.grad, rtol=5e-2, atol=5e-2)

    # Zero-Q paired with huge-K (1e20): must NOT produce 0 * Inf = NaN!
    q0 = torch.zeros(1, 4, 32, 64, device="cuda", dtype=torch.bfloat16)
    kh = torch.randn(1, 4, 32, 64, device="cuda", dtype=torch.bfloat16) * 1e20
    vh = torch.randn(1, 4, 32, 64, device="cuda", dtype=torch.bfloat16)
    with volta_bf16.enabled(force=True):
        out0 = F.scaled_dot_product_attention(q0, kh, vh)
    assert torch.isfinite(out0).all()
    assert torch.allclose(out0.float(), vh.float().mean(dim=2, keepdim=True).expand_as(out0), rtol=2e-2, atol=2e-2)


def test_sdpa_extreme_qk_zero_sync_sticky_downgrade_to_fp32_mem_eff():
    # Q ~ 1e6, K ~ 1e6 -> eq + ek ~ 40 > 30!
    # Step 0 runs zero-sync and flips GPU sticky flag + async DMA;
    # Step 1 (after stream completion) permanently switches call-site to FP32 Memory-Efficient SDPA!
    torch.manual_seed(4)
    B, H, S, D = 1, 4, 64, 64
    q = (torch.randn(B, H, S, D, device="cuda", dtype=torch.float32) * 1e6).bfloat16()
    k = (torch.randn(B, H, S, D, device="cuda", dtype=torch.float32) * 1e6).bfloat16()
    v = torch.randn(B, H, S, D, device="cuda", dtype=torch.bfloat16)

    def _call_site(qq, kk, vv):
        return F.scaled_dot_product_attention(qq, kk, vv)

    with volta_bf16.enabled(force=True):
        # Step 0: initializes sticky flag, runs FP16 path, sets dev_flag=1 asynchronously
        _ = _call_site(q, k, v)
        torch.cuda.synchronize()
        # Step 1: non-blocking event.query() sees host_flag == 1 -> downgrades to FP32 mem-eff!
        with pytest.warns(RuntimeWarning, match="permanently switching"):
            out1 = _call_site(q, k, v)
        st = volta_bf16.stats()

    assert st["sdpa_sticky_downgrades"] >= 1
    assert st["sdpa_fp32_eff_fwd"] >= 1
    assert torch.isfinite(out1).all()
    ref = _ref_sdpa_fp32(q, k, v)
    assert torch.allclose(out1.float(), ref, rtol=2e-2, atol=2e-2)


def test_sdpa_training_v_outliers_and_per_token_grad_range():
    torch.manual_seed(5)
    B, H, S, D = 1, 4, 128, 64
    q = torch.randn(B, H, S, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(B, H, S, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(B, H, S, D, device="cuda", dtype=torch.bfloat16)
    # Inject T5-style 4e5x outlier channel in V!
    v[:, :, :, 0] *= 4e5

    # Per-token gradient dynamic range: half of tokens weighted by 1e-4, half by 1.0
    dout = torch.randn(B, H, S, D, device="cuda", dtype=torch.bfloat16)
    dout[:, :, : S // 2, :] *= 1e-4
    dout[:, :, :, 0] *= 1e-5  # keep outlier channel loss balanced so normal channels matter!

    qr, kr, vr = q.float().requires_grad_(True), k.float().requires_grad_(True), v.float().requires_grad_(True)
    ref = _ref_sdpa_fp32(qr, kr, vr)
    ref.backward(dout.float())

    with volta_bf16.enabled(force=True):
        qv, kv, vv = q.clone().requires_grad_(True), k.clone().requires_grad_(True), v.clone().requires_grad_(True)
        out = F.scaled_dot_product_attention(qv, kv, vv)
        out.backward(dout)

    # Check normal (non-outlier) channels of out and dQ/dK/dV stay accurate despite 4e5x V outlier!
    out_norm_err = (out[:, :, :, 1:].float() - ref[:, :, :, 1:]).abs().max().item()
    assert out_norm_err < 0.05, f"Training V outlier degraded normal channels: max_err={out_norm_err}"
    assert torch.isfinite(qv.grad).all() and torch.isfinite(kv.grad).all() and torch.isfinite(vv.grad).all()
    dq_cos = F.cosine_similarity(qv.grad.float().flatten(), qr.grad.flatten(), dim=0).item()
    assert dq_cos > 0.995, f"dQ cosine dropped under V outlier + per-token grad range: {dq_cos}"


def test_sdpa_backward_overflow_retry_or_fp32_fallback():
    # Long sequence with concentrated uniform attention + large constant dout can trigger dV fp16 overflow
    # if unscaled; verify volta_bf16 retries or gracefully falls back to FP32 mem-eff without crashing!
    torch.manual_seed(6)
    B, H, S, D = 1, 2, 2048, 64
    q = torch.zeros(B, H, S, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.zeros(B, H, S, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(B, H, S, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dout = torch.ones(B, H, S, D, device="cuda", dtype=torch.bfloat16) * 1e10

    with volta_bf16.enabled(force=True):
        out = F.scaled_dot_product_attention(q, k, v)
        out.backward(dout)

    assert torch.isfinite(q.grad).all()
    assert torch.isfinite(k.grad).all()
    assert torch.isfinite(v.grad).all()
    # Expected dV: uniform attention 1/S summed over S rows of dout = 1e10 everywhere
    assert torch.allclose(v.grad.float(), torch.full_like(v.float(), 1e10), rtol=5e-2)
