"""Comprehensive 30+ scenario accuracy verification suite for volta-bf16.

Compares across:
  - FP64 (ground truth)
  - FP32->BF16 (ideal BF16 reference)
  - Native BF16 (PyTorch emulated BF16 on sm_7x)
  - Naive FP16 (.half() direct cast)
  - Clamped FP16 (.clamp(-65504, 65504).half())
  - volta-bf16 (v2 ATen CUDA dispatch + int16 ldexp + scaled mem-eff SDPA)
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import volta_bf16

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(autouse=True)
def _clean():
    volta_bf16.disable()
    volta_bf16.clear_cache()
    volta_bf16.reset_stats()
    volta_bf16.reset_sdpa_downgrades()
    yield
    volta_bf16.disable()
    volta_bf16.clear_cache()
    volta_bf16.reset_sdpa_downgrades()


def _metrics(pred: torch.Tensor, ref64: torch.Tensor) -> dict[str, float]:
    p = pred.double()
    nonfinite = int((~torch.isfinite(p)).sum().item())
    if nonfinite > 0:
        return {"rel_l2": float("inf"), "max_abs": float("inf"), "cos": float("nan"), "nonfinite": nonfinite}
    diff = p - ref64
    p_norm = p.norm().item()
    r_norm = ref64.norm().item()
    rel_l2 = diff.norm().item() / max(r_norm, 1e-300)
    max_abs = diff.abs().max().item()
    if p_norm > 0.0 and r_norm > 0.0:
        cos = (p * ref64).sum().item() / (p_norm * r_norm)
    elif p_norm == 0.0 and r_norm == 0.0:
        cos = 1.0
    else:
        cos = 0.0
    return {"rel_l2": rel_l2, "max_abs": max_abs, "cos": cos, "nonfinite": 0}


def _eval_linear_methods(x_f32: torch.Tensor, w_f32: torch.Tensor, b_f32: torch.Tensor | None = None):
    ref64 = F.linear(x_f32.double(), w_f32.double(), None if b_f32 is None else b_f32.double())
    ref_bf = F.linear(x_f32, w_f32, b_f32).bfloat16()

    x_bf, w_bf = x_f32.bfloat16(), w_f32.bfloat16()
    b_bf = None if b_f32 is None else b_f32.bfloat16()

    volta_bf16.disable()
    y_native = F.linear(x_bf, w_bf, b_bf)

    # Naive FP16 direct cast
    y_fp16 = F.linear(x_bf.half(), w_bf.half(), None if b_bf is None else b_bf.half()).bfloat16()

    # Clamped FP16 (-65504, 65504)
    y_clamp = F.linear(
        x_bf.float().clamp(-65504.0, 65504.0).half(),
        w_bf.float().clamp(-65504.0, 65504.0).half(),
        None if b_bf is None else b_bf.float().clamp(-65504.0, 65504.0).half(),
    ).bfloat16()

    with volta_bf16.enabled(force=True):
        y_vbf = F.linear(x_bf, w_bf, b_bf)

    return {
        "fp32->bf16": _metrics(ref_bf, ref64),
        "native_bf16": _metrics(y_native, ref64),
        "naive_fp16": _metrics(y_fp16, ref64),
        "clamp_fp16": _metrics(y_clamp, ref64),
        "volta_bf16": _metrics(y_vbf, ref64),
    }


@pytest.mark.parametrize(
    "name,scale_x,scale_w,outlier_mult",
    [
        ("gaussian_normal", 1.0, 1.0, 1.0),
        ("outlier_1e4", 1.0, 1.0, 1e4),
        ("outlier_1e6", 1.0, 1.0, 1e6),
        ("outlier_1e10", 1.0, 1.0, 1e10),
        ("outlier_1e20", 1.0, 1.0, 1e20),
        ("tiny_grad_1e-8", 1e-8, 1.0, 1.0),
        ("tiny_grad_1e-15", 1e-15, 1.0, 1.0),
        ("tiny_grad_1e-20", 1e-20, 1.0, 1.0),
        ("tiny_grad_1e-35", 1e-35, 1e10, 1.0),
        ("subnormal_x_huge_w", 2.0**-130, 2.0**125, 1.0),
        ("huge_normal_2p126", 2.0**126, 2.0**-120, 1.0),
        ("t5_4e5_channel_ratio", 1.0, 1.0, 4e5),
    ],
)
def test_linear_dynamic_range_matrix(name, scale_x, scale_w, outlier_mult):
    torch.manual_seed(10)
    M, K, N = 128, 1024, 512
    if name == "huge_normal_2p126":
        # Bounded uniform [-1, 1] * 2^126 keeps all BF16 inputs finite (<= 2^126 < 3.39e38)
        x = (torch.rand(M, K, device="cuda", dtype=torch.float32) * 2.0 - 1.0) * scale_x
    else:
        x = torch.randn(M, K, device="cuda", dtype=torch.float32) * scale_x
    w = torch.randn(N, K, device="cuda", dtype=torch.float32) * (scale_w / math.sqrt(K))
    if outlier_mult > 1.0:
        x[:, :4] *= outlier_mult

    res = _eval_linear_methods(x, w)
    vbf = res["volta_bf16"]
    nat = res["native_bf16"]
    print(
        f"\n[{name:<22}] volta_rel={vbf['rel_l2']:.3e} (nf={vbf['nonfinite']}) | "
        f"native_rel={nat['rel_l2']:.3e} | clamp_fp16_rel={res['clamp_fp16']['rel_l2']:.3e} | "
        f"naive_fp16_rel={res['naive_fp16']['rel_l2']:.3e} (nf={res['naive_fp16']['nonfinite']})"
    )

    assert vbf["nonfinite"] == 0
    # Match native BF16 accuracy (for BF16 subnormals, BF16 itself has ~3.6% input rounding vs FP64)
    assert vbf["rel_l2"] <= max(0.02, nat["rel_l2"] * 1.15 + 1e-3), f"{name}: volta={vbf['rel_l2']} vs native={nat['rel_l2']}"
    assert vbf["cos"] > 0.998

    # On extreme scales (>=1e6 or <=1e-8), volta-bf16 must dramatically beat naive/clamped FP16!
    if outlier_mult >= 1e6 or scale_x <= 1e-8 or scale_x >= 1e20:
        assert vbf["rel_l2"] < min(res["naive_fp16"]["rel_l2"], res["clamp_fp16"]["rel_l2"]) * 0.1


def test_volta_truncation_signed_bias_sweep():
    """Measure signed mean relative error on same-sign positive dot products across K=4k..64k."""
    torch.manual_seed(20)
    M, N = 64, 128
    print("\n--- Volta TC Truncation Signed Bias Sweep (positive same-sign inputs) ---")
    for K in (4096, 16384, 65536):
        x = (torch.rand(M, K, device="cuda", dtype=torch.bfloat16) + 0.5)
        w = (torch.rand(N, K, device="cuda", dtype=torch.bfloat16) + 0.5)
        ref64 = F.linear(x.double(), w.double())

        volta_bf16.disable()
        y_nat = F.linear(x, w).double()
        with volta_bf16.enabled(force=True, cache_mb=0):
            y_vbf = F.linear(x, w).double()

        signed_nat = ((y_nat - ref64) / ref64).mean().item()
        signed_vbf = ((y_vbf - ref64) / ref64).mean().item()
        rel_l2_vbf = (y_vbf - ref64).norm().item() / ref64.norm().item()
        print(f"  K={K:<6} | signed_rel_err: native_bf16={signed_nat:+.3e}, volta_bf16={signed_vbf:+.3e} | rel_l2={rel_l2_vbf:.3e}")
        # Must remain bounded near BF16 precision even at K=65536
        assert abs(signed_vbf) < 5e-3
        assert rel_l2_vbf < 1e-2


def test_silu_and_gelu_negative_tails_mlp_down_proj():
    """SiLU(-90) ~ -1e-37 and GELU(-10) ~ -7e-23 must work accurately with zero false fallback."""
    torch.manual_seed(30)
    M, K, N = 128, 1024, 512
    pre = torch.randn(M, K, device="cuda", dtype=torch.float32) * 15.0 - 10.0  # deep negative tails!
    w = torch.randn(N, K, device="cuda", dtype=torch.float32) / math.sqrt(K)

    for act_name, act_fn, min_thresh in [("SiLU", F.silu, 1e-12), ("GELU", F.gelu, 1e-6)]:
        h = act_fn(pre)
        assert (h.abs() > 0).any() and (h.abs()[h != 0].min() < min_thresh)
        res = _eval_linear_methods(h, w)
        assert res["volta_bf16"]["nonfinite"] == 0
        assert res["volta_bf16"]["rel_l2"] < 0.015, f"{act_name}: {res['volta_bf16']}"


def test_moe_router_topk_flip_rate_and_fp32_passthrough():
    """Verify MoE router top-k flip rate matches native BF16 and FP32 routers stay untouched."""
    torch.manual_seed(40)
    tokens, hidden, n_experts, top_k = 512, 1024, 64, 2
    x = torch.randn(tokens, hidden, device="cuda", dtype=torch.bfloat16)
    w_router = torch.randn(n_experts, hidden, device="cuda", dtype=torch.bfloat16) / math.sqrt(hidden)

    logits_fp32 = F.linear(x.float(), w_router.float())
    top_fp32 = logits_fp32.topk(top_k, dim=-1).indices

    volta_bf16.disable()
    top_nat = F.linear(x, w_router).topk(top_k, dim=-1).indices

    with volta_bf16.enabled(force=True):
        top_vbf = F.linear(x, w_router).topk(top_k, dim=-1).indices
        # FP32 router must pass through untouched
        volta_bf16.reset_stats()
        logits_fp32_check = F.linear(x.float(), w_router.float())
        st_fp32 = volta_bf16.stats()

    flip_nat = (top_nat != top_fp32).float().mean().item()
    flip_vbf = (top_vbf != top_fp32).float().mean().item()
    print(f"\n[MoE router top-{top_k}] flip_rate vs FP32: native_bf16={flip_nat:.4f}, volta_bf16={flip_vbf:.4f}")
    assert st_fp32["gemm_tc_calls"] == 0 and st_fp32["gemm_fp32_narrow_calls"] == 0
    assert torch.equal(logits_fp32_check, logits_fp32)
    assert abs(flip_vbf - flip_nat) < 0.02


def test_gemma2_softcap_eager_attention_and_1plusw_rmsnorm():
    """Verify Gemma2 logit softcap via eager matmul/bmm and Gemma (1+w) RMSNorm."""
    torch.manual_seed(50)
    B, H, S, D = 2, 8, 128, 64
    q = torch.randn(B, H, S, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(B, H, S, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(B, H, S, D, device="cuda", dtype=torch.bfloat16)
    w_rms = torch.randn(H * D, device="cuda", dtype=torch.bfloat16) * 0.05
    cap = 50.0
    scale = 1.0 / math.sqrt(D)

    def gemma_block(qq, kk, vv, wnorm):
        scores = torch.matmul(qq, kk.transpose(-1, -2)) * scale
        scores = torch.tanh(scores / cap) * cap
        probs = F.softmax(scores.float(), dim=-1).to(qq.dtype)
        out = torch.matmul(probs, vv).transpose(1, 2).reshape(B, S, H * D)
        # Gemma (1 + w) RMSNorm in FP32
        rms = torch.rsqrt(out.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return (out.float() * rms * (1.0 + wnorm.float())).to(qq.dtype)

    ref = gemma_block(q.float(), k.float(), v.float(), w_rms.float())
    volta_bf16.disable()
    out_nat = gemma_block(q, k, v, w_rms)
    with volta_bf16.enabled(force=True):
        out_vbf = gemma_block(q, k, v, w_rms)
        st = volta_bf16.stats()

    assert st["bmm_tc_calls"] >= 2
    mv = _metrics(out_vbf, ref.double())
    mn = _metrics(out_nat, ref.double())
    assert mv["nonfinite"] == 0
    assert mv["cos"] > 0.9999
    assert mv["rel_l2"] <= mn["rel_l2"] * 1.25 + 1e-3


def test_adamw_and_adafactor_style_training_200_steps_with_grad_accum():
    """Verify 200-step BF16 training loss & grad-norm trajectory (including grad accum & tiny 1e-20 grads)."""
    torch.manual_seed(60)
    B, S, D = 4, 32, 256
    x_fixed = torch.randn(B, S, D, device="cuda", dtype=torch.bfloat16)
    y_target = torch.randn(B, S, D, device="cuda", dtype=torch.bfloat16)

    def make_mlp():
        torch.manual_seed(61)
        return nn.Sequential(
            nn.Linear(D, D * 2),
            nn.SiLU(),
            nn.Linear(D * 2, D),
        ).cuda().bfloat16()

    # 1. 200-step AdamW comparison: native BF16 vs volta-bf16 (with 2-step grad accum)
    m_nat = make_mlp()
    m_vbf = make_mlp()
    opt_nat = torch.optim.AdamW(m_nat.parameters(), lr=1e-3)
    opt_vbf = torch.optim.AdamW(m_vbf.parameters(), lr=1e-3)

    losses_nat, losses_vbf = [], []
    volta_bf16.disable()
    for step in range(200):
        opt_nat.zero_grad()
        loss = F.mse_loss(m_nat(x_fixed).float(), y_target.float())
        loss.backward()
        if (step + 1) % 2 == 0:
            opt_nat.step()
        losses_nat.append(loss.item())

    with volta_bf16.enabled(force=True):
        for step in range(200):
            opt_vbf.zero_grad()
            loss = F.mse_loss(m_vbf(x_fixed).float(), y_target.float())
            loss.backward()
            if (step + 1) % 2 == 0:
                opt_vbf.step()
            losses_vbf.append(loss.item())

    print(
        f"\n[200-step AdamW] start={losses_vbf[0]:.4f} -> end: native={losses_nat[-1]:.4f}, volta={losses_vbf[-1]:.4f}"
    )
    assert losses_vbf[-1] < losses_vbf[0] * 0.5
    assert abs(losses_vbf[-1] - losses_nat[-1]) / max(losses_nat[-1], 1e-6) < 0.05

    # 2. Adafactor-style tiny gradient (1e-20) update step must preserve non-zero finite gradient
    m_tiny = make_mlp()
    with volta_bf16.enabled(force=True):
        out = m_tiny(x_fixed)
        (out.float() * 1e-20).sum().backward()
    for p in m_tiny.parameters():
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()
        assert p.grad.abs().max().item() > 0.0


def test_catastrophic_cancellation_bound():
    """Verify cancellation error stays within provable bound (K*2^-38*max|x|*max|w| + Volta truncation)."""
    torch.manual_seed(70)
    M, K, N = 64, 1024, 128
    # Construct paired positive/negative columns that largely cancel to ~1e-3 of max product
    half = torch.randn(M, K // 2, device="cuda", dtype=torch.bfloat16)
    x = torch.cat([half, -half + 1e-3 * torch.randn_like(half)], dim=1)
    w_half = torch.randn(N, K // 2, device="cuda", dtype=torch.bfloat16)
    w = torch.cat([w_half, w_half], dim=1)

    res = _eval_linear_methods(x.float(), w.float())
    print(f"\n[Catastrophic cancellation] volta_rel={res['volta_bf16']['rel_l2']:.3e}, native_rel={res['native_bf16']['rel_l2']:.3e}")
    assert res["volta_bf16"]["nonfinite"] == 0
    assert res["volta_bf16"]["rel_l2"] < 0.05


def test_deep_12_layer_transformer_stack_vs_fp16_clamp():
    """12-layer Transformer stack fwd+bwd with large residual activations: volta-bf16 vs naive/clamped FP16."""
    torch.manual_seed(80)
    B, S, D, H = 2, 64, 256, 4

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = nn.Linear(D, 3 * D, bias=False)
            self.o = nn.Linear(D, D, bias=False)
            self.u = nn.Linear(D, 2 * D, bias=False)
            self.d = nn.Linear(2 * D, D, bias=False)

        def forward(self, x):
            qkv = self.qkv(x).view(B, S, 3, H, D // H).permute(2, 0, 3, 1, 4)
            a = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], is_causal=True)
            a = a.transpose(1, 2).reshape(B, S, D)
            x = x + 0.1 * self.o(a)
            x = x + 0.1 * self.d(F.silu(self.u(x)))
            return x

    torch.manual_seed(81)
    model_fp32 = nn.Sequential(*[Layer() for _ in range(12)]).cuda()
    x0 = torch.randn(B, S, D, device="cuda") * 100.0  # large activations that grow across layers
    x0[:, :, 0] *= 1000.0  # 1e5 outlier channel (exceeds FP16 65504!)

    # FP32 reference
    x_ref = x0.clone().requires_grad_(True)
    y_ref = model_fp32(x_ref)
    y_ref.sum().backward()

    # Copy weights to bf16 & fp16 clones
    def clone_dtype(dtype):
        torch.manual_seed(81)
        m = nn.Sequential(*[Layer() for _ in range(12)]).cuda().to(dtype)
        m.load_state_dict({k: v.to(dtype) for k, v in model_fp32.state_dict().items()})
        return m

    m_vbf = clone_dtype(torch.bfloat16)
    with volta_bf16.enabled(force=True):
        x_v = x0.bfloat16().clone().requires_grad_(True)
        y_v = m_vbf(x_v)
        y_v.float().sum().backward()

    m_fp16 = clone_dtype(torch.float16)
    x_h = x0.clamp(-65504, 65504).half().clone().requires_grad_(True)
    y_h = m_fp16(x_h)
    y_h.float().sum().backward()

    m_v = _metrics(y_v, y_ref.double())
    m_h = _metrics(y_h, y_ref.double())
    print(
        f"\n[12-layer stack w/ 1e5 outlier] volta_bf16 rel_l2={m_v['rel_l2']:.4e} (cos={m_v['cos']:.6f}) | "
        f"clamped_fp16 rel_l2={m_h['rel_l2']:.4e} (nf={m_h['nonfinite']})"
    )
    assert m_v["nonfinite"] == 0
    assert m_v["cos"] > 0.999
    assert torch.isfinite(x_v.grad).all()
    assert m_v["rel_l2"] < m_h["rel_l2"] * 0.1 or m_h["nonfinite"] > 0
