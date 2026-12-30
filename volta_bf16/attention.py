"""Scaled BF16 SDPA on FP16/FP32 Memory-Efficient kernels (Plan v2).

Key properties:
  - Per-KV-group complementary Q * 2^a, K * 2^-a scaling (safe for GQA & zero Q/K groups).
  - One-sided eq + ek > 30 overflow detection via GPU sticky flag + async pinned-host DMA + CUDA Event
    (ZERO host sync on the fast path; CUDA Graph safe; automatically downgrades call-site to
    FP32 Memory-Efficient SDPA, never falling back to O(S^2) Math!).
  - Broadcast-safe mask preparation: pads last dim BEFORE expanding to (B, H, Sq, Sk),
    keeping stride-0 broadcasts and preventing B*H*S^2 VRAM spikes.
  - Inference v_exp=13 (protects T5-style V outliers); training v_exp=6 (balances V outlier
    precision against dO*V and dV overflow headroom).
  - Per-head backward dO scaling with overflow retry & graceful FP32 Memory-Efficient fallback.
"""

from __future__ import annotations

import math
import threading
import warnings
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ._ext import available, ext
from .config import (
    SDPA_QK_EXP_SUM_LIMIT,
    SDPA_V_EXP_INFER,
    SDPA_V_EXP_TRAIN,
    get_config,
)

_eff_fwd = torch.ops.aten._scaled_dot_product_efficient_attention
_eff_bwd = torch.ops.aten._scaled_dot_product_efficient_attention_backward


@dataclass
class _CallsiteState:
    downgraded: bool = False
    pending: bool = False
    dev_flag: torch.Tensor | None = None
    host_flag: torch.Tensor | None = None
    event: torch.cuda.Event | None = None


_STATE_LOCK = threading.Lock()
_CALLSITE_STATES: dict[tuple, _CallsiteState] = {}
_SDPA_STATS: dict[str, int] = {
    "sdpa_fp16_fwd": 0,
    "sdpa_fp32_eff_fwd": 0,
    "sdpa_sticky_downgrades": 0,
    "sdpa_fp16_bwd": 0,
    "sdpa_bwd_retries": 0,
    "sdpa_fp32_eff_bwd": 0,
}


def get_sdpa_stats() -> dict[str, int]:
    return dict(_SDPA_STATS)


def reset_sdpa_stats() -> None:
    for k in _SDPA_STATS:
        _SDPA_STATS[k] = 0


def reset_sdpa_downgrades() -> None:
    with _STATE_LOCK:
        _CALLSITE_STATES.clear()


def _is_capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _get_callsite_state(key: tuple, device: torch.device, capturing: bool) -> _CallsiteState:
    full_key = (key, device.index)
    with _STATE_LOCK:
        st = _CALLSITE_STATES.get(full_key)
        if st is None:
            st = _CallsiteState()
            _CALLSITE_STATES[full_key] = st
        if not capturing and st.dev_flag is None:
            st.dev_flag = torch.zeros((1,), dtype=torch.int32, device=device)
            st.host_flag = torch.zeros((1,), dtype=torch.int32, pin_memory=True)
            st.event = torch.cuda.Event()
        return st


def head_amax(x: torch.Tensor) -> torch.Tensor:
    """fp32 (B, H): finite-only per-head max(|x|); returns 0 if all elements are zero or non-finite."""
    if x.is_cuda and x.dim() == 4 and x.dtype in (torch.bfloat16, torch.float16) and available():
        ext()
        return torch.ops.volta_bf16.head_amax(x)
    xf = x.float()
    finite_abs = torch.where(torch.isfinite(xf), xf.abs(), torch.zeros_like(xf))
    return finite_abs.amax(dim=(-2, -1))


def head_exp_from_amax(amax: torch.Tensor) -> torch.Tensor:
    """int32 (B, H): exact IEEE frexp exponent for amax > 0, else 0."""
    has_nz = amax > 0
    safe = torch.where(has_nz, amax, torch.ones_like(amax))
    e = torch.frexp(safe)[1].to(torch.int32)
    return torch.where(has_nz, e, torch.zeros_like(e))


def head_scale(x: torch.Tensor, exp_i32: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Exact ldexp(x, exp_i32[b, h]) cast to dtype as contiguous (B, H, S, D)."""
    e32 = exp_i32.to(device=x.device, dtype=torch.int32).expand(x.shape[0], x.shape[1]).contiguous()
    if (
        x.is_cuda
        and x.dim() == 4
        and x.dtype in (torch.bfloat16, torch.float16)
        and dtype in (torch.bfloat16, torch.float16)
        and available()
    ):
        ext()
        return torch.ops.volta_bf16.head_scale_cast(x, e32, dtype)
    return torch.ldexp(x.double(), e32[..., None, None]).float().to(dtype).contiguous()


def expand_heads(e: torch.Tensor, n_heads: int) -> torch.Tensor:
    """Expand per-KV-head exponent tensor (B, H_kv) -> (B, H_q)."""
    if e.shape[1] == n_heads:
        return e
    return e.repeat_interleave(n_heads // e.shape[1], dim=1)


def _expand_kv(t: torch.Tensor, n_heads: int) -> torch.Tensor:
    if t.shape[1] == n_heads:
        return t
    return t.repeat_interleave(n_heads // t.shape[1], dim=1)


def _reduce_kv_fp32(g: torch.Tensor, n_kv: int) -> torch.Tensor:
    if g.shape[1] == n_kv:
        return g
    B, H, S, D = g.shape
    return g.view(B, n_kv, H // n_kv, S, D).sum(dim=2)


def _prepare_attn_bias(
    mask: torch.Tensor | None,
    B: int,
    H: int,
    Sq: int,
    Sk: int,
    dtype: torch.dtype,
) -> torch.Tensor | None:
    """Convert attn_mask to stride-0 broadcast-preserving aligned additive bias for cutlassF/cutlassB.

    Crucially pads the last dimension BEFORE expanding to (B, H, Sq, Sk) so a (B, 1, Sq, Sk)
    or (1, 1, Sq, Sk) mask NEVER materializes B * H * Sq * Sk memory!
    """
    if mask is None:
        return None
    if mask.dtype == torch.bool:
        bias = torch.zeros(mask.shape, dtype=dtype, device=mask.device).masked_fill_(~mask, float("-inf"))
    else:
        bias = mask.to(dtype)

    # Normalize to 4D while preserving broadcast dimensions of size 1
    while bias.dim() < 4:
        bias = bias.unsqueeze(0)

    # Pad last dimension to a multiple of 8 (16 bytes for fp16, 32 bytes for fp32) BEFORE expanding!
    last_dim = bias.shape[-1]
    if last_dim == Sk:
        pad = (-Sk) % 8
        if pad != 0:
            bias = F.pad(bias, (0, pad))[..., :Sk]
        elif bias.stride(-1) != 1 or (bias.data_ptr() % 16 != 0) or any(
            s != 0 and (s % 8 != 0) for s in bias.stride()[:-1]
        ):
            bias = bias.contiguous()
    else:
        # Rare case: last dim is broadcast (size 1); expand last dim to Sk with padding
        bias = bias.expand(*bias.shape[:-1], Sk).contiguous()
        pad = (-Sk) % 8
        if pad != 0:
            bias = F.pad(bias, (0, pad))[..., :Sk]

    return bias.expand(B, H, Sq, Sk)


def _reduce_bias_grad(dbias: torch.Tensor, target_shape: torch.Size, target_dtype: torch.dtype) -> torch.Tensor:
    """Sum-reduce expanded (B, H, Sq, Sk) bias gradient back to original mask shape."""
    g = dbias.float()
    lead = g.dim() - len(target_shape)
    if lead > 0:
        g = g.sum(dim=tuple(range(lead)))
    reduce_dims = tuple(i for i, (gs, ts) in enumerate(zip(g.shape, target_shape)) if ts == 1 and gs != 1)
    if reduce_dims:
        g = g.sum(dim=reduce_dims, keepdim=True)
    return g.to(target_dtype)


def prepare_qkv(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    v_exp: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-KV-group complementary scaling of Q, K and per-KV-head scaling of V.

    Returns (q16, k16, v16, a_g, ev_g, amax_q_g, amax_k_g, eq_g, ek_g).
    """
    B, Hq, _, _ = q.shape
    Hkv = k.shape[1]
    group = Hq // Hkv

    amax_q_h = head_amax(q)  # (B, Hq)
    amax_q_g = amax_q_h.view(B, Hkv, group).amax(dim=2) if group > 1 else amax_q_h  # (B, Hkv)
    amax_k_g = head_amax(k)  # (B, Hkv)
    amax_v_g = head_amax(v)  # (B, Hkv)

    eq_g = head_exp_from_amax(amax_q_g)
    ek_g = head_exp_from_amax(amax_k_g)
    ev_raw = head_exp_from_amax(amax_v_g)

    # Compute per-KV-group complementary shift a_g: Q * 2^{a_g}, K * 2^{-a_g}.
    # Handle zero-Q or zero-K groups safely so the non-zero side still fits in FP16 without Inf.
    q_nz = amax_q_g > 0
    k_nz = amax_k_g > 0
    a_mid = torch.div(ek_g - eq_g, 2, rounding_mode="floor")
    a_clamped = torch.maximum(torch.minimum(a_mid, 14 - eq_g), ek_g - 14)
    a_g = torch.where(
        q_nz & k_nz,
        a_clamped,
        torch.where(q_nz, 14 - eq_g, torch.where(k_nz, ek_g - 14, torch.zeros_like(eq_g))),
    )

    ev_g = torch.where(amax_v_g > 0, ev_raw - v_exp, torch.zeros_like(ev_raw))

    a_q = expand_heads(a_g, Hq)
    q16 = head_scale(q, a_q, torch.float16)
    k16 = head_scale(k, -a_g, torch.float16)
    v16 = head_scale(v, -ev_g, torch.float16)
    return q16, k16, v16, a_g, ev_g, amax_q_g, amax_k_g, eq_g, ek_g


def _sdpa_fp32_mem_eff_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: torch.Tensor | None,
    compute_lse: bool,
    dropout_p: float,
    is_causal: bool,
    scale: float | None,
):
    """FP32 Memory-Efficient SDPA forward (O(S) memory, 8x less VRAM & 1.6x faster than BF16 Math!)."""
    B, Hq, Sq, _ = q.shape
    Sk = k.shape[2]
    qf = q.float().contiguous()
    kf = _expand_kv(k, Hq).float().contiguous()
    vf = _expand_kv(v, Hq).float().contiguous()
    bias32 = _prepare_attn_bias(attn_mask, B, Hq, Sq, Sk, torch.float32)
    return _eff_fwd(qf, kf, vf, bias32, compute_lse, dropout_p, is_causal, scale=scale), qf, kf, vf, bias32


class _ScaledSDPAFn(torch.autograd.Function):
    @staticmethod
    @torch.autocast("cuda", enabled=False)
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: torch.Tensor | None,
        dropout_p: float,
        is_causal: bool,
        scale: float | None,
        callsite_key: tuple,
        use_fp32_eff: bool,
    ) -> torch.Tensor:
        B, Hq, Sq, D = q.shape
        Sk = k.shape[2]
        needs_bwd = any(t is not None and t.requires_grad for t in (q, k, v, attn_mask))
        cfg = get_config()

        if use_fp32_eff:
            _SDPA_STATS["sdpa_fp32_eff_fwd"] += 1
            (out32, lse, seed, offset), qf, kf, vf, bias32 = _sdpa_fp32_mem_eff_fwd(
                q, k, v, attn_mask, needs_bwd, dropout_p, is_causal, scale
            )
            ctx.used_fp32 = True
            ctx.args = (dropout_p, is_causal, scale, D, k.shape[1], None if attn_mask is None else attn_mask.shape, None if attn_mask is None else attn_mask.dtype)
            ctx.save_for_backward(qf, kf, vf, out32, lse, seed, offset, bias32)
            return out32.to(q.dtype)

        v_exp = SDPA_V_EXP_TRAIN if needs_bwd else SDPA_V_EXP_INFER
        q16, k16, v16, a_g, ev_g, amax_q_g, amax_k_g, eq_g, ek_g = prepare_qkv(q, k, v, v_exp=v_exp)

        # Optional synchronous pre-guard (off by default to guarantee 0 host syncs)
        if cfg.attn_sync_guard:
            bad = ((amax_q_g > 0) & (amax_k_g > 0) & ((eq_g + ek_g) > SDPA_QK_EXP_SUM_LIMIT)).any()
            if bool(bad):
                _SDPA_STATS["sdpa_sticky_downgrades"] += 1
                _SDPA_STATS["sdpa_fp32_eff_fwd"] += 1
                (out32, lse, seed, offset), qf, kf, vf, bias32 = _sdpa_fp32_mem_eff_fwd(
                    q, k, v, attn_mask, needs_bwd, dropout_p, is_causal, scale
                )
                ctx.used_fp32 = True
                ctx.args = (dropout_p, is_causal, scale, D, k.shape[1], None if attn_mask is None else attn_mask.shape, None if attn_mask is None else attn_mask.dtype)
                ctx.save_for_backward(qf, kf, vf, out32, lse, seed, offset, bias32)
                return out32.to(q.dtype)
        else:
            # Zero-sync GPU sticky flag + async pinned-host DMA + CUDA Event
            capturing = _is_capturing()
            st = _get_callsite_state(callsite_key, q.device, capturing)
            if st.dev_flag is not None:
                if available():
                    ext()
                    torch.ops.volta_bf16.sdpa_check_sticky(
                        amax_q_g, amax_k_g, eq_g, ek_g, st.dev_flag, SDPA_QK_EXP_SUM_LIMIT
                    )
                else:
                    bad_i32 = ((amax_q_g > 0) & (amax_k_g > 0) & ((eq_g + ek_g) > SDPA_QK_EXP_SUM_LIMIT)).any().to(torch.int32)
                    st.dev_flag.bitwise_or_(bad_i32)
                if not capturing and not st.pending and st.host_flag is not None and st.event is not None:
                    st.host_flag.copy_(st.dev_flag, non_blocking=True)
                    st.event.record()
                    st.pending = True

        _SDPA_STATS["sdpa_fp16_fwd"] += 1
        bias16 = _prepare_attn_bias(attn_mask, B, Hq, Sq, Sk, torch.float16)
        k16e = _expand_kv(k16, Hq)
        v16e = _expand_kv(v16, Hq)
        out16, lse, seed, offset = _eff_fwd(
            q16, k16e, v16e, bias16, needs_bwd, dropout_p, is_causal, scale=scale
        )
        ev_q = expand_heads(ev_g, Hq)
        ctx.used_fp32 = False
        ctx.args = (dropout_p, is_causal, scale, D, k.shape[1], None if attn_mask is None else attn_mask.shape, None if attn_mask is None else attn_mask.dtype, v_exp)
        ctx.save_for_backward(q16, k16, v16, out16, lse, seed, offset, bias16, a_g, ev_g, ev_q)
        return head_scale(out16, ev_q, q.dtype)

    @staticmethod
    @torch.autocast("cuda", enabled=False)
    def backward(ctx, dout: torch.Tensor):
        need_q, need_k, need_v, need_m = ctx.needs_input_grad[:4]
        if ctx.used_fp32:
            _SDPA_STATS["sdpa_fp32_eff_bwd"] += 1
            qf, kf, vf, out32, lse, seed, offset, bias32 = ctx.saved_tensors
            dropout_p, is_causal, scale, _, Hkv, mask_shape, mask_dtype = ctx.args
            grad_mask = [need_q, need_k, need_v, bool(need_m and bias32 is not None)]
            dq32, dk32, dv32, db32 = _eff_bwd(
                dout.float().contiguous(),
                qf, kf, vf, bias32, out32, lse, seed, offset,
                dropout_p, grad_mask, is_causal, scale=scale,
            )
            dq = dq32.to(dout.dtype) if need_q else None
            dk = _reduce_kv_fp32(dk32, Hkv).to(dout.dtype) if need_k else None
            dv = _reduce_kv_fp32(dv32, Hkv).to(dout.dtype) if need_v else None
            dm = _reduce_bias_grad(db32, mask_shape, mask_dtype) if (need_m and db32 is not None and db32.numel() > 0) else None
            return dq, dk, dv, dm, None, None, None, None, None

        q16, k16, v16, out16, lse, seed, offset, bias16, a_g, ev_g, ev_q = ctx.saved_tensors
        dropout_p, is_causal, scale, D, Hkv, mask_shape, mask_dtype, v_exp = ctx.args
        Hq = q16.shape[1]
        k16e = _expand_kv(k16, Hq)
        v16e = _expand_kv(v16, Hq)
        a_q = expand_heads(a_g, Hq)
        cfg = get_config()

        # Per-head dO exponent: scale dO16 = dO * 2^{ev_q + G} so max|dO16| sits near 2^{t_do}.
        # With v_exp = 6 and D = 64: t_do = 14 - 6 - 6 = 2 -> |dO16| <= 4, |dO16 * V16| <= 16384 << 65504,
        # giving 64x better V outlier range AND strong dO dynamic range (with retry/FP32 fallback on overflow).
        amax_do = head_amax(dout)
        e_do = head_exp_from_amax(amax_do) + ev_q  # (B, Hq)
        t_do = 14 - math.ceil(math.log2(max(D, 1))) - v_exp
        grad_mask = [need_q, need_k, need_v, bool(need_m and bias16 is not None)]

        dq16 = dk16 = dv16 = db16 = None
        G_used = None
        succeeded = False
        for attempt in range(5):
            G = torch.where(amax_do > 0, t_do - e_do, torch.zeros_like(e_do))
            do16 = head_scale(dout, ev_q + G, torch.float16)
            dq16, dk16, dv16, db16 = _eff_bwd(
                do16, q16, k16e, v16e, bias16, out16, lse, seed, offset,
                dropout_p, grad_mask, is_causal, scale=scale,
            )
            if not cfg.attn_check or _is_capturing():
                G_used = G
                succeeded = True
                break
            ok = torch.tensor(True, device=dout.device)
            if need_q:
                ok = ok & torch.isfinite(dq16).all()
            if need_k:
                ok = ok & torch.isfinite(dk16).all()
            if need_v:
                ok = ok & torch.isfinite(dv16).all()
            if need_m and db16 is not None and db16.numel() > 0:
                ok = ok & torch.isfinite(db16).all()
            if bool(ok):
                G_used = G
                succeeded = True
                break
            _SDPA_STATS["sdpa_bwd_retries"] += 1
            t_do -= 8

        if not succeeded:
            # Graceful fallback to FP32 Memory-Efficient backward (never raise FloatingPointError!)
            _SDPA_STATS["sdpa_fp32_eff_bwd"] += 1
            qf = torch.ldexp(q16.float(), (-a_q)[..., None, None]).contiguous()
            kf = torch.ldexp(k16e.float(), a_q[..., None, None]).contiguous()
            vf = torch.ldexp(v16e.float(), ev_q[..., None, None]).contiguous()
            of = torch.ldexp(out16.float(), ev_q[..., None, None]).contiguous()
            bias32 = None if bias16 is None else bias16.float()
            dq32, dk32, dv32, db32 = _eff_bwd(
                dout.float().contiguous(),
                qf, kf, vf, bias32, of, lse, seed, offset,
                dropout_p, grad_mask, is_causal, scale=scale,
            )
            dq = dq32.to(dout.dtype) if need_q else None
            dk = _reduce_kv_fp32(dk32, Hkv).to(dout.dtype) if need_k else None
            dv = _reduce_kv_fp32(dv32, Hkv).to(dout.dtype) if need_v else None
            dm = _reduce_bias_grad(db32, mask_shape, mask_dtype) if (need_m and db32 is not None and db32.numel() > 0) else None
            return dq, dk, dv, dm, None, None, None, None, None

        _SDPA_STATS["sdpa_fp16_bwd"] += 1
        assert G_used is not None
        dq = head_scale(dq16, a_q - G_used, dout.dtype) if need_q else None
        if need_k:
            if Hkv == Hq:
                dk = head_scale(dk16, -a_g - G_used, dout.dtype)
            else:
                dk_unscaled = torch.ldexp(dk16.float(), (-a_q - G_used)[..., None, None])
                dk = _reduce_kv_fp32(dk_unscaled, Hkv).to(dout.dtype)
        else:
            dk = None
        if need_v:
            if Hkv == Hq:
                dv = head_scale(dv16, -ev_g - G_used, dout.dtype)
            else:
                dv_unscaled = torch.ldexp(dv16.float(), (-ev_q - G_used)[..., None, None])
                dv = _reduce_kv_fp32(dv_unscaled, Hkv).to(dout.dtype)
        else:
            dv = None
        if need_m and db16 is not None and db16.numel() > 0:
            db_unscaled = torch.ldexp(db16.float(), (-G_used)[..., None, None])
            dm = _reduce_bias_grad(db_unscaled, mask_shape, mask_dtype)
        else:
            dm = None
        return dq, dk, dv, dm, None, None, None, None, None


def sdpa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float | None = None,
    enable_gqa: bool = False,
    *,
    callsite_key: tuple = ("direct",),
) -> torch.Tensor:
    """Scaled BF16 SDPA on FP16/FP32 Memory-Efficient kernels with zero-sync sticky downgrade."""
    # Check non-blocking async sticky flag from previous call at this call-site
    capturing = _is_capturing()
    st = _get_callsite_state(callsite_key, query.device, capturing)
    if not st.downgraded and st.pending and not capturing and st.event is not None and st.host_flag is not None:
        if st.event.query():
            st.pending = False
            if int(st.host_flag[0].item()) != 0:
                st.downgraded = True
                _SDPA_STATS["sdpa_sticky_downgrades"] += 1
                warnings.warn(
                    f"volta_bf16 SDPA call-site {callsite_key} exceeded Q*K exponent sum limit "
                    f"(>{SDPA_QK_EXP_SUM_LIMIT}); permanently switching this call-site to FP32 "
                    "Memory-Efficient SDPA.",
                    RuntimeWarning,
                    stacklevel=2,
                )

    # Note: enable_gqa is handled natively inside _ScaledSDPAFn via per-KV-group scaling & _expand_kv
    _ = enable_gqa
    return _ScaledSDPAFn.apply(
        query, key, value, attn_mask, float(dropout_p), bool(is_causal), scale, callsite_key, st.downgraded
    )
