"""Reference & CUDA custom-op wrappers for signed integer-exponent ldexp quantization."""

from __future__ import annotations

import torch

from ._ext import available, ext
from .config import TARGET_EXP


def _frexp_exp_pos_finite(ax: torch.Tensor) -> torch.Tensor:
    """Exact IEEE frexp exponent e for positive finite float32 tensor (handles subnormals)."""
    _, e = torch.frexp(ax)
    return e.to(torch.int32)


def _safe_ldexp(x: torch.Tensor, shift: torch.Tensor | int) -> torch.Tensor:
    """Exact IEEE ldexp for arbitrary shifts (avoids float32 2^shift overflow in torch.ldexp for |shift|>127)."""
    if isinstance(shift, int):
        shift = torch.tensor(shift, device=x.device, dtype=torch.int32)
    return torch.ldexp(x.double(), shift).float()


def _check_target_exp(target_exp: int) -> None:
    if abs(int(target_exp)) > 1000:
        raise ValueError(f"target_exp must satisfy |target_exp| <= 1000, got {target_exp}")


def quantize_rows_ref(x: torch.Tensor, target_exp: int = TARGET_EXP) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch reference: 2D BF16 -> (FP16, int16 e_inv) using finite-only amax & ldexp."""
    _check_target_exp(target_exp)
    xf = x.float()
    finite_mask = torch.isfinite(xf)
    finite_abs = torch.where(finite_mask, xf.abs(), torch.zeros_like(xf))
    amax = finite_abs.amax(dim=-1)
    has_nz = amax > 0
    safe_amax = torch.where(has_nz, amax, torch.ones_like(amax))
    e_inv = torch.where(has_nz, _frexp_exp_pos_finite(safe_amax) - target_exp, torch.zeros_like(amax, dtype=torch.int32))
    shift = -e_inv[:, None]
    y16 = _safe_ldexp(xf, shift).to(torch.float16)
    return y16, e_inv.to(torch.int16)


def quantize_rows_folded_ref(
    x: torch.Tensor, col_exp: torch.Tensor, target_exp: int = TARGET_EXP
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch reference for contraction-axis exponent folding without FP32 overflow."""
    _check_target_exp(target_exp)
    xf = x.float()
    ce = col_exp.to(torch.int32)[None, :]
    ax = xf.abs()
    valid = torch.isfinite(ax) & (ax > 0)
    safe_ax = torch.where(valid, ax, torch.ones_like(ax))
    elem_exp = _frexp_exp_pos_finite(safe_ax) + ce
    neg_inf = torch.full_like(elem_exp, -1_000_000)
    max_exp = torch.where(valid, elem_exp, neg_inf).amax(dim=-1)
    has_nz = max_exp > -1_000_000
    e_inv = torch.where(has_nz, max_exp - target_exp, torch.zeros_like(max_exp))
    net_shift = ce - e_inv[:, None]
    y16 = _safe_ldexp(xf, net_shift).to(torch.float16)
    return y16, e_inv.to(torch.int16)


def quantize_cols_ref(
    x: torch.Tensor, target_exp: int = TARGET_EXP, row_exp: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch reference: 2D BF16 -> (FP16, int16 e_inv) quantized per column."""
    if row_exp is None:
        y16_t, e_inv = quantize_rows_ref(x.transpose(0, 1), target_exp=target_exp)
        return y16_t.transpose(0, 1).contiguous(), e_inv
    y16_t, e_inv = quantize_rows_folded_ref(x.transpose(0, 1), row_exp, target_exp=target_exp)
    return y16_t.transpose(0, 1).contiguous(), e_inv


def epilogue_ldexp_ref(
    c_fp32: torch.Tensor,
    ea: torch.Tensor,
    eb: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    alpha: float = 1.0,
    beta: float = 0.0,
    eb_scalar: int = 0,
) -> torch.Tensor:
    """Pure-PyTorch reference: ldexp(c_fp32, ea + eb) * alpha + beta * bias -> single RN to BF16."""
    if eb is not None and eb_scalar != 0:
        raise ValueError("epilogue_ldexp: eb and non-zero eb_scalar are mutually exclusive")
    exp_sum = ea.to(torch.int32)[:, None]
    if eb is not None:
        exp_sum = exp_sum + eb.to(torch.int32)[None, :]
    elif eb_scalar != 0:
        exp_sum = exp_sum + int(eb_scalar)
    val = _safe_ldexp(c_fp32.float(), exp_sum)
    if alpha != 1.0:
        val = val * alpha
    if bias is not None and beta != 0.0:
        val = val + beta * bias.float()
    return val.to(torch.bfloat16)


def scaled_matmul_ref(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: torch.Tensor | None = None,
    alpha: float = 1.0,
    beta: float = 0.0,
    target_exp: int = TARGET_EXP,
) -> torch.Tensor:
    """Pure-PyTorch reference of full integer-exponent scaled BF16 GEMM (works on CPU & CUDA)."""
    a16, ea = quantize_rows_ref(a, target_exp=target_exp)
    b16, eb = quantize_cols_ref(b, target_exp=target_exp)
    c32 = a16.float() @ b16.float()
    return epilogue_ldexp_ref(c32, ea, eb, bias=bias, alpha=alpha, beta=beta)


def compute_chunk_plan(M: int, N: int, chunk_mb: int = 128) -> tuple[int, int]:
    """Compute (m_chunk, n_chunk) capping FP32 scratch buffer to chunk_mb MiB."""
    chunk_bytes = max(16, chunk_mb) * 1024 * 1024
    if M * N * 4 <= chunk_bytes:
        return M, N
    max_elems = chunk_bytes // 4
    nc = max_elems // max(1, M)
    if nc >= 128:
        return M, min(N, (nc // 128) * 128)
    n_chunk = min(N, 128)
    mc = max_elems // max(1, n_chunk)
    m_chunk = max(1, min(M, (mc // 64) * 64 if mc >= 64 else mc))
    return m_chunk, n_chunk


def quantize_rows(x: torch.Tensor, target_exp: int = TARGET_EXP) -> tuple[torch.Tensor, torch.Tensor]:
    if x.is_cuda and available():
        ext()
        return torch.ops.volta_bf16.quantize_rows(x, target_exp)
    return quantize_rows_ref(x, target_exp=target_exp)


def quantize_rows_folded(
    x: torch.Tensor, col_exp: torch.Tensor, target_exp: int = TARGET_EXP
) -> tuple[torch.Tensor, torch.Tensor]:
    if x.is_cuda and available():
        ext()
        return torch.ops.volta_bf16.quantize_rows_folded(x, col_exp, target_exp)
    return quantize_rows_folded_ref(x, col_exp, target_exp=target_exp)


def quantize_cols(
    x: torch.Tensor, target_exp: int = TARGET_EXP, row_exp: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    if x.is_cuda and available():
        ext()
        return torch.ops.volta_bf16.quantize_cols(x, target_exp, row_exp)
    return quantize_cols_ref(x, target_exp=target_exp, row_exp=row_exp)


def epilogue_ldexp(
    c_fp32: torch.Tensor,
    ea: torch.Tensor,
    eb: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    alpha: float = 1.0,
    beta: float = 0.0,
    eb_scalar: int = 0,
) -> torch.Tensor:
    if c_fp32.is_cuda and available():
        ext()
        return torch.ops.volta_bf16.epilogue_ldexp(c_fp32, ea, eb, bias, float(alpha), float(beta), int(eb_scalar))
    return epilogue_ldexp_ref(c_fp32, ea, eb, bias=bias, alpha=alpha, beta=beta, eb_scalar=eb_scalar)


def pack_tensor_audit(
    x: torch.Tensor, target_exp: int = TARGET_EXP
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack BF16 tensor into FP16 + scalar int16 exponent + bitwise round-trip loss count."""
    ext()
    return torch.ops.volta_bf16.pack_tensor_audit(x, int(target_exp))


def pack_tensor_inplace_audit(
    x_buf: torch.Tensor, target_exp: int = TARGET_EXP
) -> tuple[torch.Tensor, torch.Tensor]:
    """In-place 2B->2B pack of contiguous BF16 buffer into FP16 + scalar int16 exponent + loss count."""
    ext()
    return torch.ops.volta_bf16.pack_tensor_inplace_audit(x_buf, int(target_exp))


def pack_rows_audit(
    x: torch.Tensor, target_exp: int = TARGET_EXP
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-row pack of 2D BF16 tensor into FP16 + int16 row exponents + bitwise round-trip loss count."""
    ext()
    return torch.ops.volta_bf16.pack_rows_audit(x, int(target_exp))


def pack_rows_inplace_audit(
    x_buf: torch.Tensor, target_exp: int = TARGET_EXP
) -> tuple[torch.Tensor, torch.Tensor]:
    """In-place per-row 2B->2B pack of row-major 2D BF16 buffer into FP16 + int16 row exponents + loss count."""
    ext()
    return torch.ops.volta_bf16.pack_rows_inplace_audit(x_buf, int(target_exp))


def unpack_fp16_embedding(
    w16: torch.Tensor,
    exp_i16: torch.Tensor,
    indices: torch.Tensor,
    padding_idx: int = -1,
) -> torch.Tensor:
    """Restore bit-exact BF16 rows from packed FP16 embedding table w16 and int16 exponent(s)."""
    ext()
    return torch.ops.volta_bf16.unpack_fp16_embedding(w16, exp_i16, indices, int(padding_idx))


def audit_groups_ro(
    x: torch.Tensor,
    num_groups: int,
    target_exp: int = TARGET_EXP,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Read-only grouped BF16->FP16 audit returning (ew_out, loss_count, max_abs_err, has_nonfinite)."""
    ext()
    return torch.ops.volta_bf16.audit_groups_ro(x, int(num_groups), int(target_exp))


def convert_groups_inplace(x_buf: torch.Tensor, ew_in: torch.Tensor) -> None:
    """In-place 2B->2B grouped BF16->FP16 conversion using pre-audited ew_in."""
    ext()
    torch.ops.volta_bf16.convert_groups_inplace(x_buf, ew_in)


def quantize_rows_inplace(
    buf: torch.Tensor,
    active_rows: torch.Tensor | None = None,
    target_exp: int = TARGET_EXP,
) -> torch.Tensor:
    """In-place 2B->2B row quantization (CUDA-Graph safe with optional GPU active_rows scalar)."""
    ext()
    return torch.ops.volta_bf16.quantize_rows_inplace(buf, active_rows, int(target_exp))


def epilogue_ldexp_f32(
    c_fp32: torch.Tensor,
    ea: torch.Tensor,
    eb: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    alpha: float = 1.0,
    eb_scalar: int = 0,
) -> torch.Tensor:
    """Exact FP32 ldexp epilogue: ldexp(c_fp32 * alpha, ea + eb) + bias (BF16 or FP32 bias)."""
    ext()
    return torch.ops.volta_bf16.epilogue_ldexp_f32(c_fp32, ea, eb, bias, float(alpha), int(eb_scalar))


def fused_rmsnorm_pack(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    unit_offset: bool = False,
    target_exp: int = TARGET_EXP,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused BF16 RMSNorm + exact int16-exponent FP16 row packing."""
    ext()
    return torch.ops.volta_bf16.fused_rmsnorm_pack(
        x, weight, float(eps), bool(unit_offset), int(target_exp)
    )


def fused_add_rmsnorm_pack(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    unit_offset: bool = False,
    target_exp: int = TARGET_EXP,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused in-place residual add + BF16 RMSNorm + exact int16-exponent FP16 row packing."""
    ext()
    return torch.ops.volta_bf16.fused_add_rmsnorm_pack(
        x, residual, weight, float(eps), bool(unit_offset), int(target_exp)
    )


def fused_act_mul_pack(
    gate_up: torch.Tensor,
    act_type: int = 0,
    target_exp: int = TARGET_EXP,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused gated activation (0=SiLU, 1=GeLU-tanh) on BF16 [M, 2*D] + FP16 row packing."""
    ext()
    return torch.ops.volta_bf16.fused_act_mul_pack(
        gate_up, int(act_type), int(target_exp)
    )


def epilogue_act_mul_pack_f32(
    c_fp32: torch.Tensor,
    ea: torch.Tensor,
    eb: torch.Tensor | None = None,
    eb_scalar: int = 0,
    act_type: int = 0,
    target_exp: int = TARGET_EXP,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused FP32 GEMM ldexp epilogue + gated activation (0=SiLU, 1=GeLU-tanh) + FP16 row packing."""
    ext()
    return torch.ops.volta_bf16.epilogue_act_mul_pack_f32(
        c_fp32, ea, eb, int(eb_scalar), int(act_type), int(target_exp)
    )
