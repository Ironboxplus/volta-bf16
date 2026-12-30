#pragma once

#include <ATen/ATen.h>
#include <cstdint>
#include <optional>
#include <tuple>

namespace volta_bf16 {

// Quantize a 2D BF16 tensor (R, K) along each row -> (FP16 (R, K) contiguous, int16 (R,) exponents).
// Finite-only amax, exact IEEE frexp + ldexpf, zero clamping, zero host sync.
std::tuple<at::Tensor, at::Tensor> quantize_rows_cuda(const at::Tensor& x, int64_t target_exp);

// Quantize a 3D BF16 tensor (B, R, K) along each row -> (FP16 (B, R, K) contiguous, int16 (B, R)).
std::tuple<at::Tensor, at::Tensor> quantize_rows_3d_cuda(const at::Tensor& x, int64_t target_exp);

// Quantize a 2D BF16 tensor (R, K) with contraction-axis exponent folding:
// effectively quantizes x[r, k] * 2^{col_exp[k]} without intermediate FP32 overflow/underflow.
std::tuple<at::Tensor, at::Tensor> quantize_rows_folded_cuda(
    const at::Tensor& x, const at::Tensor& col_exp, int64_t target_exp);

// Quantize a 2D BF16 tensor (R, K) along each column -> (FP16 (R, K) contiguous, int16 (K,) exponents).
// Optional row_exp (R,) int16 folds row exponents into each column prior to column quantization.
std::tuple<at::Tensor, at::Tensor> quantize_cols_cuda(
    const at::Tensor& x, int64_t target_exp, const std::optional<at::Tensor>& row_exp);

// Fast 1-warp-per-row exponent computation for sm_75 fused GEMM (returns int16 (M,)).
at::Tensor row_exp_only_cuda(const at::Tensor& x, int64_t target_exp);

// Accumulate ldexpf(c_fp32[m, n], ea[m]) into acc_fp32[m, n] (for streaming K-chunked giant GEMMs).
void accumulate_ldexp_2d_cuda(
    const at::Tensor& c_fp32,
    const at::Tensor& ea,
    at::Tensor& acc_fp32);

// Apply exact ldexpf(acc, ea[m] + eb[n]) * alpha + beta * bias -> single RN round to BF16.
// Writes into out[0:M, n_offset:n_offset+Nc] (supports arbitrary out strides & 0D/1D/2D bias broadcast).
void epilogue_ldexp_2d_cuda(
    const at::Tensor& c_fp32,
    const at::Tensor& ea,
    const std::optional<at::Tensor>& eb,
    const std::optional<at::Tensor>& bias,
    at::Tensor& out,
    int64_t n_offset,
    float alpha,
    float beta);

// 3D batched epilogue: writes into out[b_offset:b_offset+Bc, 0:M, n_offset:n_offset+Nc].
// ea_batch_stride and eb_batch_stride may be 0 for batch-broadcast operands.
void epilogue_ldexp_3d_cuda(
    const at::Tensor& c_fp32,
    const at::Tensor& ea,
    int64_t ea_batch_stride,
    const at::Tensor& eb,
    int64_t eb_batch_stride,
    const std::optional<at::Tensor>& bias,
    at::Tensor& out,
    int64_t b_offset,
    int64_t n_offset,
    float alpha,
    float beta);

// Zero-quantization BF16 x BF16 -> FP32 FMA -> BF16 skinny GEMM for 2 <= M <= 32,
// where B is column-major (K, N) backed by row-major W (N, K).
void bf16_skinny_gemm_cuda(
    const at::Tensor& a,
    const at::Tensor& w_nk,
    const std::optional<at::Tensor>& bias,
    at::Tensor& out,
    float alpha,
    float beta);

// Turing (sm_75) fused BF16 x FP16 -> BF16 GEMM using mma.m16n8k8 + int16 ldexpf.
bool sm75_fused_gemm_available(
    const at::Tensor& a,
    const at::Tensor& w16_nk,
    const at::Tensor& out,
    const std::optional<at::Tensor>& bias,
    float alpha,
    float beta);

void sm75_fused_gemm_cuda(
    const at::Tensor& a,
    const at::Tensor& ea,
    const at::Tensor& w16_nk,
    const at::Tensor& eb,
    const std::optional<at::Tensor>& bias,
    at::Tensor& out,
    float beta);

// SDPA helpers: finite-only per-head amax (B, H) float32, and ldexpf head scale + cast.
at::Tensor head_amax_cuda(const at::Tensor& x);
at::Tensor head_scale_cast_cuda(const at::Tensor& x, const at::Tensor& exp_i32, at::ScalarType out_dtype);

// Zero-sync device sticky flag check: sets *sticky_flag |= 1 if any (b, h) has
// amax_q > 0 && amax_k > 0 && (eq + ek > limit).
void sdpa_check_sticky_cuda(
    const at::Tensor& amax_q,
    const at::Tensor& amax_k,
    const at::Tensor& eq,
    const at::Tensor& ek,
    at::Tensor& sticky_flag,
    int64_t limit);

}  // namespace volta_bf16
