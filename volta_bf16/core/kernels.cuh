#pragma once

// volta-bf16/core/kernels.cuh — Pure C++ inference CUDA kernel launchers (zero PyTorch/ATen/Python deps).
// Designed for direct standalone compilation into downstream runtimes (e.g. vllm-v100)
// without any PyTorch dispatcher registration or wheel dependency.

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

// Core C++ ABI version guard for downstream standalone consumers (e.g. static_assert).
#define VOLTA_BF16_CORE_ABI 4

namespace volta_bf16 {
namespace core {
inline namespace v0_4 {

constexpr int kCoreAbiVersion = VOLTA_BF16_CORE_ABI;

// ---------------------------------------------------------------------------
// Inference Activation Row Quantization (act_pack.cu)
// ---------------------------------------------------------------------------

// Out-of-place 2D BF16 -> (FP16, int16 e_inv) row quantization.
// 1-pass register-cached for K <= 4096 (aligned, sx1 == 1); 2-pass fallback for K > 4096 / unaligned / strided.
cudaError_t quantize_rows(
    const __nv_bfloat16* x,
    __half* y,
    int16_t* e_inv_out,
    int64_t R,
    int64_t K,
    int64_t sx0,
    int64_t sx1,
    int64_t sy0,
    int target_exp,
    cudaStream_t stream);

cudaError_t quantize_rows_3d(
    const __nv_bfloat16* x,
    __half* y,
    int16_t* e_inv_out,
    int64_t B,
    int64_t R,
    int64_t K,
    int64_t sxb,
    int64_t sxr,
    int64_t sxk,
    int target_exp,
    cudaStream_t stream);

cudaError_t quantize_rows_folded(
    const __nv_bfloat16* x,
    const int16_t* col_exp,
    __half* y,
    int16_t* e_inv_out,
    int64_t R,
    int64_t K,
    int64_t sx0,
    int64_t sx1,
    int64_t sy0,
    int target_exp,
    cudaStream_t stream);

cudaError_t row_exp_only(
    const __nv_bfloat16* x,
    int16_t* e_inv_out,
    int64_t M,
    int64_t K,
    int64_t ld,
    int target_exp,
    cudaStream_t stream);

// In-place 2B->2B activation row quantization (CUDA-Graph safe).
// Subwarp/warp 1-pass for K <= 1024, 1-pass register-cached for 1024 < K <= 4096 (256t)
// and 4096 < K <= 24576 (1024t), 2-pass fallback for K > 24576 or unaligned inputs/strides.
// Returns cudaErrorInvalidValue if max_rows > 1 && stride0 < K (overlapping rows).
// When active_rows_ptr != nullptr, rows with row >= *active_rows_ptr exit early,
// leaving both buf[row, :] and e_inv_out[row] unwritten.
cudaError_t quantize_rows_inplace(
    __nv_bfloat16* buf,
    int16_t* e_inv_out,
    int64_t max_rows,
    int64_t K,
    int64_t stride0,
    const int32_t* active_rows_ptr,  // optional GPU ptr; early-exits when row >= *active_rows_ptr
    int target_exp,
    cudaStream_t stream);

// Fused BF16 RMSNorm + exact int16-exponent FP16 row packing (1-pass register-cached for H <= 4096).
// Computes strict IEEE FP32 variance (1.0f / sqrtf(ss / H + eps)), rounds normalized value to BF16
// before finite amax + bf16_ldexp_to_half for exact parity with unfused rmsnorm -> quantize_rows.
cudaError_t fused_rmsnorm_pack(
    const __nv_bfloat16* x,       // [M, H]
    const __nv_bfloat16* weight,  // [H]
    __half* y16_out,              // [M, H]
    int16_t* e_inv_out,           // [M]
    int64_t M,
    int64_t H,
    int64_t sx0,
    int64_t sy0,
    float eps,
    bool unit_offset,             // false: w, true: (1 + w) for Gemma/Qwen3.5
    int target_exp,
    cudaStream_t stream);

// Fused in-place residual add (residual = bf16(x + residual)) + BF16 RMSNorm + FP16 row packing.
// Returns cudaErrorInvalidValue if M > 1 && (sr0 < H || sy0 < H).
cudaError_t fused_add_rmsnorm_pack(
    const __nv_bfloat16* x,       // [M, H]
    __nv_bfloat16* residual,      // [M, H] updated IN-PLACE: residual = bf16(x + residual)
    const __nv_bfloat16* weight,  // [H]
    __half* y16_out,              // [M, H]
    int16_t* e_inv_out,           // [M]
    int64_t M,
    int64_t H,
    int64_t sx0,
    int64_t sr0,
    int64_t sy0,
    float eps,
    bool unit_offset,
    int target_exp,
    cudaStream_t stream);

// Fused gated activation (0 = SiLU, 1 = GeLU-tanh) on BF16 [M, 2*D] + FP16 row packing [M, D].
// Register-cached 1-pass for D <= 4096 (256t) and 4096 < D <= 24576 (1024t),
// 2-pass fallback for D > 24576 or unaligned D/strides.
cudaError_t fused_act_mul_pack(
    const __nv_bfloat16* gate_up, // [M, 2*D] (first D = gate, second D = up)
    __half* y16_out,              // [M, D]
    int16_t* e_inv_out,           // [M]
    int64_t M,
    int64_t D,
    int64_t sx0,
    int64_t sy0,
    int act_type,                 // 0 = SiLU, 1 = GeLU-tanh
    int target_exp,
    cudaStream_t stream);

// ---------------------------------------------------------------------------
// Load-Time Grouped Read-Only Audit, In-Place Weight Pack & Embedding Unpack (pack.cu)
// ---------------------------------------------------------------------------

// 100% READ-ONLY grouped audit covering G=1 (2D tensor), G=E (3D experts),
// G=R (2D rows), and G=E*R (3D expert-rows) via one unified implementation.
// Zero host sync; NEVER mutates x.
cudaError_t audit_groups_bf16_to_fp16_ro(
    const __nv_bfloat16* x,
    int64_t num_groups,
    int64_t group_elems,
    int16_t* ew_out,                // [num_groups]
    uint64_t* loss_count_out,       // [1]
    uint32_t* max_abs_err_bits_out, // [1] (float bits via atomicMax)
    uint32_t* has_nonfinite_out,    // [1] (0 or 1)
    uint32_t* group_max_bits_ws,    // [num_groups] scratch (used when num_groups <= 128 && group_elems > 65536)
    int target_exp,
    cudaStream_t stream);

// In-place 2B->2B grouped BF16->FP16 conversion using pre-audited ew_in[g].
cudaError_t convert_groups_bf16_to_fp16_inplace(
    __nv_bfloat16* x_buf,
    int64_t num_groups,
    int64_t group_elems,
    const int16_t* ew_in,           // [num_groups]
    cudaStream_t stream);

// Backward-compatible fused pack+audit wrappers (in-place safe, zero host sync).
cudaError_t pack_tensor_bf16_to_fp16_audit(
    const __nv_bfloat16* x,
    __half* y,
    int16_t* tensor_exp_out,
    uint64_t* loss_count_out,
    uint32_t* max_bits_ws,
    int64_t numel,
    int target_exp,
    cudaStream_t stream);

// Supports in-place when sx1 == 1, sx0 == sy0, and (R <= 1 || sx0 >= K).
// Returns cudaErrorInvalidValue if in-place preconditions are violated.
cudaError_t pack_rows_bf16_to_fp16_audit(
    const __nv_bfloat16* x,
    __half* y,
    int16_t* e_inv_out,
    uint64_t* loss_count_out,
    int64_t R,
    int64_t K,
    int64_t sx0,
    int64_t sx1,
    int64_t sy0,
    int target_exp,
    cudaStream_t stream);

// Packed FP16 embedding lookup -> bit-exact BF16 rows.
cudaError_t unpack_fp16_embedding_rows_i32(
    const __half* w16,
    const int16_t* exp_i16,
    const int32_t* indices,
    __nv_bfloat16* out,
    int64_t num_indices,
    int64_t vocab_size,
    int64_t hidden_size,
    int64_t w_stride0,
    int64_t out_stride0,
    bool per_row_exp,
    int64_t padding_idx,
    cudaStream_t stream);

cudaError_t unpack_fp16_embedding_rows_i64(
    const __half* w16,
    const int16_t* exp_i16,
    const int64_t* indices,
    __nv_bfloat16* out,
    int64_t num_indices,
    int64_t vocab_size,
    int64_t hidden_size,
    int64_t w_stride0,
    int64_t out_stride0,
    bool per_row_exp,
    int64_t padding_idx,
    cudaStream_t stream);

// ---------------------------------------------------------------------------
// Inference Epilogues & cuBLAS FP16->FP32 Launcher (epilogue.cu)
// ---------------------------------------------------------------------------

cudaError_t accumulate_ldexp_2d(
    const float* c_fp32,
    const int16_t* ea,
    float* acc_fp32,
    int64_t M,
    int64_t N,
    cudaStream_t stream);

// When eb == nullptr, uses ea[m] + eb_scalar with zero eb HBM reads and full BF16 overflow immunity.
// When eb != nullptr && eb_is_scalar, reads 1-element device scalar *eb (CUDA-Graph safe, zero ea.add_).
// Returns cudaErrorInvalidValue if M < 0 || Nc < 0, if eb != nullptr && eb_scalar != 0,
// or if eb == nullptr && eb_is_scalar.
cudaError_t epilogue_ldexp_2d(
    const float* c_fp32,
    const int16_t* ea,
    const int16_t* eb,
    const __nv_bfloat16* bias,
    int64_t bias_sm,
    int64_t bias_sn,
    __nv_bfloat16* out,
    int64_t M,
    int64_t Nc,
    int64_t out_sm,
    int64_t out_sn,
    float alpha,
    float beta,
    cudaStream_t stream,
    int eb_scalar = 0,
    bool eb_is_scalar = false);

// Exact FP32 output epilogue: out_f32[m, n] = ldexpf(c * alpha, ea[m] + ew) + bias.
// Supports eb == nullptr (eb_scalar), eb != nullptr && eb_is_scalar (*eb), or per-col eb[n].
// Supports in-place execution (c_fp32 == out_f32) when contiguous: out_sn == 1 && (M <= 1 || out_sm == Nc).
// Returns cudaErrorInvalidValue if M < 0 || Nc < 0, if both bias_bf16 and bias_f32 are non-null,
// if eb != nullptr && eb_scalar != 0, if eb == nullptr && eb_is_scalar,
// or if in-place stride preconditions are violated.
cudaError_t epilogue_ldexp_2d_f32(
    const float* c_fp32,
    const int16_t* ea,
    const int16_t* eb,
    const __nv_bfloat16* bias_bf16,
    const float* bias_f32,
    float* out_f32,
    int64_t M,
    int64_t Nc,
    int64_t out_sm,
    int64_t out_sn,
    float alpha,
    cudaStream_t stream,
    int eb_scalar = 0,
    bool eb_is_scalar = false);

// Fused FP32 GEMM ldexp epilogue + gated activation (0 = SiLU, 1 = GeLU-tanh) + FP16 row packing.
// Eliminates epilogue_ldexp_2d + act_and_mul + quantize_rows HBM roundtrips in one kernel.
// Register-cached 1-pass for D <= 4096 (256t) and 4096 < D <= 24576 (1024t),
// 2-pass L2-friendly fallback for D > 24576 or unaligned D.
cudaError_t epilogue_act_mul_pack_f32(
    const float* c_fp32,          // [M, 2*D] contiguous FP32 GEMM output (gate | up)
    const int16_t* ea,            // [M] input row exponent
    const int16_t* eb,            // nullptr (uses eb_scalar) OR [1] (device scalar) OR [2*D] (per-row)
    int eb_len,                   // 0 (use eb_scalar), 1 (device scalar *eb), or 2*D (per-row eb[col])
    int eb_scalar,                // used iff eb == nullptr
    __half* y16_out,              // [M, D] packed FP16 activation for down_proj!
    int16_t* e_inv_out,           // [M] row exponent for down_proj!
    int64_t M,
    int64_t D,
    int act_type,                 // 0 = SiLU, 1 = GeLU-tanh
    int target_exp,
    cudaStream_t stream);

cudaError_t epilogue_ldexp_3d(
    const float* c_fp32,
    const int16_t* ea,
    int64_t ea_sb,
    const int16_t* eb,
    int64_t eb_sb,
    const __nv_bfloat16* bias,
    int64_t bias_sb,
    int64_t bias_sm,
    int64_t bias_sn,
    __nv_bfloat16* out,
    int64_t Bc,
    int64_t M,
    int64_t Nc,
    int64_t out_sb,
    int64_t out_sm,
    int64_t out_sn,
    float alpha,
    float beta,
    cudaStream_t stream);

cublasStatus_t cublas_gemm_16f_to_32f(
    cublasHandle_t handle,
    bool b_is_row_major,
    bool a_is_row_major,
    int64_t M,
    int64_t N,
    int64_t K,
    const __half* b_ptr,
    int64_t ldb,
    const __half* a_ptr,
    int64_t lda,
    float* c_ptr,
    int64_t ldc,
    float alpha = 1.0f);

}  // namespace v0_4
}  // namespace core
}  // namespace volta_bf16
