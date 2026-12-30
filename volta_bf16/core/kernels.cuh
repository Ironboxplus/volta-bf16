#pragma once

// volta-bf16/core/kernels.cuh — Pure C++ CUDA kernel launchers (zero PyTorch/ATen/Python deps).
// Designed for direct standalone compilation into downstream runtimes (e.g. vllm-v100)
// without any PyTorch dispatcher registration or wheel dependency.

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace volta_bf16 {
namespace core {

// ---------------------------------------------------------------------------
// Quantization (BF16 -> FP16 + signed int16 exponent)
// ---------------------------------------------------------------------------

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

// Caller provides col_max_ws of at least K int32_t elements (initialized internally).
cudaError_t quantize_cols(
    const __nv_bfloat16* x,
    const int16_t* row_exp,
    __half* y,
    int16_t* e_inv_out,
    int32_t* col_max_ws,
    int64_t R,
    int64_t K,
    int64_t sx0,
    int64_t sx1,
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

// ---------------------------------------------------------------------------
// Load-time lossless-audited packing (in-place safe, zero host sync)
// ---------------------------------------------------------------------------

// Supports in-place: y == reinterpret_cast<__half*>(const_cast<__nv_bfloat16*>(x)).
// Caller provides max_bits_ws (1 uint32_t element), tensor_exp_out (1 int16_t),
// and loss_count_out (1 uint64_t).
cudaError_t pack_tensor_bf16_to_fp16_audit(
    const __nv_bfloat16* x,
    __half* y,
    int16_t* tensor_exp_out,
    uint64_t* loss_count_out,
    uint32_t* max_bits_ws,
    int64_t numel,
    int target_exp,
    cudaStream_t stream);

// Supports in-place when sx1 == 1, sx0 == sy0, and (R <= 1 || sx0 >= K):
//   y == reinterpret_cast<__half*>(const_cast<__nv_bfloat16*>(x)).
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

// ---------------------------------------------------------------------------
// Packed FP16 embedding lookup -> bit-exact BF16 rows
// ---------------------------------------------------------------------------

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
// Accumulation, ldexp epilogues, skinny FMA GEMM, and cuBLAS FP16->FP32 GEMM
// ---------------------------------------------------------------------------

cudaError_t accumulate_ldexp_2d(
    const float* c_fp32,
    const int16_t* ea,
    float* acc_fp32,
    int64_t M,
    int64_t N,
    cudaStream_t stream);

// When eb == nullptr, uses ea[m] + eb_scalar with zero eb HBM reads and full BF16 overflow immunity.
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
    int eb_scalar = 0);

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

cudaError_t bf16_skinny_gemm(
    const __nv_bfloat16* a,
    int64_t lda,
    const __nv_bfloat16* w_nk,
    int64_t ldw,
    const __nv_bfloat16* bias,
    int64_t bias_sm,
    int64_t bias_sn,
    __nv_bfloat16* out,
    int64_t out_sm,
    int64_t out_sn,
    int64_t M,
    int64_t N,
    int64_t K,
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

// ---------------------------------------------------------------------------
// SDPA helpers
// ---------------------------------------------------------------------------

cudaError_t head_amax(
    const __nv_bfloat16* x,
    float* amax_out,
    int64_t B,
    int64_t H,
    int64_t S,
    int64_t D,
    int64_t sb,
    int64_t sh,
    int64_t ss,
    int64_t sd,
    cudaStream_t stream);

cudaError_t head_amax(
    const __half* x,
    float* amax_out,
    int64_t B,
    int64_t H,
    int64_t S,
    int64_t D,
    int64_t sb,
    int64_t sh,
    int64_t ss,
    int64_t sd,
    cudaStream_t stream);

cudaError_t head_scale_cast(
    const __nv_bfloat16* x,
    const int32_t* exp_i32,
    __half* out,
    int64_t B,
    int64_t H,
    int64_t S,
    int64_t D,
    int64_t sb,
    int64_t sh,
    int64_t ss,
    int64_t sd,
    cudaStream_t stream);

cudaError_t head_scale_cast(
    const __half* x,
    const int32_t* exp_i32,
    __nv_bfloat16* out,
    int64_t B,
    int64_t H,
    int64_t S,
    int64_t D,
    int64_t sb,
    int64_t sh,
    int64_t ss,
    int64_t sd,
    cudaStream_t stream);

cudaError_t head_scale_cast(
    const __half* x,
    const int32_t* exp_i32,
    __half* out,
    int64_t B,
    int64_t H,
    int64_t S,
    int64_t D,
    int64_t sb,
    int64_t sh,
    int64_t ss,
    int64_t sd,
    cudaStream_t stream);

cudaError_t head_scale_cast(
    const __nv_bfloat16* x,
    const int32_t* exp_i32,
    __nv_bfloat16* out,
    int64_t B,
    int64_t H,
    int64_t S,
    int64_t D,
    int64_t sb,
    int64_t sh,
    int64_t ss,
    int64_t sd,
    cudaStream_t stream);

cudaError_t sdpa_check_sticky(
    const float* amax_q,
    const float* amax_k,
    const int32_t* eq,
    const int32_t* ek,
    int32_t* sticky_flag,
    int64_t n,
    int32_t limit,
    cudaStream_t stream);

// ---------------------------------------------------------------------------
// Hardware SWAR PRMT self-test table generator
// ---------------------------------------------------------------------------

// Populates all 256 E4M3FN, 256 E5M2, 16 E2M1, and 256 E8M0 unpacked entries on GPU.
cudaError_t test_swar_unpack_tables(
    __half* e4m3_out,
    __half* e5m2_out,
    __half* e2m1_out,
    float* e8m0_out,
    cudaStream_t stream);

}  // namespace core
}  // namespace volta_bf16
