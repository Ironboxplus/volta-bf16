#pragma once

// volta-bf16/core/train_kernels.cuh — Training & standalone-wheel-only CUDA kernel launchers.
// Strictly zero PyTorch/ATen/Python deps; isolated from inference core (kernels.cuh).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace volta_bf16 {
namespace core {
inline namespace v0_4 {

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

// Populates all 256 E4M3FN, 256 E5M2, 16 E2M1, and 256 E8M0 unpacked entries on GPU.
cudaError_t test_swar_unpack_tables(
    __half* e4m3_out,
    __half* e5m2_out,
    __half* e2m1_out,
    float* e8m0_out,
    cudaStream_t stream);

// Exercises format.cuh BF16 helpers (bf16_ldexp_3step, fast_ldexp_bf16,
// f32x2_to_bf16x2_rn, bf16_u4_max_abs, bf16_u4_scan_max_and_nf,
// bf16_combine_max_nf, bf16_packed_to_row_exp, bf16_prepare_cold_scale,
// bf16_u4_scale_single_mul) on GPU with runtime inputs.
cudaError_t test_format_bf16_helpers(
    const float* ldexp_in_f32,
    const int32_t* ldexp_exp_i32,
    float* ldexp_out_f32,
    float* fast_ldexp_out_f32,
    int64_t n_ldexp,
    const __nv_bfloat16* vec_in_bf16,
    const int32_t* target_exps,
    __half* out_fp16,
    int16_t* out_exp_i16,
    float* out_inv_s_f32,
    uint32_t* out_max_abs_u32,
    uint32_t* out_packed_u32,
    int64_t n_vec,
    const uint32_t* f32_pair_bits_in,
    uint32_t* bf16x2_bits_out,
    int64_t n_pairs,
    cudaStream_t stream);

}  // namespace v0_4
}  // namespace core
}  // namespace volta_bf16
