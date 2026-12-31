// volta-bf16/core/act_pack.cu — Inference activation row quantization (out-of-place & in-place).
// Strictly zero PyTorch/ATen/Python deps; compiles standalone for sm_70 + sm_75 with 0/0 spills.

#include "format.cuh"
#include "kernels.cuh"

#include <cstdint>
#include <cstring>

namespace volta_bf16 {
namespace core {
namespace {

// ============================================================================
// 1. quantize_rows (2D and 3D): BF16 -> (FP16 contiguous, int16 e_inv)
// ============================================================================

__global__ void __launch_bounds__(256) quantize_rows_vec_kernel(
    const __nv_bfloat16* __restrict__ x,
    __half* __restrict__ y,
    int16_t* __restrict__ e_inv_out,
    int64_t R,
    int64_t K,
    int64_t sx0,
    int64_t sy0,
    int target_exp) {
  const int64_t row = blockIdx.x;
  if (row >= R) return;
  const uint4* xr = reinterpret_cast<const uint4*>(x + row * sx0);
  uint4* yr = reinterpret_cast<uint4*>(y + row * sy0);
  const int64_t K8 = K >> 3;

  float amax = 0.f;
  for (int64_t i = threadIdx.x; i < K8; i += blockDim.x) {
    const uint4 v = __ldg(xr + i);
    amax = fmax_finite_bf16x2(amax, v.x);
    amax = fmax_finite_bf16x2(amax, v.y);
    amax = fmax_finite_bf16x2(amax, v.z);
    amax = fmax_finite_bf16x2(amax, v.w);
  }

  __shared__ float smem[32];
  amax = block_max_f32(amax, smem);

  const int e_inv = compute_scale_exp(amax, target_exp);
  if (threadIdx.x == 0) {
    e_inv_out[row] = static_cast<int16_t>(e_inv);
  }
  const int shift = -e_inv;

  for (int64_t i = threadIdx.x; i < K8; i += blockDim.x) {
    const uint4 v = __ldg(xr + i);
    uint4 out_v;
    out_v.x = bf16x2_ldexp_to_half2_bits(v.x, shift);
    out_v.y = bf16x2_ldexp_to_half2_bits(v.y, shift);
    out_v.z = bf16x2_ldexp_to_half2_bits(v.z, shift);
    out_v.w = bf16x2_ldexp_to_half2_bits(v.w, shift);
    yr[i] = out_v;
  }
}

__global__ void __launch_bounds__(256) quantize_rows_general_kernel(
    const __nv_bfloat16* __restrict__ x,
    __half* __restrict__ y,
    int16_t* __restrict__ e_inv_out,
    int64_t R,
    int64_t K,
    int64_t sx0,
    int64_t sx1,
    int64_t sy0,
    int target_exp) {
  const int64_t row = blockIdx.x;
  if (row >= R) return;
  const __nv_bfloat16* xr = x + row * sx0;
  __half* yr = y + row * sy0;

  float amax = 0.f;
  for (int64_t k = threadIdx.x; k < K; k += blockDim.x) {
    const float f = __bfloat162float(xr[k * sx1]);
    if (is_finite_f32(f)) amax = fmaxf(amax, fabsf(f));
  }

  __shared__ float smem[32];
  amax = block_max_f32(amax, smem);

  const int e_inv = compute_scale_exp(amax, target_exp);
  if (threadIdx.x == 0) {
    e_inv_out[row] = static_cast<int16_t>(e_inv);
  }
  const int shift = -e_inv;

  for (int64_t k = threadIdx.x; k < K; k += blockDim.x) {
    yr[k] = bf16_ldexp_to_half(xr[k * sx1], shift);
  }
}

__global__ void __launch_bounds__(256) quantize_rows_3d_kernel(
    const __nv_bfloat16* __restrict__ x,
    __half* __restrict__ y,
    int16_t* __restrict__ e_inv_out,
    int64_t B,
    int64_t R,
    int64_t K,
    int64_t sxb,
    int64_t sxr,
    int64_t sxk,
    int target_exp) {
  const int64_t idx = blockIdx.x;
  if (idx >= B * R) return;
  const int64_t b = idx / R;
  const int64_t r = idx % R;
  const __nv_bfloat16* xr = x + b * sxb + r * sxr;
  __half* yr = y + idx * K;

  const bool fast = (sxk == 1) && ((K & 7) == 0) && is_aligned16(xr) && is_aligned16(yr);
  __shared__ float smem[32];

  if (fast) {
    const uint4* xv = reinterpret_cast<const uint4*>(xr);
    uint4* yv = reinterpret_cast<uint4*>(yr);
    const int64_t K8 = K >> 3;
    float amax = 0.f;
    for (int64_t i = threadIdx.x; i < K8; i += blockDim.x) {
      const uint4 v = __ldg(xv + i);
      amax = fmax_finite_bf16x2(amax, v.x);
      amax = fmax_finite_bf16x2(amax, v.y);
      amax = fmax_finite_bf16x2(amax, v.z);
      amax = fmax_finite_bf16x2(amax, v.w);
    }
    amax = block_max_f32(amax, smem);
    const int e_inv = compute_scale_exp(amax, target_exp);
    if (threadIdx.x == 0) e_inv_out[idx] = static_cast<int16_t>(e_inv);
    const int shift = -e_inv;
    for (int64_t i = threadIdx.x; i < K8; i += blockDim.x) {
      const uint4 v = __ldg(xv + i);
      uint4 out_v;
      out_v.x = bf16x2_ldexp_to_half2_bits(v.x, shift);
      out_v.y = bf16x2_ldexp_to_half2_bits(v.y, shift);
      out_v.z = bf16x2_ldexp_to_half2_bits(v.z, shift);
      out_v.w = bf16x2_ldexp_to_half2_bits(v.w, shift);
      yv[i] = out_v;
    }
  } else {
    float amax = 0.f;
    for (int64_t k = threadIdx.x; k < K; k += blockDim.x) {
      const float f = __bfloat162float(xr[k * sxk]);
      if (is_finite_f32(f)) amax = fmaxf(amax, fabsf(f));
    }
    amax = block_max_f32(amax, smem);
    const int e_inv = compute_scale_exp(amax, target_exp);
    if (threadIdx.x == 0) e_inv_out[idx] = static_cast<int16_t>(e_inv);
    const int shift = -e_inv;
    for (int64_t k = threadIdx.x; k < K; k += blockDim.x) {
      yr[k] = bf16_ldexp_to_half(xr[k * sxk], shift);
    }
  }
}

// ============================================================================
// 2. quantize_rows_folded: quantize x[r, k] * 2^{col_exp[k]} along rows
// ============================================================================

__device__ __forceinline__ int max_folded_exp_pair(int cur_max, uint32_t b2_bits, uint32_t e2_bits) {
  const float2 f = bf16x2_bits_to_f2(b2_bits);
  const int16_t e0 = static_cast<int16_t>(e2_bits & 0xFFFFu);
  const int16_t e1 = static_cast<int16_t>(e2_bits >> 16);
  const float ax = fabsf(f.x);
  if (ax > 0.f && is_finite_f32(ax)) {
    cur_max = max(cur_max, frexp_exp_pos_finite(ax) + static_cast<int>(e0));
  }
  const float ay = fabsf(f.y);
  if (ay > 0.f && is_finite_f32(ay)) {
    cur_max = max(cur_max, frexp_exp_pos_finite(ay) + static_cast<int>(e1));
  }
  return cur_max;
}

__device__ __forceinline__ uint32_t folded_pair_to_half2_bits(
    uint32_t b2_bits, uint32_t e2_bits, int e_inv) {
  const float2 f = bf16x2_bits_to_f2(b2_bits);
  const int s0 = static_cast<int>(static_cast<int16_t>(e2_bits & 0xFFFFu)) - e_inv;
  const int s1 = static_cast<int>(static_cast<int16_t>(e2_bits >> 16)) - e_inv;
  const __half2 h2 = __floats2half2_rn(ldexpf(f.x, s0), ldexpf(f.y, s1));
  uint32_t out_bits;
  std::memcpy(&out_bits, &h2, sizeof(out_bits));
  return out_bits;
}

__global__ void __launch_bounds__(256) quantize_rows_folded_vec_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int16_t* __restrict__ col_exp,
    __half* __restrict__ y,
    int16_t* __restrict__ e_inv_out,
    int64_t R,
    int64_t K,
    int64_t sx0,
    int64_t sy0,
    int target_exp) {
  const int64_t row = blockIdx.x;
  if (row >= R) return;
  const uint4* xr = reinterpret_cast<const uint4*>(x + row * sx0);
  const uint4* ce = reinterpret_cast<const uint4*>(col_exp);
  uint4* yr = reinterpret_cast<uint4*>(y + row * sy0);
  const int64_t K8 = K >> 3;

  int max_exp = kNegInfExp;
  for (int64_t i = threadIdx.x; i < K8; i += blockDim.x) {
    const uint4 v = __ldg(xr + i);
    const uint4 ev = __ldg(ce + i);
    max_exp = max_folded_exp_pair(max_exp, v.x, ev.x);
    max_exp = max_folded_exp_pair(max_exp, v.y, ev.y);
    max_exp = max_folded_exp_pair(max_exp, v.z, ev.z);
    max_exp = max_folded_exp_pair(max_exp, v.w, ev.w);
  }

  __shared__ int smem[32];
  max_exp = block_max_i32(max_exp, smem);
  const int e_inv = (max_exp > kNegInfExp) ? (max_exp - target_exp) : 0;
  if (threadIdx.x == 0) {
    e_inv_out[row] = static_cast<int16_t>(e_inv);
  }

  for (int64_t i = threadIdx.x; i < K8; i += blockDim.x) {
    const uint4 v = __ldg(xr + i);
    const uint4 ev = __ldg(ce + i);
    uint4 out_v;
    out_v.x = folded_pair_to_half2_bits(v.x, ev.x, e_inv);
    out_v.y = folded_pair_to_half2_bits(v.y, ev.y, e_inv);
    out_v.z = folded_pair_to_half2_bits(v.z, ev.z, e_inv);
    out_v.w = folded_pair_to_half2_bits(v.w, ev.w, e_inv);
    yr[i] = out_v;
  }
}

__global__ void __launch_bounds__(256) quantize_rows_folded_general_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int16_t* __restrict__ col_exp,
    __half* __restrict__ y,
    int16_t* __restrict__ e_inv_out,
    int64_t R,
    int64_t K,
    int64_t sx0,
    int64_t sx1,
    int64_t sy0,
    int target_exp) {
  const int64_t row = blockIdx.x;
  if (row >= R) return;
  const __nv_bfloat16* xr = x + row * sx0;
  __half* yr = y + row * sy0;

  int max_exp = kNegInfExp;
  for (int64_t k = threadIdx.x; k < K; k += blockDim.x) {
    const float ax = fabsf(__bfloat162float(xr[k * sx1]));
    if (ax > 0.f && is_finite_f32(ax)) {
      max_exp = max(max_exp, frexp_exp_pos_finite(ax) + static_cast<int>(col_exp[k]));
    }
  }

  __shared__ int smem[32];
  max_exp = block_max_i32(max_exp, smem);
  const int e_inv = (max_exp > kNegInfExp) ? (max_exp - target_exp) : 0;
  if (threadIdx.x == 0) {
    e_inv_out[row] = static_cast<int16_t>(e_inv);
  }

  for (int64_t k = threadIdx.x; k < K; k += blockDim.x) {
    const int shift = static_cast<int>(col_exp[k]) - e_inv;
    yr[k] = bf16_ldexp_to_half(xr[k * sx1], shift);
  }
}

// ============================================================================
// 3. row_exp_only_kernel (for sm_75 fused GEMM)
// ============================================================================

__global__ void __launch_bounds__(128) row_exp_only_vec_kernel(
    const __nv_bfloat16* __restrict__ x,
    int16_t* __restrict__ e_inv_out,
    int64_t M,
    int64_t K,
    int64_t ld,
    int target_exp) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (row >= M) return;
  const uint4* xr = reinterpret_cast<const uint4*>(x + row * ld);
  const int64_t K8 = K >> 3;
  float amax = 0.f;
  for (int64_t i = lane; i < K8; i += 32) {
    const uint4 v = __ldg(xr + i);
    amax = fmax_finite_bf16x2(amax, v.x);
    amax = fmax_finite_bf16x2(amax, v.y);
    amax = fmax_finite_bf16x2(amax, v.z);
    amax = fmax_finite_bf16x2(amax, v.w);
  }
  amax = warp_max_f32(amax);
  if (lane == 0) {
    e_inv_out[row] = static_cast<int16_t>(compute_scale_exp(amax, target_exp));
  }
}

// ============================================================================
// 4. quantize_rows_inplace (1-pass register-cached K<=4096, 2-pass K>4096/unaligned)
//    1 CTA (256t) per row, CUDA-Graph safe via optional GPU active_rows_ptr.
// ============================================================================

template <int CACHE_VECS>
__global__ void __launch_bounds__(256) quantize_rows_inplace_1pass_kernel(
    uint4* __restrict__ buf,
    int16_t* __restrict__ e_inv_out,
    int64_t max_rows,
    int64_t K8,
    int64_t stride08,
    const int32_t* __restrict__ active_rows_ptr,
    int target_exp) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= max_rows) return;
  if (active_rows_ptr != nullptr &&
      row >= static_cast<int64_t>(__ldg(active_rows_ptr))) {
    return;
  }

  uint4* row_ptr = buf + row * stride08;
  const int64_t idx0 = static_cast<int64_t>(threadIdx.x);
  uint4 r0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 r1 = make_uint4(0u, 0u, 0u, 0u);
  float amax = 0.0f;

  if (idx0 < K8) {
    r0 = row_ptr[idx0];
    amax = fmax_finite_bf16x2(amax, r0.x);
    amax = fmax_finite_bf16x2(amax, r0.y);
    amax = fmax_finite_bf16x2(amax, r0.z);
    amax = fmax_finite_bf16x2(amax, r0.w);
  }
  if constexpr (CACHE_VECS == 2) {
    const int64_t idx1 = idx0 + 256;
    if (idx1 < K8) {
      r1 = row_ptr[idx1];
      amax = fmax_finite_bf16x2(amax, r1.x);
      amax = fmax_finite_bf16x2(amax, r1.y);
      amax = fmax_finite_bf16x2(amax, r1.z);
      amax = fmax_finite_bf16x2(amax, r1.w);
    }
  }

  __shared__ float smem[32];
  amax = block_max_f32(amax, smem);
  const int e_inv = compute_scale_exp(amax, target_exp);
  if (threadIdx.x == 0) {
    e_inv_out[row] = static_cast<int16_t>(e_inv);
  }
  const int shift = -e_inv;

  if (idx0 < K8) {
    uint4 out0;
    out0.x = bf16x2_ldexp_to_half2_bits(r0.x, shift);
    out0.y = bf16x2_ldexp_to_half2_bits(r0.y, shift);
    out0.z = bf16x2_ldexp_to_half2_bits(r0.z, shift);
    out0.w = bf16x2_ldexp_to_half2_bits(r0.w, shift);
    row_ptr[idx0] = out0;
  }
  if constexpr (CACHE_VECS == 2) {
    const int64_t idx1 = idx0 + 256;
    if (idx1 < K8) {
      uint4 out1;
      out1.x = bf16x2_ldexp_to_half2_bits(r1.x, shift);
      out1.y = bf16x2_ldexp_to_half2_bits(r1.y, shift);
      out1.z = bf16x2_ldexp_to_half2_bits(r1.z, shift);
      out1.w = bf16x2_ldexp_to_half2_bits(r1.w, shift);
      row_ptr[idx1] = out1;
    }
  }
}

__global__ void __launch_bounds__(256) quantize_rows_inplace_2pass_vec_kernel(
    uint4* __restrict__ buf,
    int16_t* __restrict__ e_inv_out,
    int64_t max_rows,
    int64_t K8,
    int64_t stride08,
    const int32_t* __restrict__ active_rows_ptr,
    int target_exp) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= max_rows) return;
  if (active_rows_ptr != nullptr &&
      row >= static_cast<int64_t>(__ldg(active_rows_ptr))) {
    return;
  }

  uint4* row_ptr = buf + row * stride08;
  float amax = 0.0f;
  for (int64_t i = threadIdx.x; i < K8; i += blockDim.x) {
    const uint4 v = row_ptr[i];
    amax = fmax_finite_bf16x2(amax, v.x);
    amax = fmax_finite_bf16x2(amax, v.y);
    amax = fmax_finite_bf16x2(amax, v.z);
    amax = fmax_finite_bf16x2(amax, v.w);
  }

  __shared__ float smem[32];
  amax = block_max_f32(amax, smem);
  const int e_inv = compute_scale_exp(amax, target_exp);
  if (threadIdx.x == 0) {
    e_inv_out[row] = static_cast<int16_t>(e_inv);
  }
  const int shift = -e_inv;

  for (int64_t i = threadIdx.x; i < K8; i += blockDim.x) {
    const uint4 v = row_ptr[i];
    uint4 out_v;
    out_v.x = bf16x2_ldexp_to_half2_bits(v.x, shift);
    out_v.y = bf16x2_ldexp_to_half2_bits(v.y, shift);
    out_v.z = bf16x2_ldexp_to_half2_bits(v.z, shift);
    out_v.w = bf16x2_ldexp_to_half2_bits(v.w, shift);
    row_ptr[i] = out_v;
  }
}

__global__ void __launch_bounds__(256) quantize_rows_inplace_2pass_general_kernel(
    uint16_t* __restrict__ buf,
    int16_t* __restrict__ e_inv_out,
    int64_t max_rows,
    int64_t K,
    int64_t stride0,
    const int32_t* __restrict__ active_rows_ptr,
    int target_exp) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= max_rows) return;
  if (active_rows_ptr != nullptr &&
      row >= static_cast<int64_t>(__ldg(active_rows_ptr))) {
    return;
  }

  uint16_t* row_ptr = buf + row * stride0;
  float amax = 0.0f;
  for (int64_t k = threadIdx.x; k < K; k += blockDim.x) {
    const float f = bf16_to_f32_fast(row_ptr[k]);
    if (is_finite_f32(f)) amax = fmaxf(amax, fabsf(f));
  }

  __shared__ float smem[32];
  amax = block_max_f32(amax, smem);
  const int e_inv = compute_scale_exp(amax, target_exp);
  if (threadIdx.x == 0) {
    e_inv_out[row] = static_cast<int16_t>(e_inv);
  }
  const int shift = -e_inv;

  for (int64_t k = threadIdx.x; k < K; k += blockDim.x) {
    const float f = bf16_to_f32_fast(row_ptr[k]);
    const __half h = __float2half_rn(ldexpf(f, shift));
    uint16_t out_bits;
    std::memcpy(&out_bits, &h, sizeof(out_bits));
    row_ptr[k] = out_bits;
  }
}

}  // namespace

// ============================================================================
// Pure C++ CUDA Host Launchers (namespace volta_bf16::core)
// ============================================================================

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
    cudaStream_t stream) {
  if (R <= 0) return cudaSuccess;
  if (K <= 0) {
    return cudaMemsetAsync(e_inv_out, 0, static_cast<size_t>(R) * sizeof(int16_t), stream);
  }
  const bool vec_ok = (sx1 == 1) && ((K & 7) == 0) && ((sx0 & 7) == 0) && ((sy0 & 7) == 0) &&
                      is_aligned16(x) && is_aligned16(y);
  if (vec_ok) {
    quantize_rows_vec_kernel<<<static_cast<unsigned>(R), 256, 0, stream>>>(
        x, y, e_inv_out, R, K, sx0, sy0, target_exp);
  } else {
    quantize_rows_general_kernel<<<static_cast<unsigned>(R), 256, 0, stream>>>(
        x, y, e_inv_out, R, K, sx0, sx1, sy0, target_exp);
  }
  return cudaGetLastError();
}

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
    cudaStream_t stream) {
  if (B <= 0 || R <= 0) return cudaSuccess;
  if (K <= 0) {
    return cudaMemsetAsync(e_inv_out, 0, static_cast<size_t>(B * R) * sizeof(int16_t), stream);
  }
  quantize_rows_3d_kernel<<<static_cast<unsigned>(B * R), 256, 0, stream>>>(
      x, y, e_inv_out, B, R, K, sxb, sxr, sxk, target_exp);
  return cudaGetLastError();
}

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
    cudaStream_t stream) {
  if (R <= 0) return cudaSuccess;
  if (K <= 0) {
    return cudaMemsetAsync(e_inv_out, 0, static_cast<size_t>(R) * sizeof(int16_t), stream);
  }
  const bool vec_ok = (sx1 == 1) && ((K & 7) == 0) && ((sx0 & 7) == 0) && ((sy0 & 7) == 0) &&
                      is_aligned16(x) && is_aligned16(col_exp) && is_aligned16(y);
  if (vec_ok) {
    quantize_rows_folded_vec_kernel<<<static_cast<unsigned>(R), 256, 0, stream>>>(
        x, col_exp, y, e_inv_out, R, K, sx0, sy0, target_exp);
  } else {
    quantize_rows_folded_general_kernel<<<static_cast<unsigned>(R), 256, 0, stream>>>(
        x, col_exp, y, e_inv_out, R, K, sx0, sx1, sy0, target_exp);
  }
  return cudaGetLastError();
}

cudaError_t row_exp_only(
    const __nv_bfloat16* x,
    int16_t* e_inv_out,
    int64_t M,
    int64_t K,
    int64_t ld,
    int target_exp,
    cudaStream_t stream) {
  if (M <= 0) return cudaSuccess;
  if (K <= 0) {
    return cudaMemsetAsync(e_inv_out, 0, static_cast<size_t>(M) * sizeof(int16_t), stream);
  }
  if ((K & 7) != 0 || (ld & 7) != 0 || !is_aligned16(x)) {
    return cudaErrorInvalidValue;
  }
  constexpr int warps = 4;
  row_exp_only_vec_kernel<<<static_cast<unsigned>((M + warps - 1) / warps), warps * 32, 0, stream>>>(
      x, e_inv_out, M, K, ld, target_exp);
  return cudaGetLastError();
}

cudaError_t quantize_rows_inplace(
    __nv_bfloat16* buf,
    int16_t* e_inv_out,
    int64_t max_rows,
    int64_t K,
    int64_t stride0,
    const int32_t* active_rows_ptr,
    int target_exp,
    cudaStream_t stream) {
  if (max_rows < 0 || K < 0) return cudaErrorInvalidValue;
  if (max_rows > 1 && stride0 < K) return cudaErrorInvalidValue;
  if (max_rows == 0) return cudaSuccess;
  if (K == 0 && active_rows_ptr == nullptr) {
    return cudaMemsetAsync(
        e_inv_out, 0, static_cast<size_t>(max_rows) * sizeof(int16_t), stream);
  }

  const unsigned grid = static_cast<unsigned>(max_rows);
  const bool vec_ok =
      (K > 0) && ((K & 7) == 0) && is_aligned16(buf) &&
      (max_rows <= 1 || (stride0 >= K && (stride0 & 7) == 0));

  if (vec_ok) {
    const int64_t K8 = K >> 3;
    const int64_t stride08 = (max_rows <= 1) ? 0 : (stride0 >> 3);
    if (K8 <= 256) {
      quantize_rows_inplace_1pass_kernel<1><<<grid, 256, 0, stream>>>(
          reinterpret_cast<uint4*>(buf), e_inv_out, max_rows, K8, stride08,
          active_rows_ptr, target_exp);
    } else if (K8 <= 512) {
      quantize_rows_inplace_1pass_kernel<2><<<grid, 256, 0, stream>>>(
          reinterpret_cast<uint4*>(buf), e_inv_out, max_rows, K8, stride08,
          active_rows_ptr, target_exp);
    } else {
      quantize_rows_inplace_2pass_vec_kernel<<<grid, 256, 0, stream>>>(
          reinterpret_cast<uint4*>(buf), e_inv_out, max_rows, K8, stride08,
          active_rows_ptr, target_exp);
    }
  } else {
    quantize_rows_inplace_2pass_general_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<uint16_t*>(buf), e_inv_out, max_rows, K, stride0,
        active_rows_ptr, target_exp);
  }
  return cudaGetLastError();
}

}  // namespace core
}  // namespace volta_bf16
