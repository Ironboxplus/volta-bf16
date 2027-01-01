// volta-bf16/core/act_pack.cu — Inference activation row quantization (out-of-place & in-place).
// Strictly zero PyTorch/ATen/Python deps; compiles standalone for sm_70 + sm_75 with 0/0 spills.

#include "format.cuh"
#include "kernels.cuh"

#include <cstdint>
#include <cstring>

namespace volta_bf16 {
namespace core {
inline namespace v0_4 {
namespace {

// ============================================================================
// Shared vector quantization helpers (fast single-mul + exact 3-step ldexp)
// ============================================================================

__device__ __forceinline__ float bf16_u4_fmax_finite(float amax, const uint4& v) {
  amax = fmax_finite_bf16x2(amax, v.x);
  amax = fmax_finite_bf16x2(amax, v.y);
  amax = fmax_finite_bf16x2(amax, v.z);
  amax = fmax_finite_bf16x2(amax, v.w);
  return amax;
}

__device__ __forceinline__ uint4 bf16_u4_shift_to_half8(
    const uint4& raw, int shift, bool fast_shift, float s_fast) {
  if (fast_shift) {
    return bf16_u4_scale_single_mul(raw, s_fast);
  }
  auto cvt2 = [&](uint32_t w) -> uint32_t {
    const float f0 = __uint_as_float((w & 0xFFFFu) << 16);
    const float f1 = __uint_as_float(w & 0xFFFF0000u);
    const __half2 h = __floats2half2_rn(
        bf16_ldexp_3step(f0, shift),
        bf16_ldexp_3step(f1, shift));
    uint32_t out;
    std::memcpy(&out, &h, sizeof(out));
    return out;
  };
  return make_uint4(cvt2(raw.x), cvt2(raw.y), cvt2(raw.z), cvt2(raw.w));
}

// ============================================================================
// 1. quantize_rows (2D and 3D): BF16 -> (FP16 contiguous, int16 e_inv)
// ============================================================================

// Register-cached 1-pass activation quantization for K <= 4096 (aligned, sx1 == 1).
template <int THREADS, int CACHE_VECS>
__global__ void __launch_bounds__(THREADS) quantize_rows_1pass_kernel(
    const uint4* __restrict__ x,
    uint4* __restrict__ y,
    int16_t* __restrict__ e_inv_out,
    int64_t R,
    int32_t K8,
    int64_t sx08,
    int64_t sy08,
    int target_exp) {
  static_assert(THREADS >= 32 && (THREADS % 32) == 0 && THREADS <= 1024);
  constexpr int NWARPS = THREADS / 32;
  static_assert((NWARPS & (NWARPS - 1)) == 0);

  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= R) return;
  const uint4* xr = x + row * sx08;
  uint4* yr = y + row * sy08;
  const int tid = static_cast<int>(threadIdx.x);

  uint4 r[CACHE_VECS];
  float amax = 0.0f;
#pragma unroll
  for (int c = 0; c < CACHE_VECS; ++c) {
    const int idx = tid + c * THREADS;
    if (idx < K8) {
      r[c] = __ldg(xr + idx);
      amax = bf16_u4_fmax_finite(amax, r[c]);
    }
  }

  amax = warp_max_f32(amax);
  if constexpr (THREADS > 32) {
    __shared__ float smem[NWARPS];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) smem[warp] = amax;
    __syncthreads();
    if (warp == 0) {
      float v = (lane < NWARPS) ? smem[lane] : 0.0f;
#pragma unroll
      for (int off = NWARPS >> 1; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
      }
      if (lane == 0) smem[0] = v;
    }
    __syncthreads();
    amax = smem[0];
  }

  const int e_inv = compute_scale_exp(amax, target_exp);
  if (tid == 0) {
    e_inv_out[row] = static_cast<int16_t>(e_inv);
  }
  const int shift = -e_inv;
  const bool fast_s = (static_cast<uint32_t>(shift) + 126u) <= 253u;
  const float s_fast = fast_s ? bf16_pow2_f32(shift) : 1.0f;

#pragma unroll
  for (int c = 0; c < CACHE_VECS; ++c) {
    const int idx = tid + c * THREADS;
    if (idx < K8) {
      yr[idx] = bf16_u4_shift_to_half8(r[c], shift, fast_s, s_fast);
    }
  }
}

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
    amax = bf16_u4_fmax_finite(amax, __ldg(xr + i));
  }

  __shared__ float smem[32];
  amax = block_max_f32(amax, smem);

  const int e_inv = compute_scale_exp(amax, target_exp);
  if (threadIdx.x == 0) {
    e_inv_out[row] = static_cast<int16_t>(e_inv);
  }
  const int shift = -e_inv;
  const bool fast_s = (static_cast<uint32_t>(shift) + 126u) <= 253u;
  const float s_fast = fast_s ? bf16_pow2_f32(shift) : 1.0f;

  for (int64_t i = threadIdx.x; i < K8; i += blockDim.x) {
    yr[i] = bf16_u4_shift_to_half8(__ldg(xr + i), shift, fast_s, s_fast);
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
    yr[k] = __float2half_rn(fast_ldexp_bf16(__bfloat162float(xr[k * sx1]), shift));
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
// 4. quantize_rows_inplace (subwarp/warp K<=1024, 1-pass 256t 1024<K<=4096,
//    1-pass 1024t 4096<K<=24576, 2-pass K>24576/unaligned). CUDA-Graph safe via active_rows_ptr.
// ============================================================================

// Volta ITS-safe subwarp/warp in-place BF16 -> FP16 quantization for K <= 1024.
// Packs 8-16 rows per 256-thread CTA (zero __syncthreads(), zero SMEM, exact half-warp mask).
template <int SUBWARP, int VECS_PER_LANE>
__global__ void __launch_bounds__(256) quantize_rows_inplace_subwarp_kernel(
    uint4* __restrict__ buf,
    int16_t* __restrict__ e_inv_out,
    int64_t max_rows,
    int32_t K8,
    int64_t stride08,
    const int32_t* __restrict__ active_rows_ptr,
    int target_exp) {
  static_assert(SUBWARP == 16 || SUBWARP == 32);
  constexpr int ROWS_PER_CTA = 256 / SUBWARP;
  const int sub_id = static_cast<int>(threadIdx.x) / SUBWARP;
  const int slane = static_cast<int>(threadIdx.x) & (SUBWARP - 1);
  const int64_t row = static_cast<int64_t>(blockIdx.x) * ROWS_PER_CTA + sub_id;
  if (row >= max_rows) return;
  if (active_rows_ptr != nullptr &&
      row >= static_cast<int64_t>(__ldg(active_rows_ptr))) {
    return;
  }

  uint4* row_ptr = buf + row * stride08;
  uint4 r[VECS_PER_LANE];
  float amax = 0.0f;
#pragma unroll
  for (int c = 0; c < VECS_PER_LANE; ++c) {
    const int idx = slane + c * SUBWARP;
    if (idx < K8) {
      r[c] = row_ptr[idx];
      amax = bf16_u4_fmax_finite(amax, r[c]);
    }
  }

  const uint32_t mask = (SUBWARP == 16)
                            ? ((sub_id & 1) ? 0xFFFF0000u : 0x0000FFFFu)
                            : 0xFFFFFFFFu;
#pragma unroll
  for (int off = SUBWARP >> 1; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, off, SUBWARP));
  }

  const int e_inv = compute_scale_exp(amax, target_exp);
  if (slane == 0) {
    e_inv_out[row] = static_cast<int16_t>(e_inv);
  }
  const int shift = -e_inv;
  const bool fast_s = (static_cast<uint32_t>(shift) + 126u) <= 253u;
  const float s_fast = fast_s ? bf16_pow2_f32(shift) : 1.0f;

#pragma unroll
  for (int c = 0; c < VECS_PER_LANE; ++c) {
    const int idx = slane + c * SUBWARP;
    if (idx < K8) {
      row_ptr[idx] = bf16_u4_shift_to_half8(r[c], shift, fast_s, s_fast);
    }
  }
}

template <int CACHE_VECS>
__global__ void __launch_bounds__(1024, 1) quantize_rows_inplace_wide_1pass_kernel(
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
  const int k8_i = static_cast<int>(K8);
  uint4 r[CACHE_VECS];
  float amax = 0.0f;
#pragma unroll
  for (int c = 0; c < CACHE_VECS; ++c) {
    const int idx = static_cast<int>(threadIdx.x) + c * 1024;
    if (idx < k8_i) {
      r[c] = row_ptr[idx];
      amax = bf16_u4_fmax_finite(amax, r[c]);
    }
  }

  __shared__ float smem[32];
  amax = block_max_f32(amax, smem);
  const int e_inv = compute_scale_exp(amax, target_exp);
  if (threadIdx.x == 0) {
    e_inv_out[row] = static_cast<int16_t>(e_inv);
  }
  const int shift = -e_inv;
  const bool fast_s = (static_cast<uint32_t>(shift) + 126u) <= 253u;
  const float s_fast = fast_s ? bf16_pow2_f32(shift) : 1.0f;

#pragma unroll
  for (int c = 0; c < CACHE_VECS; ++c) {
    const int idx = static_cast<int>(threadIdx.x) + c * 1024;
    if (idx < k8_i) {
      row_ptr[idx] = bf16_u4_shift_to_half8(r[c], shift, fast_s, s_fast);
    }
  }
}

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
    amax = bf16_u4_fmax_finite(amax, r0);
  }
  if constexpr (CACHE_VECS == 2) {
    const int64_t idx1 = idx0 + 256;
    if (idx1 < K8) {
      r1 = row_ptr[idx1];
      amax = bf16_u4_fmax_finite(amax, r1);
    }
  }

  __shared__ float smem[32];
  amax = block_max_f32(amax, smem);
  const int e_inv = compute_scale_exp(amax, target_exp);
  if (threadIdx.x == 0) {
    e_inv_out[row] = static_cast<int16_t>(e_inv);
  }
  const int shift = -e_inv;
  const bool fast_s = (static_cast<uint32_t>(shift) + 126u) <= 253u;
  const float s_fast = fast_s ? bf16_pow2_f32(shift) : 1.0f;

  if (idx0 < K8) {
    row_ptr[idx0] = bf16_u4_shift_to_half8(r0, shift, fast_s, s_fast);
  }
  if constexpr (CACHE_VECS == 2) {
    const int64_t idx1 = idx0 + 256;
    if (idx1 < K8) {
      row_ptr[idx1] = bf16_u4_shift_to_half8(r1, shift, fast_s, s_fast);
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
    amax = bf16_u4_fmax_finite(amax, row_ptr[i]);
  }

  __shared__ float smem[32];
  amax = block_max_f32(amax, smem);
  const int e_inv = compute_scale_exp(amax, target_exp);
  if (threadIdx.x == 0) {
    e_inv_out[row] = static_cast<int16_t>(e_inv);
  }
  const int shift = -e_inv;
  const bool fast_s = (static_cast<uint32_t>(shift) + 126u) <= 253u;
  const float s_fast = fast_s ? bf16_pow2_f32(shift) : 1.0f;

  for (int64_t i = threadIdx.x; i < K8; i += blockDim.x) {
    row_ptr[i] = bf16_u4_shift_to_half8(row_ptr[i], shift, fast_s, s_fast);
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
    const __half h = __float2half_rn(fast_ldexp_bf16(f, shift));
    uint16_t out_bits;
    std::memcpy(&out_bits, &h, sizeof(out_bits));
    row_ptr[k] = out_bits;
  }
}

// ============================================================================
// 5. Fused RMSNorm + Pack, Fused Add+RMSNorm + Pack, Fused ActMul + Pack
//    Strict IEEE FP32 math, BF16 intermediate rounding for exact unfused parity,
//    exact int16_t exponent scaling (compute_scale_exp + ldexpf), 0/0 spills.
// ============================================================================

__device__ __forceinline__ float bf16x2_sum_sq(float ss, uint32_t b2_bits) {
  const float2 f = bf16x2_bits_to_f2(b2_bits);
  ss = fmaf(f.x, f.x, ss);
  ss = fmaf(f.y, f.y, ss);
  return ss;
}

__device__ __forceinline__ float bf16_u4_sum_sq(float ss, const uint4& v) {
  ss = bf16x2_sum_sq(ss, v.x);
  ss = bf16x2_sum_sq(ss, v.y);
  ss = bf16x2_sum_sq(ss, v.z);
  ss = bf16x2_sum_sq(ss, v.w);
  return ss;
}

__device__ __forceinline__ uint4 bf16_u4_ldexp_to_half8(const uint4& v, int shift) {
  uint4 out_v;
  out_v.x = bf16x2_ldexp_to_half2_bits(v.x, shift);
  out_v.y = bf16x2_ldexp_to_half2_bits(v.y, shift);
  out_v.z = bf16x2_ldexp_to_half2_bits(v.z, shift);
  out_v.w = bf16x2_ldexp_to_half2_bits(v.w, shift);
  return out_v;
}

__device__ __forceinline__ uint32_t add_bf16x2_bits(uint32_t x2_bits, uint32_t r2_bits) {
  const float2 xf = bf16x2_bits_to_f2(x2_bits);
  const float2 rf = bf16x2_bits_to_f2(r2_bits);
  const __nv_bfloat162 s2 = __floats2bfloat162_rn(xf.x + rf.x, xf.y + rf.y);
  uint32_t out_bits;
  std::memcpy(&out_bits, &s2, sizeof(out_bits));
  return out_bits;
}

__device__ __forceinline__ uint4 add_bf16_u4(const uint4& xv, const uint4& rv) {
  uint4 sv;
  sv.x = add_bf16x2_bits(xv.x, rv.x);
  sv.y = add_bf16x2_bits(xv.y, rv.y);
  sv.z = add_bf16x2_bits(xv.z, rv.z);
  sv.w = add_bf16x2_bits(xv.w, rv.w);
  return sv;
}

template <bool UNIT_OFFSET>
__device__ __forceinline__ uint32_t rmsnorm_bf16x2_bits(
    uint32_t x2_bits, uint32_t w2_bits, float inv) {
  const float2 xf = bf16x2_bits_to_f2(x2_bits);
  const float2 wf = bf16x2_bits_to_f2(w2_bits);
  const float g0 = UNIT_OFFSET ? (1.0f + wf.x) : wf.x;
  const float g1 = UNIT_OFFSET ? (1.0f + wf.y) : wf.y;
  const __nv_bfloat162 y2 = __floats2bfloat162_rn(xf.x * inv * g0, xf.y * inv * g1);
  uint32_t out_bits;
  std::memcpy(&out_bits, &y2, sizeof(out_bits));
  return out_bits;
}

template <bool UNIT_OFFSET>
__device__ __forceinline__ uint4 rmsnorm_bf16_u4(
    const uint4& xv, const uint4& wv, float inv) {
  uint4 yv;
  yv.x = rmsnorm_bf16x2_bits<UNIT_OFFSET>(xv.x, wv.x, inv);
  yv.y = rmsnorm_bf16x2_bits<UNIT_OFFSET>(xv.y, wv.y, inv);
  yv.z = rmsnorm_bf16x2_bits<UNIT_OFFSET>(xv.z, wv.z, inv);
  yv.w = rmsnorm_bf16x2_bits<UNIT_OFFSET>(xv.w, wv.w, inv);
  return yv;
}

template <int ACT_TYPE>
__device__ __forceinline__ uint32_t act_mul_bf16x2_bits(uint32_t g2_bits, uint32_t u2_bits) {
  const float2 gf = bf16x2_bits_to_f2(g2_bits);
  const float2 uf = bf16x2_bits_to_f2(u2_bits);
  const __nv_bfloat162 y2 = __floats2bfloat162_rn(
      apply_act_f32<ACT_TYPE>(gf.x) * uf.x,
      apply_act_f32<ACT_TYPE>(gf.y) * uf.y);
  uint32_t out_bits;
  std::memcpy(&out_bits, &y2, sizeof(out_bits));
  return out_bits;
}

template <int ACT_TYPE>
__device__ __forceinline__ uint4 act_mul_bf16_u4(const uint4& gv, const uint4& uv) {
  uint4 yv;
  yv.x = act_mul_bf16x2_bits<ACT_TYPE>(gv.x, uv.x);
  yv.y = act_mul_bf16x2_bits<ACT_TYPE>(gv.y, uv.y);
  yv.z = act_mul_bf16x2_bits<ACT_TYPE>(gv.z, uv.z);
  yv.w = act_mul_bf16x2_bits<ACT_TYPE>(gv.w, uv.w);
  return yv;
}

// --- 5a. fused_rmsnorm_pack kernels ---

template <bool UNIT_OFFSET, int CACHE_VECS>
__global__ void __launch_bounds__(256) fused_rmsnorm_pack_1pass_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __half* __restrict__ y16_out,
    int16_t* __restrict__ e_inv_out,
    int64_t M,
    int64_t H,
    int64_t sx0,
    int64_t sy0,
    float eps,
    int target_exp) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= M) return;
  const uint4* xr = reinterpret_cast<const uint4*>(x + row * sx0);
  const uint4* wr = reinterpret_cast<const uint4*>(weight);
  uint4* yr = reinterpret_cast<uint4*>(y16_out + row * sy0);
  const int64_t H8 = H >> 3;
  const int64_t idx0 = static_cast<int64_t>(threadIdx.x);

  uint4 r0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 r1 = make_uint4(0u, 0u, 0u, 0u);
  float ss = 0.0f;

  if (idx0 < H8) {
    r0 = __ldg(xr + idx0);
    ss = bf16_u4_sum_sq(ss, r0);
  }
  if constexpr (CACHE_VECS == 2) {
    const int64_t idx1 = idx0 + 256;
    if (idx1 < H8) {
      r1 = __ldg(xr + idx1);
      ss = bf16_u4_sum_sq(ss, r1);
    }
  }

  __shared__ float smem_sum[32];
  __shared__ float smem_max[32];
  const float inv = 1.0f / sqrtf(block_sum_f32(ss, smem_sum) / static_cast<float>(H) + eps);

  float amax = 0.0f;
  if (idx0 < H8) {
    r0 = rmsnorm_bf16_u4<UNIT_OFFSET>(r0, __ldg(wr + idx0), inv);
    amax = bf16_u4_fmax_finite(amax, r0);
  }
  if constexpr (CACHE_VECS == 2) {
    const int64_t idx1 = idx0 + 256;
    if (idx1 < H8) {
      r1 = rmsnorm_bf16_u4<UNIT_OFFSET>(r1, __ldg(wr + idx1), inv);
      amax = bf16_u4_fmax_finite(amax, r1);
    }
  }

  amax = block_max_f32(amax, smem_max);
  const int e_inv = compute_scale_exp(amax, target_exp);
  if (threadIdx.x == 0) {
    e_inv_out[row] = static_cast<int16_t>(e_inv);
  }
  const int shift = -e_inv;

  if (idx0 < H8) {
    yr[idx0] = bf16_u4_ldexp_to_half8(r0, shift);
  }
  if constexpr (CACHE_VECS == 2) {
    const int64_t idx1 = idx0 + 256;
    if (idx1 < H8) {
      yr[idx1] = bf16_u4_ldexp_to_half8(r1, shift);
    }
  }
}

template <bool UNIT_OFFSET>
__global__ void __launch_bounds__(256) fused_rmsnorm_pack_2pass_vec_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __half* __restrict__ y16_out,
    int16_t* __restrict__ e_inv_out,
    int64_t M,
    int64_t H,
    int64_t sx0,
    int64_t sy0,
    float eps,
    int target_exp) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= M) return;
  const uint4* xr = reinterpret_cast<const uint4*>(x + row * sx0);
  const uint4* wr = reinterpret_cast<const uint4*>(weight);
  uint4* yr = reinterpret_cast<uint4*>(y16_out + row * sy0);
  const int64_t H8 = H >> 3;

  float ss = 0.0f;
  for (int64_t i = threadIdx.x; i < H8; i += blockDim.x) {
    ss = bf16_u4_sum_sq(ss, __ldg(xr + i));
  }

  __shared__ float smem_sum[32];
  __shared__ float smem_max[32];
  const float inv = 1.0f / sqrtf(block_sum_f32(ss, smem_sum) / static_cast<float>(H) + eps);

  float amax = 0.0f;
  for (int64_t i = threadIdx.x; i < H8; i += blockDim.x) {
    const uint4 yv = rmsnorm_bf16_u4<UNIT_OFFSET>(__ldg(xr + i), __ldg(wr + i), inv);
    amax = bf16_u4_fmax_finite(amax, yv);
  }

  amax = block_max_f32(amax, smem_max);
  const int e_inv = compute_scale_exp(amax, target_exp);
  if (threadIdx.x == 0) {
    e_inv_out[row] = static_cast<int16_t>(e_inv);
  }
  const int shift = -e_inv;

  for (int64_t i = threadIdx.x; i < H8; i += blockDim.x) {
    const uint4 yv = rmsnorm_bf16_u4<UNIT_OFFSET>(__ldg(xr + i), __ldg(wr + i), inv);
    yr[i] = bf16_u4_ldexp_to_half8(yv, shift);
  }
}

template <bool UNIT_OFFSET>
__global__ void __launch_bounds__(256) fused_rmsnorm_pack_general_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __half* __restrict__ y16_out,
    int16_t* __restrict__ e_inv_out,
    int64_t M,
    int64_t H,
    int64_t sx0,
    int64_t sy0,
    float eps,
    int target_exp) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= M) return;
  const __nv_bfloat16* xr = x + row * sx0;
  __half* yr = y16_out + row * sy0;

  float ss = 0.0f;
  for (int64_t k = threadIdx.x; k < H; k += blockDim.x) {
    const float xf = __bfloat162float(xr[k]);
    ss = fmaf(xf, xf, ss);
  }

  __shared__ float smem_sum[32];
  __shared__ float smem_max[32];
  const float inv = 1.0f / sqrtf(block_sum_f32(ss, smem_sum) / static_cast<float>(H) + eps);

  float amax = 0.0f;
  for (int64_t k = threadIdx.x; k < H; k += blockDim.x) {
    const float xf = __bfloat162float(xr[k]);
    const float wf = __bfloat162float(weight[k]);
    const float g = UNIT_OFFSET ? (1.0f + wf) : wf;
    const __nv_bfloat16 yb = __float2bfloat16_rn(xf * inv * g);
    const float yf = __bfloat162float(yb);
    if (is_finite_f32(yf)) amax = fmaxf(amax, fabsf(yf));
  }

  amax = block_max_f32(amax, smem_max);
  const int e_inv = compute_scale_exp(amax, target_exp);
  if (threadIdx.x == 0) {
    e_inv_out[row] = static_cast<int16_t>(e_inv);
  }
  const int shift = -e_inv;

  for (int64_t k = threadIdx.x; k < H; k += blockDim.x) {
    const float xf = __bfloat162float(xr[k]);
    const float wf = __bfloat162float(weight[k]);
    const float g = UNIT_OFFSET ? (1.0f + wf) : wf;
    const __nv_bfloat16 yb = __float2bfloat16_rn(xf * inv * g);
    yr[k] = bf16_ldexp_to_half(yb, shift);
  }
}

template <bool UNIT_OFFSET>
cudaError_t launch_fused_rmsnorm_pack(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    __half* y16_out,
    int16_t* e_inv_out,
    int64_t M,
    int64_t H,
    int64_t sx0,
    int64_t sy0,
    float eps,
    int target_exp,
    cudaStream_t stream) {
  const unsigned grid = static_cast<unsigned>(M);
  const bool vec_ok =
      ((H & 7) == 0) && is_aligned16(x) && is_aligned16(weight) && is_aligned16(y16_out) &&
      (M <= 1 || (((sx0 & 7) == 0) && ((sy0 & 7) == 0)));
  if (vec_ok) {
    const int64_t H8 = H >> 3;
    if (H8 <= 256) {
      fused_rmsnorm_pack_1pass_kernel<UNIT_OFFSET, 1><<<grid, 256, 0, stream>>>(
          x, weight, y16_out, e_inv_out, M, H, sx0, sy0, eps, target_exp);
    } else if (H8 <= 512) {
      fused_rmsnorm_pack_1pass_kernel<UNIT_OFFSET, 2><<<grid, 256, 0, stream>>>(
          x, weight, y16_out, e_inv_out, M, H, sx0, sy0, eps, target_exp);
    } else {
      fused_rmsnorm_pack_2pass_vec_kernel<UNIT_OFFSET><<<grid, 256, 0, stream>>>(
          x, weight, y16_out, e_inv_out, M, H, sx0, sy0, eps, target_exp);
    }
  } else {
    fused_rmsnorm_pack_general_kernel<UNIT_OFFSET><<<grid, 256, 0, stream>>>(
        x, weight, y16_out, e_inv_out, M, H, sx0, sy0, eps, target_exp);
  }
  return cudaGetLastError();
}

// --- 5b. fused_add_rmsnorm_pack kernels ---
// Note: x and residual omit __restrict__ (and residual omits __ldg) for safe aliasing & pass 2/3 reads.

template <bool UNIT_OFFSET, int CACHE_VECS>
__global__ void __launch_bounds__(256) fused_add_rmsnorm_pack_1pass_kernel(
    const __nv_bfloat16* x,
    __nv_bfloat16* residual,
    const __nv_bfloat16* __restrict__ weight,
    __half* __restrict__ y16_out,
    int16_t* __restrict__ e_inv_out,
    int64_t M,
    int64_t H,
    int64_t sx0,
    int64_t sr0,
    int64_t sy0,
    float eps,
    int target_exp) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= M) return;
  const uint4* xr = reinterpret_cast<const uint4*>(x + row * sx0);
  uint4* rr = reinterpret_cast<uint4*>(residual + row * sr0);
  const uint4* wr = reinterpret_cast<const uint4*>(weight);
  uint4* yr = reinterpret_cast<uint4*>(y16_out + row * sy0);
  const int64_t H8 = H >> 3;
  const int64_t idx0 = static_cast<int64_t>(threadIdx.x);

  uint4 r0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 r1 = make_uint4(0u, 0u, 0u, 0u);
  float ss = 0.0f;

  if (idx0 < H8) {
    r0 = add_bf16_u4(xr[idx0], rr[idx0]);
    rr[idx0] = r0;
    ss = bf16_u4_sum_sq(ss, r0);
  }
  if constexpr (CACHE_VECS == 2) {
    const int64_t idx1 = idx0 + 256;
    if (idx1 < H8) {
      r1 = add_bf16_u4(xr[idx1], rr[idx1]);
      rr[idx1] = r1;
      ss = bf16_u4_sum_sq(ss, r1);
    }
  }

  __shared__ float smem_sum[32];
  __shared__ float smem_max[32];
  const float inv = 1.0f / sqrtf(block_sum_f32(ss, smem_sum) / static_cast<float>(H) + eps);

  float amax = 0.0f;
  if (idx0 < H8) {
    r0 = rmsnorm_bf16_u4<UNIT_OFFSET>(r0, __ldg(wr + idx0), inv);
    amax = bf16_u4_fmax_finite(amax, r0);
  }
  if constexpr (CACHE_VECS == 2) {
    const int64_t idx1 = idx0 + 256;
    if (idx1 < H8) {
      r1 = rmsnorm_bf16_u4<UNIT_OFFSET>(r1, __ldg(wr + idx1), inv);
      amax = bf16_u4_fmax_finite(amax, r1);
    }
  }

  amax = block_max_f32(amax, smem_max);
  const int e_inv = compute_scale_exp(amax, target_exp);
  if (threadIdx.x == 0) {
    e_inv_out[row] = static_cast<int16_t>(e_inv);
  }
  const int shift = -e_inv;

  if (idx0 < H8) {
    yr[idx0] = bf16_u4_ldexp_to_half8(r0, shift);
  }
  if constexpr (CACHE_VECS == 2) {
    const int64_t idx1 = idx0 + 256;
    if (idx1 < H8) {
      yr[idx1] = bf16_u4_ldexp_to_half8(r1, shift);
    }
  }
}

template <bool UNIT_OFFSET>
__global__ void __launch_bounds__(256) fused_add_rmsnorm_pack_2pass_vec_kernel(
    const __nv_bfloat16* x,
    __nv_bfloat16* residual,
    const __nv_bfloat16* __restrict__ weight,
    __half* __restrict__ y16_out,
    int16_t* __restrict__ e_inv_out,
    int64_t M,
    int64_t H,
    int64_t sx0,
    int64_t sr0,
    int64_t sy0,
    float eps,
    int target_exp) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= M) return;
  const uint4* xr = reinterpret_cast<const uint4*>(x + row * sx0);
  uint4* rr = reinterpret_cast<uint4*>(residual + row * sr0);
  const uint4* wr = reinterpret_cast<const uint4*>(weight);
  uint4* yr = reinterpret_cast<uint4*>(y16_out + row * sy0);
  const int64_t H8 = H >> 3;

  float ss = 0.0f;
  for (int64_t i = threadIdx.x; i < H8; i += blockDim.x) {
    const uint4 sv = add_bf16_u4(xr[i], rr[i]);
    rr[i] = sv;
    ss = bf16_u4_sum_sq(ss, sv);
  }

  __shared__ float smem_sum[32];
  __shared__ float smem_max[32];
  const float inv = 1.0f / sqrtf(block_sum_f32(ss, smem_sum) / static_cast<float>(H) + eps);

  float amax = 0.0f;
  for (int64_t i = threadIdx.x; i < H8; i += blockDim.x) {
    const uint4 yv = rmsnorm_bf16_u4<UNIT_OFFSET>(rr[i], __ldg(wr + i), inv);
    amax = bf16_u4_fmax_finite(amax, yv);
  }

  amax = block_max_f32(amax, smem_max);
  const int e_inv = compute_scale_exp(amax, target_exp);
  if (threadIdx.x == 0) {
    e_inv_out[row] = static_cast<int16_t>(e_inv);
  }
  const int shift = -e_inv;

  for (int64_t i = threadIdx.x; i < H8; i += blockDim.x) {
    const uint4 yv = rmsnorm_bf16_u4<UNIT_OFFSET>(rr[i], __ldg(wr + i), inv);
    yr[i] = bf16_u4_ldexp_to_half8(yv, shift);
  }
}

template <bool UNIT_OFFSET>
__global__ void __launch_bounds__(256) fused_add_rmsnorm_pack_general_kernel(
    const __nv_bfloat16* x,
    __nv_bfloat16* residual,
    const __nv_bfloat16* __restrict__ weight,
    __half* __restrict__ y16_out,
    int16_t* __restrict__ e_inv_out,
    int64_t M,
    int64_t H,
    int64_t sx0,
    int64_t sr0,
    int64_t sy0,
    float eps,
    int target_exp) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= M) return;
  const __nv_bfloat16* xr = x + row * sx0;
  __nv_bfloat16* rr = residual + row * sr0;
  __half* yr = y16_out + row * sy0;

  float ss = 0.0f;
  for (int64_t k = threadIdx.x; k < H; k += blockDim.x) {
    const __nv_bfloat16 sb = __float2bfloat16_rn(__bfloat162float(xr[k]) + __bfloat162float(rr[k]));
    rr[k] = sb;
    const float sf = __bfloat162float(sb);
    ss = fmaf(sf, sf, ss);
  }

  __shared__ float smem_sum[32];
  __shared__ float smem_max[32];
  const float inv = 1.0f / sqrtf(block_sum_f32(ss, smem_sum) / static_cast<float>(H) + eps);

  float amax = 0.0f;
  for (int64_t k = threadIdx.x; k < H; k += blockDim.x) {
    const float sf = __bfloat162float(rr[k]);
    const float wf = __bfloat162float(weight[k]);
    const float g = UNIT_OFFSET ? (1.0f + wf) : wf;
    const __nv_bfloat16 yb = __float2bfloat16_rn(sf * inv * g);
    const float yf = __bfloat162float(yb);
    if (is_finite_f32(yf)) amax = fmaxf(amax, fabsf(yf));
  }

  amax = block_max_f32(amax, smem_max);
  const int e_inv = compute_scale_exp(amax, target_exp);
  if (threadIdx.x == 0) {
    e_inv_out[row] = static_cast<int16_t>(e_inv);
  }
  const int shift = -e_inv;

  for (int64_t k = threadIdx.x; k < H; k += blockDim.x) {
    const float sf = __bfloat162float(rr[k]);
    const float wf = __bfloat162float(weight[k]);
    const float g = UNIT_OFFSET ? (1.0f + wf) : wf;
    const __nv_bfloat16 yb = __float2bfloat16_rn(sf * inv * g);
    yr[k] = bf16_ldexp_to_half(yb, shift);
  }
}

template <bool UNIT_OFFSET>
cudaError_t launch_fused_add_rmsnorm_pack(
    const __nv_bfloat16* x,
    __nv_bfloat16* residual,
    const __nv_bfloat16* weight,
    __half* y16_out,
    int16_t* e_inv_out,
    int64_t M,
    int64_t H,
    int64_t sx0,
    int64_t sr0,
    int64_t sy0,
    float eps,
    int target_exp,
    cudaStream_t stream) {
  const unsigned grid = static_cast<unsigned>(M);
  const bool vec_ok =
      ((H & 7) == 0) && is_aligned16(x) && is_aligned16(residual) &&
      is_aligned16(weight) && is_aligned16(y16_out) &&
      (M <= 1 || (((sx0 & 7) == 0) && ((sr0 & 7) == 0) && ((sy0 & 7) == 0)));
  if (vec_ok) {
    const int64_t H8 = H >> 3;
    if (H8 <= 256) {
      fused_add_rmsnorm_pack_1pass_kernel<UNIT_OFFSET, 1><<<grid, 256, 0, stream>>>(
          x, residual, weight, y16_out, e_inv_out, M, H, sx0, sr0, sy0, eps, target_exp);
    } else if (H8 <= 512) {
      fused_add_rmsnorm_pack_1pass_kernel<UNIT_OFFSET, 2><<<grid, 256, 0, stream>>>(
          x, residual, weight, y16_out, e_inv_out, M, H, sx0, sr0, sy0, eps, target_exp);
    } else {
      fused_add_rmsnorm_pack_2pass_vec_kernel<UNIT_OFFSET><<<grid, 256, 0, stream>>>(
          x, residual, weight, y16_out, e_inv_out, M, H, sx0, sr0, sy0, eps, target_exp);
    }
  } else {
    fused_add_rmsnorm_pack_general_kernel<UNIT_OFFSET><<<grid, 256, 0, stream>>>(
        x, residual, weight, y16_out, e_inv_out, M, H, sx0, sr0, sy0, eps, target_exp);
  }
  return cudaGetLastError();
}

// --- 5c. fused_act_mul_pack kernels ---

template <int ACT_TYPE, int CACHE_VECS>
__global__ void __launch_bounds__(256) fused_act_mul_pack_1pass_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    __half* __restrict__ y16_out,
    int16_t* __restrict__ e_inv_out,
    int64_t M,
    int64_t D,
    int64_t sx0,
    int64_t sy0,
    int target_exp) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= M) return;
  const uint4* gr = reinterpret_cast<const uint4*>(gate_up + row * sx0);
  const uint4* ur = reinterpret_cast<const uint4*>(gate_up + row * sx0 + D);
  uint4* yr = reinterpret_cast<uint4*>(y16_out + row * sy0);
  const int64_t D8 = D >> 3;
  const int64_t idx0 = static_cast<int64_t>(threadIdx.x);

  uint4 r0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 r1 = make_uint4(0u, 0u, 0u, 0u);
  float amax = 0.0f;

  if (idx0 < D8) {
    r0 = act_mul_bf16_u4<ACT_TYPE>(__ldg(gr + idx0), __ldg(ur + idx0));
    amax = bf16_u4_fmax_finite(amax, r0);
  }
  if constexpr (CACHE_VECS == 2) {
    const int64_t idx1 = idx0 + 256;
    if (idx1 < D8) {
      r1 = act_mul_bf16_u4<ACT_TYPE>(__ldg(gr + idx1), __ldg(ur + idx1));
      amax = bf16_u4_fmax_finite(amax, r1);
    }
  }

  __shared__ float smem[32];
  amax = block_max_f32(amax, smem);
  const int e_inv = compute_scale_exp(amax, target_exp);
  if (threadIdx.x == 0) {
    e_inv_out[row] = static_cast<int16_t>(e_inv);
  }
  const int shift = -e_inv;

  if (idx0 < D8) {
    yr[idx0] = bf16_u4_ldexp_to_half8(r0, shift);
  }
  if constexpr (CACHE_VECS == 2) {
    const int64_t idx1 = idx0 + 256;
    if (idx1 < D8) {
      yr[idx1] = bf16_u4_ldexp_to_half8(r1, shift);
    }
  }
}

template <int ACT_TYPE, int CACHE_VECS>
__global__ void __launch_bounds__(1024, 1) fused_act_mul_pack_wide_1pass_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    __half* __restrict__ y16_out,
    int16_t* __restrict__ e_inv_out,
    int64_t M,
    int64_t D,
    int64_t sx0,
    int64_t sy0,
    int target_exp) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= M) return;
  const uint4* gr = reinterpret_cast<const uint4*>(gate_up + row * sx0);
  const uint4* ur = reinterpret_cast<const uint4*>(gate_up + row * sx0 + D);
  uint4* yr = reinterpret_cast<uint4*>(y16_out + row * sy0);
  const int d8_i = static_cast<int>(D >> 3);

  uint4 r[CACHE_VECS];
  float amax = 0.0f;
#pragma unroll
  for (int c = 0; c < CACHE_VECS; ++c) {
    const int idx = static_cast<int>(threadIdx.x) + c * 1024;
    if (idx < d8_i) {
      r[c] = act_mul_bf16_u4<ACT_TYPE>(__ldg(gr + idx), __ldg(ur + idx));
      amax = bf16_u4_fmax_finite(amax, r[c]);
    }
  }

  __shared__ float smem[32];
  amax = block_max_f32(amax, smem);
  const int e_inv = compute_scale_exp(amax, target_exp);
  if (threadIdx.x == 0) {
    e_inv_out[row] = static_cast<int16_t>(e_inv);
  }
  const int shift = -e_inv;
  const bool fast_s = (static_cast<uint32_t>(shift) + 126u) <= 253u;
  const float s_fast = fast_s ? bf16_pow2_f32(shift) : 1.0f;

#pragma unroll
  for (int c = 0; c < CACHE_VECS; ++c) {
    const int idx = static_cast<int>(threadIdx.x) + c * 1024;
    if (idx < d8_i) {
      yr[idx] = bf16_u4_shift_to_half8(r[c], shift, fast_s, s_fast);
    }
  }
}

template <int ACT_TYPE>
__global__ void __launch_bounds__(256) fused_act_mul_pack_2pass_vec_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    __half* __restrict__ y16_out,
    int16_t* __restrict__ e_inv_out,
    int64_t M,
    int64_t D,
    int64_t sx0,
    int64_t sy0,
    int target_exp) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= M) return;
  const uint4* gr = reinterpret_cast<const uint4*>(gate_up + row * sx0);
  const uint4* ur = reinterpret_cast<const uint4*>(gate_up + row * sx0 + D);
  uint4* yr = reinterpret_cast<uint4*>(y16_out + row * sy0);
  const int64_t D8 = D >> 3;

  float amax = 0.0f;
  for (int64_t i = threadIdx.x; i < D8; i += blockDim.x) {
    const uint4 yv = act_mul_bf16_u4<ACT_TYPE>(__ldg(gr + i), __ldg(ur + i));
    amax = bf16_u4_fmax_finite(amax, yv);
  }

  __shared__ float smem[32];
  amax = block_max_f32(amax, smem);
  const int e_inv = compute_scale_exp(amax, target_exp);
  if (threadIdx.x == 0) {
    e_inv_out[row] = static_cast<int16_t>(e_inv);
  }
  const int shift = -e_inv;

  for (int64_t i = threadIdx.x; i < D8; i += blockDim.x) {
    const uint4 yv = act_mul_bf16_u4<ACT_TYPE>(__ldg(gr + i), __ldg(ur + i));
    yr[i] = bf16_u4_ldexp_to_half8(yv, shift);
  }
}

template <int ACT_TYPE>
__global__ void __launch_bounds__(256) fused_act_mul_pack_general_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    __half* __restrict__ y16_out,
    int16_t* __restrict__ e_inv_out,
    int64_t M,
    int64_t D,
    int64_t sx0,
    int64_t sy0,
    int target_exp) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= M) return;
  const __nv_bfloat16* gr = gate_up + row * sx0;
  const __nv_bfloat16* ur = gr + D;
  __half* yr = y16_out + row * sy0;

  float amax = 0.0f;
  for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
    const float gf = __bfloat162float(gr[d]);
    const float uf = __bfloat162float(ur[d]);
    const __nv_bfloat16 yb = __float2bfloat16_rn(apply_act_f32<ACT_TYPE>(gf) * uf);
    const float yf = __bfloat162float(yb);
    if (is_finite_f32(yf)) amax = fmaxf(amax, fabsf(yf));
  }

  __shared__ float smem[32];
  amax = block_max_f32(amax, smem);
  const int e_inv = compute_scale_exp(amax, target_exp);
  if (threadIdx.x == 0) {
    e_inv_out[row] = static_cast<int16_t>(e_inv);
  }
  const int shift = -e_inv;

  for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
    const float gf = __bfloat162float(gr[d]);
    const float uf = __bfloat162float(ur[d]);
    const __nv_bfloat16 yb = __float2bfloat16_rn(apply_act_f32<ACT_TYPE>(gf) * uf);
    yr[d] = bf16_ldexp_to_half(yb, shift);
  }
}

template <int ACT_TYPE>
cudaError_t launch_fused_act_mul_pack(
    const __nv_bfloat16* gate_up,
    __half* y16_out,
    int16_t* e_inv_out,
    int64_t M,
    int64_t D,
    int64_t sx0,
    int64_t sy0,
    int target_exp,
    cudaStream_t stream) {
  const unsigned grid = static_cast<unsigned>(M);
  const bool vec_ok =
      ((D & 7) == 0) && is_aligned16(gate_up) && is_aligned16(y16_out) &&
      (M <= 1 || (((sx0 & 7) == 0) && ((sy0 & 7) == 0)));
  if (vec_ok) {
    const int64_t D8 = D >> 3;
    if (D8 <= 256) {
      fused_act_mul_pack_1pass_kernel<ACT_TYPE, 1><<<grid, 256, 0, stream>>>(
          gate_up, y16_out, e_inv_out, M, D, sx0, sy0, target_exp);
    } else if (D8 <= 512) {
      fused_act_mul_pack_1pass_kernel<ACT_TYPE, 2><<<grid, 256, 0, stream>>>(
          gate_up, y16_out, e_inv_out, M, D, sx0, sy0, target_exp);
    } else if (D8 <= 2048) {
      fused_act_mul_pack_wide_1pass_kernel<ACT_TYPE, 2><<<grid, 1024, 0, stream>>>(
          gate_up, y16_out, e_inv_out, M, D, sx0, sy0, target_exp);
    } else if (D8 <= 3072) {
      fused_act_mul_pack_wide_1pass_kernel<ACT_TYPE, 3><<<grid, 1024, 0, stream>>>(
          gate_up, y16_out, e_inv_out, M, D, sx0, sy0, target_exp);
    } else {
      fused_act_mul_pack_2pass_vec_kernel<ACT_TYPE><<<grid, 256, 0, stream>>>(
          gate_up, y16_out, e_inv_out, M, D, sx0, sy0, target_exp);
    }
  } else {
    fused_act_mul_pack_general_kernel<ACT_TYPE><<<grid, 256, 0, stream>>>(
        gate_up, y16_out, e_inv_out, M, D, sx0, sy0, target_exp);
  }
  return cudaGetLastError();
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
  const bool vec_ok = (sx1 == 1) && ((K & 7) == 0) && is_aligned16(x) && is_aligned16(y) &&
                      (R <= 1 || (((sx0 & 7) == 0) && ((sy0 & 7) == 0)));
  if (vec_ok) {
    const int64_t K8 = K >> 3;
    const int64_t sx08 = (R <= 1) ? 0 : (sx0 >> 3);
    const int64_t sy08 = (R <= 1) ? 0 : (sy0 >> 3);
    if (K8 <= 256) {
      quantize_rows_1pass_kernel<64, 4><<<static_cast<unsigned>(R), 64, 0, stream>>>(
          reinterpret_cast<const uint4*>(x), reinterpret_cast<uint4*>(y), e_inv_out,
          R, static_cast<int32_t>(K8), sx08, sy08, target_exp);
    } else if (K8 <= 512) {
      quantize_rows_1pass_kernel<128, 4><<<static_cast<unsigned>(R), 128, 0, stream>>>(
          reinterpret_cast<const uint4*>(x), reinterpret_cast<uint4*>(y), e_inv_out,
          R, static_cast<int32_t>(K8), sx08, sy08, target_exp);
    } else {
      quantize_rows_vec_kernel<<<static_cast<unsigned>(R), 256, 0, stream>>>(
          x, y, e_inv_out, R, K, sx0, sy0, target_exp);
    }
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
    uint4* buf_u4 = reinterpret_cast<uint4*>(buf);
    if (K8 <= 16) {
      const unsigned sub_grid = static_cast<unsigned>((max_rows + 15) / 16);
      quantize_rows_inplace_subwarp_kernel<16, 1><<<sub_grid, 256, 0, stream>>>(
          buf_u4, e_inv_out, max_rows, static_cast<int32_t>(K8), stride08,
          active_rows_ptr, target_exp);
    } else if (K8 <= 32) {
      const unsigned sub_grid = static_cast<unsigned>((max_rows + 7) / 8);
      quantize_rows_inplace_subwarp_kernel<32, 1><<<sub_grid, 256, 0, stream>>>(
          buf_u4, e_inv_out, max_rows, static_cast<int32_t>(K8), stride08,
          active_rows_ptr, target_exp);
    } else if (K8 <= 64) {
      const unsigned sub_grid = static_cast<unsigned>((max_rows + 7) / 8);
      quantize_rows_inplace_subwarp_kernel<32, 2><<<sub_grid, 256, 0, stream>>>(
          buf_u4, e_inv_out, max_rows, static_cast<int32_t>(K8), stride08,
          active_rows_ptr, target_exp);
    } else if (K8 <= 128) {
      const unsigned sub_grid = static_cast<unsigned>((max_rows + 7) / 8);
      quantize_rows_inplace_subwarp_kernel<32, 4><<<sub_grid, 256, 0, stream>>>(
          buf_u4, e_inv_out, max_rows, static_cast<int32_t>(K8), stride08,
          active_rows_ptr, target_exp);
    } else if (K8 <= 256) {
      quantize_rows_inplace_1pass_kernel<1><<<grid, 256, 0, stream>>>(
          buf_u4, e_inv_out, max_rows, K8, stride08,
          active_rows_ptr, target_exp);
    } else if (K8 <= 512) {
      quantize_rows_inplace_1pass_kernel<2><<<grid, 256, 0, stream>>>(
          buf_u4, e_inv_out, max_rows, K8, stride08,
          active_rows_ptr, target_exp);
    } else if (K8 <= 2048) {
      quantize_rows_inplace_wide_1pass_kernel<2><<<grid, 1024, 0, stream>>>(
          buf_u4, e_inv_out, max_rows, K8, stride08,
          active_rows_ptr, target_exp);
    } else if (K8 <= 3072) {
      quantize_rows_inplace_wide_1pass_kernel<3><<<grid, 1024, 0, stream>>>(
          buf_u4, e_inv_out, max_rows, K8, stride08,
          active_rows_ptr, target_exp);
    } else {
      quantize_rows_inplace_2pass_vec_kernel<<<grid, 256, 0, stream>>>(
          buf_u4, e_inv_out, max_rows, K8, stride08,
          active_rows_ptr, target_exp);
    }
  } else {
    quantize_rows_inplace_2pass_general_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<uint16_t*>(buf), e_inv_out, max_rows, K, stride0,
        active_rows_ptr, target_exp);
  }
  return cudaGetLastError();
}

cudaError_t fused_rmsnorm_pack(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    __half* y16_out,
    int16_t* e_inv_out,
    int64_t M,
    int64_t H,
    int64_t sx0,
    int64_t sy0,
    float eps,
    bool unit_offset,
    int target_exp,
    cudaStream_t stream) {
  if (M < 0 || H < 0) return cudaErrorInvalidValue;
  if (M > 1 && sy0 < H) return cudaErrorInvalidValue;
  if (M == 0) return cudaSuccess;
  if (H == 0) {
    return cudaMemsetAsync(e_inv_out, 0, static_cast<size_t>(M) * sizeof(int16_t), stream);
  }
  if (unit_offset) {
    return launch_fused_rmsnorm_pack<true>(
        x, weight, y16_out, e_inv_out, M, H, sx0, sy0, eps, target_exp, stream);
  }
  return launch_fused_rmsnorm_pack<false>(
      x, weight, y16_out, e_inv_out, M, H, sx0, sy0, eps, target_exp, stream);
}

cudaError_t fused_add_rmsnorm_pack(
    const __nv_bfloat16* x,
    __nv_bfloat16* residual,
    const __nv_bfloat16* weight,
    __half* y16_out,
    int16_t* e_inv_out,
    int64_t M,
    int64_t H,
    int64_t sx0,
    int64_t sr0,
    int64_t sy0,
    float eps,
    bool unit_offset,
    int target_exp,
    cudaStream_t stream) {
  if (M < 0 || H < 0) return cudaErrorInvalidValue;
  if (M > 1 && (sr0 < H || sy0 < H)) return cudaErrorInvalidValue;
  if (M == 0) return cudaSuccess;
  if (H == 0) {
    return cudaMemsetAsync(e_inv_out, 0, static_cast<size_t>(M) * sizeof(int16_t), stream);
  }
  if (unit_offset) {
    return launch_fused_add_rmsnorm_pack<true>(
        x, residual, weight, y16_out, e_inv_out, M, H, sx0, sr0, sy0, eps, target_exp, stream);
  }
  return launch_fused_add_rmsnorm_pack<false>(
      x, residual, weight, y16_out, e_inv_out, M, H, sx0, sr0, sy0, eps, target_exp, stream);
}

cudaError_t fused_act_mul_pack(
    const __nv_bfloat16* gate_up,
    __half* y16_out,
    int16_t* e_inv_out,
    int64_t M,
    int64_t D,
    int64_t sx0,
    int64_t sy0,
    int act_type,
    int target_exp,
    cudaStream_t stream) {
  if (M < 0 || D < 0) return cudaErrorInvalidValue;
  if (act_type != 0 && act_type != 1) return cudaErrorInvalidValue;
  if (M > 1 && sy0 < D) return cudaErrorInvalidValue;
  if (M == 0) return cudaSuccess;
  if (D == 0) {
    return cudaMemsetAsync(e_inv_out, 0, static_cast<size_t>(M) * sizeof(int16_t), stream);
  }
  if (act_type == 0) {
    return launch_fused_act_mul_pack<0>(
        gate_up, y16_out, e_inv_out, M, D, sx0, sy0, target_exp, stream);
  }
  return launch_fused_act_mul_pack<1>(
      gate_up, y16_out, e_inv_out, M, D, sx0, sy0, target_exp, stream);
}

}  // namespace v0_4
}  // namespace core
}  // namespace volta_bf16
