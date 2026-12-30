// CUDA helper kernels for volta-bf16 (sm_70 Volta + sm_75 Turing):
//   - Signed int16 integer-exponent quantization with finite-only amax & ldexpf
//   - Contraction-axis exponent-folded quantization (zero intermediate FP32 overflow)
//   - 2D / 3D ldexpf epilogue with alpha/beta/broadcast-bias -> single RN round to BF16
//   - Small-M (2..32) zero-quantization BF16 x BF16 FP32-FMA skinny GEMM
//   - SDPA finite-only head_amax, ldexpf head_scale_cast, and zero-sync sticky flag
#include "volta_bf16_kernels.cuh"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace volta_bf16 {
namespace {

constexpr int kNegInfExp = -1000000;

__device__ __forceinline__ bool is_finite_f32(float x) {
  return (__float_as_uint(x) & 0x7F800000u) != 0x7F800000u;
}

// Exact IEEE-754 frexp exponent e for positive finite float ax > 0, such that
// ax = m * 2^e with m in [0.5, 1.0). Handles ALL normals and ALL subnormals.
__device__ __forceinline__ int frexp_exp_pos_finite(float ax) {
  uint32_t bits = __float_as_uint(ax);
  uint32_t eb = (bits >> 23) & 0xFFu;
  if (eb != 0u) {
    return static_cast<int>(eb) - 126;
  }
  return -117 - __clz(bits);
}

__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  }
  return v;
}

__device__ __forceinline__ int warp_max_i32(int v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    v = max(v, __shfl_xor_sync(0xffffffffu, v, o));
  }
  return v;
}

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, o);
  }
  return v;
}

__device__ __forceinline__ float block_max_f32(float v, float* smem) {
  int lane = threadIdx.x & 31;
  int warp = threadIdx.x >> 5;
  int nwarps = blockDim.x >> 5;
  v = warp_max_f32(v);
  if (lane == 0) smem[warp] = v;
  __syncthreads();
  float out = (threadIdx.x < nwarps) ? smem[lane] : 0.f;
  if (warp == 0) {
    out = warp_max_f32(out);
    if (lane == 0) smem[0] = out;
  }
  __syncthreads();
  return smem[0];
}

__device__ __forceinline__ int block_max_i32(int v, int* smem) {
  int lane = threadIdx.x & 31;
  int warp = threadIdx.x >> 5;
  int nwarps = blockDim.x >> 5;
  v = warp_max_i32(v);
  if (lane == 0) smem[warp] = v;
  __syncthreads();
  int out = (threadIdx.x < nwarps) ? smem[lane] : kNegInfExp;
  if (warp == 0) {
    out = warp_max_i32(out);
    if (lane == 0) smem[0] = out;
  }
  __syncthreads();
  return smem[0];
}

__device__ __forceinline__ __half bf16_ldexp_to_half(__nv_bfloat16 x, int shift) {
  float f = __bfloat162float(x);
  return __float2half_rn(ldexpf(f, shift));
}

inline bool is_aligned16(const void* ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

// ============================================================================
// 1. quantize_rows (2D and 3D): BF16 -> (FP16 contiguous, int16 e_inv)
// ============================================================================

__global__ void quantize_rows_vec_kernel(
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
    uint4 v = __ldg(xr + i);
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f = __bfloat1622float2(h[j]);
      if (is_finite_f32(f.x)) amax = fmaxf(amax, fabsf(f.x));
      if (is_finite_f32(f.y)) amax = fmaxf(amax, fabsf(f.y));
    }
  }

  __shared__ float smem[32];
  amax = block_max_f32(amax, smem);

  int e_inv = (amax > 0.f) ? (frexp_exp_pos_finite(amax) - target_exp) : 0;
  if (threadIdx.x == 0) {
    e_inv_out[row] = static_cast<int16_t>(e_inv);
  }
  const int shift = -e_inv;

  for (int64_t i = threadIdx.x; i < K8; i += blockDim.x) {
    uint4 v = __ldg(xr + i);
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
    uint4 out_v;
    __half2* oh = reinterpret_cast<__half2*>(&out_v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f = __bfloat1622float2(h[j]);
      oh[j] = __floats2half2_rn(ldexpf(f.x, shift), ldexpf(f.y, shift));
    }
    yr[i] = out_v;
  }
}

__global__ void quantize_rows_general_kernel(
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
    float f = __bfloat162float(xr[k * sx1]);
    if (is_finite_f32(f)) amax = fmaxf(amax, fabsf(f));
  }

  __shared__ float smem[32];
  amax = block_max_f32(amax, smem);

  int e_inv = (amax > 0.f) ? (frexp_exp_pos_finite(amax) - target_exp) : 0;
  if (threadIdx.x == 0) {
    e_inv_out[row] = static_cast<int16_t>(e_inv);
  }
  const int shift = -e_inv;

  for (int64_t k = threadIdx.x; k < K; k += blockDim.x) {
    yr[k] = bf16_ldexp_to_half(xr[k * sx1], shift);
  }
}

__global__ void quantize_rows_3d_kernel(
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

  const bool fast = (sxk == 1) && ((K & 7) == 0) &&
                    ((reinterpret_cast<uintptr_t>(xr) & 15u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(yr) & 15u) == 0u);
  __shared__ float smem[32];

  if (fast) {
    const uint4* xv = reinterpret_cast<const uint4*>(xr);
    uint4* yv = reinterpret_cast<uint4*>(yr);
    const int64_t K8 = K >> 3;
    float amax = 0.f;
    for (int64_t i = threadIdx.x; i < K8; i += blockDim.x) {
      uint4 v = __ldg(xv + i);
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f = __bfloat1622float2(h[j]);
        if (is_finite_f32(f.x)) amax = fmaxf(amax, fabsf(f.x));
        if (is_finite_f32(f.y)) amax = fmaxf(amax, fabsf(f.y));
      }
    }
    amax = block_max_f32(amax, smem);
    int e_inv = (amax > 0.f) ? (frexp_exp_pos_finite(amax) - target_exp) : 0;
    if (threadIdx.x == 0) e_inv_out[idx] = static_cast<int16_t>(e_inv);
    int shift = -e_inv;
    for (int64_t i = threadIdx.x; i < K8; i += blockDim.x) {
      uint4 v = __ldg(xv + i);
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
      uint4 out_v;
      __half2* oh = reinterpret_cast<__half2*>(&out_v);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f = __bfloat1622float2(h[j]);
        oh[j] = __floats2half2_rn(ldexpf(f.x, shift), ldexpf(f.y, shift));
      }
      yv[i] = out_v;
    }
  } else {
    float amax = 0.f;
    for (int64_t k = threadIdx.x; k < K; k += blockDim.x) {
      float f = __bfloat162float(xr[k * sxk]);
      if (is_finite_f32(f)) amax = fmaxf(amax, fabsf(f));
    }
    amax = block_max_f32(amax, smem);
    int e_inv = (amax > 0.f) ? (frexp_exp_pos_finite(amax) - target_exp) : 0;
    if (threadIdx.x == 0) e_inv_out[idx] = static_cast<int16_t>(e_inv);
    int shift = -e_inv;
    for (int64_t k = threadIdx.x; k < K; k += blockDim.x) {
      yr[k] = bf16_ldexp_to_half(xr[k * sxk], shift);
    }
  }
}

// ============================================================================
// 2. quantize_rows_folded: quantize x[r, k] * 2^{col_exp[k]} along rows
//    Uses exact integer max_exp = max(frexp_exp(|x[r,k]|) + col_exp[k]) so
//    intermediate products never overflow/underflow FP32.
// ============================================================================

__global__ void quantize_rows_folded_vec_kernel(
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
    uint4 v = __ldg(xr + i);
    uint4 ev = __ldg(ce + i);
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
    const int16_t* e8 = reinterpret_cast<const int16_t*>(&ev);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f = __bfloat1622float2(h[j]);
      float ax = fabsf(f.x);
      if (ax > 0.f && is_finite_f32(ax)) {
        max_exp = max(max_exp, frexp_exp_pos_finite(ax) + static_cast<int>(e8[2 * j]));
      }
      float ay = fabsf(f.y);
      if (ay > 0.f && is_finite_f32(ay)) {
        max_exp = max(max_exp, frexp_exp_pos_finite(ay) + static_cast<int>(e8[2 * j + 1]));
      }
    }
  }

  __shared__ int smem[32];
  max_exp = block_max_i32(max_exp, smem);
  const int e_inv = (max_exp > kNegInfExp) ? (max_exp - target_exp) : 0;
  if (threadIdx.x == 0) {
    e_inv_out[row] = static_cast<int16_t>(e_inv);
  }

  for (int64_t i = threadIdx.x; i < K8; i += blockDim.x) {
    uint4 v = __ldg(xr + i);
    uint4 ev = __ldg(ce + i);
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
    const int16_t* e8 = reinterpret_cast<const int16_t*>(&ev);
    uint4 out_v;
    __half2* oh = reinterpret_cast<__half2*>(&out_v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f = __bfloat1622float2(h[j]);
      int s0 = static_cast<int>(e8[2 * j]) - e_inv;
      int s1 = static_cast<int>(e8[2 * j + 1]) - e_inv;
      oh[j] = __floats2half2_rn(ldexpf(f.x, s0), ldexpf(f.y, s1));
    }
    yr[i] = out_v;
  }
}

__global__ void quantize_rows_folded_general_kernel(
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
    float ax = fabsf(__bfloat162float(xr[k * sx1]));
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
    int shift = static_cast<int>(col_exp[k]) - e_inv;
    yr[k] = bf16_ldexp_to_half(xr[k * sx1], shift);
  }
}

// ============================================================================
// 3. quantize_cols (with optional row_exp folding): exact signed atomicMax
// ============================================================================

__global__ void col_max_exp_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int16_t* __restrict__ row_exp,
    int32_t* __restrict__ col_max_exp,
    int64_t R,
    int64_t K,
    int64_t sx0,
    int64_t sx1,
    int64_t rows_per_chunk) {
  const int64_t k = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= K) return;
  const int64_t r0 = static_cast<int64_t>(blockIdx.y) * rows_per_chunk;
  const int64_t r1 = min(R, r0 + rows_per_chunk);

  int local_max = kNegInfExp;
  for (int64_t r = r0; r < r1; ++r) {
    float ax = fabsf(__bfloat162float(x[r * sx0 + k * sx1]));
    if (ax > 0.f && is_finite_f32(ax)) {
      int re = row_exp ? static_cast<int>(row_exp[r]) : 0;
      local_max = max(local_max, frexp_exp_pos_finite(ax) + re);
    }
  }
  if (local_max > kNegInfExp) {
    atomicMax(col_max_exp + k, local_max);
  }
}

__global__ void col_finalize_exp_kernel(
    const int32_t* __restrict__ col_max_exp,
    int16_t* __restrict__ e_inv_out,
    int64_t K,
    int target_exp) {
  const int64_t k = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= K) return;
  int m = col_max_exp[k];
  e_inv_out[k] = static_cast<int16_t>((m > kNegInfExp) ? (m - target_exp) : 0);
}

__global__ void col_convert_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int16_t* __restrict__ row_exp,
    const int16_t* __restrict__ e_inv,
    __half* __restrict__ y,
    int64_t R,
    int64_t K,
    int64_t sx0,
    int64_t sx1) {
  const int64_t total = R * K;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t r = idx / K;
    const int64_t k = idx - r * K;
    int re = row_exp ? static_cast<int>(row_exp[r]) : 0;
    int shift = re - static_cast<int>(e_inv[k]);
    y[idx] = bf16_ldexp_to_half(x[r * sx0 + k * sx1], shift);
  }
}

// ============================================================================
// 4. row_exp_only_kernel (for sm_75 fused GEMM)
// ============================================================================

__global__ void row_exp_only_vec_kernel(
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
    uint4 v = __ldg(xr + i);
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f = __bfloat1622float2(h[j]);
      if (is_finite_f32(f.x)) amax = fmaxf(amax, fabsf(f.x));
      if (is_finite_f32(f.y)) amax = fmaxf(amax, fabsf(f.y));
    }
  }
  amax = warp_max_f32(amax);
  if (lane == 0) {
    e_inv_out[row] = static_cast<int16_t>((amax > 0.f) ? (frexp_exp_pos_finite(amax) - target_exp) : 0);
  }
}

// ============================================================================
// 5. 2D & 3D ldexpf epilogue kernels (single RN round to BF16)
// ============================================================================

__global__ void accumulate_ldexp_2d_kernel(
    const float* __restrict__ c_fp32,
    const int16_t* __restrict__ ea,
    float* __restrict__ acc_fp32,
    int64_t M,
    int64_t N) {
  const int64_t total = M * N;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t m = idx / N;
    acc_fp32[idx] += ldexpf(c_fp32[idx], static_cast<int>(ea[m]));
  }
}

__global__ void epilogue_ldexp_2d_vec_kernel(
    const float* __restrict__ c_fp32,
    const int16_t* __restrict__ ea,
    const int16_t* __restrict__ eb,
    const __nv_bfloat16* __restrict__ bias,
    int64_t bias_sm,
    int64_t bias_sn,
    __nv_bfloat16* __restrict__ out,
    int64_t M,
    int64_t Nc,
    int64_t out_sm,
    float alpha,
    float beta) {
  const int64_t total8 = M * (Nc >> 3);
  const int64_t Nc8 = Nc >> 3;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total8;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t m = idx / Nc8;
    const int64_t n8 = idx - m * Nc8;
    const int64_t n = n8 << 3;

    const float4 c0 = __ldg(reinterpret_cast<const float4*>(c_fp32 + m * Nc + n));
    const float4 c1 = __ldg(reinterpret_cast<const float4*>(c_fp32 + m * Nc + n + 4));
    const int ea_m = static_cast<int>(__ldg(ea + m));

    int eb_vals[8];
    if (eb) {
      uint4 ev = __ldg(reinterpret_cast<const uint4*>(eb + n));
      const int16_t* e8 = reinterpret_cast<const int16_t*>(&ev);
#pragma unroll
      for (int i = 0; i < 8; ++i) eb_vals[i] = static_cast<int>(e8[i]);
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) eb_vals[i] = 0;
    }

    float vals[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float v = ldexpf(vals[i], ea_m + eb_vals[i]);
      if (alpha != 1.0f) v *= alpha;
      vals[i] = v;
    }

    if (bias != nullptr && beta != 0.0f) {
      if (bias_sn == 1) {
        uint4 bv = __ldg(reinterpret_cast<const uint4*>(bias + m * bias_sm + n));
        const __nv_bfloat162* bh = reinterpret_cast<const __nv_bfloat162*>(&bv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 bf = __bfloat1622float2(bh[j]);
          vals[2 * j] += beta * bf.x;
          vals[2 * j + 1] += beta * bf.y;
        }
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          float bf = __bfloat162float(bias[m * bias_sm + (n + i) * bias_sn]);
          vals[i] += beta * bf;
        }
      }
    }

    uint4 packed;
    __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(&packed);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      oh[j] = __floats2bfloat162_rn(vals[2 * j], vals[2 * j + 1]);
    }
    *reinterpret_cast<uint4*>(out + m * out_sm + n) = packed;
  }
}

__global__ void epilogue_ldexp_2d_general_kernel(
    const float* __restrict__ c_fp32,
    const int16_t* __restrict__ ea,
    const int16_t* __restrict__ eb,
    const __nv_bfloat16* __restrict__ bias,
    int64_t bias_sm,
    int64_t bias_sn,
    __nv_bfloat16* __restrict__ out,
    int64_t M,
    int64_t Nc,
    int64_t out_sm,
    int64_t out_sn,
    float alpha,
    float beta) {
  const int64_t total = M * Nc;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t m = idx / Nc;
    const int64_t n = idx - m * Nc;
    int exp_sum = static_cast<int>(ea[m]) + (eb ? static_cast<int>(eb[n]) : 0);
    float v = ldexpf(c_fp32[idx], exp_sum);
    if (alpha != 1.0f) v *= alpha;
    if (bias != nullptr && beta != 0.0f) {
      v += beta * __bfloat162float(bias[m * bias_sm + n * bias_sn]);
    }
    out[m * out_sm + n * out_sn] = __float2bfloat16_rn(v);
  }
}

__global__ void epilogue_ldexp_3d_kernel(
    const float* __restrict__ c_fp32,
    const int16_t* __restrict__ ea,
    int64_t ea_sb,
    const int16_t* __restrict__ eb,
    int64_t eb_sb,
    const __nv_bfloat16* __restrict__ bias,
    int64_t bias_sb,
    int64_t bias_sm,
    int64_t bias_sn,
    __nv_bfloat16* __restrict__ out,
    int64_t Bc,
    int64_t M,
    int64_t Nc,
    int64_t out_sb,
    int64_t out_sm,
    int64_t out_sn,
    float alpha,
    float beta) {
  const int64_t MN = M * Nc;
  const int64_t total = Bc * MN;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t b = idx / MN;
    const int64_t rem = idx - b * MN;
    const int64_t m = rem / Nc;
    const int64_t n = rem - m * Nc;
    int exp_sum = static_cast<int>(ea[b * ea_sb + m]) + static_cast<int>(eb[b * eb_sb + n]);
    float v = ldexpf(c_fp32[idx], exp_sum);
    if (alpha != 1.0f) v *= alpha;
    if (bias != nullptr && beta != 0.0f) {
      v += beta * __bfloat162float(bias[b * bias_sb + m * bias_sm + n * bias_sn]);
    }
    out[b * out_sb + m * out_sm + n * out_sn] = __float2bfloat16_rn(v);
  }
}

// ============================================================================
// 6. Small-M (2..32) zero-quantization BF16 x BF16 FP32-FMA skinny GEMM
//    One warp per output column n; streams W[n, :] once with coalesced uint4
//    loads while reusing tiny A[0..M-1, :] from L1/L2.
// ============================================================================

template <int MAX_M>
__global__ void bf16_skinny_gemm_vec_kernel(
    const __nv_bfloat16* __restrict__ A,
    int64_t lda,
    const __nv_bfloat16* __restrict__ W,
    int64_t ldw,
    const __nv_bfloat16* __restrict__ bias,
    int64_t bias_sm,
    int64_t bias_sn,
    __nv_bfloat16* __restrict__ out,
    int64_t out_sm,
    int64_t out_sn,
    int M,
    int N,
    int K,
    float alpha,
    float beta) {
  const int warp_in_block = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
  if (n >= N) return;

  float acc[MAX_M];
#pragma unroll
  for (int m = 0; m < MAX_M; ++m) acc[m] = 0.f;

  const uint4* wr = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(n) * ldw);
  const int K8 = K >> 3;

  for (int k8 = lane; k8 < K8; k8 += 32) {
    uint4 wv = __ldg(wr + k8);
    const __nv_bfloat162* wh = reinterpret_cast<const __nv_bfloat162*>(&wv);
    float2 wf0 = __bfloat1622float2(wh[0]);
    float2 wf1 = __bfloat1622float2(wh[1]);
    float2 wf2 = __bfloat1622float2(wh[2]);
    float2 wf3 = __bfloat1622float2(wh[3]);

#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
      if (m < M) {
        const uint4* ar = reinterpret_cast<const uint4*>(A + static_cast<int64_t>(m) * lda);
        uint4 av = __ldg(ar + k8);
        const __nv_bfloat162* ah = reinterpret_cast<const __nv_bfloat162*>(&av);
        float2 af0 = __bfloat1622float2(ah[0]);
        float2 af1 = __bfloat1622float2(ah[1]);
        float2 af2 = __bfloat1622float2(ah[2]);
        float2 af3 = __bfloat1622float2(ah[3]);
        acc[m] = fmaf(af0.x, wf0.x, acc[m]);
        acc[m] = fmaf(af0.y, wf0.y, acc[m]);
        acc[m] = fmaf(af1.x, wf1.x, acc[m]);
        acc[m] = fmaf(af1.y, wf1.y, acc[m]);
        acc[m] = fmaf(af2.x, wf2.x, acc[m]);
        acc[m] = fmaf(af2.y, wf2.y, acc[m]);
        acc[m] = fmaf(af3.x, wf3.x, acc[m]);
        acc[m] = fmaf(af3.y, wf3.y, acc[m]);
      }
    }
  }

#pragma unroll
  for (int m = 0; m < MAX_M; ++m) {
    if (m < M) {
      float sum = warp_sum_f32(acc[m]);
      if (lane == 0) {
        float v = (alpha != 1.0f) ? (sum * alpha) : sum;
        if (bias != nullptr && beta != 0.0f) {
          v += beta * __bfloat162float(bias[m * bias_sm + n * bias_sn]);
        }
        out[m * out_sm + n * out_sn] = __float2bfloat16_rn(v);
      }
    }
  }
}

// ============================================================================
// 7. SDPA helpers: finite-only head_amax, ldexpf head_scale_cast, sticky check
// ============================================================================

template <typename T>
__device__ __forceinline__ float load_as_f32(T v);

template <>
__device__ __forceinline__ float load_as_f32<__nv_bfloat16>(__nv_bfloat16 v) {
  return __bfloat162float(v);
}

template <>
__device__ __forceinline__ float load_as_f32<__half>(__half v) {
  return __half2float(v);
}

template <typename T>
__global__ void head_amax_vec_kernel(
    const T* __restrict__ x,
    float* __restrict__ amax_out,
    int64_t B,
    int64_t H,
    int64_t S,
    int64_t D8,
    int64_t sb8,
    int64_t sh8,
    int64_t ss8) {
  const int64_t bh = blockIdx.x;
  if (bh >= B * H) return;
  const int64_t b = bh / H;
  const int64_t h = bh - b * H;
  const uint4* base = reinterpret_cast<const uint4*>(x) + b * sb8 + h * sh8;
  const bool contig_sd = (ss8 == D8);
  const int64_t total8 = S * D8;

  float amax = 0.f;
  for (int64_t idx = threadIdx.x; idx < total8; idx += blockDim.x) {
    uint4 v;
    if (contig_sd) {
      v = __ldg(base + idx);
    } else {
      const int64_t s = idx / D8;
      const int64_t d8 = idx - s * D8;
      v = __ldg(base + s * ss8 + d8);
    }
    if constexpr (std::is_same<T, __nv_bfloat16>::value) {
      const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f = __bfloat1622float2(p[j]);
        if (is_finite_f32(f.x)) amax = fmaxf(amax, fabsf(f.x));
        if (is_finite_f32(f.y)) amax = fmaxf(amax, fabsf(f.y));
      }
    } else {
      const __half2* p = reinterpret_cast<const __half2*>(&v);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f = __half22float2(p[j]);
        if (is_finite_f32(f.x)) amax = fmaxf(amax, fabsf(f.x));
        if (is_finite_f32(f.y)) amax = fmaxf(amax, fabsf(f.y));
      }
    }
  }
  __shared__ float smem[32];
  amax = block_max_f32(amax, smem);
  if (threadIdx.x == 0) {
    amax_out[bh] = amax;
  }
}

template <typename T>
__global__ void head_amax_kernel(
    const T* __restrict__ x,
    float* __restrict__ amax_out,
    int64_t B,
    int64_t H,
    int64_t S,
    int64_t D,
    int64_t sb,
    int64_t sh,
    int64_t ss,
    int64_t sd) {
  const int64_t bh = blockIdx.x;
  if (bh >= B * H) return;
  const int64_t b = bh / H;
  const int64_t h = bh - b * H;
  const T* base = x + b * sb + h * sh;

  float amax = 0.f;
  const int64_t SD = S * D;
  for (int64_t idx = threadIdx.x; idx < SD; idx += blockDim.x) {
    const int64_t s = idx / D;
    const int64_t d = idx - s * D;
    float f = load_as_f32<T>(base[s * ss + d * sd]);
    if (is_finite_f32(f)) {
      amax = fmaxf(amax, fabsf(f));
    }
  }
  __shared__ float smem[32];
  amax = block_max_f32(amax, smem);
  if (threadIdx.x == 0) {
    amax_out[bh] = amax;
  }
}

template <typename InT, typename OutT>
__device__ __forceinline__ OutT f32_to_out(float f);

template <>
__device__ __forceinline__ __half f32_to_out<__nv_bfloat16, __half>(float f) {
  return __float2half_rn(f);
}

template <>
__device__ __forceinline__ __half f32_to_out<__half, __half>(float f) {
  return __float2half_rn(f);
}

template <>
__device__ __forceinline__ __nv_bfloat16 f32_to_out<__half, __nv_bfloat16>(float f) {
  return __float2bfloat16_rn(f);
}

template <>
__device__ __forceinline__ __nv_bfloat16 f32_to_out<__nv_bfloat16, __nv_bfloat16>(float f) {
  return __float2bfloat16_rn(f);
}

template <typename InT, typename OutT>
__global__ void head_scale_cast_vec_kernel(
    const InT* __restrict__ x,
    const int32_t* __restrict__ exp_i32,
    OutT* __restrict__ out,
    int64_t B,
    int64_t H,
    int64_t S,
    int64_t D8,
    int64_t sb8,
    int64_t sh8,
    int64_t ss8) {
  const int64_t SD8 = S * D8;
  const int64_t total8 = B * H * SD8;
  const bool contig_sd = (ss8 == D8);
  const uint4* xv = reinterpret_cast<const uint4*>(x);
  uint4* ov = reinterpret_cast<uint4*>(out);

  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total8;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t bh = idx / SD8;
    const int64_t rem = idx - bh * SD8;
    const int64_t b = bh / H;
    const int64_t h = bh - b * H;
    const int shift = exp_i32[bh];

    uint4 v;
    if (contig_sd) {
      v = __ldg(xv + b * sb8 + h * sh8 + rem);
    } else {
      const int64_t s = rem / D8;
      const int64_t d8 = rem - s * D8;
      v = __ldg(xv + b * sb8 + h * sh8 + s * ss8 + d8);
    }

    uint4 out_v;
    float2 f[4];
    if constexpr (std::is_same<InT, __nv_bfloat16>::value) {
      const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
      for (int j = 0; j < 4; ++j) f[j] = __bfloat1622float2(p[j]);
    } else {
      const __half2* p = reinterpret_cast<const __half2*>(&v);
#pragma unroll
      for (int j = 0; j < 4; ++j) f[j] = __half22float2(p[j]);
    }

    if constexpr (std::is_same<OutT, __half>::value) {
      __half2* oh = reinterpret_cast<__half2*>(&out_v);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        oh[j] = __floats2half2_rn(ldexpf(f[j].x, shift), ldexpf(f[j].y, shift));
      }
    } else {
      __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&out_v);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        ob[j] = __floats2bfloat162_rn(ldexpf(f[j].x, shift), ldexpf(f[j].y, shift));
      }
    }
    ov[idx] = out_v;
  }
}

template <typename InT, typename OutT>
__global__ void head_scale_cast_kernel(
    const InT* __restrict__ x,
    const int32_t* __restrict__ exp_i32,
    OutT* __restrict__ out,
    int64_t B,
    int64_t H,
    int64_t S,
    int64_t D,
    int64_t sb,
    int64_t sh,
    int64_t ss,
    int64_t sd) {
  const int64_t SD = S * D;
  const int64_t total = B * H * SD;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t bh = idx / SD;
    const int64_t rem = idx - bh * SD;
    const int64_t s = rem / D;
    const int64_t d = rem - s * D;
    const int64_t b = bh / H;
    const int64_t h = bh - b * H;
    const int shift = exp_i32[bh];
    float f = load_as_f32<InT>(x[b * sb + h * sh + s * ss + d * sd]);
    out[idx] = f32_to_out<InT, OutT>(ldexpf(f, shift));
  }
}

__global__ void sdpa_check_sticky_kernel(
    const float* __restrict__ amax_q,
    const float* __restrict__ amax_k,
    const int32_t* __restrict__ eq,
    const int32_t* __restrict__ ek,
    int32_t* __restrict__ sticky_flag,
    int64_t n,
    int32_t limit) {
  int bad = 0;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    if (amax_q[i] > 0.f && amax_k[i] > 0.f && (eq[i] + ek[i] > limit)) {
      bad = 1;
    }
  }
  if (bad) {
    atomicOr(sticky_flag, 1);
  }
}

}  // namespace

// ============================================================================
// Host Launchers (ALL enforce c10::cuda::CUDAGuard)
// ============================================================================

std::tuple<at::Tensor, at::Tensor> quantize_rows_cuda(const at::Tensor& x, int64_t target_exp) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 2,
              "quantize_rows_cuda expects 2D CUDA bfloat16 tensor");
  c10::cuda::CUDAGuard device_guard(x.device());
  const int64_t R = x.size(0);
  const int64_t K = x.size(1);
  auto y = at::empty({R, K}, x.options().dtype(at::kHalf));
  auto e_inv = at::empty({R}, x.options().dtype(at::kShort));
  if (R == 0) return {y, e_inv};
  if (K == 0) {
    e_inv.zero_();
    return {y, e_inv};
  }
  auto stream = c10::cuda::getCurrentCUDAStream();
  const int threads = 256;
  const bool vec_ok = (x.stride(1) == 1) && ((K & 7) == 0) &&
                      ((x.stride(0) & 7) == 0) && is_aligned16(x.data_ptr());
  if (vec_ok) {
    quantize_rows_vec_kernel<<<static_cast<unsigned>(R), threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<__half*>(y.data_ptr()),
        e_inv.data_ptr<int16_t>(),
        R, K, x.stride(0), K, static_cast<int>(target_exp));
  } else {
    quantize_rows_general_kernel<<<static_cast<unsigned>(R), threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<__half*>(y.data_ptr()),
        e_inv.data_ptr<int16_t>(),
        R, K, x.stride(0), x.stride(1), K, static_cast<int>(target_exp));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {y, e_inv};
}

std::tuple<at::Tensor, at::Tensor> quantize_rows_3d_cuda(const at::Tensor& x, int64_t target_exp) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 3,
              "quantize_rows_3d_cuda expects 3D CUDA bfloat16 tensor");
  c10::cuda::CUDAGuard device_guard(x.device());
  const int64_t B = x.size(0);
  const int64_t R = x.size(1);
  const int64_t K = x.size(2);
  auto y = at::empty({B, R, K}, x.options().dtype(at::kHalf));
  auto e_inv = at::empty({B, R}, x.options().dtype(at::kShort));
  if (B == 0 || R == 0) return {y, e_inv};
  if (K == 0) {
    e_inv.zero_();
    return {y, e_inv};
  }
  auto stream = c10::cuda::getCurrentCUDAStream();
  quantize_rows_3d_kernel<<<static_cast<unsigned>(B * R), 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      reinterpret_cast<__half*>(y.data_ptr()),
      e_inv.data_ptr<int16_t>(),
      B, R, K, x.stride(0), x.stride(1), x.stride(2), static_cast<int>(target_exp));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {y, e_inv};
}

std::tuple<at::Tensor, at::Tensor> quantize_rows_folded_cuda(
    const at::Tensor& x, const at::Tensor& col_exp, int64_t target_exp) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 2,
              "quantize_rows_folded_cuda expects 2D CUDA bfloat16 tensor");
  TORCH_CHECK(col_exp.is_cuda() && col_exp.scalar_type() == at::kShort &&
              col_exp.dim() == 1 && col_exp.size(0) == x.size(1),
              "quantize_rows_folded_cuda: col_exp must be 1D int16 matching K");
  c10::cuda::CUDAGuard device_guard(x.device());
  auto ce = col_exp.contiguous();
  const int64_t R = x.size(0);
  const int64_t K = x.size(1);
  auto y = at::empty({R, K}, x.options().dtype(at::kHalf));
  auto e_inv = at::empty({R}, x.options().dtype(at::kShort));
  if (R == 0) return {y, e_inv};
  if (K == 0) {
    e_inv.zero_();
    return {y, e_inv};
  }
  auto stream = c10::cuda::getCurrentCUDAStream();
  const bool vec_ok = (x.stride(1) == 1) && ((K & 7) == 0) &&
                      ((x.stride(0) & 7) == 0) && is_aligned16(x.data_ptr()) &&
                      is_aligned16(ce.data_ptr());
  if (vec_ok) {
    quantize_rows_folded_vec_kernel<<<static_cast<unsigned>(R), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        ce.data_ptr<int16_t>(),
        reinterpret_cast<__half*>(y.data_ptr()),
        e_inv.data_ptr<int16_t>(),
        R, K, x.stride(0), K, static_cast<int>(target_exp));
  } else {
    quantize_rows_folded_general_kernel<<<static_cast<unsigned>(R), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        ce.data_ptr<int16_t>(),
        reinterpret_cast<__half*>(y.data_ptr()),
        e_inv.data_ptr<int16_t>(),
        R, K, x.stride(0), x.stride(1), K, static_cast<int>(target_exp));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {y, e_inv};
}

std::tuple<at::Tensor, at::Tensor> quantize_cols_cuda(
    const at::Tensor& x, int64_t target_exp, const std::optional<at::Tensor>& row_exp) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 2,
              "quantize_cols_cuda expects 2D CUDA bfloat16 tensor");
  c10::cuda::CUDAGuard device_guard(x.device());
  const int64_t R = x.size(0);
  const int64_t K = x.size(1);
  auto y = at::empty({R, K}, x.options().dtype(at::kHalf));
  auto e_inv = at::empty({K}, x.options().dtype(at::kShort));
  if (K == 0) return {y, e_inv};
  if (R == 0) {
    e_inv.zero_();
    return {y, e_inv};
  }
  auto stream = c10::cuda::getCurrentCUDAStream();
  auto col_max = at::full({K}, kNegInfExp, x.options().dtype(at::kInt));

  at::Tensor re_contig;
  const int16_t* re_ptr = nullptr;
  if (row_exp.has_value() && row_exp->defined()) {
    TORCH_CHECK(row_exp->is_cuda() && row_exp->scalar_type() == at::kShort &&
                row_exp->dim() == 1 && row_exp->size(0) == R,
                "quantize_cols_cuda: row_exp must be 1D int16 matching R");
    re_contig = row_exp->contiguous();
    re_ptr = re_contig.data_ptr<int16_t>();
  }

  const int threads = 256;
  const int col_blocks = static_cast<int>((K + threads - 1) / threads);
  const int64_t chunks = std::max<int64_t>(1, std::min<int64_t>((R + 63) / 64, 64));
  const int64_t rows_per_chunk = (R + chunks - 1) / chunks;
  col_max_exp_kernel<<<dim3(col_blocks, static_cast<unsigned>(chunks)), threads, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      re_ptr,
      col_max.data_ptr<int32_t>(),
      R, K, x.stride(0), x.stride(1), rows_per_chunk);

  col_finalize_exp_kernel<<<col_blocks, threads, 0, stream>>>(
      col_max.data_ptr<int32_t>(), e_inv.data_ptr<int16_t>(), K, static_cast<int>(target_exp));

  const int64_t total = R * K;
  const int cvt_blocks = static_cast<int>(std::min<int64_t>((total + 255) / 256, 4096));
  col_convert_kernel<<<cvt_blocks, 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      re_ptr,
      e_inv.data_ptr<int16_t>(),
      reinterpret_cast<__half*>(y.data_ptr()),
      R, K, x.stride(0), x.stride(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {y, e_inv};
}

at::Tensor row_exp_only_cuda(const at::Tensor& x, int64_t target_exp) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 2 &&
              x.stride(1) == 1 && (x.size(1) % 8 == 0) && (x.stride(0) % 8 == 0) &&
              is_aligned16(x.data_ptr()),
              "row_exp_only_cuda requires 16-byte aligned 2D BF16 tensor with K%8==0");
  c10::cuda::CUDAGuard device_guard(x.device());
  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  auto e_inv = at::empty({M}, x.options().dtype(at::kShort));
  if (M == 0) return e_inv;
  auto stream = c10::cuda::getCurrentCUDAStream();
  constexpr int warps = 4;
  row_exp_only_vec_kernel<<<static_cast<unsigned>((M + warps - 1) / warps), warps * 32, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      e_inv.data_ptr<int16_t>(),
      M, K, x.stride(0), static_cast<int>(target_exp));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return e_inv;
}

void accumulate_ldexp_2d_cuda(
    const at::Tensor& c_fp32,
    const at::Tensor& ea,
    at::Tensor& acc_fp32) {
  c10::cuda::CUDAGuard device_guard(c_fp32.device());
  const int64_t M = c_fp32.size(0);
  const int64_t N = c_fp32.size(1);
  if (M == 0 || N == 0) return;
  auto stream = c10::cuda::getCurrentCUDAStream();
  const int64_t total = M * N;
  const int blocks = static_cast<int>(std::min<int64_t>((total + 255) / 256, 4096));
  accumulate_ldexp_2d_kernel<<<blocks, 256, 0, stream>>>(
      c_fp32.data_ptr<float>(), ea.data_ptr<int16_t>(), acc_fp32.data_ptr<float>(), M, N);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void epilogue_ldexp_2d_cuda(
    const at::Tensor& c_fp32,
    const at::Tensor& ea,
    const std::optional<at::Tensor>& eb,
    const std::optional<at::Tensor>& bias,
    at::Tensor& out,
    int64_t n_offset,
    float alpha,
    float beta) {
  TORCH_CHECK(c_fp32.is_cuda() && c_fp32.scalar_type() == at::kFloat && c_fp32.is_contiguous(),
              "epilogue_ldexp_2d_cuda expects contiguous CUDA float32 c_fp32");
  c10::cuda::CUDAGuard device_guard(c_fp32.device());
  const int64_t M = c_fp32.size(0);
  const int64_t Nc = c_fp32.size(1);
  if (M == 0 || Nc == 0) return;

  const int64_t eb_off = (eb.has_value() && eb->defined() && eb->size(0) > Nc) ? n_offset : 0;
  const int16_t* eb_ptr = (eb.has_value() && eb->defined()) ? (eb->data_ptr<int16_t>() + eb_off) : nullptr;

  const __nv_bfloat16* bias_ptr = nullptr;
  int64_t bias_sm = 0, bias_sn = 0;
  if (bias.has_value() && bias->defined() && beta != 0.0f) {
    bias_ptr = reinterpret_cast<const __nv_bfloat16*>(bias->data_ptr());
    if (bias->dim() == 0) {
      bias_sm = 0;
      bias_sn = 0;
    } else if (bias->dim() == 1) {
      bias_sm = 0;
      bias_sn = (bias->size(0) == 1) ? 0 : bias->stride(0);
    } else {
      bias_sm = (bias->size(0) == 1) ? 0 : bias->stride(0);
      bias_sn = (bias->size(1) == 1) ? 0 : bias->stride(1);
    }
    bias_ptr += n_offset * bias_sn;
  }

  __nv_bfloat16* out_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr()) + n_offset * out.stride(1);
  auto stream = c10::cuda::getCurrentCUDAStream();

  const bool vec_ok = ((Nc & 7) == 0) &&
                      (out.stride(1) == 1) && ((out.stride(0) & 7) == 0) &&
                      is_aligned16(out_ptr) && is_aligned16(c_fp32.data_ptr()) &&
                      (eb_ptr == nullptr || is_aligned16(eb_ptr)) &&
                      (bias_ptr == nullptr || bias_sn != 1 || (((bias_sm & 7) == 0) && is_aligned16(bias_ptr)));

  if (vec_ok) {
    const int64_t total8 = M * (Nc >> 3);
    const int blocks = static_cast<int>(std::min<int64_t>((total8 + 255) / 256, 4096));
    epilogue_ldexp_2d_vec_kernel<<<blocks, 256, 0, stream>>>(
        c_fp32.data_ptr<float>(),
        ea.data_ptr<int16_t>(),
        eb_ptr,
        bias_ptr,
        bias_sm,
        bias_sn,
        out_ptr,
        M, Nc, out.stride(0), alpha, beta);
  } else {
    const int64_t total = M * Nc;
    const int blocks = static_cast<int>(std::min<int64_t>((total + 255) / 256, 4096));
    epilogue_ldexp_2d_general_kernel<<<blocks, 256, 0, stream>>>(
        c_fp32.data_ptr<float>(),
        ea.data_ptr<int16_t>(),
        eb_ptr,
        bias_ptr,
        bias_sm,
        bias_sn,
        out_ptr,
        M, Nc, out.stride(0), out.stride(1), alpha, beta);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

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
    float beta) {
  TORCH_CHECK(c_fp32.is_cuda() && c_fp32.scalar_type() == at::kFloat && c_fp32.is_contiguous(),
              "epilogue_ldexp_3d_cuda expects contiguous CUDA float32 c_fp32");
  c10::cuda::CUDAGuard device_guard(c_fp32.device());
  const int64_t Bc = c_fp32.size(0);
  const int64_t M = c_fp32.size(1);
  const int64_t Nc = c_fp32.size(2);
  if (Bc == 0 || M == 0 || Nc == 0) return;

  const int16_t* ea_ptr = ea.data_ptr<int16_t>() + b_offset * ea_batch_stride;
  const int16_t* eb_ptr = eb.data_ptr<int16_t>() + b_offset * eb_batch_stride + n_offset;

  const __nv_bfloat16* bias_ptr = nullptr;
  int64_t bias_sb = 0, bias_sm = 0, bias_sn = 0;
  if (bias.has_value() && bias->defined() && beta != 0.0f) {
    bias_ptr = reinterpret_cast<const __nv_bfloat16*>(bias->data_ptr());
    if (bias->dim() == 0) {
      bias_sb = bias_sm = bias_sn = 0;
    } else if (bias->dim() == 1) {
      bias_sb = bias_sm = 0;
      bias_sn = (bias->size(0) == 1) ? 0 : bias->stride(0);
    } else if (bias->dim() == 2) {
      bias_sb = 0;
      bias_sm = (bias->size(0) == 1) ? 0 : bias->stride(0);
      bias_sn = (bias->size(1) == 1) ? 0 : bias->stride(1);
    } else {
      bias_sb = (bias->size(0) == 1) ? 0 : bias->stride(0);
      bias_sm = (bias->size(1) == 1) ? 0 : bias->stride(1);
      bias_sn = (bias->size(2) == 1) ? 0 : bias->stride(2);
    }
    bias_ptr += b_offset * bias_sb + n_offset * bias_sn;
  }

  __nv_bfloat16* out_ptr =
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()) + b_offset * out.stride(0) + n_offset * out.stride(2);
  auto stream = c10::cuda::getCurrentCUDAStream();
  const int64_t total = Bc * M * Nc;
  const int blocks = static_cast<int>(std::min<int64_t>((total + 255) / 256, 4096));
  epilogue_ldexp_3d_kernel<<<blocks, 256, 0, stream>>>(
      c_fp32.data_ptr<float>(),
      ea_ptr, ea_batch_stride,
      eb_ptr, eb_batch_stride,
      bias_ptr, bias_sb, bias_sm, bias_sn,
      out_ptr,
      Bc, M, Nc, out.stride(0), out.stride(1), out.stride(2), alpha, beta);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void bf16_skinny_gemm_cuda(
    const at::Tensor& a,
    const at::Tensor& w_nk,
    const std::optional<at::Tensor>& bias,
    at::Tensor& out,
    float alpha,
    float beta) {
  c10::cuda::CUDAGuard device_guard(a.device());
  const int64_t M = a.size(0);
  const int64_t K = a.size(1);
  const int64_t N = w_nk.size(0);
  TORCH_CHECK(M >= 1 && M <= 32 && (K % 8 == 0),
              "bf16_skinny_gemm_cuda requires 1 <= M <= 32 and K % 8 == 0");

  const __nv_bfloat16* bias_ptr = nullptr;
  int64_t bias_sm = 0, bias_sn = 0;
  if (bias.has_value() && bias->defined() && beta != 0.0f) {
    bias_ptr = reinterpret_cast<const __nv_bfloat16*>(bias->data_ptr());
    if (bias->dim() == 0) {
      bias_sm = bias_sn = 0;
    } else if (bias->dim() == 1) {
      bias_sm = 0;
      bias_sn = (bias->size(0) == 1) ? 0 : bias->stride(0);
    } else {
      bias_sm = (bias->size(0) == 1) ? 0 : bias->stride(0);
      bias_sn = (bias->size(1) == 1) ? 0 : bias->stride(1);
    }
  }

  auto stream = c10::cuda::getCurrentCUDAStream();
  constexpr int warps = 4;
  const unsigned grid = static_cast<unsigned>((N + warps - 1) / warps);
  const auto* a_ptr = reinterpret_cast<const __nv_bfloat16*>(a.data_ptr());
  const auto* w_ptr = reinterpret_cast<const __nv_bfloat16*>(w_nk.data_ptr());
  auto* o_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());

  if (M <= 4) {
    bf16_skinny_gemm_vec_kernel<4><<<grid, warps * 32, 0, stream>>>(
        a_ptr, a.stride(0), w_ptr, w_nk.stride(0), bias_ptr, bias_sm, bias_sn,
        o_ptr, out.stride(0), out.stride(1), (int)M, (int)N, (int)K, alpha, beta);
  } else if (M <= 8) {
    bf16_skinny_gemm_vec_kernel<8><<<grid, warps * 32, 0, stream>>>(
        a_ptr, a.stride(0), w_ptr, w_nk.stride(0), bias_ptr, bias_sm, bias_sn,
        o_ptr, out.stride(0), out.stride(1), (int)M, (int)N, (int)K, alpha, beta);
  } else if (M <= 16) {
    bf16_skinny_gemm_vec_kernel<16><<<grid, warps * 32, 0, stream>>>(
        a_ptr, a.stride(0), w_ptr, w_nk.stride(0), bias_ptr, bias_sm, bias_sn,
        o_ptr, out.stride(0), out.stride(1), (int)M, (int)N, (int)K, alpha, beta);
  } else {
    bf16_skinny_gemm_vec_kernel<32><<<grid, warps * 32, 0, stream>>>(
        a_ptr, a.stride(0), w_ptr, w_nk.stride(0), bias_ptr, bias_sm, bias_sn,
        o_ptr, out.stride(0), out.stride(1), (int)M, (int)N, (int)K, alpha, beta);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

at::Tensor head_amax_cuda(const at::Tensor& x) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 4 &&
              (x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kHalf),
              "head_amax_cuda expects 4D CUDA bf16 or fp16 tensor");
  c10::cuda::CUDAGuard device_guard(x.device());
  const int64_t B = x.size(0), H = x.size(1), S = x.size(2), D = x.size(3);
  auto out = at::empty({B, H}, x.options().dtype(at::kFloat));
  if (B == 0 || H == 0) return out;
  if (S == 0 || D == 0) {
    out.zero_();
    return out;
  }
  auto stream = c10::cuda::getCurrentCUDAStream();
  const bool vec_ok = (x.stride(3) == 1) && ((D & 7) == 0) &&
                      ((x.stride(0) & 7) == 0) && ((x.stride(1) & 7) == 0) && ((x.stride(2) & 7) == 0) &&
                      is_aligned16(x.data_ptr());
  if (vec_ok) {
    if (x.scalar_type() == at::kBFloat16) {
      head_amax_vec_kernel<__nv_bfloat16><<<static_cast<unsigned>(B * H), 256, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
          out.data_ptr<float>(),
          B, H, S, D >> 3, x.stride(0) >> 3, x.stride(1) >> 3, x.stride(2) >> 3);
    } else {
      head_amax_vec_kernel<__half><<<static_cast<unsigned>(B * H), 256, 0, stream>>>(
          reinterpret_cast<const __half*>(x.data_ptr()),
          out.data_ptr<float>(),
          B, H, S, D >> 3, x.stride(0) >> 3, x.stride(1) >> 3, x.stride(2) >> 3);
    }
  } else if (x.scalar_type() == at::kBFloat16) {
    head_amax_kernel<__nv_bfloat16><<<static_cast<unsigned>(B * H), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        out.data_ptr<float>(),
        B, H, S, D, x.stride(0), x.stride(1), x.stride(2), x.stride(3));
  } else {
    head_amax_kernel<__half><<<static_cast<unsigned>(B * H), 256, 0, stream>>>(
        reinterpret_cast<const __half*>(x.data_ptr()),
        out.data_ptr<float>(),
        B, H, S, D, x.stride(0), x.stride(1), x.stride(2), x.stride(3));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

at::Tensor head_scale_cast_cuda(const at::Tensor& x, const at::Tensor& exp_i32, at::ScalarType out_dtype) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 4 &&
              (x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kHalf),
              "head_scale_cast_cuda expects 4D CUDA bf16 or fp16 tensor");
  TORCH_CHECK(out_dtype == at::kBFloat16 || out_dtype == at::kHalf,
              "head_scale_cast_cuda supports bf16 or fp16 output");
  c10::cuda::CUDAGuard device_guard(x.device());
  const int64_t B = x.size(0), H = x.size(1), S = x.size(2), D = x.size(3);
  auto e = exp_i32.to(x.device(), at::kInt).expand({B, H}).contiguous();
  auto out = at::empty({B, H, S, D}, x.options().dtype(out_dtype));
  if (out.numel() == 0) return out;
  auto stream = c10::cuda::getCurrentCUDAStream();
  const bool vec_ok = (x.stride(3) == 1) && ((D & 7) == 0) &&
                      ((x.stride(0) & 7) == 0) && ((x.stride(1) & 7) == 0) && ((x.stride(2) & 7) == 0) &&
                      is_aligned16(x.data_ptr()) && is_aligned16(out.data_ptr());
  if (vec_ok) {
    const int64_t total8 = out.numel() >> 3;
    const int blocks = static_cast<int>(std::min<int64_t>((total8 + 255) / 256, 4096));
    if (x.scalar_type() == at::kBFloat16 && out_dtype == at::kHalf) {
      head_scale_cast_vec_kernel<__nv_bfloat16, __half><<<blocks, 256, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), e.data_ptr<int32_t>(),
          reinterpret_cast<__half*>(out.data_ptr()),
          B, H, S, D >> 3, x.stride(0) >> 3, x.stride(1) >> 3, x.stride(2) >> 3);
    } else if (x.scalar_type() == at::kHalf && out_dtype == at::kBFloat16) {
      head_scale_cast_vec_kernel<__half, __nv_bfloat16><<<blocks, 256, 0, stream>>>(
          reinterpret_cast<const __half*>(x.data_ptr()), e.data_ptr<int32_t>(),
          reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
          B, H, S, D >> 3, x.stride(0) >> 3, x.stride(1) >> 3, x.stride(2) >> 3);
    } else if (x.scalar_type() == at::kHalf && out_dtype == at::kHalf) {
      head_scale_cast_vec_kernel<__half, __half><<<blocks, 256, 0, stream>>>(
          reinterpret_cast<const __half*>(x.data_ptr()), e.data_ptr<int32_t>(),
          reinterpret_cast<__half*>(out.data_ptr()),
          B, H, S, D >> 3, x.stride(0) >> 3, x.stride(1) >> 3, x.stride(2) >> 3);
    } else {
      head_scale_cast_vec_kernel<__nv_bfloat16, __nv_bfloat16><<<blocks, 256, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), e.data_ptr<int32_t>(),
          reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
          B, H, S, D >> 3, x.stride(0) >> 3, x.stride(1) >> 3, x.stride(2) >> 3);
    }
  } else {
    const int blocks = static_cast<int>(std::min<int64_t>((out.numel() + 255) / 256, 4096));
    if (x.scalar_type() == at::kBFloat16 && out_dtype == at::kHalf) {
      head_scale_cast_kernel<__nv_bfloat16, __half><<<blocks, 256, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), e.data_ptr<int32_t>(),
          reinterpret_cast<__half*>(out.data_ptr()),
          B, H, S, D, x.stride(0), x.stride(1), x.stride(2), x.stride(3));
    } else if (x.scalar_type() == at::kHalf && out_dtype == at::kBFloat16) {
      head_scale_cast_kernel<__half, __nv_bfloat16><<<blocks, 256, 0, stream>>>(
          reinterpret_cast<const __half*>(x.data_ptr()), e.data_ptr<int32_t>(),
          reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
          B, H, S, D, x.stride(0), x.stride(1), x.stride(2), x.stride(3));
    } else if (x.scalar_type() == at::kHalf && out_dtype == at::kHalf) {
      head_scale_cast_kernel<__half, __half><<<blocks, 256, 0, stream>>>(
          reinterpret_cast<const __half*>(x.data_ptr()), e.data_ptr<int32_t>(),
          reinterpret_cast<__half*>(out.data_ptr()),
          B, H, S, D, x.stride(0), x.stride(1), x.stride(2), x.stride(3));
    } else {
      head_scale_cast_kernel<__nv_bfloat16, __nv_bfloat16><<<blocks, 256, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), e.data_ptr<int32_t>(),
          reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
          B, H, S, D, x.stride(0), x.stride(1), x.stride(2), x.stride(3));
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

void sdpa_check_sticky_cuda(
    const at::Tensor& amax_q,
    const at::Tensor& amax_k,
    const at::Tensor& eq,
    const at::Tensor& ek,
    at::Tensor& sticky_flag,
    int64_t limit) {
  c10::cuda::CUDAGuard device_guard(amax_q.device());
  auto aq = amax_q.contiguous();
  auto ak = amax_k.contiguous();
  auto q_e = eq.to(at::kInt).contiguous();
  auto k_e = ek.to(at::kInt).contiguous();
  const int64_t n = aq.numel();
  if (n == 0) return;
  auto stream = c10::cuda::getCurrentCUDAStream();
  const int blocks = static_cast<int>(std::min<int64_t>((n + 127) / 128, 32));
  sdpa_check_sticky_kernel<<<blocks, 128, 0, stream>>>(
      aq.data_ptr<float>(), ak.data_ptr<float>(),
      q_e.data_ptr<int32_t>(), k_e.data_ptr<int32_t>(),
      sticky_flag.data_ptr<int32_t>(), n, static_cast<int32_t>(limit));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace volta_bf16
