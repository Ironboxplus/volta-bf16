// volta-bf16/core/epilogue.cu — Inference ldexp epilogues (BF16 & FP32 out) + cuBLAS GEMM launcher.
// Strictly zero PyTorch/ATen/Python deps; compiles standalone for sm_70 + sm_75 with 0/0 spills.

#include "format.cuh"
#include "kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace volta_bf16 {
namespace core {
inline namespace v0_4 {
namespace {

__host__ __device__ __forceinline__ bool is_aligned8(const void* ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u;
}

// Splits finite non-zero alpha != 1.0f into m_alpha * 2^e_alpha so m_alpha stays near unity,
// preventing premature FP32 overflow or subnormal precision loss before ldexpf.
inline void split_alpha_frexp(float alpha, float& m_alpha, int& e_alpha) {
  m_alpha = alpha;
  e_alpha = 0;
  if (alpha != 1.0f && alpha != 0.0f && std::isfinite(alpha)) {
    m_alpha = std::frexp(alpha, &e_alpha);
    if (m_alpha == 0.5f) {
      m_alpha = 1.0f;
      e_alpha -= 1;
    } else if (m_alpha == -0.5f) {
      m_alpha = -1.0f;
      e_alpha -= 1;
    }
  }
}

// ============================================================================
// 1. 2D & 3D ldexpf epilogue kernels (BF16 output & FP32 accumulate)
// ============================================================================

__global__ void __launch_bounds__(256) accumulate_ldexp_2d_kernel(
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

__device__ __forceinline__ uint32_t epilogue_pair_to_bf16x2(
    float c0,
    float c1,
    int e0,
    int e1,
    float m_alpha,
    float b0,
    float b1,
    float beta,
    bool has_bias) {
  if (m_alpha != 1.0f) {
    c0 *= m_alpha;
    c1 *= m_alpha;
  }
  float v0 = ldexpf(c0, e0);
  float v1 = ldexpf(c1, e1);
  if (has_bias) {
    v0 += beta * b0;
    v1 += beta * b1;
  }
  return f32x2_to_bf16x2_rn(v0, v1);
}

__global__ void __launch_bounds__(256) epilogue_ldexp_2d_vec_kernel(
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
    float m_alpha,
    float beta,
    int exp_bias,
    bool eb_is_scalar) {
  const int64_t Nc8 = Nc >> 3;
  const int64_t total8 = M * Nc8;
  const bool has_bias = (bias != nullptr && beta != 0.0f);
  const int eb_dev = (eb != nullptr && eb_is_scalar) ? static_cast<int>(__ldg(eb)) : 0;
  const bool per_col_eb = (eb != nullptr && !eb_is_scalar);

  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total8;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t m = idx / Nc8;
    const int64_t n8 = idx - m * Nc8;
    const int64_t n = n8 << 3;

    const float4 c0 = __ldg(reinterpret_cast<const float4*>(c_fp32 + m * Nc + n));
    const float4 c1 = __ldg(reinterpret_cast<const float4*>(c_fp32 + m * Nc + n + 4));
    const int ea_m = static_cast<int>(__ldg(ea + m)) + exp_bias + eb_dev;

    int e0, e1, e2, e3, e4, e5, e6, e7;
    if (per_col_eb) {
      const uint4 ev = __ldg(reinterpret_cast<const uint4*>(eb + n));
      e0 = ea_m + static_cast<int>(static_cast<int16_t>(ev.x & 0xFFFFu));
      e1 = ea_m + static_cast<int>(static_cast<int16_t>(ev.x >> 16));
      e2 = ea_m + static_cast<int>(static_cast<int16_t>(ev.y & 0xFFFFu));
      e3 = ea_m + static_cast<int>(static_cast<int16_t>(ev.y >> 16));
      e4 = ea_m + static_cast<int>(static_cast<int16_t>(ev.z & 0xFFFFu));
      e5 = ea_m + static_cast<int>(static_cast<int16_t>(ev.z >> 16));
      e6 = ea_m + static_cast<int>(static_cast<int16_t>(ev.w & 0xFFFFu));
      e7 = ea_m + static_cast<int>(static_cast<int16_t>(ev.w >> 16));
    } else {
      e0 = e1 = e2 = e3 = e4 = e5 = e6 = e7 = ea_m;
    }

    float2 bf0 = make_float2(0.f, 0.f);
    float2 bf1 = make_float2(0.f, 0.f);
    float2 bf2 = make_float2(0.f, 0.f);
    float2 bf3 = make_float2(0.f, 0.f);
    if (has_bias) {
      if (bias_sn == 1) {
        const uint4 bv = __ldg(reinterpret_cast<const uint4*>(bias + m * bias_sm + n));
        bf0 = bf16x2_bits_to_f2(bv.x);
        bf1 = bf16x2_bits_to_f2(bv.y);
        bf2 = bf16x2_bits_to_f2(bv.z);
        bf3 = bf16x2_bits_to_f2(bv.w);
      } else {
        const __nv_bfloat16* brow = bias + m * bias_sm;
        bf0 = make_float2(__bfloat162float(brow[(n + 0) * bias_sn]),
                          __bfloat162float(brow[(n + 1) * bias_sn]));
        bf1 = make_float2(__bfloat162float(brow[(n + 2) * bias_sn]),
                          __bfloat162float(brow[(n + 3) * bias_sn]));
        bf2 = make_float2(__bfloat162float(brow[(n + 4) * bias_sn]),
                          __bfloat162float(brow[(n + 5) * bias_sn]));
        bf3 = make_float2(__bfloat162float(brow[(n + 6) * bias_sn]),
                          __bfloat162float(brow[(n + 7) * bias_sn]));
      }
    }

    uint4 packed;
    packed.x = epilogue_pair_to_bf16x2(c0.x, c0.y, e0, e1, m_alpha, bf0.x, bf0.y, beta, has_bias);
    packed.y = epilogue_pair_to_bf16x2(c0.z, c0.w, e2, e3, m_alpha, bf1.x, bf1.y, beta, has_bias);
    packed.z = epilogue_pair_to_bf16x2(c1.x, c1.y, e4, e5, m_alpha, bf2.x, bf2.y, beta, has_bias);
    packed.w = epilogue_pair_to_bf16x2(c1.z, c1.w, e6, e7, m_alpha, bf3.x, bf3.y, beta, has_bias);
    *reinterpret_cast<uint4*>(out + m * out_sm + n) = packed;
  }
}

__global__ void __launch_bounds__(256) epilogue_ldexp_2d_general_kernel(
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
    float m_alpha,
    float beta,
    int exp_bias,
    bool eb_is_scalar) {
  const int64_t total = M * Nc;
  const int eb_dev = (eb != nullptr && eb_is_scalar) ? static_cast<int>(__ldg(eb)) : 0;
  const bool per_col_eb = (eb != nullptr && !eb_is_scalar);
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t m = idx / Nc;
    const int64_t n = idx - m * Nc;
    float c = c_fp32[idx];
    if (m_alpha != 1.0f) c *= m_alpha;
    const int exp_sum =
        static_cast<int>(ea[m]) + exp_bias + eb_dev + (per_col_eb ? static_cast<int>(eb[n]) : 0);
    float v = ldexpf(c, exp_sum);
    if (bias != nullptr && beta != 0.0f) {
      v += beta * __bfloat162float(bias[m * bias_sm + n * bias_sn]);
    }
    out[m * out_sm + n * out_sn] = f32_to_bf16_rn(v);
  }
}

__global__ void __launch_bounds__(256) epilogue_ldexp_3d_kernel(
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
    float m_alpha,
    float beta,
    int e_alpha) {
  const int64_t MN = M * Nc;
  const int64_t total = Bc * MN;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t b = idx / MN;
    const int64_t rem = idx - b * MN;
    const int64_t m = rem / Nc;
    const int64_t n = rem - m * Nc;
    float c = c_fp32[idx];
    if (m_alpha != 1.0f) c *= m_alpha;
    const int exp_sum =
        static_cast<int>(ea[b * ea_sb + m]) + static_cast<int>(eb[b * eb_sb + n]) + e_alpha;
    float v = ldexpf(c, exp_sum);
    if (bias != nullptr && beta != 0.0f) {
      v += beta * __bfloat162float(bias[b * bias_sb + m * bias_sm + n * bias_sn]);
    }
    out[b * out_sb + m * out_sm + n * out_sn] = f32_to_bf16_rn(v);
  }
}

// ============================================================================
// 2. Exact FP32 output epilogue: ldexpf(c * alpha, ea[m] + (eb ? eb[n] : eb_scalar)) + bias
// ============================================================================

// Note: c_fp32 and out_f32 intentionally omit __restrict__ and __ldg on c_fp32 so in-place
// c_fp32 == out_f32 execution is strictly UB-free.
template <int BIAS_MODE>  // 0 = none, 1 = bf16, 2 = f32
__global__ void __launch_bounds__(256) epilogue_ldexp_2d_f32_vec_kernel(
    const float* c_fp32,
    const int16_t* __restrict__ ea,
    const int16_t* __restrict__ eb,
    const __nv_bfloat16* __restrict__ bias_bf16,
    const float* __restrict__ bias_f32,
    float* out_f32,
    int64_t M,
    int64_t Nc,
    int64_t out_sm,
    float m_alpha,
    int exp_bias,
    bool eb_is_scalar) {
  const int64_t Nc4 = Nc >> 2;
  const int64_t total4 = M * Nc4;
  const int eb_dev = (eb != nullptr && eb_is_scalar) ? static_cast<int>(__ldg(eb)) : 0;
  const bool per_col_eb = (eb != nullptr && !eb_is_scalar);

  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total4;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t m = idx / Nc4;
    const int64_t n4 = idx - m * Nc4;
    const int64_t n = n4 << 2;

    float4 c = *reinterpret_cast<const float4*>(c_fp32 + m * Nc + n);
    if (m_alpha != 1.0f) {
      c.x *= m_alpha;
      c.y *= m_alpha;
      c.z *= m_alpha;
      c.w *= m_alpha;
    }

    const int ea_m = static_cast<int>(__ldg(ea + m)) + exp_bias + eb_dev;
    int e0, e1, e2, e3;
    if (per_col_eb) {
      const uint2 ev = __ldg(reinterpret_cast<const uint2*>(eb + n));
      e0 = ea_m + static_cast<int>(static_cast<int16_t>(ev.x & 0xFFFFu));
      e1 = ea_m + static_cast<int>(static_cast<int16_t>(ev.x >> 16));
      e2 = ea_m + static_cast<int>(static_cast<int16_t>(ev.y & 0xFFFFu));
      e3 = ea_m + static_cast<int>(static_cast<int16_t>(ev.y >> 16));
    } else {
      e0 = e1 = e2 = e3 = ea_m;
    }

    float4 out;
    out.x = ldexpf(c.x, e0);
    out.y = ldexpf(c.y, e1);
    out.z = ldexpf(c.z, e2);
    out.w = ldexpf(c.w, e3);

    if constexpr (BIAS_MODE == 1) {
      const uint2 bv = __ldg(reinterpret_cast<const uint2*>(bias_bf16 + n));
      const float2 b01 = bf16x2_bits_to_f2(bv.x);
      const float2 b23 = bf16x2_bits_to_f2(bv.y);
      out.x += b01.x;
      out.y += b01.y;
      out.z += b23.x;
      out.w += b23.y;
    } else if constexpr (BIAS_MODE == 2) {
      const float4 bv = __ldg(reinterpret_cast<const float4*>(bias_f32 + n));
      out.x += bv.x;
      out.y += bv.y;
      out.z += bv.z;
      out.w += bv.w;
    }

    *reinterpret_cast<float4*>(out_f32 + m * out_sm + n) = out;
  }
}

template <int BIAS_MODE>
__global__ void __launch_bounds__(256) epilogue_ldexp_2d_f32_general_kernel(
    const float* c_fp32,
    const int16_t* __restrict__ ea,
    const int16_t* __restrict__ eb,
    const __nv_bfloat16* __restrict__ bias_bf16,
    const float* __restrict__ bias_f32,
    float* out_f32,
    int64_t M,
    int64_t Nc,
    int64_t out_sm,
    int64_t out_sn,
    float m_alpha,
    int exp_bias,
    bool eb_is_scalar) {
  const int64_t total = M * Nc;
  const int eb_dev = (eb != nullptr && eb_is_scalar) ? static_cast<int>(__ldg(eb)) : 0;
  const bool per_col_eb = (eb != nullptr && !eb_is_scalar);
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t m = idx / Nc;
    const int64_t n = idx - m * Nc;
    float c = c_fp32[idx];
    if (m_alpha != 1.0f) c *= m_alpha;
    const int e = static_cast<int>(__ldg(ea + m)) + exp_bias + eb_dev +
                  (per_col_eb ? static_cast<int>(__ldg(eb + n)) : 0);
    float v = ldexpf(c, e);
    if constexpr (BIAS_MODE == 1) {
      v += __bfloat162float(__ldg(bias_bf16 + n));
    } else if constexpr (BIAS_MODE == 2) {
      v += __ldg(bias_f32 + n);
    }
    out_f32[m * out_sm + n * out_sn] = v;
  }
}

template <int BIAS_MODE>
cudaError_t launch_epilogue_ldexp_2d_f32(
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
    float m_alpha,
    cudaStream_t stream,
    int exp_bias,
    bool eb_is_scalar) {
  const bool vec_ok =
      ((Nc & 3) == 0) && (out_sn == 1) && ((out_sm & 3) == 0) &&
      is_aligned16(c_fp32) && is_aligned16(out_f32) &&
      (eb == nullptr || eb_is_scalar || is_aligned8(eb)) &&
      (bias_bf16 == nullptr || is_aligned8(bias_bf16)) &&
      (bias_f32 == nullptr || is_aligned16(bias_f32));
  if (vec_ok) {
    const int64_t total4 = M * (Nc >> 2);
    const int blocks = static_cast<int>(std::min<int64_t>((total4 + 255) / 256, 4096));
    epilogue_ldexp_2d_f32_vec_kernel<BIAS_MODE><<<blocks, 256, 0, stream>>>(
        c_fp32, ea, eb, bias_bf16, bias_f32, out_f32, M, Nc, out_sm, m_alpha, exp_bias, eb_is_scalar);
  } else {
    const int64_t total = M * Nc;
    const int blocks = static_cast<int>(std::min<int64_t>((total + 255) / 256, 4096));
    epilogue_ldexp_2d_f32_general_kernel<BIAS_MODE><<<blocks, 256, 0, stream>>>(
        c_fp32, ea, eb, bias_bf16, bias_f32, out_f32, M, Nc, out_sm, out_sn, m_alpha, exp_bias, eb_is_scalar);
  }
  return cudaGetLastError();
}

// ============================================================================
// 3. Fused FP32 GEMM ldexp epilogue + gated activation + FP16 row packing
//    Reads c_fp32 [M, 2*D] once in 1-pass (256t D<=4096, 1024t 4096<D<=24576),
//    or falls back to 2-pass for D>24576 / unaligned D.
// ============================================================================

__device__ __forceinline__ float fmax_finite_f32(float amax, float x) {
  return is_finite_f32(x) ? fmaxf(amax, fabsf(x)) : amax;
}

__device__ __forceinline__ float fmax_finite_f4(float amax, const float4& v) {
  amax = fmax_finite_f32(amax, v.x);
  amax = fmax_finite_f32(amax, v.y);
  amax = fmax_finite_f32(amax, v.z);
  amax = fmax_finite_f32(amax, v.w);
  return amax;
}

__device__ __forceinline__ uint2 float4_ldexp_to_half4(const float4& v, int shift) {
  const __half2 h0 = __floats2half2_rn(ldexpf(v.x, shift), ldexpf(v.y, shift));
  const __half2 h1 = __floats2half2_rn(ldexpf(v.z, shift), ldexpf(v.w, shift));
  uint2 out;
  std::memcpy(&out.x, &h0, sizeof(out.x));
  std::memcpy(&out.y, &h1, sizeof(out.y));
  return out;
}

__device__ __forceinline__ uint4 float4x2_ldexp_to_half8(
    const float4& v0, const float4& v1, int shift) {
  const uint2 lo = float4_ldexp_to_half4(v0, shift);
  const uint2 hi = float4_ldexp_to_half4(v1, shift);
  return make_uint4(lo.x, lo.y, hi.x, hi.y);
}

template <int ACT_TYPE, int EB_PER_COL>
__device__ __forceinline__ float4 eval_epilogue_act_mul_4(
    const float4* cg4,
    const float4* cu4,
    const int16_t* eb,
    int64_t D,
    int64_t vc4,
    int row_base_exp) {
  const float4 g = __ldg(cg4 + vc4);
  const float4 u = __ldg(cu4 + vc4);
  float4 v;
  if constexpr (EB_PER_COL == 0) {
    v.x = apply_act_f32<ACT_TYPE>(ldexpf(g.x, row_base_exp)) * ldexpf(u.x, row_base_exp);
    v.y = apply_act_f32<ACT_TYPE>(ldexpf(g.y, row_base_exp)) * ldexpf(u.y, row_base_exp);
    v.z = apply_act_f32<ACT_TYPE>(ldexpf(g.z, row_base_exp)) * ldexpf(u.z, row_base_exp);
    v.w = apply_act_f32<ACT_TYPE>(ldexpf(g.w, row_base_exp)) * ldexpf(u.w, row_base_exp);
  } else {
    const uint2 eg = __ldg(reinterpret_cast<const uint2*>(eb) + vc4);
    const uint2 eu = __ldg(reinterpret_cast<const uint2*>(eb + D) + vc4);
    v.x = apply_act_f32<ACT_TYPE>(ldexpf(g.x, row_base_exp + static_cast<int>(static_cast<int16_t>(eg.x & 0xFFFFu)))) *
          ldexpf(u.x, row_base_exp + static_cast<int>(static_cast<int16_t>(eu.x & 0xFFFFu)));
    v.y = apply_act_f32<ACT_TYPE>(ldexpf(g.y, row_base_exp + static_cast<int>(static_cast<int16_t>(eg.x >> 16)))) *
          ldexpf(u.y, row_base_exp + static_cast<int>(static_cast<int16_t>(eu.x >> 16)));
    v.z = apply_act_f32<ACT_TYPE>(ldexpf(g.z, row_base_exp + static_cast<int>(static_cast<int16_t>(eg.y & 0xFFFFu)))) *
          ldexpf(u.z, row_base_exp + static_cast<int>(static_cast<int16_t>(eu.y & 0xFFFFu)));
    v.w = apply_act_f32<ACT_TYPE>(ldexpf(g.w, row_base_exp + static_cast<int>(static_cast<int16_t>(eg.y >> 16)))) *
          ldexpf(u.w, row_base_exp + static_cast<int>(static_cast<int16_t>(eu.y >> 16)));
  }
  return v;
}

template <int ACT_TYPE, int EB_PER_COL, int CACHE_VECS>
__global__ void __launch_bounds__(256) epilogue_act_mul_pack_f32_1pass_kernel(
    const float* __restrict__ c_fp32,
    const int16_t* __restrict__ ea,
    const int16_t* __restrict__ eb,
    int eb_scalar,
    __half* __restrict__ y16_out,
    int16_t* __restrict__ e_inv_out,
    int64_t M,
    int64_t D,
    int target_exp) {
  const int64_t m = static_cast<int64_t>(blockIdx.x);
  if (m >= M) return;

  const int row_base_exp =
      static_cast<int>(__ldg(ea + m)) +
      ((EB_PER_COL == 0) ? ((eb != nullptr) ? static_cast<int>(__ldg(eb)) : eb_scalar) : 0);

  const float* row_c = c_fp32 + m * (D << 1);
  const float4* cg4 = reinterpret_cast<const float4*>(row_c);
  const float4* cu4 = reinterpret_cast<const float4*>(row_c + D);
  uint4* yr = reinterpret_cast<uint4*>(y16_out + m * D);
  const int64_t D8 = D >> 3;
  const int64_t idx0 = static_cast<int64_t>(threadIdx.x);

  float4 a0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 a1 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 b0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 b1 = make_float4(0.f, 0.f, 0.f, 0.f);
  float amax = 0.0f;

  if (idx0 < D8) {
    a0 = eval_epilogue_act_mul_4<ACT_TYPE, EB_PER_COL>(cg4, cu4, eb, D, idx0 << 1, row_base_exp);
    amax = fmax_finite_f4(amax, a0);
    a1 = eval_epilogue_act_mul_4<ACT_TYPE, EB_PER_COL>(cg4, cu4, eb, D, (idx0 << 1) + 1, row_base_exp);
    amax = fmax_finite_f4(amax, a1);
  }
  if constexpr (CACHE_VECS == 2) {
    const int64_t idx1 = idx0 + 256;
    if (idx1 < D8) {
      b0 = eval_epilogue_act_mul_4<ACT_TYPE, EB_PER_COL>(cg4, cu4, eb, D, idx1 << 1, row_base_exp);
      amax = fmax_finite_f4(amax, b0);
      b1 = eval_epilogue_act_mul_4<ACT_TYPE, EB_PER_COL>(cg4, cu4, eb, D, (idx1 << 1) + 1, row_base_exp);
      amax = fmax_finite_f4(amax, b1);
    }
  }

  __shared__ float smem[32];
  amax = block_max_f32(amax, smem);
  const int e_inv = compute_scale_exp(amax, target_exp);
  if (threadIdx.x == 0) {
    e_inv_out[m] = static_cast<int16_t>(e_inv);
  }
  const int shift = -e_inv;

  if (idx0 < D8) {
    yr[idx0] = float4x2_ldexp_to_half8(a0, a1, shift);
  }
  if constexpr (CACHE_VECS == 2) {
    const int64_t idx1 = idx0 + 256;
    if (idx1 < D8) {
      yr[idx1] = float4x2_ldexp_to_half8(b0, b1, shift);
    }
  }
}

__device__ __forceinline__ float fast_ldexp_f32(float x, int exp) {
  if (static_cast<uint32_t>(exp + 126) <= 252u) {
    return x * bf16_pow2_f32(exp);
  }
  return bf16_ldexp_3step(x, exp);
}

__device__ __forceinline__ uint2 float4_shift_to_half4(
    const float4& v, int shift, bool fast_shift, float s_fast) {
  auto scale_out = [&](float val) -> float {
    return fast_shift ? (val * s_fast) : bf16_ldexp_3step(val, shift);
  };
  const __half2 h0 = __floats2half2_rn(scale_out(v.x), scale_out(v.y));
  const __half2 h1 = __floats2half2_rn(scale_out(v.z), scale_out(v.w));
  uint2 out;
  std::memcpy(&out.x, &h0, sizeof(out.x));
  std::memcpy(&out.y, &h1, sizeof(out.y));
  return out;
}

__device__ __forceinline__ uint4 float4x2_shift_to_half8(
    const float4& v0, const float4& v1, int shift, bool fast_shift, float s_fast) {
  const uint2 lo = float4_shift_to_half4(v0, shift, fast_shift, s_fast);
  const uint2 hi = float4_shift_to_half4(v1, shift, fast_shift, s_fast);
  return make_uint4(lo.x, lo.y, hi.x, hi.y);
}

template <int ACT_TYPE, int EB_PER_COL>
__device__ __forceinline__ float4 eval_epilogue_act_mul_4_fast(
    const float4* cg4,
    const float4* cu4,
    const int16_t* eb,
    int64_t D,
    int vc4,
    int row_base_exp,
    bool fast_in,
    float s_in) {
  const float4 g = __ldg(cg4 + vc4);
  const float4 u = __ldg(cu4 + vc4);
  float4 v;
  if constexpr (EB_PER_COL == 0) {
    auto scale_in = [&](float val) -> float {
      return fast_in ? (val * s_in) : bf16_ldexp_3step(val, row_base_exp);
    };
    v.x = apply_act_f32<ACT_TYPE>(scale_in(g.x)) * scale_in(u.x);
    v.y = apply_act_f32<ACT_TYPE>(scale_in(g.y)) * scale_in(u.y);
    v.z = apply_act_f32<ACT_TYPE>(scale_in(g.z)) * scale_in(u.z);
    v.w = apply_act_f32<ACT_TYPE>(scale_in(g.w)) * scale_in(u.w);
  } else {
    const uint2 eg = __ldg(reinterpret_cast<const uint2*>(eb) + vc4);
    const uint2 eu = __ldg(reinterpret_cast<const uint2*>(eb + D) + vc4);
    v.x = apply_act_f32<ACT_TYPE>(fast_ldexp_f32(g.x, row_base_exp + static_cast<int>(static_cast<int16_t>(eg.x & 0xFFFFu)))) *
          fast_ldexp_f32(u.x, row_base_exp + static_cast<int>(static_cast<int16_t>(eu.x & 0xFFFFu)));
    v.y = apply_act_f32<ACT_TYPE>(fast_ldexp_f32(g.y, row_base_exp + static_cast<int>(static_cast<int16_t>(eg.x >> 16)))) *
          fast_ldexp_f32(u.y, row_base_exp + static_cast<int>(static_cast<int16_t>(eu.x >> 16)));
    v.z = apply_act_f32<ACT_TYPE>(fast_ldexp_f32(g.z, row_base_exp + static_cast<int>(static_cast<int16_t>(eg.y & 0xFFFFu)))) *
          fast_ldexp_f32(u.z, row_base_exp + static_cast<int>(static_cast<int16_t>(eu.y & 0xFFFFu)));
    v.w = apply_act_f32<ACT_TYPE>(fast_ldexp_f32(g.w, row_base_exp + static_cast<int>(static_cast<int16_t>(eg.y >> 16)))) *
          fast_ldexp_f32(u.w, row_base_exp + static_cast<int>(static_cast<int16_t>(eu.y >> 16)));
  }
  return v;
}

template <int ACT_TYPE, int EB_PER_COL, int CACHE_VECS>
__global__ void __launch_bounds__(1024, 1) epilogue_act_mul_pack_f32_wide_1pass_kernel(
    const float* __restrict__ c_fp32,
    const int16_t* __restrict__ ea,
    const int16_t* __restrict__ eb,
    int eb_scalar,
    __half* __restrict__ y16_out,
    int16_t* __restrict__ e_inv_out,
    int64_t M,
    int64_t D,
    int target_exp) {
  const int64_t m = static_cast<int64_t>(blockIdx.x);
  if (m >= M) return;

  const int row_base_exp =
      static_cast<int>(__ldg(ea + m)) +
      ((EB_PER_COL == 0) ? ((eb != nullptr) ? static_cast<int>(__ldg(eb)) : eb_scalar) : 0);
  const bool fast_in = static_cast<uint32_t>(row_base_exp + 126) <= 252u;
  const float s_in = fast_in ? bf16_pow2_f32(row_base_exp) : 1.0f;

  const float* row_c = c_fp32 + m * (D << 1);
  const float4* cg4 = reinterpret_cast<const float4*>(row_c);
  const float4* cu4 = reinterpret_cast<const float4*>(row_c + D);
  const int d8_i = static_cast<int>(D >> 3);

  float4 v0[CACHE_VECS];
  float4 v1[CACHE_VECS];
  float amax = 0.0f;

#pragma unroll
  for (int c = 0; c < CACHE_VECS; ++c) {
    const int idx = static_cast<int>(threadIdx.x) + c * 1024;
    if (idx < d8_i) {
      v0[c] = eval_epilogue_act_mul_4_fast<ACT_TYPE, EB_PER_COL>(
          cg4, cu4, eb, D, idx << 1, row_base_exp, fast_in, s_in);
      amax = fmax_finite_f4(amax, v0[c]);
      v1[c] = eval_epilogue_act_mul_4_fast<ACT_TYPE, EB_PER_COL>(
          cg4, cu4, eb, D, (idx << 1) + 1, row_base_exp, fast_in, s_in);
      amax = fmax_finite_f4(amax, v1[c]);
    }
  }

  __shared__ float smem[32];
  amax = block_max_f32(amax, smem);
  const int e_inv = compute_scale_exp(amax, target_exp);
  if (threadIdx.x == 0) {
    e_inv_out[m] = static_cast<int16_t>(e_inv);
  }
  const int shift = -e_inv;
  const bool fast_s = static_cast<uint32_t>(shift + 126) <= 252u;
  const float s_fast = fast_s ? bf16_pow2_f32(shift) : 1.0f;

  uint4* yr = reinterpret_cast<uint4*>(y16_out + m * D);
#pragma unroll
  for (int c = 0; c < CACHE_VECS; ++c) {
    const int idx = static_cast<int>(threadIdx.x) + c * 1024;
    if (idx < d8_i) {
      yr[idx] = float4x2_shift_to_half8(v0[c], v1[c], shift, fast_s, s_fast);
    }
  }
}

template <int ACT_TYPE, int EB_PER_COL>
__global__ void __launch_bounds__(256) epilogue_act_mul_pack_f32_2pass_vec_kernel(
    const float* __restrict__ c_fp32,
    const int16_t* __restrict__ ea,
    const int16_t* __restrict__ eb,
    int eb_scalar,
    __half* __restrict__ y16_out,
    int16_t* __restrict__ e_inv_out,
    int64_t M,
    int64_t D,
    int target_exp) {
  const int64_t m = static_cast<int64_t>(blockIdx.x);
  if (m >= M) return;

  const int row_base_exp =
      static_cast<int>(__ldg(ea + m)) +
      ((EB_PER_COL == 0) ? ((eb != nullptr) ? static_cast<int>(__ldg(eb)) : eb_scalar) : 0);

  const float* row_c = c_fp32 + m * (D << 1);
  const float4* cg4 = reinterpret_cast<const float4*>(row_c);
  const float4* cu4 = reinterpret_cast<const float4*>(row_c + D);
  uint2* yr2 = reinterpret_cast<uint2*>(y16_out + m * D);
  const int64_t D4 = D >> 2;

  float amax = 0.0f;
  for (int64_t vc4 = threadIdx.x; vc4 < D4; vc4 += blockDim.x) {
    const float4 v = eval_epilogue_act_mul_4<ACT_TYPE, EB_PER_COL>(cg4, cu4, eb, D, vc4, row_base_exp);
    amax = fmax_finite_f4(amax, v);
  }

  __shared__ float smem[32];
  amax = block_max_f32(amax, smem);
  const int e_inv = compute_scale_exp(amax, target_exp);
  if (threadIdx.x == 0) {
    e_inv_out[m] = static_cast<int16_t>(e_inv);
  }
  const int shift = -e_inv;

  for (int64_t vc4 = threadIdx.x; vc4 < D4; vc4 += blockDim.x) {
    const float4 v = eval_epilogue_act_mul_4<ACT_TYPE, EB_PER_COL>(cg4, cu4, eb, D, vc4, row_base_exp);
    yr2[vc4] = float4_ldexp_to_half4(v, shift);
  }
}

template <int ACT_TYPE, int EB_PER_COL>
__global__ void __launch_bounds__(256) epilogue_act_mul_pack_f32_general_kernel(
    const float* __restrict__ c_fp32,
    const int16_t* __restrict__ ea,
    const int16_t* __restrict__ eb,
    int eb_scalar,
    __half* __restrict__ y16_out,
    int16_t* __restrict__ e_inv_out,
    int64_t M,
    int64_t D,
    int target_exp) {
  const int64_t m = static_cast<int64_t>(blockIdx.x);
  if (m >= M) return;

  const int row_base_exp =
      static_cast<int>(__ldg(ea + m)) +
      ((EB_PER_COL == 0) ? ((eb != nullptr) ? static_cast<int>(__ldg(eb)) : eb_scalar) : 0);

  const float* cg = c_fp32 + m * (D << 1);
  const float* cu = cg + D;
  __half* yr = y16_out + m * D;

  float amax = 0.0f;
  for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
    const int eg = row_base_exp + (EB_PER_COL ? static_cast<int>(__ldg(eb + d)) : 0);
    const int eu = row_base_exp + (EB_PER_COL ? static_cast<int>(__ldg(eb + D + d)) : 0);
    const float g = ldexpf(__ldg(cg + d), eg);
    const float u = ldexpf(__ldg(cu + d), eu);
    const float val = apply_act_f32<ACT_TYPE>(g) * u;
    amax = fmax_finite_f32(amax, val);
  }

  __shared__ float smem[32];
  amax = block_max_f32(amax, smem);
  const int e_inv = compute_scale_exp(amax, target_exp);
  if (threadIdx.x == 0) {
    e_inv_out[m] = static_cast<int16_t>(e_inv);
  }
  const int shift = -e_inv;

  for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
    const int eg = row_base_exp + (EB_PER_COL ? static_cast<int>(__ldg(eb + d)) : 0);
    const int eu = row_base_exp + (EB_PER_COL ? static_cast<int>(__ldg(eb + D + d)) : 0);
    const float g = ldexpf(__ldg(cg + d), eg);
    const float u = ldexpf(__ldg(cu + d), eu);
    const float val = apply_act_f32<ACT_TYPE>(g) * u;
    yr[d] = __float2half_rn(ldexpf(val, shift));
  }
}

template <int ACT_TYPE, int EB_PER_COL>
cudaError_t launch_epilogue_act_mul_pack_f32(
    const float* c_fp32,
    const int16_t* ea,
    const int16_t* eb,
    int eb_scalar,
    __half* y16_out,
    int16_t* e_inv_out,
    int64_t M,
    int64_t D,
    int target_exp,
    cudaStream_t stream) {
  const unsigned grid = static_cast<unsigned>(M);
  const bool vec_ok =
      ((D & 7) == 0) && is_aligned16(c_fp32) && is_aligned16(y16_out) &&
      (EB_PER_COL == 0 || is_aligned16(eb));
  if (vec_ok) {
    const int64_t D8 = D >> 3;
    if (D8 <= 256) {
      epilogue_act_mul_pack_f32_1pass_kernel<ACT_TYPE, EB_PER_COL, 1><<<grid, 256, 0, stream>>>(
          c_fp32, ea, eb, eb_scalar, y16_out, e_inv_out, M, D, target_exp);
    } else if (D8 <= 512) {
      epilogue_act_mul_pack_f32_1pass_kernel<ACT_TYPE, EB_PER_COL, 2><<<grid, 256, 0, stream>>>(
          c_fp32, ea, eb, eb_scalar, y16_out, e_inv_out, M, D, target_exp);
    } else if (D8 <= 2048) {
      epilogue_act_mul_pack_f32_wide_1pass_kernel<ACT_TYPE, EB_PER_COL, 2><<<grid, 1024, 0, stream>>>(
          c_fp32, ea, eb, eb_scalar, y16_out, e_inv_out, M, D, target_exp);
    } else if (D8 <= 3072) {
      epilogue_act_mul_pack_f32_wide_1pass_kernel<ACT_TYPE, EB_PER_COL, 3><<<grid, 1024, 0, stream>>>(
          c_fp32, ea, eb, eb_scalar, y16_out, e_inv_out, M, D, target_exp);
    } else {
      epilogue_act_mul_pack_f32_2pass_vec_kernel<ACT_TYPE, EB_PER_COL><<<grid, 256, 0, stream>>>(
          c_fp32, ea, eb, eb_scalar, y16_out, e_inv_out, M, D, target_exp);
    }
  } else {
    epilogue_act_mul_pack_f32_general_kernel<ACT_TYPE, EB_PER_COL><<<grid, 256, 0, stream>>>(
        c_fp32, ea, eb, eb_scalar, y16_out, e_inv_out, M, D, target_exp);
  }
  return cudaGetLastError();
}

}  // namespace

// ============================================================================
// Pure C++ CUDA Host Launchers (namespace volta_bf16::core)
// ============================================================================

cudaError_t accumulate_ldexp_2d(
    const float* c_fp32,
    const int16_t* ea,
    float* acc_fp32,
    int64_t M,
    int64_t N,
    cudaStream_t stream) {
  if (M <= 0 || N <= 0) return cudaSuccess;
  const int64_t total = M * N;
  const int blocks = static_cast<int>(std::min<int64_t>((total + 255) / 256, 4096));
  accumulate_ldexp_2d_kernel<<<blocks, 256, 0, stream>>>(c_fp32, ea, acc_fp32, M, N);
  return cudaGetLastError();
}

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
    int eb_scalar,
    bool eb_is_scalar) {
  if (M < 0 || Nc < 0) return cudaErrorInvalidValue;
  if (eb != nullptr && eb_scalar != 0) return cudaErrorInvalidValue;
  if (eb == nullptr && eb_is_scalar) return cudaErrorInvalidValue;
  if (M == 0 || Nc == 0) return cudaSuccess;
  float m_alpha = alpha;
  int e_alpha = 0;
  split_alpha_frexp(alpha, m_alpha, e_alpha);
  const int exp_bias = eb_scalar + e_alpha;

  const bool vec_ok = ((Nc & 7) == 0) && (out_sn == 1) && ((out_sm & 7) == 0) &&
                      is_aligned16(out) && is_aligned16(c_fp32) &&
                      (eb == nullptr || eb_is_scalar || is_aligned16(eb)) &&
                      (bias == nullptr || beta == 0.0f || bias_sn != 1 ||
                       (((bias_sm & 7) == 0) && is_aligned16(bias)));
  if (vec_ok) {
    const int64_t total8 = M * (Nc >> 3);
    const int blocks = static_cast<int>(std::min<int64_t>((total8 + 255) / 256, 4096));
    epilogue_ldexp_2d_vec_kernel<<<blocks, 256, 0, stream>>>(
        c_fp32, ea, eb, bias, bias_sm, bias_sn, out, M, Nc, out_sm, m_alpha, beta, exp_bias, eb_is_scalar);
  } else {
    const int64_t total = M * Nc;
    const int blocks = static_cast<int>(std::min<int64_t>((total + 255) / 256, 4096));
    epilogue_ldexp_2d_general_kernel<<<blocks, 256, 0, stream>>>(
        c_fp32, ea, eb, bias, bias_sm, bias_sn, out, M, Nc, out_sm, out_sn, m_alpha, beta, exp_bias, eb_is_scalar);
  }
  return cudaGetLastError();
}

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
    int eb_scalar,
    bool eb_is_scalar) {
  if (M < 0 || Nc < 0) return cudaErrorInvalidValue;
  if (bias_bf16 != nullptr && bias_f32 != nullptr) return cudaErrorInvalidValue;
  if (eb != nullptr && eb_scalar != 0) return cudaErrorInvalidValue;
  if (eb == nullptr && eb_is_scalar) return cudaErrorInvalidValue;
  if (out_sm < 0 || out_sn < 0) return cudaErrorInvalidValue;
  if (M == 0 || Nc == 0) return cudaSuccess;
  if (c_fp32 != nullptr && out_f32 != nullptr) {
    const uintptr_t c_lo = reinterpret_cast<uintptr_t>(c_fp32);
    const uintptr_t c_hi = c_lo + static_cast<size_t>(M) * static_cast<size_t>(Nc) * sizeof(float);
    const uintptr_t o_lo = reinterpret_cast<uintptr_t>(out_f32);
    const size_t o_span =
        static_cast<size_t>(M - 1) * static_cast<size_t>(out_sm) +
        static_cast<size_t>(Nc - 1) * static_cast<size_t>(out_sn) + 1u;
    const uintptr_t o_hi = o_lo + o_span * sizeof(float);
    if (c_lo < o_hi && o_lo < c_hi) {
      if (c_lo != o_lo || out_sn != 1 || (M > 1 && out_sm != Nc)) {
        return cudaErrorInvalidValue;
      }
    }
  }
  float m_alpha = alpha;
  int e_alpha = 0;
  split_alpha_frexp(alpha, m_alpha, e_alpha);
  const int exp_bias = eb_scalar + e_alpha;

  if (bias_bf16 != nullptr) {
    return launch_epilogue_ldexp_2d_f32<1>(
        c_fp32, ea, eb, bias_bf16, nullptr, out_f32, M, Nc, out_sm, out_sn, m_alpha, stream, exp_bias, eb_is_scalar);
  }
  if (bias_f32 != nullptr) {
    return launch_epilogue_ldexp_2d_f32<2>(
        c_fp32, ea, eb, nullptr, bias_f32, out_f32, M, Nc, out_sm, out_sn, m_alpha, stream, exp_bias, eb_is_scalar);
  }
  return launch_epilogue_ldexp_2d_f32<0>(
      c_fp32, ea, eb, nullptr, nullptr, out_f32, M, Nc, out_sm, out_sn, m_alpha, stream, exp_bias, eb_is_scalar);
}

cudaError_t epilogue_act_mul_pack_f32(
    const float* c_fp32,
    const int16_t* ea,
    const int16_t* eb,
    int eb_len,
    int eb_scalar,
    __half* y16_out,
    int16_t* e_inv_out,
    int64_t M,
    int64_t D,
    int act_type,
    int target_exp,
    cudaStream_t stream) {
  if (M < 0 || D < 0) return cudaErrorInvalidValue;
  if (act_type != 0 && act_type != 1) return cudaErrorInvalidValue;
  if (eb == nullptr) {
    if (eb_len != 0) return cudaErrorInvalidValue;
  } else {
    if (eb_scalar != 0) return cudaErrorInvalidValue;
    if (eb_len != 1 && static_cast<int64_t>(eb_len) != 2 * D) {
      return cudaErrorInvalidValue;
    }
  }
  if (M == 0) return cudaSuccess;
  if (D == 0) {
    return cudaMemsetAsync(e_inv_out, 0, static_cast<size_t>(M) * sizeof(int16_t), stream);
  }

  const bool per_col_eb = (eb != nullptr && eb_len != 1);
  if (act_type == 0) {
    if (per_col_eb) {
      return launch_epilogue_act_mul_pack_f32<0, 1>(
          c_fp32, ea, eb, eb_scalar, y16_out, e_inv_out, M, D, target_exp, stream);
    }
    return launch_epilogue_act_mul_pack_f32<0, 0>(
        c_fp32, ea, eb, eb_scalar, y16_out, e_inv_out, M, D, target_exp, stream);
  }
  if (per_col_eb) {
    return launch_epilogue_act_mul_pack_f32<1, 1>(
        c_fp32, ea, eb, eb_scalar, y16_out, e_inv_out, M, D, target_exp, stream);
  }
  return launch_epilogue_act_mul_pack_f32<1, 0>(
      c_fp32, ea, eb, eb_scalar, y16_out, e_inv_out, M, D, target_exp, stream);
}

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
    cudaStream_t stream) {
  if (Bc < 0 || M < 0 || Nc < 0) return cudaErrorInvalidValue;
  if (Bc == 0 || M == 0 || Nc == 0) return cudaSuccess;
  float m_alpha = alpha;
  int e_alpha = 0;
  split_alpha_frexp(alpha, m_alpha, e_alpha);
  const int64_t total = Bc * M * Nc;
  const int blocks = static_cast<int>(std::min<int64_t>((total + 255) / 256, 4096));
  epilogue_ldexp_3d_kernel<<<blocks, 256, 0, stream>>>(
      c_fp32, ea, ea_sb, eb, eb_sb, bias, bias_sb, bias_sm, bias_sn,
      out, Bc, M, Nc, out_sb, out_sm, out_sn, m_alpha, beta, e_alpha);
  return cudaGetLastError();
}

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
    float alpha) {
  const float zero = 0.0f;
  // Row-major C(M,N) = A(M,K) @ B(K,N)  <=>  Col-major C^T(N,M) = B^T(N,K) @ A^T(K,M)
  const cublasOperation_t opA = b_is_row_major ? CUBLAS_OP_N : CUBLAS_OP_T;
  const cublasOperation_t opB = a_is_row_major ? CUBLAS_OP_N : CUBLAS_OP_T;
  return cublasGemmEx(
      handle,
      opA,
      opB,
      static_cast<int>(N),
      static_cast<int>(M),
      static_cast<int>(K),
      &alpha,
      b_ptr,
      CUDA_R_16F,
      static_cast<int>(ldb),
      a_ptr,
      CUDA_R_16F,
      static_cast<int>(lda),
      &zero,
      c_ptr,
      CUDA_R_32F,
      static_cast<int>(ldc),
      CUBLAS_COMPUTE_32F,
      CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

}  // namespace v0_4
}  // namespace core
}  // namespace volta_bf16
