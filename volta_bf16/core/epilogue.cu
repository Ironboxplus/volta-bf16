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
  const __nv_bfloat162 o2 = __floats2bfloat162_rn(v0, v1);
  uint32_t bits;
  std::memcpy(&bits, &o2, sizeof(bits));
  return bits;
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
    int exp_bias) {
  const int64_t Nc8 = Nc >> 3;
  const int64_t total8 = M * Nc8;
  const bool has_bias = (bias != nullptr && beta != 0.0f);

  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total8;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t m = idx / Nc8;
    const int64_t n8 = idx - m * Nc8;
    const int64_t n = n8 << 3;

    const float4 c0 = __ldg(reinterpret_cast<const float4*>(c_fp32 + m * Nc + n));
    const float4 c1 = __ldg(reinterpret_cast<const float4*>(c_fp32 + m * Nc + n + 4));
    const int ea_m = static_cast<int>(__ldg(ea + m)) + exp_bias;

    int e0, e1, e2, e3, e4, e5, e6, e7;
    if (eb != nullptr) {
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
    int exp_bias) {
  const int64_t total = M * Nc;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t m = idx / Nc;
    const int64_t n = idx - m * Nc;
    float c = c_fp32[idx];
    if (m_alpha != 1.0f) c *= m_alpha;
    const int exp_sum = static_cast<int>(ea[m]) + exp_bias + (eb ? static_cast<int>(eb[n]) : 0);
    float v = ldexpf(c, exp_sum);
    if (bias != nullptr && beta != 0.0f) {
      v += beta * __bfloat162float(bias[m * bias_sm + n * bias_sn]);
    }
    out[m * out_sm + n * out_sn] = __float2bfloat16_rn(v);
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
    const int exp_sum = static_cast<int>(ea[b * ea_sb + m]) + static_cast<int>(eb[b * eb_sb + n]);
    float v = ldexpf(c_fp32[idx], exp_sum);
    if (alpha != 1.0f) v *= alpha;
    if (bias != nullptr && beta != 0.0f) {
      v += beta * __bfloat162float(bias[b * bias_sb + m * bias_sm + n * bias_sn]);
    }
    out[b * out_sb + m * out_sm + n * out_sn] = __float2bfloat16_rn(v);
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
    int exp_bias) {
  const int64_t Nc4 = Nc >> 2;
  const int64_t total4 = M * Nc4;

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

    const int ea_m = static_cast<int>(__ldg(ea + m)) + exp_bias;
    int e0, e1, e2, e3;
    if (eb != nullptr) {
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
    int exp_bias) {
  const int64_t total = M * Nc;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t m = idx / Nc;
    const int64_t n = idx - m * Nc;
    float c = c_fp32[idx];
    if (m_alpha != 1.0f) c *= m_alpha;
    const int e = static_cast<int>(__ldg(ea + m)) + exp_bias +
                  (eb != nullptr ? static_cast<int>(__ldg(eb + n)) : 0);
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
    int exp_bias) {
  const bool vec_ok =
      ((Nc & 3) == 0) && (out_sn == 1) && ((out_sm & 3) == 0) &&
      is_aligned16(c_fp32) && is_aligned16(out_f32) &&
      (eb == nullptr || is_aligned8(eb)) &&
      (bias_bf16 == nullptr || is_aligned8(bias_bf16)) &&
      (bias_f32 == nullptr || is_aligned16(bias_f32));
  if (vec_ok) {
    const int64_t total4 = M * (Nc >> 2);
    const int blocks = static_cast<int>(std::min<int64_t>((total4 + 255) / 256, 4096));
    epilogue_ldexp_2d_f32_vec_kernel<BIAS_MODE><<<blocks, 256, 0, stream>>>(
        c_fp32, ea, eb, bias_bf16, bias_f32, out_f32, M, Nc, out_sm, m_alpha, exp_bias);
  } else {
    const int64_t total = M * Nc;
    const int blocks = static_cast<int>(std::min<int64_t>((total + 255) / 256, 4096));
    epilogue_ldexp_2d_f32_general_kernel<BIAS_MODE><<<blocks, 256, 0, stream>>>(
        c_fp32, ea, eb, bias_bf16, bias_f32, out_f32, M, Nc, out_sm, out_sn, m_alpha, exp_bias);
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
    int eb_scalar) {
  if (M < 0 || Nc < 0) return cudaErrorInvalidValue;
  if (eb != nullptr && eb_scalar != 0) return cudaErrorInvalidValue;
  if (M == 0 || Nc == 0) return cudaSuccess;
  float m_alpha = alpha;
  int e_alpha = 0;
  split_alpha_frexp(alpha, m_alpha, e_alpha);
  const int exp_bias = eb_scalar + e_alpha;

  const bool vec_ok = ((Nc & 7) == 0) && (out_sn == 1) && ((out_sm & 7) == 0) &&
                      is_aligned16(out) && is_aligned16(c_fp32) &&
                      (eb == nullptr || is_aligned16(eb)) &&
                      (bias == nullptr || beta == 0.0f || bias_sn != 1 ||
                       (((bias_sm & 7) == 0) && is_aligned16(bias)));
  if (vec_ok) {
    const int64_t total8 = M * (Nc >> 3);
    const int blocks = static_cast<int>(std::min<int64_t>((total8 + 255) / 256, 4096));
    epilogue_ldexp_2d_vec_kernel<<<blocks, 256, 0, stream>>>(
        c_fp32, ea, eb, bias, bias_sm, bias_sn, out, M, Nc, out_sm, m_alpha, beta, exp_bias);
  } else {
    const int64_t total = M * Nc;
    const int blocks = static_cast<int>(std::min<int64_t>((total + 255) / 256, 4096));
    epilogue_ldexp_2d_general_kernel<<<blocks, 256, 0, stream>>>(
        c_fp32, ea, eb, bias, bias_sm, bias_sn, out, M, Nc, out_sm, out_sn, m_alpha, beta, exp_bias);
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
    int eb_scalar) {
  if (M < 0 || Nc < 0) return cudaErrorInvalidValue;
  if (bias_bf16 != nullptr && bias_f32 != nullptr) return cudaErrorInvalidValue;
  if (eb != nullptr && eb_scalar != 0) return cudaErrorInvalidValue;
  if (c_fp32 != nullptr && c_fp32 == out_f32 && (out_sn != 1 || (M > 1 && out_sm != Nc))) {
    return cudaErrorInvalidValue;
  }
  if (M == 0 || Nc == 0) return cudaSuccess;
  float m_alpha = alpha;
  int e_alpha = 0;
  split_alpha_frexp(alpha, m_alpha, e_alpha);
  const int exp_bias = eb_scalar + e_alpha;

  if (bias_bf16 != nullptr) {
    return launch_epilogue_ldexp_2d_f32<1>(
        c_fp32, ea, eb, bias_bf16, nullptr, out_f32, M, Nc, out_sm, out_sn, m_alpha, stream, exp_bias);
  }
  if (bias_f32 != nullptr) {
    return launch_epilogue_ldexp_2d_f32<2>(
        c_fp32, ea, eb, nullptr, bias_f32, out_f32, M, Nc, out_sm, out_sn, m_alpha, stream, exp_bias);
  }
  return launch_epilogue_ldexp_2d_f32<0>(
      c_fp32, ea, eb, nullptr, nullptr, out_f32, M, Nc, out_sm, out_sn, m_alpha, stream, exp_bias);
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
  if (Bc <= 0 || M <= 0 || Nc <= 0) return cudaSuccess;
  const int64_t total = Bc * M * Nc;
  const int blocks = static_cast<int>(std::min<int64_t>((total + 255) / 256, 4096));
  epilogue_ldexp_3d_kernel<<<blocks, 256, 0, stream>>>(
      c_fp32, ea, ea_sb, eb, eb_sb, bias, bias_sb, bias_sm, bias_sn,
      out, Bc, M, Nc, out_sb, out_sm, out_sn, alpha, beta);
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

}  // namespace core
}  // namespace volta_bf16
