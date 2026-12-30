#pragma once

// volta-bf16/core/format.cuh — Single numerical source of truth (zero PyTorch/ATen/Python deps).
//
// Provides:
//   - Signed int16 exponent scaling (exact IEEE frexp + ldexpf, finite-only amax, zero clamping)
//   - Bitwise round-trip BF16->FP16 lossless packing audit predicate
//   - Warp & block reductions (f32, i32, u64)
//   - MIT-attributed pure sm_70/sm_75-compatible SWAR PRMT unpackers & UE8M0 helpers
//     adapted from JohnnyHBomb/carbons-kernels@f4f3276 (MIT License):
//     Copyright (c) 2026 John Ho & Carbon's Kernels Contributors.

#if defined(__CUDA_ARCH__) && defined(__FAST_MATH__)
#error "volta_bf16/core/format.cuh must NOT be compiled with --use_fast_math / --ftz=true (flushes BF16 subnormals)"
#endif

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>

namespace volta_bf16 {
namespace core {

// Scaled amax lands in [2^(kDefaultTargetExp - 1), 2^kDefaultTargetExp) = [16384, 32768),
// leaving 1 bit of headroom below FP16 max (65504) while maximizing subnormal-free dynamic range.
constexpr int kDefaultTargetExp = 15;
constexpr int kNegInfExp = -1000000;

__host__ __device__ __forceinline__ bool is_aligned16(const void* ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

__host__ __device__ __forceinline__ uint16_t bf16_to_u16(__nv_bfloat16 x) {
  uint16_t bits;
  std::memcpy(&bits, &x, sizeof(bits));
  return bits;
}

__host__ __device__ __forceinline__ float bf16_to_f32_fast(uint16_t raw) {
  const uint32_t bits = static_cast<uint32_t>(raw) << 16;
#ifdef __CUDA_ARCH__
  return __uint_as_float(bits);
#else
  float out;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
#endif
}

__host__ __device__ __forceinline__ bool is_finite_f32(float x) {
#ifdef __CUDA_ARCH__
  return (__float_as_uint(x) & 0x7F800000u) != 0x7F800000u;
#else
  uint32_t bits;
  std::memcpy(&bits, &x, sizeof(bits));
  return (bits & 0x7F800000u) != 0x7F800000u;
#endif
}

// Exact IEEE-754 frexp exponent e for positive finite float ax > 0, such that
// ax = m * 2^e with m in [0.5, 1.0). Handles ALL normals and ALL subnormals.
__host__ __device__ __forceinline__ int frexp_exp_pos_finite(float ax) {
#ifdef __CUDA_ARCH__
  const uint32_t bits = __float_as_uint(ax);
  const uint32_t eb = (bits >> 23) & 0xFFu;
  if (eb != 0u) {
    return static_cast<int>(eb) - 126;
  }
  return -117 - __clz(bits);
#else
  int e = 0;
  std::frexp(ax, &e);
  return e;
#endif
}

__host__ __device__ __forceinline__ int compute_scale_exp(
    float amax, int target_exp = kDefaultTargetExp) {
  return (amax > 0.f && is_finite_f32(amax))
             ? (frexp_exp_pos_finite(amax) - target_exp)
             : 0;
}

// ---------------------------------------------------------------------------
// MIT-attributed OCP MX v1.0 UE8M0 & E4M3FN host/device scalar helpers
// Adapted from JohnnyHBomb/carbons-kernels@f4f3276 (MIT License):
//   Copyright (c) 2026 John Ho & Carbon's Kernels Contributors
//   - carbons_kernels/mxfp4_tc/csrc/sm75_mxfp4_tc.cu:41-87
// ---------------------------------------------------------------------------

__host__ __device__ __forceinline__ float e8m0_to_f32(uint8_t raw) {
  const uint32_t bits = (raw == 0u)
                            ? 0x00400000u  // 2^-127 exact IEEE FP32 subnormal per OCP MX v1.0
                            : ((raw == 255u) ? 0x7FC00000u : (static_cast<uint32_t>(raw) << 23));
#ifdef __CUDA_ARCH__
  return __uint_as_float(bits);
#else
  float out;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
#endif
}

// Exact OCP MX v1.0 UE8M0 unbiased exponent: raw in [0, 254] -> raw - 127; 255 (NaN) -> kNegInfExp.
__host__ __device__ __forceinline__ int e8m0_to_exp_unbiased(uint8_t raw) {
  return (raw == 255u) ? kNegInfExp : (static_cast<int>(raw) - 127);
}

__host__ __device__ __forceinline__ float e4m3fn_to_f32(uint8_t raw) {
  const uint32_t s = static_cast<uint32_t>(raw & 0x80u) << 24;
  const uint32_t e = (raw >> 3) & 0x0Fu;
  const uint32_t m = raw & 0x07u;
  if (e == 0u) {
    if (m == 0u) {
#ifdef __CUDA_ARCH__
      return __uint_as_float(s);
#else
      float z;
      std::memcpy(&z, &s, sizeof(z));
      return z;
#endif
    }
    const float val = static_cast<float>(m) * (1.0f / 512.0f);
    return (s != 0u) ? -val : val;
  }
  if (e == 15u && m == 7u) {
    const uint32_t nan_bits = 0x7FC00000u;
#ifdef __CUDA_ARCH__
    return __uint_as_float(nan_bits);
#else
    float nan_v;
    std::memcpy(&nan_v, &nan_bits, sizeof(nan_v));
    return nan_v;
#endif
  }
  const uint32_t bits = s | ((e + 120u) << 23) | (m << 20);
#ifdef __CUDA_ARCH__
  return __uint_as_float(bits);
#else
  float out;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
#endif
}

#if defined(__CUDACC__)

// ---------------------------------------------------------------------------
// Device-side BF16 <-> FP16 ldexp conversions & exact round-trip loss audit
// ---------------------------------------------------------------------------

__device__ __forceinline__ __half bf16_ldexp_to_half(__nv_bfloat16 x, int shift) {
  const float f = __bfloat162float(x);
  return __float2half_rn(ldexpf(f, shift));
}

__device__ __forceinline__ __nv_bfloat16 half_ldexp_to_bf16(__half h, int shift) {
  const float f = __half2float(h);
  return __float2bfloat16_rn(ldexpf(f, shift));
}

__device__ __forceinline__ bool is_bf16_pack_lossy_from_half(
    __nv_bfloat16 x, __half h, int shift) {
  const uint16_t x_bits = bf16_to_u16(x);
  if ((x_bits & 0x7F80u) == 0x7F80u) {
    return true;
  }
  const __nv_bfloat16 recon = half_ldexp_to_bf16(h, -shift);
  return bf16_to_u16(recon) != x_bits;
}

__device__ __forceinline__ bool is_bf16_pack_lossy(__nv_bfloat16 x, int shift) {
  return is_bf16_pack_lossy_from_half(x, bf16_ldexp_to_half(x, shift), shift);
}

// ---------------------------------------------------------------------------
// Warp & Block Reductions
// ---------------------------------------------------------------------------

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

__device__ __forceinline__ uint64_t warp_sum_u64(uint64_t v) {
  unsigned long long u = static_cast<unsigned long long>(v);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    u += __shfl_xor_sync(0xffffffffu, u, o);
  }
  return static_cast<uint64_t>(u);
}

// Precondition: blockDim.x must be a multiple of 32 and <= 1024; smem must hold >= 32 elements.
__device__ __forceinline__ float block_max_f32(float v, float* smem) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int nwarps = blockDim.x >> 5;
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

// Precondition: blockDim.x must be a multiple of 32 and <= 1024; smem must hold >= 32 elements.
__device__ __forceinline__ int block_max_i32(int v, int* smem) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int nwarps = blockDim.x >> 5;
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

// Precondition: blockDim.x must be a multiple of 32 and <= 1024; smem must hold >= 32 elements.
__device__ __forceinline__ uint64_t block_sum_u64(uint64_t v, uint64_t* smem) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int nwarps = blockDim.x >> 5;
  v = warp_sum_u64(v);
  if (lane == 0) smem[warp] = v;
  __syncthreads();
  uint64_t out = (threadIdx.x < nwarps) ? smem[lane] : 0ULL;
  if (warp == 0) {
    out = warp_sum_u64(out);
    if (lane == 0) smem[0] = out;
  }
  __syncthreads();
  return smem[0];
}

// ---------------------------------------------------------------------------
// MIT-attributed pure sm_70/sm_75-compatible SWAR PRMT register unpackers
// Adapted from JohnnyHBomb/carbons-kernels@f4f3276 (MIT License):
//   Copyright (c) 2026 John Ho & Carbon's Kernels Contributors
//   - carbons_kernels/fp8_tc/csrc/sm75_fp8_tc.cu:79-119
//   - carbons_kernels/mxfp4_tc/csrc/sm75_mxfp4_tc.cu:41-87, 176-193
// Uses only PRMT + integer bitwise ops + FP162 HMUL2 (no Turing-only instructions).
// ---------------------------------------------------------------------------

// Branchless bit-exact SWAR E4M3FN -> FP16x2 register unpack:
//   Input u holds two E4M3FN bytes in bits [15:8] and [31:24] (low bytes 0).
//   Preserves +-0.0, all 7 subnormals per sign, all normals up to +-448.0, and quiet NaNs.
__device__ __forceinline__ uint32_t cvt_e4m3_prmt_to_h2(uint32_t u) {
  const uint32_t shr = (u >> 1) & 0x3F803F80u;
  const uint32_t nan_bit = (shr + 0x00800080u) & 0x40004000u;
  const uint32_t pre = (u & 0x80008000u) | shr | nan_bit;
  const uint32_t kScale256 = 0x5C005C00u;
  __half2 h_pre, h_scale;
  std::memcpy(&h_pre, &pre, sizeof(h_pre));
  std::memcpy(&h_scale, &kScale256, sizeof(h_scale));
  const __half2 h = __hmul2(h_pre, h_scale);
  uint32_t out;
  std::memcpy(&out, &h, sizeof(out));
  return out;
}

__device__ __forceinline__ void unpack_fp8x4_to_h2x2(
    uint32_t p4, bool is_e5m2, uint32_t& h01, uint32_t& h23) {
  uint32_t u01, u23;
  asm("prmt.b32 %0, %1, 0, 0x1404;" : "=r"(u01) : "r"(p4));
  asm("prmt.b32 %0, %1, 0, 0x3424;" : "=r"(u23) : "r"(p4));
  if (is_e5m2) {
    h01 = u01;
    h23 = u23;
  } else {
    h01 = cvt_e4m3_prmt_to_h2(u01);
    h23 = cvt_e4m3_prmt_to_h2(u23);
  }
}

__device__ __forceinline__ void unpack_fp8x16_to_fp16x16(
    const uint4& raw16, bool is_e5m2, uint4& out_lo, uint4& out_hi) {
  unpack_fp8x4_to_h2x2(raw16.x, is_e5m2, out_lo.x, out_lo.y);
  unpack_fp8x4_to_h2x2(raw16.y, is_e5m2, out_lo.z, out_lo.w);
  unpack_fp8x4_to_h2x2(raw16.z, is_e5m2, out_hi.x, out_hi.y);
  unpack_fp8x4_to_h2x2(raw16.w, is_e5m2, out_hi.z, out_hi.w);
}

__device__ __forceinline__ uint16_t unpack_fp8x1_to_h1(uint8_t b, bool is_e5m2) {
  const uint32_t u = static_cast<uint32_t>(b) << 8;
  if (is_e5m2) {
    return static_cast<uint16_t>(u);
  }
  return static_cast<uint16_t>(cvt_e4m3_prmt_to_h2(u) & 0xFFFFu);
}

// Branchless bit-exact SWAR E2M1x2 -> FP16x2 register unpack via PRMT LUT.
// Low nibble -> lane 0 (bits 15:0), high nibble -> lane 1 (bits 31:16).
__device__ __forceinline__ uint32_t unpack_e2m1x2_to_half2_bits(uint32_t packed_byte) {
  constexpr uint32_t LUT_LO = 0x3E3C3800u;  // +0.0, +0.5, +1.0, +1.5 FP16 high bytes
  constexpr uint32_t LUT_HI = 0x46444240u;  // +2.0, +3.0, +4.0, +6.0 FP16 high bytes
  const uint32_t sel = ((packed_byte & 0x07u) << 4) | ((packed_byte & 0x70u) << 8);
  uint32_t mag_h2;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(mag_h2) : "r"(LUT_LO), "r"(LUT_HI), "r"(sel));
  const uint32_t signs = ((packed_byte & 0x08u) << 12) | ((packed_byte & 0x80u) << 24);
  return mag_h2 | signs;
}

__device__ __forceinline__ uint4 unpack_e2m1x8_to_half8(uint32_t p4) {
  uint4 out;
  out.x = unpack_e2m1x2_to_half2_bits(p4 & 0xFFu);
  out.y = unpack_e2m1x2_to_half2_bits((p4 >> 8) & 0xFFu);
  out.z = unpack_e2m1x2_to_half2_bits((p4 >> 16) & 0xFFu);
  out.w = unpack_e2m1x2_to_half2_bits((p4 >> 24) & 0xFFu);
  return out;
}

#endif  // defined(__CUDACC__)

}  // namespace core
}  // namespace volta_bf16
