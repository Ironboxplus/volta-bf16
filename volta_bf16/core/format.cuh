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

// NOTE: Do NOT compile with --use_fast_math or --ftz=true (flushes BF16 subnormals).
// nvcc does not define __FAST_MATH__ during device compilation; strict no-FTZ enforcement
// is performed at the SASS binary level by tools/sass_audit.py.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>

namespace volta_bf16 {
namespace core {
inline namespace v0_4 {

// Scaled amax lands in [2^(kDefaultTargetExp - 1), 2^kDefaultTargetExp) = [16384, 32768),
// leaving 1 bit of headroom below FP16 max (65504) while maximizing subnormal-free dynamic range.
constexpr int kDefaultTargetExp = 15;
constexpr int kNegInfExp = -1000000;
// Sentinel exponent for strictly all-zero rows (never truncate kNegInfExp into int16_t).
constexpr int16_t kBf16ZeroRowExp = static_cast<int16_t>(-32768);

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
// Fast device BF16 micro-scaling, branchless 3-step ldexp, & packed vector helpers
// ---------------------------------------------------------------------------

// Exact normal FP32 power of 2 (2^e). Precondition: e in [-126, 127].
__device__ __forceinline__ float bf16_pow2_f32(int e) {
  return __uint_as_float(static_cast<uint32_t>(127 + e) << 23);
}

// Branchless 3-step power-of-2 scaling (zero branches, zero integer division, zero stack frame).
// Bit-exact vs ldexpf for all normal FP32 results; 0-ULP deviation after RN to BF16.
__device__ __forceinline__ float bf16_ldexp_3step(float x, int exp) {
  const int e = max(-378, min(378, exp));
  const int e1 = max(-126, min(126, e >> 1));
  const int r1 = e - e1;
  const int e2 = r1 >> 1;
  const int e3 = r1 - e2;
  return ((x * bf16_pow2_f32(e1)) * bf16_pow2_f32(e2)) * bf16_pow2_f32(e3);
}

// Fast power-of-2 scaling: single FP32 multiply for normal e in [-126, 127],
// falling back to branchless 3-step bf16_ldexp_3step outside [-126, 127].
// Bit-exact vs ldexpf across normal, subnormal, and extreme exponents.
__device__ __forceinline__ float fast_ldexp_bf16(float v, int e) {
  if ((static_cast<uint32_t>(e) + 126u) <= 253u) {
    return v * bf16_pow2_f32(e);
  }
  return bf16_ldexp_3step(v, e);
}

// Branchless IEEE-754 RNE FP32x2 -> packed BF16x2 (low 16 bits = a, high 16 bits = b).
// Preserves +-0.0, all normals/subnormals, ties-to-even, max finite overflow to +-Inf,
// and canonicalizes all NaNs to quiet 0x7FC0.
__device__ __forceinline__ uint32_t f32x2_to_bf16x2_rn(float a, float b) {
  const uint32_t ua = __float_as_uint(a);
  const uint32_t ub = __float_as_uint(b);
  const uint32_t ra = ua + 0x7FFFu + ((ua >> 16) & 1u);
  const uint32_t rb = ub + 0x7FFFu + ((ub >> 16) & 1u);
  const uint32_t ha = (a == a) ? ra : 0x7FC00000u;
  const uint32_t hb = (b == b) ? rb : 0x7FC00000u;
  return __byte_perm(ha, hb, 0x7632u);
}

// Branchless IEEE-754 RNE FP32 -> __nv_bfloat16 with canonical quiet NaN 0x7FC0.
// Bit-exact match with f32x2_to_bf16x2_rn for every FP32 input (including all NaNs and +-0.0).
__device__ __forceinline__ __nv_bfloat16 f32_to_bf16_rn(float a) {
  const uint32_t ua = __float_as_uint(a);
  const uint32_t ra = ua + 0x7FFFu + ((ua >> 16) & 1u);
  const uint16_t bits = static_cast<uint16_t>(((a == a) ? ra : 0x7FC00000u) >> 16);
  __nv_bfloat16 out;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

// Branchless 8xBF16 magnitude max in a uint4 (bits [14:0] = max |bf16| bits).
__device__ __forceinline__ uint32_t bf16_u4_max_abs(const uint4& v) {
  uint32_t m = max(v.x & 0x7FFFu, (v.x >> 16) & 0x7FFFu);
  m = max(m, max(v.y & 0x7FFFu, (v.y >> 16) & 0x7FFFu));
  m = max(m, max(v.z & 0x7FFFu, (v.z >> 16) & 0x7FFFu));
  m = max(m, max(v.w & 0x7FFFu, (v.w >> 16) & 0x7FFFu));
  return m;
}

// Cold-path scan separating finite magnitude max [15:0] and non-finite bit [16].
__device__ __forceinline__ uint32_t bf16_u4_scan_max_and_nf(const uint4& v) {
  uint32_t max_u = 0u;
  uint32_t nf = 0u;
  auto scan_word = [&](uint32_t w) {
    const uint32_t a0 = w & 0x7FFFu;
    const uint32_t a1 = (w >> 16) & 0x7FFFu;
    max_u = (a0 < 0x7F80u) ? max(max_u, a0) : max_u;
    nf |= static_cast<uint32_t>(a0 >= 0x7F80u);
    max_u = (a1 < 0x7F80u) ? max(max_u, a1) : max_u;
    nf |= static_cast<uint32_t>(a1 >= 0x7F80u);
  };
  scan_word(v.x);
  scan_word(v.y);
  scan_word(v.z);
  scan_word(v.w);
  return max_u | (nf << 16);
}

__device__ __forceinline__ uint32_t bf16_combine_max_nf(uint32_t a, uint32_t b) {
  return max(a & 0xFFFFu, b & 0xFFFFu) | ((a | b) & 0x10000u);
}

__device__ __forceinline__ int16_t bf16_packed_to_row_exp(
    uint32_t packed, int target_exp = kDefaultTargetExp) {
  const uint32_t max_u = packed & 0xFFFFu;
  if (max_u == 0u) {
    return ((packed & 0x10000u) != 0u) ? static_cast<int16_t>(0) : kBf16ZeroRowExp;
  }
  const float amax = bf16_to_f32_fast(static_cast<uint16_t>(max_u));
  return static_cast<int16_t>(compute_scale_exp(amax, target_exp));
}

// Single shared 8xBF16 -> 8xFP16 converter via one FP32 multiply per lane.
__device__ __forceinline__ uint4 bf16_u4_scale_single_mul(const uint4& raw, float inv_s) {
  const __half2 h0 = __floats2half2_rn(
      __uint_as_float((raw.x & 0xFFFFu) << 16) * inv_s,
      __uint_as_float(raw.x & 0xFFFF0000u) * inv_s);
  const __half2 h1 = __floats2half2_rn(
      __uint_as_float((raw.y & 0xFFFFu) << 16) * inv_s,
      __uint_as_float(raw.y & 0xFFFF0000u) * inv_s);
  const __half2 h2 = __floats2half2_rn(
      __uint_as_float((raw.z & 0xFFFFu) << 16) * inv_s,
      __uint_as_float(raw.z & 0xFFFF0000u) * inv_s);
  const __half2 h3 = __floats2half2_rn(
      __uint_as_float((raw.w & 0xFFFFu) << 16) * inv_s,
      __uint_as_float(raw.w & 0xFFFF0000u) * inv_s);
  uint4 out;
  std::memcpy(&out.x, &h0, sizeof(out.x));
  std::memcpy(&out.y, &h1, sizeof(out.y));
  std::memcpy(&out.z, &h2, sizeof(out.z));
  std::memcpy(&out.w, &h3, sizeof(out.w));
  return out;
}

// Cold-path preparation for zero, tiny subnormal (shift > 126), extreme negative (shift < -126),
// or non-finite rows. Pre-scales v in exact normal BF16 steps of 2^(+-64) and clamps extreme
// shifts so bf16_pow2_f32(shift) always receives shift in [-126, 126] for ANY target_exp.
__device__ __forceinline__ float bf16_prepare_cold_scale(uint4& v, int16_t e) {
  if (e == kBf16ZeroRowExp) {
    return 0.0f;
  }
  // Finite non-zero BF16 has |x| in [2^-133, 2^128), so |shift| >= 318 saturates all finite lanes
  // to +-Inf or +-0.0 in FP32 while preserving +-0.0, +-Inf, and NaN via positive pow2 steps.
  int shift = max(-318, min(318, -static_cast<int>(e)));
  while (shift > 126 || shift < -126) {
    const bool pos = (shift > 126);
    const float s64 = bf16_pow2_f32(pos ? 64 : -64);
    auto sh64 = [&](uint32_t w) -> uint32_t {
      const float f0 = __uint_as_float((w & 0xFFFFu) << 16) * s64;
      const float f1 = __uint_as_float(w & 0xFFFF0000u) * s64;
      return (__float_as_uint(f0) >> 16) | (__float_as_uint(f1) & 0xFFFF0000u);
    };
    v.x = sh64(v.x);
    v.y = sh64(v.y);
    v.z = sh64(v.z);
    v.w = sh64(v.w);
    shift += pos ? -64 : 64;
  }
  return bf16_pow2_f32(shift);
}

__device__ __forceinline__ float2 bf16x2_bits_to_f2(uint32_t bf16x2) {
  const uint16_t u0 = static_cast<uint16_t>(bf16x2 & 0xFFFFu);
  const uint16_t u1 = static_cast<uint16_t>(bf16x2 >> 16);
  return make_float2(bf16_to_f32_fast(u0), bf16_to_f32_fast(u1));
}

__device__ __forceinline__ float fmax_finite_bf16x2(float amax, uint32_t bf16x2) {
  const float2 f = bf16x2_bits_to_f2(bf16x2);
  if (is_finite_f32(f.x)) amax = fmaxf(amax, fabsf(f.x));
  if (is_finite_f32(f.y)) amax = fmaxf(amax, fabsf(f.y));
  return amax;
}

__device__ __forceinline__ uint32_t bf16x2_ldexp_to_half2_bits(uint32_t bf16x2, int shift) {
  const float2 f = bf16x2_bits_to_f2(bf16x2);
  const __half2 h2 = __floats2half2_rn(ldexpf(f.x, shift), ldexpf(f.y, shift));
  uint32_t out_bits;
  std::memcpy(&out_bits, &h2, sizeof(out_bits));
  return out_bits;
}

__device__ __forceinline__ uint32_t half2_ldexp_to_bf16x2_bits(uint32_t h2_bits, int shift) {
  __half2 h2;
  std::memcpy(&h2, &h2_bits, sizeof(h2));
  const float2 f = __half22float2(h2);
  const __nv_bfloat162 b2 = __floats2bfloat162_rn(ldexpf(f.x, shift), ldexpf(f.y, shift));
  uint32_t out_bits;
  std::memcpy(&out_bits, &b2, sizeof(out_bits));
  return out_bits;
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
__device__ __forceinline__ float block_sum_f32(float v, float* smem) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int nwarps = blockDim.x >> 5;
  v = warp_sum_f32(v);
  if (lane == 0) smem[warp] = v;
  __syncthreads();
  float out = (threadIdx.x < nwarps) ? smem[lane] : 0.f;
  if (warp == 0) {
    out = warp_sum_f32(out);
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

// Strict IEEE FP32 gated-MLP activations (0 = SiLU, 1 = GeLU-tanh matching PyTorch/vLLM).
__device__ __forceinline__ float silu_f32(float x) {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float gelu_tanh_f32(float x) {
  constexpr float kBeta = 0.7978845608028654f;  // sqrt(2 / pi)
  constexpr float kKappa = 0.044715f;
  const float x3 = x * x * x;
  return 0.5f * x * (1.0f + tanhf(kBeta * (x + kKappa * x3)));
}

template <int ACT_TYPE>
__device__ __forceinline__ float apply_act_f32(float x) {
  if constexpr (ACT_TYPE == 0) {
    return silu_f32(x);
  } else {
    return gelu_tanh_f32(x);
  }
}

#endif  // defined(__CUDACC__)

}  // namespace v0_4
}  // namespace core
}  // namespace volta_bf16
