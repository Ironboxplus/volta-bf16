// volta-bf16/core/train_kernels.cu — Training & standalone-wheel-only CUDA kernels.
// Isolated from inference core (pack.cu, act_pack.cu, epilogue.cu); zero PyTorch/ATen/Python deps.

#include "format.cuh"
#include "train_kernels.cuh"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace volta_bf16 {
namespace core {
inline namespace v0_4 {
namespace {

// ============================================================================
// 1. quantize_cols (with optional row_exp folding): exact signed atomicMax
// ============================================================================

__global__ void __launch_bounds__(256) fill_i32_kernel(
    int32_t* __restrict__ dst, int64_t n, int32_t value) {
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    dst[i] = value;
  }
}

__global__ void __launch_bounds__(256) col_max_exp_kernel(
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
    const float ax = fabsf(__bfloat162float(x[r * sx0 + k * sx1]));
    if (ax > 0.f && is_finite_f32(ax)) {
      const int re = row_exp ? static_cast<int>(row_exp[r]) : 0;
      local_max = max(local_max, frexp_exp_pos_finite(ax) + re);
    }
  }
  if (local_max > kNegInfExp) {
    atomicMax(col_max_exp + k, local_max);
  }
}

__global__ void __launch_bounds__(256) col_finalize_exp_kernel(
    const int32_t* __restrict__ col_max_exp,
    int16_t* __restrict__ e_inv_out,
    int64_t K,
    int target_exp) {
  const int64_t k = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= K) return;
  const int m = col_max_exp[k];
  e_inv_out[k] = static_cast<int16_t>((m > kNegInfExp) ? (m - target_exp) : 0);
}

__global__ void __launch_bounds__(256) col_convert_kernel(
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
    const int re = row_exp ? static_cast<int>(row_exp[r]) : 0;
    const int shift = re - static_cast<int>(e_inv[k]);
    y[idx] = bf16_ldexp_to_half(x[r * sx0 + k * sx1], shift);
  }
}

// ============================================================================
// 2. Small-M (1..32) zero-quantization BF16 x BF16 FP32-FMA skinny GEMM
// ============================================================================

template <int MAX_M>
__global__ void __launch_bounds__(128) bf16_skinny_gemm_vec_kernel(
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
    const uint4 wv = __ldg(wr + k8);
    const float2 wf0 = bf16x2_bits_to_f2(wv.x);
    const float2 wf1 = bf16x2_bits_to_f2(wv.y);
    const float2 wf2 = bf16x2_bits_to_f2(wv.z);
    const float2 wf3 = bf16x2_bits_to_f2(wv.w);

#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
      if (m < M) {
        const uint4* ar = reinterpret_cast<const uint4*>(A + static_cast<int64_t>(m) * lda);
        const uint4 av = __ldg(ar + k8);
        const float2 af0 = bf16x2_bits_to_f2(av.x);
        const float2 af1 = bf16x2_bits_to_f2(av.y);
        const float2 af2 = bf16x2_bits_to_f2(av.z);
        const float2 af3 = bf16x2_bits_to_f2(av.w);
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
      const float sum = warp_sum_f32(acc[m]);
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
// 3. SDPA helpers: finite-only head_amax, ldexpf head_scale_cast, sticky check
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
__device__ __forceinline__ float2 load_pair_as_f2(uint32_t bits) {
  if constexpr (std::is_same<T, __nv_bfloat16>::value) {
    return bf16x2_bits_to_f2(bits);
  } else {
    __half2 h2;
    std::memcpy(&h2, &bits, sizeof(h2));
    return __half22float2(h2);
  }
}

template <typename OutT>
__device__ __forceinline__ uint32_t store_f2_ldexp_bits(float2 f, int shift) {
  if constexpr (std::is_same<OutT, __half>::value) {
    const __half2 h2 = __floats2half2_rn(ldexpf(f.x, shift), ldexpf(f.y, shift));
    uint32_t out_bits;
    std::memcpy(&out_bits, &h2, sizeof(out_bits));
    return out_bits;
  } else {
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(ldexpf(f.x, shift), ldexpf(f.y, shift));
    uint32_t out_bits;
    std::memcpy(&out_bits, &b2, sizeof(out_bits));
    return out_bits;
  }
}

template <typename T>
__global__ void __launch_bounds__(256) head_amax_vec_kernel(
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
    const float2 f0 = load_pair_as_f2<T>(v.x);
    const float2 f1 = load_pair_as_f2<T>(v.y);
    const float2 f2 = load_pair_as_f2<T>(v.z);
    const float2 f3 = load_pair_as_f2<T>(v.w);
    if (is_finite_f32(f0.x)) amax = fmaxf(amax, fabsf(f0.x));
    if (is_finite_f32(f0.y)) amax = fmaxf(amax, fabsf(f0.y));
    if (is_finite_f32(f1.x)) amax = fmaxf(amax, fabsf(f1.x));
    if (is_finite_f32(f1.y)) amax = fmaxf(amax, fabsf(f1.y));
    if (is_finite_f32(f2.x)) amax = fmaxf(amax, fabsf(f2.x));
    if (is_finite_f32(f2.y)) amax = fmaxf(amax, fabsf(f2.y));
    if (is_finite_f32(f3.x)) amax = fmaxf(amax, fabsf(f3.x));
    if (is_finite_f32(f3.y)) amax = fmaxf(amax, fabsf(f3.y));
  }
  __shared__ float smem[32];
  amax = block_max_f32(amax, smem);
  if (threadIdx.x == 0) {
    amax_out[bh] = amax;
  }
}

template <typename T>
__global__ void __launch_bounds__(256) head_amax_kernel(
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
    const float f = load_as_f32<T>(base[s * ss + d * sd]);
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

template <typename OutT>
__device__ __forceinline__ OutT f32_to_out(float f);

template <>
__device__ __forceinline__ __half f32_to_out<__half>(float f) {
  return __float2half_rn(f);
}

template <>
__device__ __forceinline__ __nv_bfloat16 f32_to_out<__nv_bfloat16>(float f) {
  return __float2bfloat16_rn(f);
}

template <typename InT, typename OutT>
__global__ void __launch_bounds__(256) head_scale_cast_vec_kernel(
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
    out_v.x = store_f2_ldexp_bits<OutT>(load_pair_as_f2<InT>(v.x), shift);
    out_v.y = store_f2_ldexp_bits<OutT>(load_pair_as_f2<InT>(v.y), shift);
    out_v.z = store_f2_ldexp_bits<OutT>(load_pair_as_f2<InT>(v.z), shift);
    out_v.w = store_f2_ldexp_bits<OutT>(load_pair_as_f2<InT>(v.w), shift);
    ov[idx] = out_v;
  }
}

template <typename InT, typename OutT>
__global__ void __launch_bounds__(256) head_scale_cast_kernel(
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
    const float f = load_as_f32<InT>(x[b * sb + h * sh + s * ss + d * sd]);
    out[idx] = f32_to_out<OutT>(ldexpf(f, shift));
  }
}

__global__ void __launch_bounds__(128) sdpa_check_sticky_kernel(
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
    if (amax_q[i] > 0.f && amax_k[i] > 0.f &&
        (static_cast<int64_t>(eq[i]) + static_cast<int64_t>(ek[i]) >
         static_cast<int64_t>(limit))) {
      bad = 1;
    }
  }
  if (bad) {
    atomicOr(sticky_flag, 1);
  }
}

template <typename T>
cudaError_t launch_head_amax(
    const T* x,
    float* amax_out,
    int64_t B,
    int64_t H,
    int64_t S,
    int64_t D,
    int64_t sb,
    int64_t sh,
    int64_t ss,
    int64_t sd,
    cudaStream_t stream) {
  if (B <= 0 || H <= 0) return cudaSuccess;
  if (S <= 0 || D <= 0) {
    return cudaMemsetAsync(amax_out, 0, static_cast<size_t>(B * H) * sizeof(float), stream);
  }
  const bool vec_ok = (sd == 1) && ((D & 7) == 0) && ((sb & 7) == 0) &&
                      ((sh & 7) == 0) && ((ss & 7) == 0) && is_aligned16(x);
  if (vec_ok) {
    head_amax_vec_kernel<T><<<static_cast<unsigned>(B * H), 256, 0, stream>>>(
        x, amax_out, B, H, S, D >> 3, sb >> 3, sh >> 3, ss >> 3);
  } else {
    head_amax_kernel<T><<<static_cast<unsigned>(B * H), 256, 0, stream>>>(
        x, amax_out, B, H, S, D, sb, sh, ss, sd);
  }
  return cudaGetLastError();
}

template <typename InT, typename OutT>
cudaError_t launch_head_scale_cast(
    const InT* x,
    const int32_t* exp_i32,
    OutT* out,
    int64_t B,
    int64_t H,
    int64_t S,
    int64_t D,
    int64_t sb,
    int64_t sh,
    int64_t ss,
    int64_t sd,
    cudaStream_t stream) {
  const int64_t total = B * H * S * D;
  if (total <= 0) return cudaSuccess;
  const bool vec_ok = (sd == 1) && ((D & 7) == 0) && ((sb & 7) == 0) &&
                      ((sh & 7) == 0) && ((ss & 7) == 0) &&
                      is_aligned16(x) && is_aligned16(out);
  if (vec_ok) {
    const int64_t total8 = total >> 3;
    const int blocks = static_cast<int>(std::min<int64_t>((total8 + 255) / 256, 4096));
    head_scale_cast_vec_kernel<InT, OutT><<<blocks, 256, 0, stream>>>(
        x, exp_i32, out, B, H, S, D >> 3, sb >> 3, sh >> 3, ss >> 3);
  } else {
    const int blocks = static_cast<int>(std::min<int64_t>((total + 255) / 256, 4096));
    head_scale_cast_kernel<InT, OutT><<<blocks, 256, 0, stream>>>(
        x, exp_i32, out, B, H, S, D, sb, sh, ss, sd);
  }
  return cudaGetLastError();
}

// ============================================================================
// 4. SWAR PRMT & UE8M0 hardware self-test table kernel
// ============================================================================

__device__ __forceinline__ uint32_t pack4_bytes(uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3) {
  return (b0 & 0xFFu) | ((b1 & 0xFFu) << 8) | ((b2 & 0xFFu) << 16) | ((b3 & 0xFFu) << 24);
}

__global__ void __launch_bounds__(256) test_swar_unpack_tables_kernel(
    __half* __restrict__ e4m3_out,
    __half* __restrict__ e5m2_out,
    __half* __restrict__ e2m1_out,
    float* __restrict__ e8m0_out) {
  const uint32_t tid = threadIdx.x;
  if (tid >= 256u) return;

  if (tid < 16u) {
    const uint32_t base = tid * 16u;
    const uint4 raw16 = make_uint4(
        pack4_bytes(base + 0u, base + 1u, base + 2u, base + 3u),
        pack4_bytes(base + 4u, base + 5u, base + 6u, base + 7u),
        pack4_bytes(base + 8u, base + 9u, base + 10u, base + 11u),
        pack4_bytes(base + 12u, base + 13u, base + 14u, base + 15u));

    uint4 e4_lo, e4_hi, e5_lo, e5_hi;
    unpack_fp8x16_to_fp16x16(raw16, false, e4_lo, e4_hi);
    unpack_fp8x16_to_fp16x16(raw16, true, e5_lo, e5_hi);
    reinterpret_cast<uint4*>(e4m3_out)[2u * tid] = e4_lo;
    reinterpret_cast<uint4*>(e4m3_out)[2u * tid + 1u] = e4_hi;
    reinterpret_cast<uint4*>(e5m2_out)[2u * tid] = e5_lo;
    reinterpret_cast<uint4*>(e5m2_out)[2u * tid + 1u] = e5_hi;
  }

  if (tid < 2u) {
    const uint32_t p4 = (tid == 0u) ? 0x76543210u : 0xFEDCBA98u;
    reinterpret_cast<uint4*>(e2m1_out)[tid] = unpack_e2m1x8_to_half8(p4);
  }

  const uint8_t code = static_cast<uint8_t>(tid);
  float e8 = e8m0_to_f32(code);
  const int exp_u = e8m0_to_exp_unbiased(code);
  if (code == 255u) {
    if (exp_u != kNegInfExp) e8 = 0.0f;
  } else {
    const float via_ldexp = ldexpf(1.0f, exp_u);
    if (__float_as_uint(via_ldexp) != __float_as_uint(e8)) e8 = -1.0f;
  }
  e8m0_out[tid] = e8;

  __syncthreads();

  const uint16_t h1_e4 = unpack_fp8x1_to_h1(code, false);
  const uint16_t h1_e5 = unpack_fp8x1_to_h1(code, true);
  uint16_t vec_e4_bits, vec_e5_bits;
  std::memcpy(&vec_e4_bits, e4m3_out + tid, sizeof(vec_e4_bits));
  std::memcpy(&vec_e5_bits, e5m2_out + tid, sizeof(vec_e5_bits));
  if (h1_e4 != vec_e4_bits) {
    const uint16_t bad = static_cast<uint16_t>(vec_e4_bits ^ 0x0001u);
    std::memcpy(e4m3_out + tid, &bad, sizeof(bad));
  }
  if (h1_e5 != vec_e5_bits) {
    const uint16_t bad = static_cast<uint16_t>(vec_e5_bits ^ 0x0001u);
    std::memcpy(e5m2_out + tid, &bad, sizeof(bad));
  }
  const float f_ref = e4m3fn_to_f32(code);
  const float f_vec = __half2float(e4m3_out[tid]);
  const bool both_nan = isnan(f_ref) && isnan(f_vec);
  if (!both_nan && __float_as_uint(f_ref) != __float_as_uint(f_vec)) {
    const uint16_t bad = static_cast<uint16_t>(vec_e4_bits ^ 0x0002u);
    std::memcpy(e4m3_out + tid, &bad, sizeof(bad));
  }
}

__global__ void __launch_bounds__(256) test_format_bf16_helpers_kernel(
    const float* __restrict__ ldexp_in_f32,
    const int32_t* __restrict__ ldexp_exp_i32,
    float* __restrict__ ldexp_out_f32,
    float* __restrict__ fast_ldexp_out_f32,
    int64_t n_ldexp,
    const __nv_bfloat16* __restrict__ vec_in_bf16,
    const int32_t* __restrict__ target_exps,
    __half* __restrict__ out_fp16,
    int16_t* __restrict__ out_exp_i16,
    float* __restrict__ out_inv_s_f32,
    uint32_t* __restrict__ out_max_abs_u32,
    uint32_t* __restrict__ out_packed_u32,
    int64_t n_vec,
    const uint32_t* __restrict__ f32_pair_bits_in,
    uint32_t* __restrict__ bf16x2_bits_out,
    int64_t n_pairs) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  for (int64_t i = tid; i < n_ldexp; i += stride) {
    const float v = ldexp_in_f32[i];
    const int e = ldexp_exp_i32[i];
    ldexp_out_f32[i] = bf16_ldexp_3step(v, e);
    if (fast_ldexp_out_f32 != nullptr) {
      fast_ldexp_out_f32[i] = fast_ldexp_bf16(v, e);
    }
  }

  const uint4* vec_src = reinterpret_cast<const uint4*>(vec_in_bf16);
  uint4* vec_dst = reinterpret_cast<uint4*>(out_fp16);
  for (int64_t i = tid; i < n_vec; i += stride) {
    uint4 v = vec_src[i];
    out_max_abs_u32[i] = bf16_u4_max_abs(v);
    const uint32_t p_full = bf16_u4_scan_max_and_nf(v);
    const uint32_t p_lo = bf16_u4_scan_max_and_nf(make_uint4(v.x, v.y, 0u, 0u));
    const uint32_t p_hi = bf16_u4_scan_max_and_nf(make_uint4(0u, 0u, v.z, v.w));
    const uint32_t p_split = bf16_combine_max_nf(p_lo, p_hi);
    out_packed_u32[i] = (p_full == p_split) ? p_full : 0xFFFFFFFFu;
    const int16_t e = bf16_packed_to_row_exp(p_full, target_exps[i]);
    out_exp_i16[i] = e;
    const float inv_s = bf16_prepare_cold_scale(v, e);
    out_inv_s_f32[i] = inv_s;
    vec_dst[i] = bf16_u4_scale_single_mul(v, inv_s);
  }

  for (int64_t i = tid; i < n_pairs; i += stride) {
    const float a = __uint_as_float(f32_pair_bits_in[2 * i]);
    const float b = __uint_as_float(f32_pair_bits_in[2 * i + 1]);
    bf16x2_bits_out[i] = f32x2_to_bf16x2_rn(a, b);
  }
}

}  // namespace

// ============================================================================
// Pure C++ CUDA Host Launchers (namespace volta_bf16::core)
// ============================================================================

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
    cudaStream_t stream) {
  if (K <= 0) return cudaSuccess;
  if (R <= 0) {
    return cudaMemsetAsync(e_inv_out, 0, static_cast<size_t>(K) * sizeof(int16_t), stream);
  }
  const int threads = 256;
  const int col_blocks = static_cast<int>((K + threads - 1) / threads);
  const int fill_blocks = std::min(col_blocks, 4096);
  fill_i32_kernel<<<fill_blocks, threads, 0, stream>>>(col_max_ws, K, kNegInfExp);

  const int64_t chunks = std::max<int64_t>(1, std::min<int64_t>((R + 63) / 64, 64));
  const int64_t rows_per_chunk = (R + chunks - 1) / chunks;
  col_max_exp_kernel<<<dim3(col_blocks, static_cast<unsigned>(chunks)), threads, 0, stream>>>(
      x, row_exp, col_max_ws, R, K, sx0, sx1, rows_per_chunk);

  col_finalize_exp_kernel<<<col_blocks, threads, 0, stream>>>(
      col_max_ws, e_inv_out, K, target_exp);

  const int64_t total = R * K;
  const int cvt_blocks = static_cast<int>(std::min<int64_t>((total + 255) / 256, 4096));
  col_convert_kernel<<<cvt_blocks, 256, 0, stream>>>(
      x, row_exp, e_inv_out, y, R, K, sx0, sx1);
  return cudaGetLastError();
}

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
    cudaStream_t stream) {
  if (M <= 0 || N <= 0 || K <= 0) return cudaSuccess;
  if (M > 32 || (K & 7) != 0 || (lda & 7) != 0 || (ldw & 7) != 0 ||
      !is_aligned16(a) || !is_aligned16(w_nk)) {
    return cudaErrorInvalidValue;
  }
  constexpr int warps = 4;
  const unsigned grid = static_cast<unsigned>((N + warps - 1) / warps);
  if (M <= 4) {
    bf16_skinny_gemm_vec_kernel<4><<<grid, warps * 32, 0, stream>>>(
        a, lda, w_nk, ldw, bias, bias_sm, bias_sn, out, out_sm, out_sn,
        static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), alpha, beta);
  } else if (M <= 8) {
    bf16_skinny_gemm_vec_kernel<8><<<grid, warps * 32, 0, stream>>>(
        a, lda, w_nk, ldw, bias, bias_sm, bias_sn, out, out_sm, out_sn,
        static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), alpha, beta);
  } else if (M <= 16) {
    bf16_skinny_gemm_vec_kernel<16><<<grid, warps * 32, 0, stream>>>(
        a, lda, w_nk, ldw, bias, bias_sm, bias_sn, out, out_sm, out_sn,
        static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), alpha, beta);
  } else {
    bf16_skinny_gemm_vec_kernel<32><<<grid, warps * 32, 0, stream>>>(
        a, lda, w_nk, ldw, bias, bias_sm, bias_sn, out, out_sm, out_sn,
        static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), alpha, beta);
  }
  return cudaGetLastError();
}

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
    cudaStream_t stream) {
  return launch_head_amax<__nv_bfloat16>(x, amax_out, B, H, S, D, sb, sh, ss, sd, stream);
}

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
    cudaStream_t stream) {
  return launch_head_amax<__half>(x, amax_out, B, H, S, D, sb, sh, ss, sd, stream);
}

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
    cudaStream_t stream) {
  return launch_head_scale_cast<__nv_bfloat16, __half>(
      x, exp_i32, out, B, H, S, D, sb, sh, ss, sd, stream);
}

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
    cudaStream_t stream) {
  return launch_head_scale_cast<__half, __nv_bfloat16>(
      x, exp_i32, out, B, H, S, D, sb, sh, ss, sd, stream);
}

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
    cudaStream_t stream) {
  return launch_head_scale_cast<__half, __half>(
      x, exp_i32, out, B, H, S, D, sb, sh, ss, sd, stream);
}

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
    cudaStream_t stream) {
  return launch_head_scale_cast<__nv_bfloat16, __nv_bfloat16>(
      x, exp_i32, out, B, H, S, D, sb, sh, ss, sd, stream);
}

cudaError_t sdpa_check_sticky(
    const float* amax_q,
    const float* amax_k,
    const int32_t* eq,
    const int32_t* ek,
    int32_t* sticky_flag,
    int64_t n,
    int32_t limit,
    cudaStream_t stream) {
  if (n <= 0) return cudaSuccess;
  const int blocks = static_cast<int>(std::min<int64_t>((n + 127) / 128, 32));
  sdpa_check_sticky_kernel<<<blocks, 128, 0, stream>>>(
      amax_q, amax_k, eq, ek, sticky_flag, n, limit);
  return cudaGetLastError();
}

cudaError_t test_swar_unpack_tables(
    __half* e4m3_out,
    __half* e5m2_out,
    __half* e2m1_out,
    float* e8m0_out,
    cudaStream_t stream) {
  test_swar_unpack_tables_kernel<<<1, 256, 0, stream>>>(e4m3_out, e5m2_out, e2m1_out, e8m0_out);
  return cudaGetLastError();
}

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
    cudaStream_t stream) {
  if (n_ldexp < 0 || n_vec < 0 || n_pairs < 0) return cudaErrorInvalidValue;
  const int64_t n = std::max(std::max(n_ldexp, n_vec), n_pairs);
  if (n == 0) return cudaSuccess;
  if (n_vec > 0 && (!is_aligned16(vec_in_bf16) || !is_aligned16(out_fp16))) {
    return cudaErrorInvalidValue;
  }
  const int blocks = static_cast<int>(std::min<int64_t>((n + 255) / 256, 256));
  test_format_bf16_helpers_kernel<<<blocks, 256, 0, stream>>>(
      ldexp_in_f32, ldexp_exp_i32, ldexp_out_f32, fast_ldexp_out_f32, n_ldexp,
      vec_in_bf16, target_exps, out_fp16, out_exp_i16,
      out_inv_s_f32, out_max_abs_u32, out_packed_u32, n_vec,
      f32_pair_bits_in, bf16x2_bits_out, n_pairs);
  return cudaGetLastError();
}

}  // namespace v0_4
}  // namespace core
}  // namespace volta_bf16
