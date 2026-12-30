// volta-bf16/core/kernels.cu — Standalone CUDA kernels & C++ launchers (zero PyTorch/ATen/Python deps).
// Compiles directly with `nvcc -c volta_bf16/core/kernels.cu -Ivolta_bf16/core` for sm_70 + sm_75.

#include "format.cuh"
#include "kernels.cuh"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace volta_bf16 {
namespace core {
namespace {

static_assert(sizeof(unsigned long long) == sizeof(uint64_t), "uint64_t atomicAdd size mismatch");

// ============================================================================
// Register-only packed pair helpers (avoids local array spills -> 0/0 spill)
// ============================================================================

__device__ __forceinline__ float2 bf16x2_bits_to_f2(uint32_t b2_bits) {
  const uint16_t u0 = static_cast<uint16_t>(b2_bits & 0xFFFFu);
  const uint16_t u1 = static_cast<uint16_t>(b2_bits >> 16);
  return make_float2(bf16_to_f32_fast(u0), bf16_to_f32_fast(u1));
}

__device__ __forceinline__ uint32_t pack_audit_bf16x2(
    uint32_t b2_bits, int shift, uint64_t& loss_acc) {
  const uint16_t u0 = static_cast<uint16_t>(b2_bits & 0xFFFFu);
  const uint16_t u1 = static_cast<uint16_t>(b2_bits >> 16);
  const float f0 = bf16_to_f32_fast(u0);
  const float f1 = bf16_to_f32_fast(u1);
  const __half2 h2 = __floats2half2_rn(ldexpf(f0, shift), ldexpf(f1, shift));
  const float2 hf = __half22float2(h2);
  const __nv_bfloat162 r2 = __floats2bfloat162_rn(ldexpf(hf.x, -shift), ldexpf(hf.y, -shift));
  uint32_t r2_bits;
  std::memcpy(&r2_bits, &r2, sizeof(r2_bits));
  const uint16_t r0 = static_cast<uint16_t>(r2_bits & 0xFFFFu);
  const uint16_t r1 = static_cast<uint16_t>(r2_bits >> 16);
  const bool loss0 = ((u0 & 0x7F80u) == 0x7F80u) || (r0 != u0);
  const bool loss1 = ((u1 & 0x7F80u) == 0x7F80u) || (r1 != u1);
  loss_acc += static_cast<uint64_t>(loss0) + static_cast<uint64_t>(loss1);
  uint32_t h2_bits;
  std::memcpy(&h2_bits, &h2, sizeof(h2_bits));
  return h2_bits;
}

__device__ __forceinline__ uint32_t half2_ldexp_to_bf16x2(uint32_t h2_bits, int shift) {
  __half2 h2;
  std::memcpy(&h2, &h2_bits, sizeof(h2));
  const float2 f = __half22float2(h2);
  const __nv_bfloat162 b2 = __floats2bfloat162_rn(ldexpf(f.x, shift), ldexpf(f.y, shift));
  uint32_t out_bits;
  std::memcpy(&out_bits, &b2, sizeof(out_bits));
  return out_bits;
}

__device__ __forceinline__ float fmax_finite_bf16x2(float amax, uint32_t b2_bits) {
  const float2 f = bf16x2_bits_to_f2(b2_bits);
  if (is_finite_f32(f.x)) amax = fmaxf(amax, fabsf(f.x));
  if (is_finite_f32(f.y)) amax = fmaxf(amax, fabsf(f.y));
  return amax;
}

__device__ __forceinline__ uint32_t bf16x2_ldexp_to_half2_bits(uint32_t b2_bits, int shift) {
  const float2 f = bf16x2_bits_to_f2(b2_bits);
  const __half2 h2 = __floats2half2_rn(ldexpf(f.x, shift), ldexpf(f.y, shift));
  uint32_t out_bits;
  std::memcpy(&out_bits, &h2, sizeof(out_bits));
  return out_bits;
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
// 3. quantize_cols (with optional row_exp folding): exact signed atomicMax
// ============================================================================

__global__ void fill_i32_kernel(int32_t* __restrict__ dst, int64_t n, int32_t value) {
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    dst[i] = value;
  }
}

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

__global__ void col_finalize_exp_kernel(
    const int32_t* __restrict__ col_max_exp,
    int16_t* __restrict__ e_inv_out,
    int64_t K,
    int target_exp) {
  const int64_t k = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= K) return;
  const int m = col_max_exp[k];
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
    const int re = row_exp ? static_cast<int>(row_exp[r]) : 0;
    const int shift = re - static_cast<int>(e_inv[k]);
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
// 5. Load-time lossless-audited packing (per-tensor & per-row, in-place safe)
// ============================================================================

__global__ void pack_tensor_amax_vec_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint32_t* __restrict__ max_bits_ws,
    int64_t numel8) {
  const uint4* xv = reinterpret_cast<const uint4*>(x);
  float amax = 0.f;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < numel8;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const uint4 v = __ldg(xv + i);
    amax = fmax_finite_bf16x2(amax, v.x);
    amax = fmax_finite_bf16x2(amax, v.y);
    amax = fmax_finite_bf16x2(amax, v.z);
    amax = fmax_finite_bf16x2(amax, v.w);
  }
  __shared__ float smem[32];
  amax = block_max_f32(amax, smem);
  if (threadIdx.x == 0 && amax > 0.f) {
    atomicMax(max_bits_ws, __float_as_uint(amax));
  }
}

__global__ void pack_tensor_amax_general_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint32_t* __restrict__ max_bits_ws,
    int64_t numel) {
  float amax = 0.f;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < numel;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const float f = __bfloat162float(x[i]);
    if (is_finite_f32(f)) amax = fmaxf(amax, fabsf(f));
  }
  __shared__ float smem[32];
  amax = block_max_f32(amax, smem);
  if (threadIdx.x == 0 && amax > 0.f) {
    atomicMax(max_bits_ws, __float_as_uint(amax));
  }
}

__global__ void pack_tensor_finalize_exp_kernel(
    const uint32_t* __restrict__ max_bits_ws,
    int16_t* __restrict__ tensor_exp_out,
    int target_exp) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    const float amax = __uint_as_float(*max_bits_ws);
    *tensor_exp_out = static_cast<int16_t>(compute_scale_exp(amax, target_exp));
  }
}

// Note: x and y intentionally omit __restrict__ to guarantee in-place aliasing safety.
__global__ void pack_tensor_convert_audit_vec_kernel(
    const __nv_bfloat16* x,
    __half* y,
    const int16_t* __restrict__ tensor_exp,
    uint64_t* __restrict__ loss_count_out,
    int64_t numel8) {
  const int shift = -static_cast<int>(__ldg(tensor_exp));
  const uint4* xv = reinterpret_cast<const uint4*>(x);
  uint4* yv = reinterpret_cast<uint4*>(y);
  uint64_t local_loss = 0;

  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < numel8;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const uint4 v = xv[i];
    uint4 out_v;
    out_v.x = pack_audit_bf16x2(v.x, shift, local_loss);
    out_v.y = pack_audit_bf16x2(v.y, shift, local_loss);
    out_v.z = pack_audit_bf16x2(v.z, shift, local_loss);
    out_v.w = pack_audit_bf16x2(v.w, shift, local_loss);
    yv[i] = out_v;
  }

  __shared__ uint64_t smem[32];
  const uint64_t block_loss = block_sum_u64(local_loss, smem);
  if (threadIdx.x == 0 && block_loss != 0ULL) {
    atomicAdd(reinterpret_cast<unsigned long long*>(loss_count_out),
              static_cast<unsigned long long>(block_loss));
  }
}

__global__ void pack_tensor_convert_audit_general_kernel(
    const __nv_bfloat16* x,
    __half* y,
    const int16_t* __restrict__ tensor_exp,
    uint64_t* __restrict__ loss_count_out,
    int64_t numel) {
  const int shift = -static_cast<int>(__ldg(tensor_exp));
  uint64_t local_loss = 0;

  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < numel;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const __nv_bfloat16 bv = x[i];
    const __half hv = bf16_ldexp_to_half(bv, shift);
    local_loss += is_bf16_pack_lossy_from_half(bv, hv, shift) ? 1ULL : 0ULL;
    y[i] = hv;
  }

  __shared__ uint64_t smem[32];
  const uint64_t block_loss = block_sum_u64(local_loss, smem);
  if (threadIdx.x == 0 && block_loss != 0ULL) {
    atomicAdd(reinterpret_cast<unsigned long long*>(loss_count_out),
              static_cast<unsigned long long>(block_loss));
  }
}

// Note: x and y omit __restrict__ and __ldg for in-place aliasing safety; block_max_f32
// terminates with __syncthreads() so all reads complete before any element in the row is written.
__global__ void pack_rows_audit_vec_kernel(
    const __nv_bfloat16* x,
    __half* y,
    int16_t* __restrict__ e_inv_out,
    uint64_t* __restrict__ loss_count_out,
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
    const uint4 v = xr[i];
    amax = fmax_finite_bf16x2(amax, v.x);
    amax = fmax_finite_bf16x2(amax, v.y);
    amax = fmax_finite_bf16x2(amax, v.z);
    amax = fmax_finite_bf16x2(amax, v.w);
  }

  __shared__ float smem_f[32];
  __shared__ uint64_t smem_u64[32];

  amax = block_max_f32(amax, smem_f);
  const int e_inv = compute_scale_exp(amax, target_exp);
  if (threadIdx.x == 0) {
    e_inv_out[row] = static_cast<int16_t>(e_inv);
  }
  const int shift = -e_inv;

  uint64_t local_loss = 0;
  for (int64_t i = threadIdx.x; i < K8; i += blockDim.x) {
    const uint4 v = xr[i];
    uint4 out_v;
    out_v.x = pack_audit_bf16x2(v.x, shift, local_loss);
    out_v.y = pack_audit_bf16x2(v.y, shift, local_loss);
    out_v.z = pack_audit_bf16x2(v.z, shift, local_loss);
    out_v.w = pack_audit_bf16x2(v.w, shift, local_loss);
    yr[i] = out_v;
  }

  const uint64_t block_loss = block_sum_u64(local_loss, smem_u64);
  if (threadIdx.x == 0 && block_loss != 0ULL) {
    atomicAdd(reinterpret_cast<unsigned long long*>(loss_count_out),
              static_cast<unsigned long long>(block_loss));
  }
}

__global__ void pack_rows_audit_general_kernel(
    const __nv_bfloat16* x,
    __half* y,
    int16_t* __restrict__ e_inv_out,
    uint64_t* __restrict__ loss_count_out,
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

  __shared__ float smem_f[32];
  __shared__ uint64_t smem_u64[32];

  amax = block_max_f32(amax, smem_f);
  const int e_inv = compute_scale_exp(amax, target_exp);
  if (threadIdx.x == 0) {
    e_inv_out[row] = static_cast<int16_t>(e_inv);
  }
  const int shift = -e_inv;

  uint64_t local_loss = 0;
  for (int64_t k = threadIdx.x; k < K; k += blockDim.x) {
    const __nv_bfloat16 bv = xr[k * sx1];
    const __half hv = bf16_ldexp_to_half(bv, shift);
    local_loss += is_bf16_pack_lossy_from_half(bv, hv, shift) ? 1ULL : 0ULL;
    yr[k] = hv;
  }

  const uint64_t block_loss = block_sum_u64(local_loss, smem_u64);
  if (threadIdx.x == 0 && block_loss != 0ULL) {
    atomicAdd(reinterpret_cast<unsigned long long*>(loss_count_out),
              static_cast<unsigned long long>(block_loss));
  }
}

// ============================================================================
// 6. Packed FP16 embedding lookup -> bit-exact BF16 rows
// ============================================================================

template <typename IndexT>
__global__ void unpack_fp16_embedding_rows_vec_kernel(
    const __half* __restrict__ w16,
    const int16_t* __restrict__ exp_i16,
    const IndexT* __restrict__ indices,
    __nv_bfloat16* __restrict__ out,
    int64_t num_indices,
    int64_t vocab_size,
    int64_t hidden_size,
    int64_t w_stride0,
    int64_t out_stride0,
    bool per_row_exp,
    int64_t padding_idx) {
  const int64_t row = blockIdx.x;
  if (row >= num_indices) return;

  const int64_t idx = static_cast<int64_t>(__ldg(indices + row));
  const bool zero_row = (idx == padding_idx) || (idx < 0) || (idx >= vocab_size);
  uint4* dst = reinterpret_cast<uint4*>(out + row * out_stride0);
  const int64_t H8 = hidden_size >> 3;

  if (zero_row) {
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    for (int64_t i = threadIdx.x; i < H8; i += blockDim.x) {
      dst[i] = z;
    }
    return;
  }

  const int shift = static_cast<int>(__ldg(per_row_exp ? (exp_i16 + idx) : exp_i16));
  const uint4* src = reinterpret_cast<const uint4*>(w16 + idx * w_stride0);
  for (int64_t i = threadIdx.x; i < H8; i += blockDim.x) {
    const uint4 v = __ldg(src + i);
    uint4 ov;
    ov.x = half2_ldexp_to_bf16x2(v.x, shift);
    ov.y = half2_ldexp_to_bf16x2(v.y, shift);
    ov.z = half2_ldexp_to_bf16x2(v.z, shift);
    ov.w = half2_ldexp_to_bf16x2(v.w, shift);
    dst[i] = ov;
  }
}

template <typename IndexT>
__global__ void unpack_fp16_embedding_rows_general_kernel(
    const __half* __restrict__ w16,
    const int16_t* __restrict__ exp_i16,
    const IndexT* __restrict__ indices,
    __nv_bfloat16* __restrict__ out,
    int64_t num_indices,
    int64_t vocab_size,
    int64_t hidden_size,
    int64_t w_stride0,
    int64_t out_stride0,
    bool per_row_exp,
    int64_t padding_idx) {
  const int64_t row = blockIdx.x;
  if (row >= num_indices) return;

  const int64_t idx = static_cast<int64_t>(__ldg(indices + row));
  const bool zero_row = (idx == padding_idx) || (idx < 0) || (idx >= vocab_size);
  __nv_bfloat16* dst = out + row * out_stride0;

  if (zero_row) {
    const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
    for (int64_t h = threadIdx.x; h < hidden_size; h += blockDim.x) {
      dst[h] = z;
    }
    return;
  }

  const int shift = static_cast<int>(__ldg(per_row_exp ? (exp_i16 + idx) : exp_i16));
  const __half* src = w16 + idx * w_stride0;
  for (int64_t h = threadIdx.x; h < hidden_size; h += blockDim.x) {
    dst[h] = half_ldexp_to_bf16(src[h], shift);
  }
}

template <typename IndexT>
cudaError_t launch_unpack_fp16_embedding(
    const __half* w16,
    const int16_t* exp_i16,
    const IndexT* indices,
    __nv_bfloat16* out,
    int64_t num_indices,
    int64_t vocab_size,
    int64_t hidden_size,
    int64_t w_stride0,
    int64_t out_stride0,
    bool per_row_exp,
    int64_t padding_idx,
    cudaStream_t stream) {
  if (num_indices <= 0 || hidden_size <= 0) return cudaSuccess;
  const bool vec_ok = ((hidden_size & 7) == 0) && ((w_stride0 & 7) == 0) &&
                      ((out_stride0 & 7) == 0) && is_aligned16(w16) && is_aligned16(out);
  const unsigned grid = static_cast<unsigned>(num_indices);
  if (vec_ok) {
    unpack_fp16_embedding_rows_vec_kernel<IndexT><<<grid, 256, 0, stream>>>(
        w16, exp_i16, indices, out, num_indices, vocab_size, hidden_size,
        w_stride0, out_stride0, per_row_exp, padding_idx);
  } else {
    unpack_fp16_embedding_rows_general_kernel<IndexT><<<grid, 256, 0, stream>>>(
        w16, exp_i16, indices, out, num_indices, vocab_size, hidden_size,
        w_stride0, out_stride0, per_row_exp, padding_idx);
  }
  return cudaGetLastError();
}

// ============================================================================
// 7. 2D & 3D ldexpf epilogue kernels (single RN round to BF16)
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

__device__ __forceinline__ uint32_t epilogue_pair_to_bf16x2(
    float c0,
    float c1,
    int e0,
    int e1,
    float alpha,
    float b0,
    float b1,
    float beta,
    bool has_bias) {
  float v0 = ldexpf(c0, e0);
  float v1 = ldexpf(c1, e1);
  if (alpha != 1.0f) {
    v0 *= alpha;
    v1 *= alpha;
  }
  if (has_bias) {
    v0 += beta * b0;
    v1 += beta * b1;
  }
  const __nv_bfloat162 o2 = __floats2bfloat162_rn(v0, v1);
  uint32_t bits;
  std::memcpy(&bits, &o2, sizeof(bits));
  return bits;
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
    float beta,
    int eb_scalar) {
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
    const int ea_m = static_cast<int>(__ldg(ea + m));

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
      const int e_const = ea_m + eb_scalar;
      e0 = e1 = e2 = e3 = e4 = e5 = e6 = e7 = e_const;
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
    packed.x = epilogue_pair_to_bf16x2(c0.x, c0.y, e0, e1, alpha, bf0.x, bf0.y, beta, has_bias);
    packed.y = epilogue_pair_to_bf16x2(c0.z, c0.w, e2, e3, alpha, bf1.x, bf1.y, beta, has_bias);
    packed.z = epilogue_pair_to_bf16x2(c1.x, c1.y, e4, e5, alpha, bf2.x, bf2.y, beta, has_bias);
    packed.w = epilogue_pair_to_bf16x2(c1.z, c1.w, e6, e7, alpha, bf3.x, bf3.y, beta, has_bias);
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
    float beta,
    int eb_scalar) {
  const int64_t total = M * Nc;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t m = idx / Nc;
    const int64_t n = idx - m * Nc;
    const int exp_sum = static_cast<int>(ea[m]) + (eb ? static_cast<int>(eb[n]) : eb_scalar);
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
// 8. Small-M (1..32) zero-quantization BF16 x BF16 FP32-FMA skinny GEMM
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
// 9. SDPA helpers: finite-only head_amax, ldexpf head_scale_cast, sticky check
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
    out_v.x = store_f2_ldexp_bits<OutT>(load_pair_as_f2<InT>(v.x), shift);
    out_v.y = store_f2_ldexp_bits<OutT>(load_pair_as_f2<InT>(v.y), shift);
    out_v.z = store_f2_ldexp_bits<OutT>(load_pair_as_f2<InT>(v.z), shift);
    out_v.w = store_f2_ldexp_bits<OutT>(load_pair_as_f2<InT>(v.w), shift);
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
    const float f = load_as_f32<InT>(x[b * sb + h * sh + s * ss + d * sd]);
    out[idx] = f32_to_out<OutT>(ldexpf(f, shift));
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
// 10. SWAR PRMT & UE8M0 hardware self-test table kernel
// ============================================================================

__device__ __forceinline__ uint32_t pack4_bytes(uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3) {
  return (b0 & 0xFFu) | ((b1 & 0xFFu) << 8) | ((b2 & 0xFFu) << 16) | ((b3 & 0xFFu) << 24);
}

__global__ void test_swar_unpack_tables_kernel(
    __half* __restrict__ e4m3_out,
    __half* __restrict__ e5m2_out,
    __half* __restrict__ e2m1_out,
    float* __restrict__ e8m0_out) {
  const uint32_t tid = threadIdx.x;
  if (tid >= 256u) return;

  // 1. Exercise unpack_fp8x16_to_fp16x16 (and nested unpack_fp8x4_to_h2x2 / cvt_e4m3_prmt_to_h2)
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

  // 2. Exercise unpack_e2m1x8_to_half8 (and nested unpack_e2m1x2_to_half2_bits)
  if (tid < 2u) {
    const uint32_t p4 = (tid == 0u) ? 0x76543210u : 0xFEDCBA98u;
    reinterpret_cast<uint4*>(e2m1_out)[tid] = unpack_e2m1x8_to_half8(p4);
  }

  // 3. Exercise e8m0_to_f32 and cross-check against e8m0_to_exp_unbiased
  const uint8_t code = static_cast<uint8_t>(tid);
  float e8 = e8m0_to_f32(code);
  const int exp_u = e8m0_to_exp_unbiased(code);
  if (code == 255u) {
    if (exp_u != kNegInfExp) e8 = 0.0f;  // fail test if sentinel breaks
  } else {
    const float via_ldexp = ldexpf(1.0f, exp_u);
    if (__float_as_uint(via_ldexp) != __float_as_uint(e8)) e8 = -1.0f;
  }
  e8m0_out[tid] = e8;

  __syncthreads();

  // 4. Cross-check unpack_fp8x1_to_h1 and e4m3fn_to_f32 against the vectorized tables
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

cudaError_t pack_tensor_bf16_to_fp16_audit(
    const __nv_bfloat16* x,
    __half* y,
    int16_t* tensor_exp_out,
    uint64_t* loss_count_out,
    uint32_t* max_bits_ws,
    int64_t numel,
    int target_exp,
    cudaStream_t stream) {
  cudaError_t err = cudaMemsetAsync(loss_count_out, 0, sizeof(uint64_t), stream);
  if (err != cudaSuccess) return err;
  if (numel <= 0) {
    return cudaMemsetAsync(tensor_exp_out, 0, sizeof(int16_t), stream);
  }
  err = cudaMemsetAsync(max_bits_ws, 0, sizeof(uint32_t), stream);
  if (err != cudaSuccess) return err;

  const bool vec_ok = ((numel & 7) == 0) && is_aligned16(x) && is_aligned16(y);
  if (vec_ok) {
    const int64_t numel8 = numel >> 3;
    const int blocks = static_cast<int>(std::min<int64_t>((numel8 + 255) / 256, 2048));
    pack_tensor_amax_vec_kernel<<<blocks, 256, 0, stream>>>(x, max_bits_ws, numel8);
    pack_tensor_finalize_exp_kernel<<<1, 1, 0, stream>>>(max_bits_ws, tensor_exp_out, target_exp);
    pack_tensor_convert_audit_vec_kernel<<<blocks, 256, 0, stream>>>(
        x, y, tensor_exp_out, loss_count_out, numel8);
  } else {
    const int blocks = static_cast<int>(std::min<int64_t>((numel + 255) / 256, 2048));
    pack_tensor_amax_general_kernel<<<blocks, 256, 0, stream>>>(x, max_bits_ws, numel);
    pack_tensor_finalize_exp_kernel<<<1, 1, 0, stream>>>(max_bits_ws, tensor_exp_out, target_exp);
    pack_tensor_convert_audit_general_kernel<<<blocks, 256, 0, stream>>>(
        x, y, tensor_exp_out, loss_count_out, numel);
  }
  return cudaGetLastError();
}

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
    cudaStream_t stream) {
  const bool is_inplace = (x != nullptr) &&
      (reinterpret_cast<const void*>(x) == reinterpret_cast<const void*>(y));
  if (R > 0 && K > 0 && is_inplace && ((R > 1 && sx0 < K) || sx1 != 1 || sx0 != sy0)) {
    return cudaErrorInvalidValue;
  }
  cudaError_t err = cudaMemsetAsync(loss_count_out, 0, sizeof(uint64_t), stream);
  if (err != cudaSuccess) return err;
  if (R <= 0) return cudaSuccess;
  if (K <= 0) {
    return cudaMemsetAsync(e_inv_out, 0, static_cast<size_t>(R) * sizeof(int16_t), stream);
  }
  const bool vec_ok = (sx1 == 1) && ((K & 7) == 0) && ((sx0 & 7) == 0) && ((sy0 & 7) == 0) &&
                      is_aligned16(x) && is_aligned16(y);
  if (vec_ok) {
    pack_rows_audit_vec_kernel<<<static_cast<unsigned>(R), 256, 0, stream>>>(
        x, y, e_inv_out, loss_count_out, R, K, sx0, sy0, target_exp);
  } else {
    pack_rows_audit_general_kernel<<<static_cast<unsigned>(R), 256, 0, stream>>>(
        x, y, e_inv_out, loss_count_out, R, K, sx0, sx1, sy0, target_exp);
  }
  return cudaGetLastError();
}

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
    cudaStream_t stream) {
  return launch_unpack_fp16_embedding<int32_t>(
      w16, exp_i16, indices, out, num_indices, vocab_size, hidden_size,
      w_stride0, out_stride0, per_row_exp, padding_idx, stream);
}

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
    cudaStream_t stream) {
  return launch_unpack_fp16_embedding<int64_t>(
      w16, exp_i16, indices, out, num_indices, vocab_size, hidden_size,
      w_stride0, out_stride0, per_row_exp, padding_idx, stream);
}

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
  if (M <= 0 || Nc <= 0) return cudaSuccess;
  const bool vec_ok = ((Nc & 7) == 0) && (out_sn == 1) && ((out_sm & 7) == 0) &&
                      is_aligned16(out) && is_aligned16(c_fp32) &&
                      (eb == nullptr || is_aligned16(eb)) &&
                      (bias == nullptr || beta == 0.0f || bias_sn != 1 ||
                       (((bias_sm & 7) == 0) && is_aligned16(bias)));
  if (vec_ok) {
    const int64_t total8 = M * (Nc >> 3);
    const int blocks = static_cast<int>(std::min<int64_t>((total8 + 255) / 256, 4096));
    epilogue_ldexp_2d_vec_kernel<<<blocks, 256, 0, stream>>>(
        c_fp32, ea, eb, bias, bias_sm, bias_sn, out, M, Nc, out_sm, alpha, beta, eb_scalar);
  } else {
    const int64_t total = M * Nc;
    const int blocks = static_cast<int>(std::min<int64_t>((total + 255) / 256, 4096));
    epilogue_ldexp_2d_general_kernel<<<blocks, 256, 0, stream>>>(
        c_fp32, ea, eb, bias, bias_sm, bias_sn, out, M, Nc, out_sm, out_sn, alpha, beta, eb_scalar);
  }
  return cudaGetLastError();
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

}  // namespace core
}  // namespace volta_bf16
