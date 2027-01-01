// volta-bf16/core/pack.cu — Inference weight read-only audit, in-place packing & embedding unpack.
// Strictly zero PyTorch/ATen/Python deps; compiles standalone for sm_70 + sm_75 with 0/0 spills.

#include "format.cuh"
#include "kernels.cuh"

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace volta_bf16 {
namespace core {
inline namespace v0_4 {
namespace {

static_assert(sizeof(unsigned long long) == sizeof(uint64_t), "uint64_t atomicAdd size mismatch");

// ============================================================================
// Device audit & pack helpers (register-only, zero stack spills)
// ============================================================================

__device__ __forceinline__ float ro_fmax_and_nf_bf16x2(
    float amax, uint32_t b2_bits, uint32_t& nonfinite) {
  const uint16_t u0 = static_cast<uint16_t>(b2_bits & 0xFFFFu);
  const uint16_t u1 = static_cast<uint16_t>(b2_bits >> 16);
  if ((u0 & 0x7F80u) == 0x7F80u) {
    nonfinite = 1u;
  } else {
    amax = fmaxf(amax, fabsf(bf16_to_f32_fast(u0)));
  }
  if ((u1 & 0x7F80u) == 0x7F80u) {
    nonfinite = 1u;
  } else {
    amax = fmaxf(amax, fabsf(bf16_to_f32_fast(u1)));
  }
  return amax;
}

__device__ __forceinline__ uint64_t audit_ro_bf16_elem(
    uint16_t u, int shift, float& max_err) {
  if ((u & 0x7F80u) == 0x7F80u) {
    return 1ULL;
  }
  const float f = bf16_to_f32_fast(u);
  const __half h = __float2half_rn(ldexpf(f, shift));
  const __nv_bfloat16 r = __float2bfloat16_rn(ldexpf(__half2float(h), -shift));
  const uint16_t r_bits = bf16_to_u16(r);
  if (r_bits != u) {
    max_err = fmaxf(max_err, fabsf(f - bf16_to_f32_fast(r_bits)));
    return 1ULL;
  }
  return 0ULL;
}

__device__ __forceinline__ uint64_t audit_ro_bf16x2(
    uint32_t b2_bits, int shift, float& max_err) {
  const uint16_t u0 = static_cast<uint16_t>(b2_bits & 0xFFFFu);
  const uint16_t u1 = static_cast<uint16_t>(b2_bits >> 16);
  const bool nf0 = (u0 & 0x7F80u) == 0x7F80u;
  const bool nf1 = (u1 & 0x7F80u) == 0x7F80u;
  const float f0 = bf16_to_f32_fast(u0);
  const float f1 = bf16_to_f32_fast(u1);
  const __half2 h2 = __floats2half2_rn(ldexpf(f0, shift), ldexpf(f1, shift));
  const float2 hf = __half22float2(h2);
  const __nv_bfloat162 r2 = __floats2bfloat162_rn(ldexpf(hf.x, -shift), ldexpf(hf.y, -shift));
  uint32_t r2_bits;
  std::memcpy(&r2_bits, &r2, sizeof(r2_bits));
  const uint16_t r0 = static_cast<uint16_t>(r2_bits & 0xFFFFu);
  const uint16_t r1 = static_cast<uint16_t>(r2_bits >> 16);
  uint64_t loss = 0ULL;
  if (nf0) {
    loss += 1ULL;
  } else if (r0 != u0) {
    max_err = fmaxf(max_err, fabsf(f0 - bf16_to_f32_fast(r0)));
    loss += 1ULL;
  }
  if (nf1) {
    loss += 1ULL;
  } else if (r1 != u1) {
    max_err = fmaxf(max_err, fabsf(f1 - bf16_to_f32_fast(r1)));
    loss += 1ULL;
  }
  return loss;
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

// ============================================================================
// 1. Unified Read-Only Grouped Audit (G=1, G=E, G=R, G=E*R)
// ============================================================================

__global__ void __launch_bounds__(256) audit_groups_ro_amax_vec_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint32_t* __restrict__ group_max_bits_ws,
    uint32_t* __restrict__ has_nonfinite_out,
    int64_t group_elems8) {
  const int64_t g = static_cast<int64_t>(blockIdx.y);
  const uint4* xg = reinterpret_cast<const uint4*>(x) + g * group_elems8;
  float amax = 0.0f;
  uint32_t nonfinite = 0u;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < group_elems8;
       i += stride) {
    const uint4 v = __ldg(xg + i);
    amax = ro_fmax_and_nf_bf16x2(amax, v.x, nonfinite);
    amax = ro_fmax_and_nf_bf16x2(amax, v.y, nonfinite);
    amax = ro_fmax_and_nf_bf16x2(amax, v.z, nonfinite);
    amax = ro_fmax_and_nf_bf16x2(amax, v.w, nonfinite);
  }
  if (__any_sync(0xFFFFFFFFu, nonfinite != 0u) && (threadIdx.x & 31) == 0) {
    atomicOr(has_nonfinite_out, 1u);
  }
  __shared__ float smem[32];
  amax = block_max_f32(amax, smem);
  if (threadIdx.x == 0 && amax > 0.0f) {
    atomicMax(group_max_bits_ws + g, __float_as_uint(amax));
  }
}

__global__ void __launch_bounds__(256) audit_groups_ro_amax_general_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint32_t* __restrict__ group_max_bits_ws,
    uint32_t* __restrict__ has_nonfinite_out,
    int64_t group_elems) {
  const int64_t g = static_cast<int64_t>(blockIdx.y);
  const __nv_bfloat16* xg = x + g * group_elems;
  float amax = 0.0f;
  uint32_t nonfinite = 0u;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < group_elems;
       i += stride) {
    const uint16_t u = bf16_to_u16(__ldg(xg + i));
    if ((u & 0x7F80u) == 0x7F80u) {
      nonfinite = 1u;
    } else {
      amax = fmaxf(amax, fabsf(bf16_to_f32_fast(u)));
    }
  }
  if (__any_sync(0xFFFFFFFFu, nonfinite != 0u) && (threadIdx.x & 31) == 0) {
    atomicOr(has_nonfinite_out, 1u);
  }
  __shared__ float smem[32];
  amax = block_max_f32(amax, smem);
  if (threadIdx.x == 0 && amax > 0.0f) {
    atomicMax(group_max_bits_ws + g, __float_as_uint(amax));
  }
}

__global__ void __launch_bounds__(256) audit_groups_ro_finalize_exp_kernel(
    const uint32_t* __restrict__ group_max_bits_ws,
    int16_t* __restrict__ ew_out,
    int64_t num_groups,
    int target_exp) {
  const int64_t g = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (g < num_groups) {
    const float amax = __uint_as_float(group_max_bits_ws[g]);
    ew_out[g] = static_cast<int16_t>(compute_scale_exp(amax, target_exp));
  }
}

__global__ void __launch_bounds__(256) audit_groups_ro_loss_vec_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int16_t* __restrict__ ew_out,
    uint64_t* __restrict__ loss_count_out,
    uint32_t* __restrict__ max_abs_err_bits_out,
    int64_t group_elems8) {
  const int64_t g = static_cast<int64_t>(blockIdx.y);
  const int shift = -static_cast<int>(__ldg(ew_out + g));
  const uint4* xg = reinterpret_cast<const uint4*>(x) + g * group_elems8;
  uint64_t local_loss = 0ULL;
  float local_err = 0.0f;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < group_elems8;
       i += stride) {
    const uint4 v = __ldg(xg + i);
    local_loss += audit_ro_bf16x2(v.x, shift, local_err);
    local_loss += audit_ro_bf16x2(v.y, shift, local_err);
    local_loss += audit_ro_bf16x2(v.z, shift, local_err);
    local_loss += audit_ro_bf16x2(v.w, shift, local_err);
  }
  __shared__ uint64_t smem_u64[32];
  __shared__ float smem_f32[32];
  const uint64_t blk_loss = block_sum_u64(local_loss, smem_u64);
  const float blk_err = block_max_f32(local_err, smem_f32);
  if (threadIdx.x == 0) {
    if (blk_loss != 0ULL) {
      atomicAdd(
          reinterpret_cast<unsigned long long*>(loss_count_out),
          static_cast<unsigned long long>(blk_loss));
    }
    if (blk_err > 0.0f) {
      atomicMax(max_abs_err_bits_out, __float_as_uint(blk_err));
    }
  }
}

__global__ void __launch_bounds__(256) audit_groups_ro_loss_general_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int16_t* __restrict__ ew_out,
    uint64_t* __restrict__ loss_count_out,
    uint32_t* __restrict__ max_abs_err_bits_out,
    int64_t group_elems) {
  const int64_t g = static_cast<int64_t>(blockIdx.y);
  const int shift = -static_cast<int>(__ldg(ew_out + g));
  const __nv_bfloat16* xg = x + g * group_elems;
  uint64_t local_loss = 0ULL;
  float local_err = 0.0f;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < group_elems;
       i += stride) {
    const uint16_t u = bf16_to_u16(__ldg(xg + i));
    local_loss += audit_ro_bf16_elem(u, shift, local_err);
  }
  __shared__ uint64_t smem_u64[32];
  __shared__ float smem_f32[32];
  const uint64_t blk_loss = block_sum_u64(local_loss, smem_u64);
  const float blk_err = block_max_f32(local_err, smem_f32);
  if (threadIdx.x == 0) {
    if (blk_loss != 0ULL) {
      atomicAdd(
          reinterpret_cast<unsigned long long*>(loss_count_out),
          static_cast<unsigned long long>(blk_loss));
    }
    if (blk_err > 0.0f) {
      atomicMax(max_abs_err_bits_out, __float_as_uint(blk_err));
    }
  }
}

__global__ void __launch_bounds__(256) audit_groups_ro_single_cta_vec_kernel(
    const __nv_bfloat16* __restrict__ x,
    int64_t num_groups,
    int64_t group_elems8,
    int16_t* __restrict__ ew_out,
    uint64_t* __restrict__ loss_count_out,
    uint32_t* __restrict__ max_abs_err_bits_out,
    uint32_t* __restrict__ has_nonfinite_out,
    int target_exp) {
  __shared__ float smem_f32[32];
  __shared__ uint64_t smem_u64[32];
  uint64_t accum_loss = 0ULL;
  float accum_err = 0.0f;
  uint32_t accum_nf = 0u;

  for (int64_t g = static_cast<int64_t>(blockIdx.x);
       g < num_groups;
       g += static_cast<int64_t>(gridDim.x)) {
    const uint4* xg = reinterpret_cast<const uint4*>(x) + g * group_elems8;
    float amax = 0.0f;
    for (int64_t i = threadIdx.x; i < group_elems8; i += blockDim.x) {
      const uint4 v = __ldg(xg + i);
      amax = ro_fmax_and_nf_bf16x2(amax, v.x, accum_nf);
      amax = ro_fmax_and_nf_bf16x2(amax, v.y, accum_nf);
      amax = ro_fmax_and_nf_bf16x2(amax, v.z, accum_nf);
      amax = ro_fmax_and_nf_bf16x2(amax, v.w, accum_nf);
    }
    amax = block_max_f32(amax, smem_f32);
    const int e_g = compute_scale_exp(amax, target_exp);
    if (threadIdx.x == 0) {
      ew_out[g] = static_cast<int16_t>(e_g);
    }
    const int shift = -e_g;
    for (int64_t i = threadIdx.x; i < group_elems8; i += blockDim.x) {
      const uint4 v = __ldg(xg + i);
      accum_loss += audit_ro_bf16x2(v.x, shift, accum_err);
      accum_loss += audit_ro_bf16x2(v.y, shift, accum_err);
      accum_loss += audit_ro_bf16x2(v.z, shift, accum_err);
      accum_loss += audit_ro_bf16x2(v.w, shift, accum_err);
    }
    __syncthreads();
  }

  if (__any_sync(0xFFFFFFFFu, accum_nf != 0u) && (threadIdx.x & 31) == 0) {
    atomicOr(has_nonfinite_out, 1u);
  }
  const uint64_t blk_loss = block_sum_u64(accum_loss, smem_u64);
  const float blk_err = block_max_f32(accum_err, smem_f32);
  if (threadIdx.x == 0) {
    if (blk_loss != 0ULL) {
      atomicAdd(
          reinterpret_cast<unsigned long long*>(loss_count_out),
          static_cast<unsigned long long>(blk_loss));
    }
    if (blk_err > 0.0f) {
      atomicMax(max_abs_err_bits_out, __float_as_uint(blk_err));
    }
  }
}

__global__ void __launch_bounds__(256) audit_groups_ro_single_cta_general_kernel(
    const __nv_bfloat16* __restrict__ x,
    int64_t num_groups,
    int64_t group_elems,
    int16_t* __restrict__ ew_out,
    uint64_t* __restrict__ loss_count_out,
    uint32_t* __restrict__ max_abs_err_bits_out,
    uint32_t* __restrict__ has_nonfinite_out,
    int target_exp) {
  __shared__ float smem_f32[32];
  __shared__ uint64_t smem_u64[32];
  uint64_t accum_loss = 0ULL;
  float accum_err = 0.0f;
  uint32_t accum_nf = 0u;

  for (int64_t g = static_cast<int64_t>(blockIdx.x);
       g < num_groups;
       g += static_cast<int64_t>(gridDim.x)) {
    const __nv_bfloat16* xg = x + g * group_elems;
    float amax = 0.0f;
    for (int64_t i = threadIdx.x; i < group_elems; i += blockDim.x) {
      const uint16_t u = bf16_to_u16(__ldg(xg + i));
      if ((u & 0x7F80u) == 0x7F80u) {
        accum_nf = 1u;
      } else {
        amax = fmaxf(amax, fabsf(bf16_to_f32_fast(u)));
      }
    }
    amax = block_max_f32(amax, smem_f32);
    const int e_g = compute_scale_exp(amax, target_exp);
    if (threadIdx.x == 0) {
      ew_out[g] = static_cast<int16_t>(e_g);
    }
    const int shift = -e_g;
    for (int64_t i = threadIdx.x; i < group_elems; i += blockDim.x) {
      const uint16_t u = bf16_to_u16(__ldg(xg + i));
      accum_loss += audit_ro_bf16_elem(u, shift, accum_err);
    }
    __syncthreads();
  }

  if (__any_sync(0xFFFFFFFFu, accum_nf != 0u) && (threadIdx.x & 31) == 0) {
    atomicOr(has_nonfinite_out, 1u);
  }
  const uint64_t blk_loss = block_sum_u64(accum_loss, smem_u64);
  const float blk_err = block_max_f32(accum_err, smem_f32);
  if (threadIdx.x == 0) {
    if (blk_loss != 0ULL) {
      atomicAdd(
          reinterpret_cast<unsigned long long*>(loss_count_out),
          static_cast<unsigned long long>(blk_loss));
    }
    if (blk_err > 0.0f) {
      atomicMax(max_abs_err_bits_out, __float_as_uint(blk_err));
    }
  }
}

// ============================================================================
// 2. Unified In-Place Grouped BF16 -> FP16 Conversion (pre-audited ew_in[g])
// ============================================================================

__global__ void __launch_bounds__(256) convert_groups_inplace_multi_vec_kernel(
    uint4* __restrict__ buf,
    const int16_t* __restrict__ ew_in,
    int64_t group_elems8) {
  const int64_t g = static_cast<int64_t>(blockIdx.y);
  const int shift = -static_cast<int>(__ldg(ew_in + g));
  uint4* bg = buf + g * group_elems8;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < group_elems8;
       i += stride) {
    const uint4 v = bg[i];
    uint4 out;
    out.x = bf16x2_ldexp_to_half2_bits(v.x, shift);
    out.y = bf16x2_ldexp_to_half2_bits(v.y, shift);
    out.z = bf16x2_ldexp_to_half2_bits(v.z, shift);
    out.w = bf16x2_ldexp_to_half2_bits(v.w, shift);
    bg[i] = out;
  }
}

__global__ void __launch_bounds__(256) convert_groups_inplace_multi_general_kernel(
    uint16_t* __restrict__ buf,
    const int16_t* __restrict__ ew_in,
    int64_t group_elems) {
  const int64_t g = static_cast<int64_t>(blockIdx.y);
  const int shift = -static_cast<int>(__ldg(ew_in + g));
  uint16_t* bg = buf + g * group_elems;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < group_elems;
       i += stride) {
    const float f = bf16_to_f32_fast(bg[i]);
    const __half h = __float2half_rn(ldexpf(f, shift));
    uint16_t out_bits;
    std::memcpy(&out_bits, &h, sizeof(out_bits));
    bg[i] = out_bits;
  }
}

__global__ void __launch_bounds__(256) convert_groups_inplace_1cta_vec_kernel(
    uint4* __restrict__ buf,
    const int16_t* __restrict__ ew_in,
    int64_t num_groups,
    int64_t group_elems8) {
  for (int64_t g = static_cast<int64_t>(blockIdx.x);
       g < num_groups;
       g += static_cast<int64_t>(gridDim.x)) {
    const int shift = -static_cast<int>(__ldg(ew_in + g));
    uint4* bg = buf + g * group_elems8;
    for (int64_t i = threadIdx.x; i < group_elems8; i += blockDim.x) {
      const uint4 v = bg[i];
      uint4 out;
      out.x = bf16x2_ldexp_to_half2_bits(v.x, shift);
      out.y = bf16x2_ldexp_to_half2_bits(v.y, shift);
      out.z = bf16x2_ldexp_to_half2_bits(v.z, shift);
      out.w = bf16x2_ldexp_to_half2_bits(v.w, shift);
      bg[i] = out;
    }
  }
}

__global__ void __launch_bounds__(256) convert_groups_inplace_1cta_general_kernel(
    uint16_t* __restrict__ buf,
    const int16_t* __restrict__ ew_in,
    int64_t num_groups,
    int64_t group_elems) {
  for (int64_t g = static_cast<int64_t>(blockIdx.x);
       g < num_groups;
       g += static_cast<int64_t>(gridDim.x)) {
    const int shift = -static_cast<int>(__ldg(ew_in + g));
    uint16_t* bg = buf + g * group_elems;
    for (int64_t i = threadIdx.x; i < group_elems; i += blockDim.x) {
      const float f = bf16_to_f32_fast(bg[i]);
      const __half h = __float2half_rn(ldexpf(f, shift));
      uint16_t out_bits;
      std::memcpy(&out_bits, &h, sizeof(out_bits));
      bg[i] = out_bits;
    }
  }
}

// ============================================================================
// 3. Backward-compatible fused pack+audit (per-tensor & per-row, in-place safe)
// ============================================================================

__global__ void __launch_bounds__(256) pack_tensor_amax_vec_kernel(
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

__global__ void __launch_bounds__(256) pack_tensor_amax_general_kernel(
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
__global__ void __launch_bounds__(256) pack_tensor_convert_audit_vec_kernel(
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

__global__ void __launch_bounds__(256) pack_tensor_convert_audit_general_kernel(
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
__global__ void __launch_bounds__(256) pack_rows_audit_vec_kernel(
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

__global__ void __launch_bounds__(256) pack_rows_audit_general_kernel(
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
// 4. Packed FP16 embedding lookup -> bit-exact BF16 rows
// ============================================================================

template <typename IndexT>
__global__ void __launch_bounds__(256) unpack_fp16_embedding_rows_vec_kernel(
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
    ov.x = half2_ldexp_to_bf16x2_bits(v.x, shift);
    ov.y = half2_ldexp_to_bf16x2_bits(v.y, shift);
    ov.z = half2_ldexp_to_bf16x2_bits(v.z, shift);
    ov.w = half2_ldexp_to_bf16x2_bits(v.w, shift);
    dst[i] = ov;
  }
}

template <typename IndexT>
__global__ void __launch_bounds__(256) unpack_fp16_embedding_rows_general_kernel(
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

}  // namespace

// ============================================================================
// Pure C++ CUDA Host Launchers (namespace volta_bf16::core)
// ============================================================================

cudaError_t audit_groups_bf16_to_fp16_ro(
    const __nv_bfloat16* x,
    int64_t num_groups,
    int64_t group_elems,
    int16_t* ew_out,
    uint64_t* loss_count_out,
    uint32_t* max_abs_err_bits_out,
    uint32_t* has_nonfinite_out,
    uint32_t* group_max_bits_ws,
    int target_exp,
    cudaStream_t stream) {
  if (num_groups < 0 || group_elems < 0) return cudaErrorInvalidValue;
  cudaError_t err = cudaMemsetAsync(loss_count_out, 0, sizeof(uint64_t), stream);
  if (err != cudaSuccess) return err;
  err = cudaMemsetAsync(max_abs_err_bits_out, 0, sizeof(uint32_t), stream);
  if (err != cudaSuccess) return err;
  err = cudaMemsetAsync(has_nonfinite_out, 0, sizeof(uint32_t), stream);
  if (err != cudaSuccess) return err;
  if (num_groups == 0) return cudaSuccess;
  if (group_elems == 0) {
    return cudaMemsetAsync(
        ew_out, 0, static_cast<size_t>(num_groups) * sizeof(int16_t), stream);
  }

  const bool vec_ok = ((group_elems & 7) == 0) && is_aligned16(x);
  const bool use_multi_cta =
      (num_groups <= 128) && (group_elems > 65536) && (group_max_bits_ws != nullptr);

  if (use_multi_cta) {
    err = cudaMemsetAsync(
        group_max_bits_ws, 0, static_cast<size_t>(num_groups) * sizeof(uint32_t), stream);
    if (err != cudaSuccess) return err;
    const int64_t work = vec_ok ? (group_elems >> 3) : group_elems;
    const int max_bpg = std::max<int>(1, static_cast<int>(2048 / num_groups));
    const int bpg = static_cast<int>(
        std::max<int64_t>(1, std::min<int64_t>((work + 255) / 256, max_bpg)));
    const dim3 grid(static_cast<unsigned>(bpg), static_cast<unsigned>(num_groups));
    if (vec_ok) {
      audit_groups_ro_amax_vec_kernel<<<grid, 256, 0, stream>>>(
          x, group_max_bits_ws, has_nonfinite_out, work);
    } else {
      audit_groups_ro_amax_general_kernel<<<grid, 256, 0, stream>>>(
          x, group_max_bits_ws, has_nonfinite_out, work);
    }
    const int fin_blocks = static_cast<int>((num_groups + 255) / 256);
    audit_groups_ro_finalize_exp_kernel<<<fin_blocks, 256, 0, stream>>>(
        group_max_bits_ws, ew_out, num_groups, target_exp);
    if (vec_ok) {
      audit_groups_ro_loss_vec_kernel<<<grid, 256, 0, stream>>>(
          x, ew_out, loss_count_out, max_abs_err_bits_out, work);
    } else {
      audit_groups_ro_loss_general_kernel<<<grid, 256, 0, stream>>>(
          x, ew_out, loss_count_out, max_abs_err_bits_out, work);
    }
    return cudaGetLastError();
  }

  const int blocks = static_cast<int>(std::min<int64_t>(num_groups, 32768));
  if (vec_ok) {
    audit_groups_ro_single_cta_vec_kernel<<<blocks, 256, 0, stream>>>(
        x, num_groups, group_elems >> 3, ew_out, loss_count_out,
        max_abs_err_bits_out, has_nonfinite_out, target_exp);
  } else {
    audit_groups_ro_single_cta_general_kernel<<<blocks, 256, 0, stream>>>(
        x, num_groups, group_elems, ew_out, loss_count_out,
        max_abs_err_bits_out, has_nonfinite_out, target_exp);
  }
  return cudaGetLastError();
}

cudaError_t convert_groups_bf16_to_fp16_inplace(
    __nv_bfloat16* x_buf,
    int64_t num_groups,
    int64_t group_elems,
    const int16_t* ew_in,
    cudaStream_t stream) {
  if (num_groups < 0 || group_elems < 0) return cudaErrorInvalidValue;
  if (num_groups == 0 || group_elems == 0) return cudaSuccess;

  const bool vec_ok = ((group_elems & 7) == 0) && is_aligned16(x_buf);
  if (num_groups <= 128) {
    const int64_t work = vec_ok ? (group_elems >> 3) : group_elems;
    const int max_bpg = std::max<int>(1, static_cast<int>(2048 / num_groups));
    const int bpg = static_cast<int>(
        std::max<int64_t>(1, std::min<int64_t>((work + 255) / 256, max_bpg)));
    const dim3 grid(static_cast<unsigned>(bpg), static_cast<unsigned>(num_groups));
    if (vec_ok) {
      convert_groups_inplace_multi_vec_kernel<<<grid, 256, 0, stream>>>(
          reinterpret_cast<uint4*>(x_buf), ew_in, work);
    } else {
      convert_groups_inplace_multi_general_kernel<<<grid, 256, 0, stream>>>(
          reinterpret_cast<uint16_t*>(x_buf), ew_in, work);
    }
    return cudaGetLastError();
  }

  const int blocks = static_cast<int>(std::min<int64_t>(num_groups, 32768));
  if (vec_ok) {
    convert_groups_inplace_1cta_vec_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<uint4*>(x_buf), ew_in, num_groups, group_elems >> 3);
  } else {
    convert_groups_inplace_1cta_general_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<uint16_t*>(x_buf), ew_in, num_groups, group_elems);
  }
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

}  // namespace v0_4
}  // namespace core
}  // namespace volta_bf16
