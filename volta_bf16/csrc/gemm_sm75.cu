// Fused BF16 x FP16 -> BF16 GEMM for NVIDIA Turing (sm_75), adapted from turing-bf16
// and upgraded to signed int16 integer exponents + ldexpf (zero clamping, full BF16 range).
// Guarded by __CUDA_ARCH__ >= 750 so CUDA 12 builds compile cleanly for sm_70 + sm_75 fatbins.
#include "volta_bf16_kernels.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace volta_bf16 {
namespace {

constexpr int BK = 32;

__device__ __forceinline__ int swz(int r, int c) {
  return r * 64 + ((c ^ ((r >> 1) & 3)) << 4);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
__device__ __forceinline__ void ldsm_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}

__device__ __forceinline__ void mma_1688(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t b) {
  asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(b));
}

__device__ __forceinline__ uint4 ldg_l2_128(const void* p) {
  uint4 v;
  asm("ld.global.nc.L2::128B.v4.u32 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(p));
  return v;
}

__device__ __forceinline__ uint32_t cvt2_ldexp(uint32_t v, int shift) {
  float f0 = __uint_as_float(v << 16);
  float f1 = __uint_as_float(v & 0xffff0000u);
  __half2 h = __floats2half2_rn(ldexpf(f0, shift), ldexpf(f1, shift));
  return *reinterpret_cast<uint32_t*>(&h);
}
#endif

template <int BM, int BN, int WM, int WN>
__global__ void __launch_bounds__(WM * WN * 32)
sm75_gemm_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __half* __restrict__ B,
    const int16_t* __restrict__ ea,
    const int16_t* __restrict__ eb,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ C,
    int M,
    int N,
    int K,
    int64_t lda,
    int64_t ldb,
    int64_t ldc,
    float beta) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  constexpr int NT = WM * WN * 32, TM = BM / WM, TN = BN / WN, MI = TM / 16, NI = TN / 8;
  constexpr int RP = NT / 4;
  constexpr int AL = BM / RP, BL = BN / RP;
  static_assert(MI % 2 == 0 && NI % 4 == 0 && AL * RP == BM && BL * RP == BN, "bad tile");
  __shared__ __align__(128) uint8_t smem[2][(BM + BN) * 64];

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp / WN, wn = warp % WN;

  constexpr int GM = 8;
  const int tiles_m = (M + BM - 1) / BM, tiles_n = (N + BN - 1) / BN;
  const int group = blockIdx.x / (GM * tiles_n), first = group * GM, gsize = min(tiles_m - first, GM);
  const int m0 = (first + static_cast<int>(blockIdx.x) % gsize) * BM;
  const int n0 = (static_cast<int>(blockIdx.x) % (GM * tiles_n)) / gsize * BN;

  const int lr = tid >> 2, lc = tid & 3;
  const __nv_bfloat16* ga = A + static_cast<int64_t>(m0 + lr) * lda + lc * 8;
  const __half* gb = B + static_cast<int64_t>(n0 + lr) * ldb + lc * 8;
  int a_shift[AL];
  uint32_t aok = 0, bok = 0;
#pragma unroll
  for (int i = 0; i < AL; ++i) {
    const bool ok = m0 + lr + i * RP < M;
    aok |= static_cast<uint32_t>(ok) << i;
    a_shift[i] = ok ? -static_cast<int>(ea[m0 + lr + i * RP]) : 0;
  }
#pragma unroll
  for (int i = 0; i < BL; ++i) {
    bok |= static_cast<uint32_t>(n0 + lr + i * RP < N) << i;
  }

  uint4 ra[AL], rb[BL];
  int kleft = K - lc * 8;
  auto load = [&]() {
    const bool kok = kleft > 0;
#pragma unroll
    for (int i = 0; i < AL; ++i)
      ra[i] = kok && ((aok >> i) & 1u) ? ldg_l2_128(ga + i * RP * lda) : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int i = 0; i < BL; ++i)
      rb[i] = kok && ((bok >> i) & 1u) ? ldg_l2_128(gb + i * RP * ldb) : make_uint4(0, 0, 0, 0);
    ga += BK;
    gb += BK;
    kleft -= BK;
  };
  auto store = [&](int stg) {
    uint8_t* sA = smem[stg];
    uint8_t* sB = smem[stg] + BM * 64;
#pragma unroll
    for (int i = 0; i < AL; ++i) {
      int sh = a_shift[i];
      uint4 h = make_uint4(cvt2_ldexp(ra[i].x, sh), cvt2_ldexp(ra[i].y, sh),
                           cvt2_ldexp(ra[i].z, sh), cvt2_ldexp(ra[i].w, sh));
      *reinterpret_cast<uint4*>(sA + swz(lr + i * RP, lc)) = h;
    }
#pragma unroll
    for (int i = 0; i < BL; ++i) {
      *reinterpret_cast<uint4*>(sB + swz(lr + i * RP, lc)) = rb[i];
    }
  };

  const uint32_t s0 = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const uint32_t fa_off = (wm * TM + lane) * 64, fb_off = BM * 64 + (wn * TN + lane) * 64;
  uint32_t fa[2][MI][2], fb[2][NI];
  auto ldfrag = [&](int buf, int stg, int kg) {
    const uint32_t base = s0 + stg * (BM + BN) * 64 + ((kg ^ ((lane >> 1) & 3)) << 4);
#pragma unroll
    for (int p = 0; p < MI / 2; ++p)
      ldsm_x4(fa[buf][2 * p][0], fa[buf][2 * p][1], fa[buf][2 * p + 1][0], fa[buf][2 * p + 1][1],
              base + fa_off + p * 32 * 64);
#pragma unroll
    for (int q = 0; q < NI / 4; ++q)
      ldsm_x4(fb[buf][4 * q], fb[buf][4 * q + 1], fb[buf][4 * q + 2], fb[buf][4 * q + 3],
              base + fb_off + q * 32 * 64);
  };

  float acc[MI][NI][4];
#pragma unroll
  for (int i = 0; i < MI; ++i)
#pragma unroll
    for (int j = 0; j < NI; ++j)
      acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;

  constexpr int KG = BK / 8;
  const int KT = (K + BK - 1) / BK;
  load();
  store(0);
  load();
  __syncthreads();
  ldfrag(0, 0, 0);
  for (int kt = 0; kt < KT; ++kt) {
    const int stg = kt & 1;
#pragma unroll
    for (int kg = 0; kg < KG; ++kg) {
      if (kg == KG - 1) __syncthreads();
      ldfrag((kg + 1) & 1, kg < KG - 1 ? stg : stg ^ 1, (kg + 1) % KG);
      if (kg == KG - 2) {
        store(stg ^ 1);
        load();
      }
#pragma unroll
      for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < NI; ++j)
          mma_1688(acc[i][j], fa[kg & 1][i][0], fa[kg & 1][i][1], fb[kg & 1][j]);
    }
  }

  constexpr int RS = TN * 2 + 16;
  constexpr int CPR = TN / 8;
  static_assert(WM * WN * 32 * RS <= sizeof(smem), "staging does not fit");
  __syncthreads();
  uint8_t* st = &smem[0][0] + warp * 32 * RS;
  const int g = lane >> 2, c2 = (lane & 3) * 2;
  int eb0[NI], eb1[NI];
  float2 cb[NI];
#pragma unroll
  for (int j = 0; j < NI; ++j) {
    const int n = n0 + wn * TN + j * 8 + c2;
    const bool ok = n < N;
    eb0[j] = ok ? static_cast<int>(eb[n]) : 0;
    eb1[j] = ok ? static_cast<int>(eb[n + 1]) : 0;
    if (ok && bias != nullptr && beta != 0.f) {
      float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + n));
      cb[j] = make_float2(beta * b2.x, beta * b2.y);
    } else {
      cb[j] = make_float2(0.f, 0.f);
    }
  }
#pragma unroll
  for (int p = 0; p < MI; p += 2) {
#pragma unroll
    for (int i = p; i < p + 2; ++i)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int rl = (i - p) * 16 + g + h * 8, r = m0 + wm * TM + i * 16 + g + h * 8;
        const int ea_r = (r < M) ? static_cast<int>(ea[r]) : 0;
#pragma unroll
        for (int j = 0; j < NI; ++j) {
          float v0 = ldexpf(acc[i][j][2 * h], ea_r + eb0[j]) + cb[j].x;
          float v1 = ldexpf(acc[i][j][2 * h + 1], ea_r + eb1[j]) + cb[j].y;
          *reinterpret_cast<__nv_bfloat162*>(st + rl * RS + (j * 8 + c2) * 2) =
              __floats2bfloat162_rn(v0, v1);
        }
      }
    __syncwarp();
#pragma unroll
    for (int e = lane; e < 32 * CPR; e += 32) {
      const int rl = e / CPR, cc = e % CPR;
      const int r = m0 + wm * TM + p * 16 + rl, n = n0 + wn * TN + cc * 8;
      if (r < M && n < N) {
        *reinterpret_cast<uint4*>(C + static_cast<int64_t>(r) * ldc + n) =
            *reinterpret_cast<const uint4*>(st + rl * RS + cc * 16);
      }
    }
    __syncwarp();
  }
#endif
}

inline bool aligned16(const at::Tensor& t) {
  return (reinterpret_cast<uintptr_t>(t.data_ptr()) & 15u) == 0u;
}

template <int BM, int BN, int WM, int WN>
void launch_sm75(
    const at::Tensor& a,
    const at::Tensor& ea,
    const at::Tensor& w16,
    const at::Tensor& eb,
    const std::optional<at::Tensor>& bias,
    at::Tensor& out,
    float beta) {
  const int M = static_cast<int>(a.size(0));
  const int N = static_cast<int>(w16.size(0));
  const int K = static_cast<int>(a.size(1));
  const __nv_bfloat16* b_ptr =
      (bias.has_value() && bias->defined() && beta != 0.f)
          ? reinterpret_cast<const __nv_bfloat16*>(bias->data_ptr())
          : nullptr;
  const unsigned grid = static_cast<unsigned>(((M + BM - 1) / BM) * ((N + BN - 1) / BN));
  sm75_gemm_kernel<BM, BN, WM, WN><<<grid, WM * WN * 32, 0, c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(a.data_ptr()),
      reinterpret_cast<const __half*>(w16.data_ptr()),
      ea.data_ptr<int16_t>(),
      eb.data_ptr<int16_t>(),
      b_ptr,
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      M, N, K, a.stride(0), w16.stride(0), out.stride(0), beta);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

bool sm75_fused_gemm_available(
    const at::Tensor& a,
    const at::Tensor& w16_nk,
    const at::Tensor& out,
    const std::optional<at::Tensor>& bias,
    float alpha,
    float beta) {
  if (alpha != 1.0f) return false;
  auto* prop = at::cuda::getCurrentDeviceProperties();
  if (prop->major * 10 + prop->minor != 75) return false;
  const int64_t M = a.size(0), K = a.size(1), N = w16_nk.size(0);
  if (M < 256 || (N % 8 != 0) || (K % 8 != 0)) return false;
  if (a.stride(1) != 1 || w16_nk.stride(1) != 1 || out.stride(1) != 1) return false;
  if ((a.stride(0) % 8 != 0) || (w16_nk.stride(0) % 8 != 0) || (out.stride(0) % 8 != 0)) return false;
  if (!aligned16(a) || !aligned16(w16_nk) || !aligned16(out)) return false;
  if (bias.has_value() && bias->defined() && beta != 0.0f) {
    if (bias->dim() != 1 || bias->size(0) != N || !bias->is_contiguous() || !aligned16(*bias)) {
      return false;
    }
  }
  return true;
}

void sm75_fused_gemm_cuda(
    const at::Tensor& a,
    const at::Tensor& ea,
    const at::Tensor& w16_nk,
    const at::Tensor& eb,
    const std::optional<at::Tensor>& bias,
    at::Tensor& out,
    float beta) {
  c10::cuda::CUDAGuard device_guard(a.device());
  const int64_t M = a.size(0), N = w16_nk.size(0);
  const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  const int64_t tiles_big = ((M + 127) / 128) * ((N + 255) / 256);
  if (tiles_big >= sms && (tiles_big >= 2 * sms || tiles_big % sms == 0)) {
    launch_sm75<128, 256, 2, 4>(a, ea, w16_nk, eb, bias, out, beta);
  } else {
    launch_sm75<128, 128, 2, 2>(a, ea, w16_nk, eb, bias, out, beta);
  }
}

}  // namespace volta_bf16
