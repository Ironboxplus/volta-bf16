// PyTorch / ATen CUDA dispatch & custom-op bridge for volta-bf16.
// All CUDA kernels live in volta_bf16/core/ (zero duplication).
//
// Provides:
//   - TORCH_LIBRARY(volta_bf16, ...) custom ops + Meta fake impls (torch.compile safe)
//   - TORCH_LIBRARY_IMPL(aten, CUDA, ...) overriding mm, mm.out, addmm, addmm.out,
//     bmm, bmm.out, baddbmm, baddbmm.out with direct at::cuda::<op> passthrough
//   - Static admission weight cache (weak StorageImpl + version_counter invalidation)
//   - Contraction-axis exponent folding & N/K-chunked FP32 workspace capping
//   - Pybind11 runtime control, stats, and SWAR PRMT verification binding

#include "format.cuh"
#include "kernels.cuh"
#include "train_kernels.cuh"
#include "sm75_gemm.h"

#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/addmm_cuda_dispatch.h>
#include <ATen/ops/baddbmm_cuda_dispatch.h>
#include <ATen/ops/bmm_cuda_dispatch.h>
#include <ATen/ops/mm_cuda_dispatch.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <torch/library.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <deque>
#include <limits>
#include <mutex>

static_assert(VOLTA_BF16_CORE_ABI == 4, "volta_bf16_ops.cpp requires VOLTA_BF16_CORE_ABI == 4");
static_assert(volta_bf16::core::kCoreAbiVersion == VOLTA_BF16_CORE_ABI,
              "volta_bf16::core::kCoreAbiVersion mismatch");
#include <optional>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace volta_bf16 {
namespace {

constexpr int64_t kTargetExp = core::kDefaultTargetExp;

inline void check_cuda(cudaError_t err, const char* op_name) {
  TORCH_CHECK(err == cudaSuccess, "volta_bf16::", op_name, " CUDA error: ", cudaGetErrorString(err));
}

inline void check_cublas(cublasStatus_t st, const char* op_name) {
  TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS,
              "volta_bf16::", op_name, " cuBLAS failed with status ", static_cast<int>(st));
}

inline void check_target_exp(int64_t target_exp, const char* op_name) {
  TORCH_CHECK(target_exp >= -1000 && target_exp <= 1000,
              "volta_bf16::", op_name, ": target_exp must satisfy |target_exp| <= 1000, got ", target_exp);
}

inline void check_eb_scalar(int64_t eb_scalar, const char* op_name) {
  TORCH_CHECK(eb_scalar >= -32768 && eb_scalar <= 32768,
              "volta_bf16::", op_name, ": eb_scalar must be in [-32768, 32768], got ", eb_scalar);
}

// ============================================================================
// Thin ATen wrappers delegating 100% to volta_bf16::core::*
// ============================================================================

std::tuple<at::Tensor, at::Tensor> quantize_rows_cuda(const at::Tensor& x, int64_t target_exp) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 2,
              "quantize_rows_cuda expects 2D CUDA bfloat16 tensor");
  check_target_exp(target_exp, "quantize_rows");
  c10::cuda::CUDAGuard device_guard(x.device());
  const int64_t R = x.size(0);
  const int64_t K = x.size(1);
  auto y = at::empty({R, K}, x.options().dtype(at::kHalf));
  auto e_inv = at::empty({R}, x.options().dtype(at::kShort));
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  check_cuda(
      core::quantize_rows(
          reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
          reinterpret_cast<__half*>(y.data_ptr()),
          e_inv.data_ptr<int16_t>(),
          R, K, x.stride(0), x.stride(1), K, static_cast<int>(target_exp), stream),
      "quantize_rows");
  return {y, e_inv};
}

std::tuple<at::Tensor, at::Tensor> quantize_rows_3d_cuda(const at::Tensor& x, int64_t target_exp) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 3,
              "quantize_rows_3d_cuda expects 3D CUDA bfloat16 tensor");
  check_target_exp(target_exp, "quantize_rows_3d");
  c10::cuda::CUDAGuard device_guard(x.device());
  const int64_t B = x.size(0);
  const int64_t R = x.size(1);
  const int64_t K = x.size(2);
  auto y = at::empty({B, R, K}, x.options().dtype(at::kHalf));
  auto e_inv = at::empty({B, R}, x.options().dtype(at::kShort));
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  check_cuda(
      core::quantize_rows_3d(
          reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
          reinterpret_cast<__half*>(y.data_ptr()),
          e_inv.data_ptr<int16_t>(),
          B, R, K, x.stride(0), x.stride(1), x.stride(2), static_cast<int>(target_exp), stream),
      "quantize_rows_3d");
  return {y, e_inv};
}

std::tuple<at::Tensor, at::Tensor> quantize_rows_folded_cuda(
    const at::Tensor& x, const at::Tensor& col_exp, int64_t target_exp) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 2,
              "quantize_rows_folded_cuda expects 2D CUDA bfloat16 tensor");
  TORCH_CHECK(col_exp.is_cuda() && col_exp.scalar_type() == at::kShort &&
                  col_exp.dim() == 1 && col_exp.size(0) == x.size(1),
              "quantize_rows_folded_cuda: col_exp must be 1D int16 matching K");
  check_target_exp(target_exp, "quantize_rows_folded");
  c10::cuda::CUDAGuard device_guard(x.device());
  auto ce = col_exp.contiguous();
  const int64_t R = x.size(0);
  const int64_t K = x.size(1);
  auto y = at::empty({R, K}, x.options().dtype(at::kHalf));
  auto e_inv = at::empty({R}, x.options().dtype(at::kShort));
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  check_cuda(
      core::quantize_rows_folded(
          reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
          ce.data_ptr<int16_t>(),
          reinterpret_cast<__half*>(y.data_ptr()),
          e_inv.data_ptr<int16_t>(),
          R, K, x.stride(0), x.stride(1), K, static_cast<int>(target_exp), stream),
      "quantize_rows_folded");
  return {y, e_inv};
}

std::tuple<at::Tensor, at::Tensor> quantize_cols_cuda(
    const at::Tensor& x, int64_t target_exp, const std::optional<at::Tensor>& row_exp) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 2,
              "quantize_cols_cuda expects 2D CUDA bfloat16 tensor");
  check_target_exp(target_exp, "quantize_cols");
  c10::cuda::CUDAGuard device_guard(x.device());
  const int64_t R = x.size(0);
  const int64_t K = x.size(1);
  auto y = at::empty({R, K}, x.options().dtype(at::kHalf));
  auto e_inv = at::empty({K}, x.options().dtype(at::kShort));
  if (K == 0) return {y, e_inv};
  auto col_max_ws = at::empty({K}, x.options().dtype(at::kInt));
  at::Tensor re_contig;
  const int16_t* re_ptr = nullptr;
  if (row_exp.has_value() && row_exp->defined()) {
    TORCH_CHECK(row_exp->is_cuda() && row_exp->scalar_type() == at::kShort &&
                    row_exp->dim() == 1 && row_exp->size(0) == R,
                "quantize_cols_cuda: row_exp must be 1D int16 matching R");
    re_contig = row_exp->contiguous();
    re_ptr = re_contig.data_ptr<int16_t>();
  }
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  check_cuda(
      core::quantize_cols(
          reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
          re_ptr,
          reinterpret_cast<__half*>(y.data_ptr()),
          e_inv.data_ptr<int16_t>(),
          col_max_ws.data_ptr<int32_t>(),
          R, K, x.stride(0), x.stride(1), static_cast<int>(target_exp), stream),
      "quantize_cols");
  return {y, e_inv};
}

at::Tensor row_exp_only_cuda(const at::Tensor& x, int64_t target_exp) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 2 &&
                  x.stride(1) == 1 && (x.size(1) % 8 == 0) && (x.stride(0) % 8 == 0) &&
                  core::is_aligned16(x.data_ptr()),
              "row_exp_only_cuda requires 16-byte aligned 2D BF16 tensor with K%8==0");
  check_target_exp(target_exp, "row_exp_only");
  c10::cuda::CUDAGuard device_guard(x.device());
  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  auto e_inv = at::empty({M}, x.options().dtype(at::kShort));
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  check_cuda(
      core::row_exp_only(
          reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
          e_inv.data_ptr<int16_t>(),
          M, K, x.stride(0), static_cast<int>(target_exp), stream),
      "row_exp_only");
  return e_inv;
}

void accumulate_ldexp_2d_cuda(
    const at::Tensor& c_fp32,
    const at::Tensor& ea,
    at::Tensor& acc_fp32) {
  c10::cuda::CUDAGuard device_guard(c_fp32.device());
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  check_cuda(
      core::accumulate_ldexp_2d(
          c_fp32.data_ptr<float>(),
          ea.data_ptr<int16_t>(),
          acc_fp32.data_ptr<float>(),
          c_fp32.size(0), c_fp32.size(1), stream),
      "accumulate_ldexp_2d");
}

void epilogue_ldexp_2d_cuda(
    const at::Tensor& c_fp32,
    const at::Tensor& ea,
    const std::optional<at::Tensor>& eb,
    const std::optional<at::Tensor>& bias,
    at::Tensor& out,
    int64_t n_offset,
    float alpha,
    float beta,
    int64_t eb_scalar = 0) {
  TORCH_CHECK(c_fp32.is_cuda() && c_fp32.scalar_type() == at::kFloat && c_fp32.dim() == 2 &&
                  c_fp32.is_contiguous(),
              "epilogue_ldexp_2d_cuda expects contiguous 2D CUDA float32 c_fp32");
  c10::cuda::CUDAGuard device_guard(c_fp32.device());
  const int64_t M = c_fp32.size(0);
  const int64_t Nc = c_fp32.size(1);
  TORCH_CHECK(ea.is_cuda() && ea.device() == c_fp32.device() && ea.scalar_type() == at::kShort &&
                  ea.dim() == 1 && ea.size(0) == M,
              "epilogue_ldexp_2d_cuda: ea must be 1D int16 CUDA tensor on same device with length M");
  TORCH_CHECK(out.is_cuda() && out.device() == c_fp32.device() && out.scalar_type() == at::kBFloat16 &&
                  out.dim() == 2 && out.size(0) == M && n_offset >= 0 && out.size(1) >= n_offset + Nc,
              "epilogue_ldexp_2d_cuda: out must be 2D bfloat16 CUDA tensor on same device covering [0:M, n_offset:n_offset+Nc]");
  const bool has_eb = eb.has_value() && eb->defined();
  TORCH_CHECK(!(has_eb && eb_scalar != 0),
              "epilogue_ldexp: eb and non-zero eb_scalar are mutually exclusive");
  check_eb_scalar(eb_scalar, "epilogue_ldexp");
  bool eb_is_scalar = false;
  if (has_eb) {
    TORCH_CHECK(eb->is_cuda() && eb->device() == c_fp32.device() && eb->scalar_type() == at::kShort &&
                    eb->dim() == 1 && (eb->size(0) == 1 || eb->size(0) >= Nc),
                "epilogue_ldexp_2d_cuda: eb must be 1D int16 CUDA tensor on same device with length 1 or >= Nc");
    if (eb->size(0) == 1) {
      eb_is_scalar = true;
    } else if (eb->size(0) > Nc) {
      TORCH_CHECK(eb->size(0) >= n_offset + Nc,
                  "epilogue_ldexp_2d_cuda: eb length must cover n_offset + Nc");
    }
  }
  if (bias.has_value() && bias->defined()) {
    TORCH_CHECK(bias->is_cuda() && bias->device() == c_fp32.device() &&
                    bias->scalar_type() == at::kBFloat16 && bias->dim() <= 2,
                "epilogue_ldexp_2d_cuda: bias must be <=2D bfloat16 CUDA tensor on same device");
  }
  if (M == 0 || Nc == 0) return;

  auto ea_contig = ea.contiguous();
  at::Tensor eb_contig;
  const int16_t* eb_ptr = nullptr;
  if (has_eb) {
    eb_contig = eb->contiguous();
    const int64_t eb_off = (!eb_is_scalar && eb_contig.size(0) > Nc) ? n_offset : 0;
    eb_ptr = eb_contig.data_ptr<int16_t>() + eb_off;
  }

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
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  check_cuda(
      core::epilogue_ldexp_2d(
          c_fp32.data_ptr<float>(),
          ea_contig.data_ptr<int16_t>(),
          eb_ptr,
          bias_ptr,
          bias_sm,
          bias_sn,
          out_ptr,
          M, Nc, out.stride(0), out.stride(1),
          alpha, beta, stream, static_cast<int>(eb_scalar), eb_is_scalar),
      "epilogue_ldexp_2d");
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
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  check_cuda(
      core::epilogue_ldexp_3d(
          c_fp32.data_ptr<float>(),
          ea_ptr, ea_batch_stride,
          eb_ptr, eb_batch_stride,
          bias_ptr, bias_sb, bias_sm, bias_sn,
          out_ptr,
          Bc, M, Nc, out.stride(0), out.stride(1), out.stride(2), alpha, beta, stream),
      "epilogue_ldexp_3d");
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

  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  check_cuda(
      core::bf16_skinny_gemm(
          reinterpret_cast<const __nv_bfloat16*>(a.data_ptr()), a.stride(0),
          reinterpret_cast<const __nv_bfloat16*>(w_nk.data_ptr()), w_nk.stride(0),
          bias_ptr, bias_sm, bias_sn,
          reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), out.stride(0), out.stride(1),
          M, N, K, alpha, beta, stream),
      "bf16_skinny_gemm");
}

at::Tensor head_amax_cuda(const at::Tensor& x) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 4 &&
                  (x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kHalf),
              "head_amax_cuda expects 4D CUDA bf16 or fp16 tensor");
  c10::cuda::CUDAGuard device_guard(x.device());
  const int64_t B = x.size(0), H = x.size(1), S = x.size(2), D = x.size(3);
  auto out = at::empty({B, H}, x.options().dtype(at::kFloat));
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  cudaError_t err;
  if (x.scalar_type() == at::kBFloat16) {
    err = core::head_amax(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        out.data_ptr<float>(),
        B, H, S, D, x.stride(0), x.stride(1), x.stride(2), x.stride(3), stream);
  } else {
    err = core::head_amax(
        reinterpret_cast<const __half*>(x.data_ptr()),
        out.data_ptr<float>(),
        B, H, S, D, x.stride(0), x.stride(1), x.stride(2), x.stride(3), stream);
  }
  check_cuda(err, "head_amax");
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
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  cudaError_t err;
  if (x.scalar_type() == at::kBFloat16 && out_dtype == at::kHalf) {
    err = core::head_scale_cast(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), e.data_ptr<int32_t>(),
        reinterpret_cast<__half*>(out.data_ptr()),
        B, H, S, D, x.stride(0), x.stride(1), x.stride(2), x.stride(3), stream);
  } else if (x.scalar_type() == at::kHalf && out_dtype == at::kBFloat16) {
    err = core::head_scale_cast(
        reinterpret_cast<const __half*>(x.data_ptr()), e.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        B, H, S, D, x.stride(0), x.stride(1), x.stride(2), x.stride(3), stream);
  } else if (x.scalar_type() == at::kHalf && out_dtype == at::kHalf) {
    err = core::head_scale_cast(
        reinterpret_cast<const __half*>(x.data_ptr()), e.data_ptr<int32_t>(),
        reinterpret_cast<__half*>(out.data_ptr()),
        B, H, S, D, x.stride(0), x.stride(1), x.stride(2), x.stride(3), stream);
  } else {
    err = core::head_scale_cast(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), e.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        B, H, S, D, x.stride(0), x.stride(1), x.stride(2), x.stride(3), stream);
  }
  check_cuda(err, "head_scale_cast");
  return out;
}

void sdpa_check_sticky_cuda(
    const at::Tensor& amax_q,
    const at::Tensor& amax_k,
    const at::Tensor& eq,
    const at::Tensor& ek,
    at::Tensor& sticky_flag,
    int64_t limit) {
  TORCH_CHECK(amax_q.is_cuda() && amax_q.scalar_type() == at::kFloat,
              "sdpa_check_sticky expects CUDA float32 amax_q");
  TORCH_CHECK(amax_k.is_cuda() && amax_k.device() == amax_q.device() &&
                  amax_k.scalar_type() == at::kFloat,
              "sdpa_check_sticky expects CUDA float32 amax_k on the same device as amax_q");
  TORCH_CHECK(eq.is_cuda() && eq.device() == amax_q.device() &&
                  at::isIntegralType(eq.scalar_type(), /*includeBool=*/false),
              "sdpa_check_sticky expects integral CUDA eq on the same device as amax_q");
  TORCH_CHECK(ek.is_cuda() && ek.device() == amax_q.device() &&
                  at::isIntegralType(ek.scalar_type(), /*includeBool=*/false),
              "sdpa_check_sticky expects integral CUDA ek on the same device as amax_q");
  TORCH_CHECK(amax_k.sizes() == amax_q.sizes() &&
                  eq.sizes() == amax_q.sizes() &&
                  ek.sizes() == amax_q.sizes(),
              "sdpa_check_sticky: amax_q, amax_k, eq, and ek must have identical shapes, got ",
              amax_q.sizes(), ", ", amax_k.sizes(), ", ", eq.sizes(), ", ", ek.sizes());
  TORCH_CHECK(sticky_flag.is_cuda() && sticky_flag.device() == amax_q.device() &&
                  sticky_flag.scalar_type() == at::kInt &&
                  sticky_flag.numel() == 1 && sticky_flag.is_contiguous(),
              "sdpa_check_sticky expects contiguous 1-element CUDA int32 sticky_flag on the same device as amax_q");
  TORCH_CHECK(limit >= static_cast<int64_t>(std::numeric_limits<int32_t>::min()) &&
                  limit <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
              "sdpa_check_sticky: limit out of int32 range, got ", limit);
  c10::cuda::CUDAGuard device_guard(amax_q.device());
  auto aq = amax_q.contiguous();
  auto ak = amax_k.contiguous();
  auto q_e = eq.to(at::kInt).contiguous();
  auto k_e = ek.to(at::kInt).contiguous();
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  check_cuda(
      core::sdpa_check_sticky(
          aq.data_ptr<float>(), ak.data_ptr<float>(),
          q_e.data_ptr<int32_t>(), k_e.data_ptr<int32_t>(),
          sticky_flag.data_ptr<int32_t>(), aq.numel(), static_cast<int32_t>(limit), stream),
      "sdpa_check_sticky");
  if (auto* impl = sticky_flag.unsafeGetTensorImpl()) {
    impl->bump_version();
  }
}

// ============================================================================
// Runtime configuration & lock-free statistics
// ============================================================================

std::atomic<bool> g_enabled{false};
std::atomic<bool> g_force_all_gpus{false};
// cache_mb: -1 = auto, 0 = disabled, >0 = explicit MiB budget
std::atomic<int64_t> g_cache_mb{-1};
std::atomic<int64_t> g_chunk_mb{128};
std::atomic<int64_t> g_min_m{2};
std::atomic<int64_t> g_skinny_max_m{8};
std::atomic<int64_t> g_narrow_dim{64};
// gemm_mode: 0 = auto, 1 = cublas, 2 = sm75_fused
std::atomic<int64_t> g_gemm_mode{0};

struct Stats {
  std::atomic<int64_t> gemm_tc_calls{0};
  std::atomic<int64_t> gemm_sm75_fused_calls{0};
  std::atomic<int64_t> gemm_skinny_fma_calls{0};
  std::atomic<int64_t> gemm_fp32_narrow_calls{0};
  std::atomic<int64_t> gemm_native_passthrough_calls{0};
  std::atomic<int64_t> bmm_tc_calls{0};
  std::atomic<int64_t> cache_hits{0};
  std::atomic<int64_t> cache_misses{0};
  std::atomic<int64_t> cache_invalidations{0};
  std::atomic<int64_t> cache_folded_hits{0};
  std::atomic<int64_t> ephemeral_hits{0};
  std::atomic<int64_t> n_chunked_calls{0};

  void reset() {
    gemm_tc_calls = 0;
    gemm_sm75_fused_calls = 0;
    gemm_skinny_fma_calls = 0;
    gemm_fp32_narrow_calls = 0;
    gemm_native_passthrough_calls = 0;
    bmm_tc_calls = 0;
    cache_hits = 0;
    cache_misses = 0;
    cache_invalidations = 0;
    cache_folded_hits = 0;
    ephemeral_hits = 0;
    n_chunked_calls = 0;
  }
};

Stats g_stats;

inline bool is_stream_capturing() {
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  cudaError_t err = cudaStreamIsCapturing(c10::cuda::getCurrentCUDAStream().stream(), &status);
  return err == cudaSuccess && status != cudaStreamCaptureStatusNone;
}

inline bool device_eligible() {
  if (g_force_all_gpus.load(std::memory_order_relaxed)) return true;
  auto* prop = at::cuda::getCurrentDeviceProperties();
  return prop->major == 7;
}

inline bool get_tensor_version(const at::Tensor& t, uint32_t& ver_out) {
  auto* impl = t.unsafeGetTensorImpl();
  if (!impl) return false;
  const auto& vc = impl->version_counter();
  if (!vc.enabled()) return false;
  ver_out = vc.current_version();
  return true;
}

inline c10::weak_intrusive_ptr<c10::StorageImpl> make_weak_storage(const at::Tensor& t) {
  auto* s = t.storage().unsafeGetStorageImpl();
  auto strong = c10::intrusive_ptr<c10::StorageImpl>::reclaim_copy(s);
  return c10::weak_intrusive_ptr<c10::StorageImpl>(strong);
}

// ============================================================================
// Static Admission Weight Cache + Ephemeral Row Cache
// ============================================================================

struct CacheKey {
  int8_t device;
  uintptr_t storage_impl_ptr;
  int64_t storage_offset;
  int64_t rows;
  int64_t cols;
  int64_t row_stride;

  bool operator==(const CacheKey& o) const {
    return device == o.device && storage_impl_ptr == o.storage_impl_ptr &&
           storage_offset == o.storage_offset && rows == o.rows &&
           cols == o.cols && row_stride == o.row_stride;
  }
};

struct CacheKeyHash {
  size_t operator()(const CacheKey& k) const noexcept {
    size_t h = std::hash<uintptr_t>{}(k.storage_impl_ptr);
    h ^= std::hash<int64_t>{}(k.storage_offset) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= std::hash<int64_t>{}(k.rows) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= std::hash<int64_t>{}(k.cols) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= std::hash<int64_t>{}(k.row_stride) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= static_cast<size_t>(k.device) << 1;
    return h;
  }
};

struct WeightCacheEntry {
  c10::weak_intrusive_ptr<c10::StorageImpl> storage_weak;
  uint32_t version{0};
  at::Tensor w16;  // (rows, cols) fp16 contiguous
  at::Tensor ew;   // (rows,) int16 contiguous
  size_t bytes{0};
};

struct EphemeralEntry {
  CacheKey key;
  c10::weak_intrusive_ptr<c10::StorageImpl> storage_weak;
  uint32_t version{0};
  at::Tensor q16;
  at::Tensor e_inv;
  size_t bytes{0};
};

class WeightAndRowCache {
 public:
  static bool canonical_2d(const at::Tensor& t, CacheKey& key, at::Tensor& phys_view, bool& is_transposed) {
    if (t.dim() != 2 || !t.is_cuda() || t.scalar_type() != at::kBFloat16 || !t.has_storage()) {
      return false;
    }
    const int64_t r = t.size(0), c = t.size(1);
    const int64_t s0 = t.stride(0), s1 = t.stride(1);
    if (s1 == 1 && s0 >= c) {
      is_transposed = false;
      phys_view = t;
      key = {static_cast<int8_t>(t.get_device()),
             reinterpret_cast<uintptr_t>(t.storage().unsafeGetStorageImpl()),
             t.storage_offset(), r, c, s0};
      return true;
    }
    if (s0 == 1 && s1 >= r) {
      is_transposed = true;
      phys_view = t.t();
      key = {static_cast<int8_t>(t.get_device()),
             reinterpret_cast<uintptr_t>(t.storage().unsafeGetStorageImpl()),
             t.storage_offset(), c, r, s1};
      return true;
    }
    return false;
  }

  int lookup_weight(const CacheKey& key, uint32_t cur_ver, at::Tensor& w16_out, at::Tensor& ew_out) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = weight_map_.find(key);
    if (it == weight_map_.end()) {
      return 0;
    }
    if (it->second.storage_weak.expired()) {
      used_bytes_[key.device] -= std::min(used_bytes_[key.device], it->second.bytes);
      weight_map_.erase(it);
      return 0;
    }
    if (it->second.version != cur_ver) {
      g_stats.cache_invalidations.fetch_add(1, std::memory_order_relaxed);
      return -1;
    }
    w16_out = it->second.w16;
    ew_out = it->second.ew;
    return 1;
  }

  void maybe_store_weight(
      const CacheKey& key,
      const at::Tensor& phys_view,
      uint32_t cur_ver,
      const at::Tensor& w16,
      const at::Tensor& ew,
      bool was_invalidated,
      bool capturing) {
    if (capturing) return;
    const int64_t cfg_mb = g_cache_mb.load(std::memory_order_relaxed);
    if (cfg_mb == 0) return;

    const size_t entry_bytes = w16.nbytes() + ew.nbytes();
    std::lock_guard<std::mutex> lock(mu_);

    if (was_invalidated) {
      auto it = weight_map_.find(key);
      if (it != weight_map_.end()) {
        size_t old_b = it->second.bytes;
        it->second.storage_weak = make_weak_storage(phys_view);
        it->second.version = cur_ver;
        it->second.w16 = w16;
        it->second.ew = ew;
        it->second.bytes = entry_bytes;
        if (entry_bytes >= old_b) {
          used_bytes_[key.device] += (entry_bytes - old_b);
        } else {
          used_bytes_[key.device] -= std::min(used_bytes_[key.device], old_b - entry_bytes);
        }
        return;
      }
    }

    prune_expired_locked(key.device);

    size_t budget = get_budget_bytes_locked(key.device, cfg_mb);
    if (used_bytes_[key.device] + entry_bytes > budget) {
      return;
    }

    weight_map_.insert_or_assign(
        key, WeightCacheEntry{make_weak_storage(phys_view), cur_ver, w16, ew, entry_bytes});
    used_bytes_[key.device] += entry_bytes;
  }

  bool lookup_ephemeral(const CacheKey& key, uint32_t cur_ver, at::Tensor& q16_out, at::Tensor& e_out) {
    std::lock_guard<std::mutex> lock(mu_);
    for (auto it = ephemeral_.begin(); it != ephemeral_.end();) {
      if (it->storage_weak.expired()) {
        ephemeral_bytes_ -= std::min(ephemeral_bytes_, it->bytes);
        it = ephemeral_.erase(it);
        continue;
      }
      if (it->key == key && it->version == cur_ver) {
        q16_out = it->q16;
        e_out = it->e_inv;
        g_stats.ephemeral_hits.fetch_add(1, std::memory_order_relaxed);
        return true;
      }
      ++it;
    }
    return false;
  }

  void store_ephemeral(
      const CacheKey& key,
      const at::Tensor& phys_view,
      uint32_t cur_ver,
      const at::Tensor& q16,
      const at::Tensor& e_inv,
      bool capturing) {
    if (capturing) return;
    constexpr size_t kMaxEphemeralBytes = 64ULL * 1024ULL * 1024ULL;
    constexpr size_t kMaxEphemeralItems = 8;
    const size_t b = q16.nbytes() + e_inv.nbytes();
    if (b > kMaxEphemeralBytes) return;

    std::lock_guard<std::mutex> lock(mu_);
    for (auto it = ephemeral_.begin(); it != ephemeral_.end();) {
      if (it->storage_weak.expired() || it->key == key) {
        ephemeral_bytes_ -= std::min(ephemeral_bytes_, it->bytes);
        it = ephemeral_.erase(it);
      } else {
        ++it;
      }
    }
    while ((ephemeral_.size() >= kMaxEphemeralItems || ephemeral_bytes_ + b > kMaxEphemeralBytes) &&
           !ephemeral_.empty()) {
      ephemeral_bytes_ -= std::min(ephemeral_bytes_, ephemeral_.front().bytes);
      ephemeral_.pop_front();
    }
    ephemeral_.push_back({key, make_weak_storage(phys_view), cur_ver, q16, e_inv, b});
    ephemeral_bytes_ += b;
  }

  bool will_fit(int8_t device, size_t entry_bytes) {
    const int64_t cfg_mb = g_cache_mb.load(std::memory_order_relaxed);
    if (cfg_mb == 0) return false;
    std::lock_guard<std::mutex> lock(mu_);
    prune_expired_locked(device);
    size_t budget = get_budget_bytes_locked(device, cfg_mb);
    return used_bytes_[device] + entry_bytes <= budget;
  }

  void clear() {
    std::lock_guard<std::mutex> lock(mu_);
    weight_map_.clear();
    used_bytes_.clear();
    auto_budget_bytes_.clear();
    ephemeral_.clear();
    ephemeral_bytes_ = 0;
  }

  void reset_budgets() {
    std::lock_guard<std::mutex> lock(mu_);
    auto_budget_bytes_.clear();
  }

  std::tuple<int64_t, int64_t, int64_t, int64_t> info(int8_t device) {
    std::lock_guard<std::mutex> lock(mu_);
    prune_expired_locked(device);
    int64_t entries = 0;
    for (const auto& kv : weight_map_) {
      if (kv.first.device == device) ++entries;
    }
    int64_t used = static_cast<int64_t>(used_bytes_[device]);
    int64_t cfg_mb = g_cache_mb.load(std::memory_order_relaxed);
    int64_t budget = (cfg_mb == 0) ? 0 : static_cast<int64_t>(get_budget_bytes_locked(device, cfg_mb));
    return {entries, used, budget, static_cast<int64_t>(ephemeral_bytes_)};
  }

 private:
  void prune_expired_locked(int8_t device) {
    for (auto it = weight_map_.begin(); it != weight_map_.end();) {
      if (it->second.storage_weak.expired()) {
        int8_t d = it->first.device;
        used_bytes_[d] -= std::min(used_bytes_[d], it->second.bytes);
        it = weight_map_.erase(it);
      } else {
        ++it;
      }
    }
    (void)device;
  }

  size_t get_budget_bytes_locked(int8_t device, int64_t cfg_mb) {
    if (cfg_mb > 0) {
      return static_cast<size_t>(cfg_mb) * 1024ULL * 1024ULL;
    }
    auto it = auto_budget_bytes_.find(device);
    if (it != auto_budget_bytes_.end()) return it->second;

    c10::cuda::CUDAGuard g(device);
    size_t free_b = 0, total_b = 0;
    size_t budget = 512ULL * 1024ULL * 1024ULL;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
      const size_t reserve = 2ULL * 1024ULL * 1024ULL * 1024ULL;
      size_t safe_free = (free_b > reserve) ? (free_b - reserve) : (free_b / 4);
      budget = std::min(total_b / 4, safe_free);
    }
    auto_budget_bytes_[device] = budget;
    return budget;
  }

  std::mutex mu_;
  std::unordered_map<CacheKey, WeightCacheEntry, CacheKeyHash> weight_map_;
  std::unordered_map<int8_t, size_t> used_bytes_;
  std::unordered_map<int8_t, size_t> auto_budget_bytes_;
  std::deque<EphemeralEntry> ephemeral_;
  size_t ephemeral_bytes_{0};
};

WeightAndRowCache g_cache;

// ============================================================================
// Direct cuBLAS FP16 x FP16 -> FP32 GEMM helpers (with N-chunking & M-chunking)
// ============================================================================

void run_chunked_2d_gemm_and_epilogue(
    const at::Tensor& a16,
    bool a_is_row_major,
    const at::Tensor& ea,
    const at::Tensor& b16,
    bool b_is_row_major,
    const std::optional<at::Tensor>& eb,
    const std::optional<at::Tensor>& bias,
    at::Tensor& out,
    int64_t M,
    int64_t N,
    int64_t K,
    float alpha,
    float beta) {
  cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
  const int64_t chunk_bytes = std::max<int64_t>(16, g_chunk_mb.load(std::memory_order_relaxed)) * 1024LL * 1024LL;
  const int64_t total_fp32_bytes = M * N * static_cast<int64_t>(sizeof(float));

  int64_t n_chunk = N;
  int64_t m_chunk = M;
  if (total_fp32_bytes > chunk_bytes) {
    g_stats.n_chunked_calls.fetch_add(1, std::memory_order_relaxed);
    int64_t max_elems = chunk_bytes / static_cast<int64_t>(sizeof(float));
    int64_t nc = max_elems / std::max<int64_t>(1, M);
    if (nc >= 128) {
      n_chunk = std::min<int64_t>(N, (nc / 128) * 128);
    } else {
      n_chunk = std::min<int64_t>(N, 128);
      int64_t mc = max_elems / std::max<int64_t>(1, n_chunk);
      m_chunk = std::max<int64_t>(1, std::min<int64_t>(M, (mc / 64) * 64));
      if (m_chunk == 0) m_chunk = std::min<int64_t>(M, std::max<int64_t>(1, mc));
    }
  }

  auto scratch = at::empty({m_chunk, n_chunk}, out.options().dtype(at::kFloat));
  const __half* a_base = reinterpret_cast<const __half*>(a16.data_ptr());
  const __half* b_base = reinterpret_cast<const __half*>(b16.data_ptr());
  const int64_t lda = a16.stride(0);
  const int64_t ldb = b16.stride(0);

  for (int64_t m0 = 0; m0 < M; m0 += m_chunk) {
    const int64_t mc = std::min<int64_t>(m_chunk, M - m0);
    const __half* a_slice = a_is_row_major ? (a_base + m0 * lda) : (a_base + m0);
    at::Tensor ea_slice = (m0 == 0 && mc == M) ? ea : ea.narrow(0, m0, mc);
    at::Tensor out_m = (m0 == 0 && mc == M) ? out : out.narrow(0, m0, mc);

    std::optional<at::Tensor> bias_m = bias;
    if (bias.has_value() && bias->defined() && beta != 0.0f && bias->dim() == 2 && bias->size(0) == M &&
        (m0 != 0 || mc != M)) {
      bias_m = bias->narrow(0, m0, mc);
    }

    for (int64_t n0 = 0; n0 < N; n0 += n_chunk) {
      const int64_t nc = std::min<int64_t>(n_chunk, N - n0);
      const __half* b_slice = b_is_row_major ? (b_base + n0) : (b_base + n0 * ldb);
      at::Tensor c_buf = scratch.view({-1}).narrow(0, 0, mc * nc).view({mc, nc});
      check_cublas(
          core::cublas_gemm_16f_to_32f(
              handle, b_is_row_major, a_is_row_major,
              mc, nc, K, b_slice, ldb, a_slice, lda, c_buf.data_ptr<float>(), nc),
          "cublasGemmEx");
      epilogue_ldexp_2d_cuda(c_buf, ea_slice, eb, bias_m, out_m, n0, alpha, beta);
    }
  }
}

// ============================================================================
// Core 2D GEMM dispatcher: out = beta * self + alpha * (mat1 @ mat2)
// ============================================================================

inline bool storage_aliases(const at::Tensor& a, const at::Tensor& b) {
  if (!a.has_storage() || !b.has_storage()) return false;
  return a.storage().data_ptr().get() == b.storage().data_ptr().get();
}

void bf16_gemm_2d_impl(
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    const std::optional<at::Tensor>& self_opt,
    at::Tensor& out,
    float alpha,
    float beta) {
  c10::cuda::CUDAGuard device_guard(mat1.device());
  const int64_t M = mat1.size(0);
  const int64_t K = mat1.size(1);
  const int64_t N = mat2.size(1);

  bool need_tmp_out = storage_aliases(out, mat1) || storage_aliases(out, mat2);
  if (!need_tmp_out && self_opt.has_value() && self_opt->defined() && beta != 0.0f &&
      storage_aliases(out, *self_opt)) {
    if (out.data_ptr() != self_opt->data_ptr() || out.sizes() != self_opt->sizes() ||
        out.strides() != self_opt->strides()) {
      need_tmp_out = true;
    }
  }
  at::Tensor target_out = need_tmp_out ? at::empty({M, N}, out.options()) : out;

  const int64_t skinny_max = g_skinny_max_m.load(std::memory_order_relaxed);
  if (M >= 2 && M <= skinny_max && N >= 64 && K >= 64 && (K % 8 == 0) &&
      mat1.stride(1) == 1 && (mat1.stride(0) % 8 == 0) &&
      mat2.stride(0) == 1 && (mat2.stride(1) % 8 == 0) &&
      core::is_aligned16(mat1.data_ptr()) && core::is_aligned16(mat2.data_ptr())) {
    g_stats.gemm_skinny_fma_calls.fetch_add(1, std::memory_order_relaxed);
    bf16_skinny_gemm_cuda(mat1, mat2.t(), self_opt, target_out, alpha, beta);
    if (need_tmp_out) out.copy_(target_out);
    return;
  }

  const int64_t narrow = g_narrow_dim.load(std::memory_order_relaxed);
  if (std::min(N, K) < narrow || (M < narrow && std::min(N, K) < 256)) {
    g_stats.gemm_fp32_narrow_calls.fetch_add(1, std::memory_order_relaxed);
    auto a32 = mat1.to(at::kFloat);
    auto b32 = mat2.to(at::kFloat);
    at::Tensor res32;
    if (self_opt.has_value() && self_opt->defined() && beta != 0.0f) {
      res32 = at::cuda::addmm(self_opt->to(at::kFloat), a32, b32, beta, alpha);
    } else {
      res32 = at::cuda::mm(a32, b32);
      if (alpha != 1.0f) res32.mul_(alpha);
    }
    target_out.copy_(res32.to(at::kBFloat16));
    if (need_tmp_out) out.copy_(target_out);
    return;
  }

  const bool capturing = is_stream_capturing();

  CacheKey key2;
  at::Tensor phys2;
  bool mat2_transposed = false;
  uint32_t ver2 = 0;
  bool mat2_cacheable = WeightAndRowCache::canonical_2d(mat2, key2, phys2, mat2_transposed) &&
                        get_tensor_version(mat2, ver2);

  at::Tensor w16, ew;
  int hit2 = 0;
  if (mat2_cacheable) {
    hit2 = g_cache.lookup_weight(key2, ver2, w16, ew);
  }

  // Case 3A: mat2 is W.t() (col-major (K, N), physical (N, K))
  if (mat2_cacheable && mat2_transposed) {
    const int64_t chunk_bytes = std::max<int64_t>(16, g_chunk_mb.load(std::memory_order_relaxed)) * 1024LL * 1024LL;
    const bool stream_uncached_w =
        (hit2 != 1) && (static_cast<int64_t>(phys2.nbytes()) > chunk_bytes) &&
        !g_cache.will_fit(key2.device, phys2.nbytes());

    if (stream_uncached_w) {
      g_stats.cache_misses.fetch_add(1, std::memory_order_relaxed);
      g_stats.gemm_tc_calls.fetch_add(1, std::memory_order_relaxed);
      g_stats.n_chunked_calls.fetch_add(1, std::memory_order_relaxed);

      at::Tensor a16, ea;
      CacheKey key1;
      at::Tensor phys1;
      bool mat1_transposed = false;
      uint32_t ver1 = 0;
      bool can_ephem = !capturing &&
                       WeightAndRowCache::canonical_2d(mat1, key1, phys1, mat1_transposed) &&
                       !mat1_transposed && get_tensor_version(mat1, ver1);
      if (!can_ephem || !g_cache.lookup_ephemeral(key1, ver1, a16, ea)) {
        std::tie(a16, ea) = quantize_rows_cuda(mat1, kTargetExp);
        if (can_ephem) {
          g_cache.store_ephemeral(key1, phys1, ver1, a16, ea, capturing);
        }
      }

      int64_t max_n_for_w = chunk_bytes / std::max<int64_t>(1, K * static_cast<int64_t>(sizeof(__half)));
      int64_t max_n_for_c = chunk_bytes / std::max<int64_t>(1, M * static_cast<int64_t>(sizeof(float)));
      int64_t nc_lim = std::min(max_n_for_w, max_n_for_c);
      int64_t n_chunk = (nc_lim >= 128) ? std::min<int64_t>(N, (nc_lim / 128) * 128)
                                        : std::max<int64_t>(1, std::min<int64_t>(N, nc_lim));
      int64_t m_chunk = M;
      if (m_chunk * n_chunk * static_cast<int64_t>(sizeof(float)) > chunk_bytes) {
        int64_t mc = (chunk_bytes / static_cast<int64_t>(sizeof(float))) / std::max<int64_t>(1, n_chunk);
        m_chunk = std::max<int64_t>(1, std::min<int64_t>(M, (mc >= 64) ? ((mc / 64) * 64) : mc));
      }

      cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
      auto scratch = at::empty({m_chunk, n_chunk}, target_out.options().dtype(at::kFloat));
      const __half* a_base = reinterpret_cast<const __half*>(a16.data_ptr());
      const int64_t lda = a16.stride(0);

      for (int64_t n0 = 0; n0 < N; n0 += n_chunk) {
        const int64_t nc = std::min<int64_t>(n_chunk, N - n0);
        auto [w16_c, ew_c] = quantize_rows_cuda(phys2.narrow(0, n0, nc), kTargetExp);
        const __half* b_ptr = reinterpret_cast<const __half*>(w16_c.data_ptr());
        const int64_t ldb = w16_c.stride(0);
        for (int64_t m0 = 0; m0 < M; m0 += m_chunk) {
          const int64_t mc = std::min<int64_t>(m_chunk, M - m0);
          at::Tensor c_buf = scratch.view({-1}).narrow(0, 0, mc * nc).view({mc, nc});
          at::Tensor ea_slice = (m0 == 0 && mc == M) ? ea : ea.narrow(0, m0, mc);
          at::Tensor out_m = (m0 == 0 && mc == M) ? target_out : target_out.narrow(0, m0, mc);
          std::optional<at::Tensor> bias_m = self_opt;
          if (self_opt.has_value() && self_opt->defined() && beta != 0.0f && self_opt->dim() == 2 &&
              self_opt->size(0) == M && (m0 != 0 || mc != M)) {
            bias_m = self_opt->narrow(0, m0, mc);
          }
          check_cublas(
              core::cublas_gemm_16f_to_32f(
                  handle, false, true, mc, nc, K, b_ptr, ldb, a_base + m0 * lda, lda,
                  c_buf.data_ptr<float>(), nc),
              "cublasGemmEx");
          epilogue_ldexp_2d_cuda(c_buf, ea_slice, ew_c, bias_m, out_m, n0, alpha, beta);
        }
      }
      if (need_tmp_out) out.copy_(target_out);
      return;
    }

    if (hit2 == 1) {
      g_stats.cache_hits.fetch_add(1, std::memory_order_relaxed);
    } else {
      g_stats.cache_misses.fetch_add(1, std::memory_order_relaxed);
      std::tie(w16, ew) = quantize_rows_cuda(phys2, kTargetExp);
      g_cache.maybe_store_weight(key2, phys2, ver2, w16, ew, hit2 == -1, capturing);
    }

    const int64_t mode = g_gemm_mode.load(std::memory_order_relaxed);
    if (mode != 1 && sm75_fused_gemm_available(mat1, w16, target_out, self_opt, alpha, beta)) {
      g_stats.gemm_sm75_fused_calls.fetch_add(1, std::memory_order_relaxed);
      auto ea = row_exp_only_cuda(mat1, kTargetExp);
      sm75_fused_gemm_cuda(mat1, ea, w16, ew, self_opt, target_out, beta);
      if (need_tmp_out) out.copy_(target_out);
      return;
    }

    at::Tensor a16, ea;
    CacheKey key1;
    at::Tensor phys1;
    bool mat1_transposed = false;
    uint32_t ver1 = 0;
    bool can_ephem = !capturing &&
                     WeightAndRowCache::canonical_2d(mat1, key1, phys1, mat1_transposed) &&
                     !mat1_transposed && get_tensor_version(mat1, ver1);
    if (!can_ephem || !g_cache.lookup_ephemeral(key1, ver1, a16, ea)) {
      std::tie(a16, ea) = quantize_rows_cuda(mat1, kTargetExp);
      if (can_ephem) {
        g_cache.store_ephemeral(key1, phys1, ver1, a16, ea, capturing);
      }
    }

    g_stats.gemm_tc_calls.fetch_add(1, std::memory_order_relaxed);
    run_chunked_2d_gemm_and_epilogue(
        a16, true, ea, w16, false, ew, self_opt, target_out, M, N, K, alpha, beta);
    if (need_tmp_out) out.copy_(target_out);
    return;
  }

  // Case 3B: Contraction-axis exponent folding for cached row-major mat2
  if (mat2_cacheable && !mat2_transposed && hit2 == 1) {
    g_stats.cache_hits.fetch_add(1, std::memory_order_relaxed);
    g_stats.cache_folded_hits.fetch_add(1, std::memory_order_relaxed);
    g_stats.gemm_tc_calls.fetch_add(1, std::memory_order_relaxed);
    auto [a16, ea] = quantize_rows_folded_cuda(mat1, ew, kTargetExp);
    run_chunked_2d_gemm_and_epilogue(
        a16, true, ea, w16, true, std::nullopt, self_opt, target_out, M, N, K, alpha, beta);
    if (need_tmp_out) out.copy_(target_out);
    return;
  }

  // Case 3C: mat1 is a cached weight
  CacheKey key1;
  at::Tensor phys1;
  bool mat1_transposed = false;
  uint32_t ver1 = 0;
  bool mat1_cacheable = WeightAndRowCache::canonical_2d(mat1, key1, phys1, mat1_transposed) &&
                        get_tensor_version(mat1, ver1);
  if (mat1_cacheable) {
    at::Tensor w1_16, ew1;
    int hit1 = g_cache.lookup_weight(key1, ver1, w1_16, ew1);
    if (hit1 == 1) {
      g_stats.cache_hits.fetch_add(1, std::memory_order_relaxed);
      g_stats.gemm_tc_calls.fetch_add(1, std::memory_order_relaxed);
      if (!mat1_transposed) {
        auto [b16, eb] = quantize_cols_cuda(mat2, kTargetExp, std::nullopt);
        run_chunked_2d_gemm_and_epilogue(
            w1_16, true, ew1, b16, true, eb, self_opt, target_out, M, N, K, alpha, beta);
      } else {
        g_stats.cache_folded_hits.fetch_add(1, std::memory_order_relaxed);
        auto [b16, eb] = quantize_cols_cuda(mat2, kTargetExp, ew1);
        auto ea_zero = at::zeros({M}, out.options().dtype(at::kShort));
        run_chunked_2d_gemm_and_epilogue(
            w1_16, false, ea_zero, b16, true, eb, self_opt, target_out, M, N, K, alpha, beta);
      }
      if (need_tmp_out) out.copy_(target_out);
      return;
    }
  }

  // Case 3D: General uncached 2D GEMM (with streaming K-chunking for giant row-major mat2)
  const int64_t chunk_bytes_3d = std::max<int64_t>(16, g_chunk_mb.load(std::memory_order_relaxed)) * 1024LL * 1024LL;
  if (mat2.stride(1) == 1 && static_cast<int64_t>(mat2.nbytes()) > chunk_bytes_3d &&
      M * N * static_cast<int64_t>(sizeof(float)) <= chunk_bytes_3d) {
    g_stats.gemm_tc_calls.fetch_add(1, std::memory_order_relaxed);
    g_stats.n_chunked_calls.fetch_add(1, std::memory_order_relaxed);
    int64_t kc_lim = chunk_bytes_3d / std::max<int64_t>(1, N * static_cast<int64_t>(sizeof(__half)));
    int64_t k_chunk = (kc_lim >= 128) ? std::min<int64_t>(K, (kc_lim / 128) * 128)
                                      : std::max<int64_t>(1, std::min<int64_t>(K, kc_lim));
    cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
    auto acc_fp32 = at::zeros({M, N}, target_out.options().dtype(at::kFloat));
    auto c_tmp = at::empty({M, N}, target_out.options().dtype(at::kFloat));
    for (int64_t k0 = 0; k0 < K; k0 += k_chunk) {
      const int64_t kc = std::min<int64_t>(k_chunk, K - k0);
      auto [w16_c, ew_c] = quantize_rows_cuda(mat2.narrow(0, k0, kc), kTargetExp);
      auto [a16_c, ea_c] = quantize_rows_folded_cuda(mat1.narrow(1, k0, kc), ew_c, kTargetExp);
      check_cublas(
          core::cublas_gemm_16f_to_32f(
              handle, true, true, M, N, kc,
              reinterpret_cast<const __half*>(w16_c.data_ptr()), w16_c.stride(0),
              reinterpret_cast<const __half*>(a16_c.data_ptr()), a16_c.stride(0),
              c_tmp.data_ptr<float>(), N),
          "cublasGemmEx");
      accumulate_ldexp_2d_cuda(c_tmp, ea_c, acc_fp32);
    }
    auto ea_zero = at::zeros({M}, target_out.options().dtype(at::kShort));
    epilogue_ldexp_2d_cuda(acc_fp32, ea_zero, std::nullopt, self_opt, target_out, 0, alpha, beta);
    if (need_tmp_out) out.copy_(target_out);
    return;
  }

  g_stats.gemm_tc_calls.fetch_add(1, std::memory_order_relaxed);

  at::Tensor a16, ea;
  bool a_row_major = true;
  if (mat1.stride(0) == 1 && mat1.stride(1) >= M) {
    std::tie(a16, ea) = quantize_cols_cuda(mat1.t(), kTargetExp, std::nullopt);
    a_row_major = false;
  } else {
    bool ephem_hit = false;
    if (!capturing && mat1_cacheable && !mat1_transposed) {
      ephem_hit = g_cache.lookup_ephemeral(key1, ver1, a16, ea);
    }
    if (!ephem_hit) {
      std::tie(a16, ea) = quantize_rows_cuda(mat1, kTargetExp);
      if (!capturing && mat1_cacheable && !mat1_transposed) {
        g_cache.store_ephemeral(key1, phys1, ver1, a16, ea, capturing);
      }
    }
    a_row_major = true;
  }

  at::Tensor b16, eb;
  bool b_row_major = true;
  if (mat2.stride(0) == 1 && mat2.stride(1) >= K) {
    std::tie(b16, eb) = quantize_rows_cuda(mat2.t(), kTargetExp);
    b_row_major = false;
  } else {
    std::tie(b16, eb) = quantize_cols_cuda(mat2, kTargetExp, std::nullopt);
    b_row_major = true;
  }

  run_chunked_2d_gemm_and_epilogue(
      a16, a_row_major, ea, b16, b_row_major, eb, self_opt, target_out, M, N, K, alpha, beta);
  if (need_tmp_out) out.copy_(target_out);
}

// ============================================================================
// Core 3D Batched GEMM dispatcher: out = beta * self + alpha * (b1 @ b2)
// ============================================================================

void bf16_bmm_3d_impl(
    const at::Tensor& batch1,
    const at::Tensor& batch2,
    const std::optional<at::Tensor>& self_opt,
    at::Tensor& out,
    float alpha,
    float beta) {
  c10::cuda::CUDAGuard device_guard(batch1.device());
  const int64_t B = batch1.size(0);
  const int64_t M = batch1.size(1);
  const int64_t K = batch1.size(2);
  const int64_t N = batch2.size(2);

  bool need_tmp_out = storage_aliases(out, batch1) || storage_aliases(out, batch2);
  if (!need_tmp_out && self_opt.has_value() && self_opt->defined() && beta != 0.0f &&
      storage_aliases(out, *self_opt)) {
    if (out.data_ptr() != self_opt->data_ptr() || out.sizes() != self_opt->sizes() ||
        out.strides() != self_opt->strides()) {
      need_tmp_out = true;
    }
  }
  at::Tensor target_out = need_tmp_out ? at::empty({B, M, N}, out.options()) : out;

  const int64_t min_mnk = std::min({M, N, K});
  if (min_mnk < 32 || (min_mnk < 64 && B * M * N * K < 32LL * 1024LL * 1024LL)) {
    g_stats.gemm_fp32_narrow_calls.fetch_add(1, std::memory_order_relaxed);
    auto a32 = batch1.to(at::kFloat);
    auto b32 = batch2.to(at::kFloat);
    at::Tensor res32;
    if (self_opt.has_value() && self_opt->defined() && beta != 0.0f) {
      res32 = at::cuda::baddbmm(self_opt->to(at::kFloat), a32, b32, beta, alpha);
    } else {
      res32 = at::cuda::bmm(a32, b32);
      if (alpha != 1.0f) res32.mul_(alpha);
    }
    target_out.copy_(res32.to(at::kBFloat16));
    if (need_tmp_out) out.copy_(target_out);
    return;
  }

  g_stats.bmm_tc_calls.fetch_add(1, std::memory_order_relaxed);

  at::Tensor a16, ea;
  int64_t strideA = M * K;
  int64_t ea_sb = M;
  if (B > 1 && batch1.stride(0) == 0) {
    std::tie(a16, ea) = quantize_rows_cuda(batch1.select(0, 0), kTargetExp);
    strideA = 0;
    ea_sb = 0;
  } else {
    std::tie(a16, ea) = quantize_rows_3d_cuda(batch1, kTargetExp);
  }

  at::Tensor b16, eb;
  int64_t strideB = N * K;
  int64_t eb_sb = N;
  auto b2_t = batch2.transpose(1, 2);
  if (B > 1 && b2_t.stride(0) == 0) {
    std::tie(b16, eb) = quantize_rows_cuda(b2_t.select(0, 0), kTargetExp);
    strideB = 0;
    eb_sb = 0;
  } else {
    std::tie(b16, eb) = quantize_rows_3d_cuda(b2_t, kTargetExp);
  }

  cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
  const int64_t chunk_bytes = std::max<int64_t>(16, g_chunk_mb.load(std::memory_order_relaxed)) * 1024LL * 1024LL;
  const int64_t max_elems = chunk_bytes / static_cast<int64_t>(sizeof(float));

  int64_t n_chunk = N;
  int64_t b_chunk = B;
  if (B * M * N > max_elems) {
    g_stats.n_chunked_calls.fetch_add(1, std::memory_order_relaxed);
    if (M * N <= max_elems) {
      b_chunk = std::max<int64_t>(1, max_elems / (M * N));
    } else {
      b_chunk = 1;
      int64_t nc = max_elems / std::max<int64_t>(1, M);
      n_chunk = std::max<int64_t>(1, std::min<int64_t>(N, (nc >= 128) ? ((nc / 128) * 128) : nc));
    }
  }

  auto scratch = at::empty({b_chunk, M, n_chunk}, target_out.options().dtype(at::kFloat));
  const __half* a_base = reinterpret_cast<const __half*>(a16.data_ptr());
  const __half* b_base = reinterpret_cast<const __half*>(b16.data_ptr());
  const float one = 1.0f;
  const float zero = 0.0f;

  for (int64_t b0 = 0; b0 < B; b0 += b_chunk) {
    const int64_t bc = std::min<int64_t>(b_chunk, B - b0);
    const __half* a_b = a_base + b0 * strideA;
    for (int64_t n0 = 0; n0 < N; n0 += n_chunk) {
      const int64_t nc = std::min<int64_t>(n_chunk, N - n0);
      const __half* b_bn = b_base + b0 * strideB + n0 * K;
      at::Tensor c_buf = scratch.view({-1}).narrow(0, 0, bc * M * nc).view({bc, M, nc});
      check_cublas(
          cublasGemmStridedBatchedEx(
              handle,
              CUBLAS_OP_T,
              CUBLAS_OP_N,
              static_cast<int>(nc),
              static_cast<int>(M),
              static_cast<int>(K),
              &one,
              b_bn,
              CUDA_R_16F,
              static_cast<int>(K),
              strideB,
              a_b,
              CUDA_R_16F,
              static_cast<int>(K),
              strideA,
              &zero,
              c_buf.data_ptr<float>(),
              CUDA_R_32F,
              static_cast<int>(nc),
              M * nc,
              static_cast<int>(bc),
              CUBLAS_COMPUTE_32F,
              CUBLAS_GEMM_DEFAULT_TENSOR_OP),
          "cublasGemmStridedBatchedEx");
      epilogue_ldexp_3d_cuda(c_buf, ea, ea_sb, eb, eb_sb, self_opt, target_out, b0, n0, alpha, beta);
    }
  }

  if (need_tmp_out) out.copy_(target_out);
}

// ============================================================================
// Eligibility checks & ATen CUDA Dispatch Overrides
// ============================================================================

inline bool eligible_2d(const at::Tensor& a, const at::Tensor& b, const at::Tensor* self_ptr,
                        const at::Tensor* out_ptr, float alpha) {
  if (!g_enabled.load(std::memory_order_relaxed)) return false;
  if (a.scalar_type() != at::kBFloat16 || b.scalar_type() != at::kBFloat16) return false;
  if (self_ptr && self_ptr->scalar_type() != at::kBFloat16) return false;
  if (out_ptr && out_ptr->scalar_type() != at::kBFloat16) return false;
  if (a.dim() != 2 || b.dim() != 2 || a.size(1) != b.size(0)) return false;
  const int64_t M = a.size(0), K = a.size(1), N = b.size(1);
  if (M == 0 || N == 0 || K == 0) return false;
  if (alpha == 0.0f) return false;
  const int64_t min_m = g_min_m.load(std::memory_order_relaxed);
  if (M < min_m || N == 1) return false;
  if (self_ptr) {
    if (self_ptr->dim() > 2) return false;
    if (self_ptr->dim() == 1 && self_ptr->size(0) != N && self_ptr->size(0) != 1) return false;
    if (self_ptr->dim() == 2 &&
        ((self_ptr->size(0) != M && self_ptr->size(0) != 1) ||
         (self_ptr->size(1) != N && self_ptr->size(1) != 1))) return false;
  }
  return true;
}

inline bool eligible_3d(const at::Tensor& a, const at::Tensor& b, const at::Tensor* self_ptr,
                        const at::Tensor* out_ptr, float alpha) {
  if (!g_enabled.load(std::memory_order_relaxed)) return false;
  if (a.scalar_type() != at::kBFloat16 || b.scalar_type() != at::kBFloat16) return false;
  if (self_ptr && self_ptr->scalar_type() != at::kBFloat16) return false;
  if (out_ptr && out_ptr->scalar_type() != at::kBFloat16) return false;
  if (a.dim() != 3 || b.dim() != 3 || a.size(0) != b.size(0) || a.size(2) != b.size(1)) return false;
  const int64_t B = a.size(0), M = a.size(1), K = a.size(2), N = b.size(2);
  if (B == 0 || M == 0 || N == 0 || K == 0) return false;
  if (alpha == 0.0f) return false;
  const int64_t min_m = g_min_m.load(std::memory_order_relaxed);
  if (M < min_m || N == 1) return false;
  if (self_ptr) {
    if (self_ptr->dim() > 3) return false;
    if (self_ptr->dim() == 1 && self_ptr->size(0) != N && self_ptr->size(0) != 1) return false;
    if (self_ptr->dim() == 2 &&
        ((self_ptr->size(0) != M && self_ptr->size(0) != 1) ||
         (self_ptr->size(1) != N && self_ptr->size(1) != 1))) return false;
    if (self_ptr->dim() == 3 &&
        ((self_ptr->size(0) != B && self_ptr->size(0) != 1) ||
         (self_ptr->size(1) != M && self_ptr->size(1) != 1) ||
         (self_ptr->size(2) != N && self_ptr->size(2) != 1))) return false;
  }
  return true;
}

at::Tensor aten_mm_cuda(const at::Tensor& self, const at::Tensor& mat2) {
  if (!eligible_2d(self, mat2, nullptr, nullptr, 1.0f)) {
    if (g_enabled.load(std::memory_order_relaxed) && self.scalar_type() == at::kBFloat16) {
      g_stats.gemm_native_passthrough_calls.fetch_add(1, std::memory_order_relaxed);
    }
    return at::cuda::mm(self, mat2);
  }
  c10::cuda::CUDAGuard device_guard(self.device());
  if (!device_eligible()) {
    return at::cuda::mm(self, mat2);
  }
  auto out = at::empty({self.size(0), mat2.size(1)}, self.options());
  bf16_gemm_2d_impl(self, mat2, std::nullopt, out, 1.0f, 0.0f);
  return out;
}

at::Tensor& aten_mm_out_cuda(const at::Tensor& self, const at::Tensor& mat2, at::Tensor& out) {
  if (!eligible_2d(self, mat2, nullptr, &out, 1.0f)) {
    if (g_enabled.load(std::memory_order_relaxed) && self.scalar_type() == at::kBFloat16) {
      g_stats.gemm_native_passthrough_calls.fetch_add(1, std::memory_order_relaxed);
    }
    return at::cuda::mm_out(out, self, mat2);
  }
  c10::cuda::CUDAGuard device_guard(self.device());
  if (!device_eligible()) {
    return at::cuda::mm_out(out, self, mat2);
  }
  if (out.dim() != 2 || out.size(0) != self.size(0) || out.size(1) != mat2.size(1)) {
    out.resize_({self.size(0), mat2.size(1)});
  }
  bf16_gemm_2d_impl(self, mat2, std::nullopt, out, 1.0f, 0.0f);
  return out;
}

at::Tensor aten_addmm_cuda(
    const at::Tensor& self,
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    const at::Scalar& beta,
    const at::Scalar& alpha) {
  const float a_val = alpha.to<float>();
  const float b_val = beta.to<float>();
  if (!eligible_2d(mat1, mat2, &self, nullptr, a_val)) {
    if (g_enabled.load(std::memory_order_relaxed) && mat1.scalar_type() == at::kBFloat16) {
      g_stats.gemm_native_passthrough_calls.fetch_add(1, std::memory_order_relaxed);
    }
    return at::cuda::addmm(self, mat1, mat2, beta, alpha);
  }
  c10::cuda::CUDAGuard device_guard(mat1.device());
  if (!device_eligible()) {
    return at::cuda::addmm(self, mat1, mat2, beta, alpha);
  }
  auto out = at::empty({mat1.size(0), mat2.size(1)}, mat1.options());
  bf16_gemm_2d_impl(mat1, mat2, self, out, a_val, b_val);
  return out;
}

at::Tensor& aten_addmm_out_cuda(
    const at::Tensor& self,
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    const at::Scalar& beta,
    const at::Scalar& alpha,
    at::Tensor& out) {
  const float a_val = alpha.to<float>();
  const float b_val = beta.to<float>();
  if (!eligible_2d(mat1, mat2, &self, &out, a_val)) {
    if (g_enabled.load(std::memory_order_relaxed) && mat1.scalar_type() == at::kBFloat16) {
      g_stats.gemm_native_passthrough_calls.fetch_add(1, std::memory_order_relaxed);
    }
    return at::cuda::addmm_out(out, self, mat1, mat2, beta, alpha);
  }
  c10::cuda::CUDAGuard device_guard(mat1.device());
  if (!device_eligible()) {
    return at::cuda::addmm_out(out, self, mat1, mat2, beta, alpha);
  }
  if (out.dim() != 2 || out.size(0) != mat1.size(0) || out.size(1) != mat2.size(1)) {
    out.resize_({mat1.size(0), mat2.size(1)});
  }
  bf16_gemm_2d_impl(mat1, mat2, self, out, a_val, b_val);
  return out;
}

at::Tensor aten_bmm_cuda(const at::Tensor& self, const at::Tensor& mat2) {
  if (!eligible_3d(self, mat2, nullptr, nullptr, 1.0f)) {
    if (g_enabled.load(std::memory_order_relaxed) && self.scalar_type() == at::kBFloat16) {
      g_stats.gemm_native_passthrough_calls.fetch_add(1, std::memory_order_relaxed);
    }
    return at::cuda::bmm(self, mat2);
  }
  c10::cuda::CUDAGuard device_guard(self.device());
  if (!device_eligible()) {
    return at::cuda::bmm(self, mat2);
  }
  auto out = at::empty({self.size(0), self.size(1), mat2.size(2)}, self.options());
  bf16_bmm_3d_impl(self, mat2, std::nullopt, out, 1.0f, 0.0f);
  return out;
}

at::Tensor& aten_bmm_out_cuda(const at::Tensor& self, const at::Tensor& mat2, at::Tensor& out) {
  if (!eligible_3d(self, mat2, nullptr, &out, 1.0f)) {
    if (g_enabled.load(std::memory_order_relaxed) && self.scalar_type() == at::kBFloat16) {
      g_stats.gemm_native_passthrough_calls.fetch_add(1, std::memory_order_relaxed);
    }
    return at::cuda::bmm_out(out, self, mat2);
  }
  c10::cuda::CUDAGuard device_guard(self.device());
  if (!device_eligible()) {
    return at::cuda::bmm_out(out, self, mat2);
  }
  if (out.dim() != 3 || out.size(0) != self.size(0) || out.size(1) != self.size(1) ||
      out.size(2) != mat2.size(2)) {
    out.resize_({self.size(0), self.size(1), mat2.size(2)});
  }
  bf16_bmm_3d_impl(self, mat2, std::nullopt, out, 1.0f, 0.0f);
  return out;
}

at::Tensor aten_baddbmm_cuda(
    const at::Tensor& self,
    const at::Tensor& batch1,
    const at::Tensor& batch2,
    const at::Scalar& beta,
    const at::Scalar& alpha) {
  const float a_val = alpha.to<float>();
  const float b_val = beta.to<float>();
  if (!eligible_3d(batch1, batch2, &self, nullptr, a_val)) {
    if (g_enabled.load(std::memory_order_relaxed) && batch1.scalar_type() == at::kBFloat16) {
      g_stats.gemm_native_passthrough_calls.fetch_add(1, std::memory_order_relaxed);
    }
    return at::cuda::baddbmm(self, batch1, batch2, beta, alpha);
  }
  c10::cuda::CUDAGuard device_guard(batch1.device());
  if (!device_eligible()) {
    return at::cuda::baddbmm(self, batch1, batch2, beta, alpha);
  }
  auto out = at::empty({batch1.size(0), batch1.size(1), batch2.size(2)}, batch1.options());
  bf16_bmm_3d_impl(batch1, batch2, self, out, a_val, b_val);
  return out;
}

at::Tensor& aten_baddbmm_out_cuda(
    const at::Tensor& self,
    const at::Tensor& batch1,
    const at::Tensor& batch2,
    const at::Scalar& beta,
    const at::Scalar& alpha,
    at::Tensor& out) {
  const float a_val = alpha.to<float>();
  const float b_val = beta.to<float>();
  if (!eligible_3d(batch1, batch2, &self, &out, a_val)) {
    if (g_enabled.load(std::memory_order_relaxed) && batch1.scalar_type() == at::kBFloat16) {
      g_stats.gemm_native_passthrough_calls.fetch_add(1, std::memory_order_relaxed);
    }
    return at::cuda::baddbmm_out(out, self, batch1, batch2, beta, alpha);
  }
  c10::cuda::CUDAGuard device_guard(batch1.device());
  if (!device_eligible()) {
    return at::cuda::baddbmm_out(out, self, batch1, batch2, beta, alpha);
  }
  if (out.dim() != 3 || out.size(0) != batch1.size(0) || out.size(1) != batch1.size(1) ||
      out.size(2) != batch2.size(2)) {
    out.resize_({batch1.size(0), batch1.size(1), batch2.size(2)});
  }
  bf16_bmm_3d_impl(batch1, batch2, self, out, a_val, b_val);
  return out;
}

// ============================================================================
// Custom op CUDA implementations (including M1A pack/audit/unpack ops)
// ============================================================================

at::Tensor op_epilogue_ldexp_cuda(
    const at::Tensor& c_fp32,
    const at::Tensor& ea,
    const std::optional<at::Tensor>& eb,
    const std::optional<at::Tensor>& bias,
    double alpha,
    double beta,
    int64_t eb_scalar) {
  TORCH_CHECK(c_fp32.is_cuda() && c_fp32.scalar_type() == at::kFloat && c_fp32.dim() == 2,
              "epilogue_ldexp expects 2D CUDA float32 c_fp32");
  c10::cuda::CUDAGuard device_guard(c_fp32.device());
  auto out = at::empty({c_fp32.size(0), c_fp32.size(1)}, c_fp32.options().dtype(at::kBFloat16));
  epilogue_ldexp_2d_cuda(c_fp32.contiguous(), ea.contiguous(), eb, bias, out, 0,
                         static_cast<float>(alpha), static_cast<float>(beta), eb_scalar);
  return out;
}

void op_sdpa_check_sticky_cuda(
    const at::Tensor& amax_q,
    const at::Tensor& amax_k,
    const at::Tensor& eq,
    const at::Tensor& ek,
    at::Tensor sticky_flag,
    int64_t limit) {
  sdpa_check_sticky_cuda(amax_q, amax_k, eq, ek, sticky_flag, limit);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> op_pack_tensor_audit_cuda(
    const at::Tensor& x, int64_t target_exp) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16,
              "pack_tensor_audit expects CUDA bfloat16 tensor");
  check_target_exp(target_exp, "pack_tensor_audit");
  c10::cuda::CUDAGuard device_guard(x.device());
  auto xc = x.contiguous();
  auto y = at::empty(xc.sizes(), xc.options().dtype(at::kHalf));
  auto exp_i16 = at::empty({1}, xc.options().dtype(at::kShort));
  auto loss_count = at::empty({1}, xc.options().dtype(at::kLong));
  auto max_bits_ws = at::empty({1}, xc.options().dtype(at::kInt));
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  check_cuda(
      core::pack_tensor_bf16_to_fp16_audit(
          reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr()),
          reinterpret_cast<__half*>(y.data_ptr()),
          exp_i16.data_ptr<int16_t>(),
          reinterpret_cast<uint64_t*>(loss_count.data_ptr<int64_t>()),
          reinterpret_cast<uint32_t*>(max_bits_ws.data_ptr<int32_t>()),
          xc.numel(), static_cast<int>(target_exp), stream),
      "pack_tensor_audit");
  return {y, exp_i16, loss_count};
}

std::tuple<at::Tensor, at::Tensor> op_pack_tensor_inplace_audit_cuda(
    at::Tensor x_buf, int64_t target_exp) {
  TORCH_CHECK(!x_buf.requires_grad(),
              "pack_tensor_inplace_audit does not allow requires_grad=True tensors (detach or use .data)");
  TORCH_CHECK(x_buf.is_cuda() && x_buf.is_contiguous() &&
                  (x_buf.scalar_type() == at::kBFloat16 ||
                   x_buf.scalar_type() == at::kUInt16 ||
                   x_buf.scalar_type() == at::kShort),
              "pack_tensor_inplace_audit expects contiguous 2-byte CUDA bfloat16/uint16/int16 tensor");
  check_target_exp(target_exp, "pack_tensor_inplace_audit");
  c10::cuda::CUDAGuard device_guard(x_buf.device());
  auto exp_i16 = at::empty({1}, x_buf.options().dtype(at::kShort));
  auto loss_count = at::empty({1}, x_buf.options().dtype(at::kLong));
  auto max_bits_ws = at::empty({1}, x_buf.options().dtype(at::kInt));
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  check_cuda(
      core::pack_tensor_bf16_to_fp16_audit(
          reinterpret_cast<const __nv_bfloat16*>(x_buf.data_ptr()),
          reinterpret_cast<__half*>(x_buf.data_ptr()),
          exp_i16.data_ptr<int16_t>(),
          reinterpret_cast<uint64_t*>(loss_count.data_ptr<int64_t>()),
          reinterpret_cast<uint32_t*>(max_bits_ws.data_ptr<int32_t>()),
          x_buf.numel(), static_cast<int>(target_exp), stream),
      "pack_tensor_inplace_audit");
  if (auto* impl = x_buf.unsafeGetTensorImpl()) {
    impl->bump_version();
  }
  return {exp_i16, loss_count};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> op_pack_rows_audit_cuda(
    const at::Tensor& x, int64_t target_exp) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 2,
              "pack_rows_audit expects 2D CUDA bfloat16 tensor");
  check_target_exp(target_exp, "pack_rows_audit");
  c10::cuda::CUDAGuard device_guard(x.device());
  const int64_t R = x.size(0);
  const int64_t K = x.size(1);
  auto y = at::empty({R, K}, x.options().dtype(at::kHalf));
  auto e_inv = at::empty({R}, x.options().dtype(at::kShort));
  auto loss_count = at::empty({1}, x.options().dtype(at::kLong));
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  check_cuda(
      core::pack_rows_bf16_to_fp16_audit(
          reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
          reinterpret_cast<__half*>(y.data_ptr()),
          e_inv.data_ptr<int16_t>(),
          reinterpret_cast<uint64_t*>(loss_count.data_ptr<int64_t>()),
          R, K, x.stride(0), x.stride(1), K, static_cast<int>(target_exp), stream),
      "pack_rows_audit");
  return {y, e_inv, loss_count};
}

std::tuple<at::Tensor, at::Tensor> op_pack_rows_inplace_audit_cuda(
    at::Tensor x_buf, int64_t target_exp) {
  TORCH_CHECK(!x_buf.requires_grad(),
              "pack_rows_inplace_audit does not allow requires_grad=True tensors (detach or use .data)");
  TORCH_CHECK(x_buf.is_cuda() && x_buf.dim() == 2 &&
                  x_buf.stride(1) == 1 && (x_buf.size(0) <= 1 || x_buf.stride(0) >= x_buf.size(1)) &&
                  (x_buf.scalar_type() == at::kBFloat16 ||
                   x_buf.scalar_type() == at::kUInt16 ||
                   x_buf.scalar_type() == at::kShort),
              "pack_rows_inplace_audit expects row-major 2D 2-byte CUDA tensor");
  check_target_exp(target_exp, "pack_rows_inplace_audit");
  c10::cuda::CUDAGuard device_guard(x_buf.device());
  const int64_t R = x_buf.size(0);
  const int64_t K = x_buf.size(1);
  auto e_inv = at::empty({R}, x_buf.options().dtype(at::kShort));
  auto loss_count = at::empty({1}, x_buf.options().dtype(at::kLong));
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  check_cuda(
      core::pack_rows_bf16_to_fp16_audit(
          reinterpret_cast<const __nv_bfloat16*>(x_buf.data_ptr()),
          reinterpret_cast<__half*>(x_buf.data_ptr()),
          e_inv.data_ptr<int16_t>(),
          reinterpret_cast<uint64_t*>(loss_count.data_ptr<int64_t>()),
          R, K, x_buf.stride(0), 1, x_buf.stride(0), static_cast<int>(target_exp), stream),
      "pack_rows_inplace_audit");
  if (auto* impl = x_buf.unsafeGetTensorImpl()) {
    impl->bump_version();
  }
  return {e_inv, loss_count};
}

at::Tensor op_unpack_fp16_embedding_cuda(
    const at::Tensor& w16,
    const at::Tensor& exp_i16,
    const at::Tensor& indices,
    int64_t padding_idx) {
  TORCH_CHECK(w16.is_cuda() && w16.scalar_type() == at::kHalf && w16.dim() == 2,
              "unpack_fp16_embedding expects 2D CUDA float16 w16");
  TORCH_CHECK(exp_i16.is_cuda() && exp_i16.device() == w16.device() &&
                  exp_i16.scalar_type() == at::kShort,
              "unpack_fp16_embedding expects CUDA int16 exp_i16 on the same device as w16");
  TORCH_CHECK(indices.is_cuda() && indices.device() == w16.device() &&
                  (indices.scalar_type() == at::kInt || indices.scalar_type() == at::kLong),
              "unpack_fp16_embedding expects CUDA int32 or int64 indices on the same device as w16");
  c10::cuda::CUDAGuard device_guard(w16.device());
  const int64_t V = w16.size(0);
  const int64_t H = w16.size(1);
  TORCH_CHECK(exp_i16.numel() == 1 || exp_i16.numel() == V,
              "unpack_fp16_embedding: exp_i16 numel must be 1 or vocab_size");

  auto w_use = (w16.stride(1) == 1) ? w16 : w16.contiguous();
  auto e_use = exp_i16.contiguous();
  auto idx_use = indices.contiguous();

  std::vector<int64_t> out_sizes(indices.sizes().begin(), indices.sizes().end());
  out_sizes.push_back(H);
  auto out = at::empty(out_sizes, w16.options().dtype(at::kBFloat16));
  const int64_t num_indices = idx_use.numel();
  if (num_indices == 0 || H == 0) return out;

  const bool per_row_exp = (e_use.numel() > 1);
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  cudaError_t err;
  if (idx_use.scalar_type() == at::kInt) {
    err = core::unpack_fp16_embedding_rows_i32(
        reinterpret_cast<const __half*>(w_use.data_ptr()),
        e_use.data_ptr<int16_t>(),
        idx_use.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        num_indices, V, H, w_use.stride(0), H, per_row_exp, padding_idx, stream);
  } else {
    err = core::unpack_fp16_embedding_rows_i64(
        reinterpret_cast<const __half*>(w_use.data_ptr()),
        e_use.data_ptr<int16_t>(),
        idx_use.data_ptr<int64_t>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        num_indices, V, H, w_use.stride(0), H, per_row_exp, padding_idx, stream);
  }
  check_cuda(err, "unpack_fp16_embedding");
  return out;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> op_audit_groups_ro_cuda(
    const at::Tensor& x, int64_t num_groups, int64_t target_exp) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.is_contiguous(),
              "audit_groups_ro expects contiguous CUDA bfloat16 tensor");
  TORCH_CHECK(num_groups >= 0, "audit_groups_ro: num_groups must be >= 0");
  check_target_exp(target_exp, "audit_groups_ro");
  int64_t group_elems = 0;
  if (num_groups == 0) {
    TORCH_CHECK(x.numel() == 0, "audit_groups_ro: num_groups == 0 requires empty tensor");
  } else {
    TORCH_CHECK(x.numel() % num_groups == 0,
                "audit_groups_ro: x.numel() (", x.numel(),
                ") must be divisible by num_groups (", num_groups, ")");
    group_elems = x.numel() / num_groups;
  }
  c10::cuda::CUDAGuard device_guard(x.device());
  auto ew_out = at::empty({num_groups}, x.options().dtype(at::kShort));
  auto loss_count = at::empty({1}, x.options().dtype(at::kLong));
  auto max_abs_err = at::empty({1}, x.options().dtype(at::kFloat));
  auto has_nonfinite = at::empty({1}, x.options().dtype(at::kInt));
  at::Tensor ws;
  uint32_t* ws_ptr = nullptr;
  if (num_groups > 0 && num_groups <= 128 && group_elems > 65536) {
    ws = at::empty({num_groups}, x.options().dtype(at::kInt));
    ws_ptr = reinterpret_cast<uint32_t*>(ws.data_ptr<int32_t>());
  }
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  check_cuda(
      core::audit_groups_bf16_to_fp16_ro(
          reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
          num_groups,
          group_elems,
          ew_out.data_ptr<int16_t>(),
          reinterpret_cast<uint64_t*>(loss_count.data_ptr<int64_t>()),
          reinterpret_cast<uint32_t*>(max_abs_err.data_ptr<float>()),
          reinterpret_cast<uint32_t*>(has_nonfinite.data_ptr<int32_t>()),
          ws_ptr,
          static_cast<int>(target_exp),
          stream),
      "audit_groups_ro");
  return {ew_out, loss_count, max_abs_err, has_nonfinite};
}

void op_convert_groups_inplace_cuda(at::Tensor x_buf, const at::Tensor& ew_in) {
  TORCH_CHECK(!x_buf.requires_grad(),
              "convert_groups_inplace does not allow requires_grad=True tensors (detach or use .data)");
  TORCH_CHECK(x_buf.is_cuda() && x_buf.is_contiguous() &&
                  (x_buf.scalar_type() == at::kBFloat16 ||
                   x_buf.scalar_type() == at::kUInt16 ||
                   x_buf.scalar_type() == at::kShort),
              "convert_groups_inplace expects contiguous 2-byte CUDA bfloat16/uint16/int16 tensor");
  TORCH_CHECK(ew_in.is_cuda() && ew_in.device() == x_buf.device() &&
                  ew_in.scalar_type() == at::kShort,
              "convert_groups_inplace expects CUDA int16 ew_in on same device as x_buf");
  const int64_t num_groups = ew_in.numel();
  int64_t group_elems = 0;
  if (num_groups == 0) {
    TORCH_CHECK(x_buf.numel() == 0, "convert_groups_inplace: empty ew_in requires empty x_buf");
  } else {
    TORCH_CHECK(x_buf.numel() % num_groups == 0,
                "convert_groups_inplace: x_buf.numel() (", x_buf.numel(),
                ") must be divisible by ew_in.numel() (", num_groups, ")");
    group_elems = x_buf.numel() / num_groups;
  }
  c10::cuda::CUDAGuard device_guard(x_buf.device());
  auto ew_c = ew_in.contiguous();
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  check_cuda(
      core::convert_groups_bf16_to_fp16_inplace(
          reinterpret_cast<__nv_bfloat16*>(x_buf.data_ptr()),
          num_groups,
          group_elems,
          ew_c.data_ptr<int16_t>(),
          stream),
      "convert_groups_inplace");
  if (auto* impl = x_buf.unsafeGetTensorImpl()) {
    impl->bump_version();
  }
}

at::Tensor op_quantize_rows_inplace_cuda(
    at::Tensor buf,
    const std::optional<at::Tensor>& active_rows,
    int64_t target_exp) {
  TORCH_CHECK(!buf.requires_grad(),
              "quantize_rows_inplace does not allow requires_grad=True tensors (detach or use .data)");
  TORCH_CHECK(buf.is_cuda() && buf.dim() == 2 && buf.stride(1) == 1 &&
                  (buf.size(0) <= 1 || buf.stride(0) >= buf.size(1)) &&
                  (buf.scalar_type() == at::kBFloat16 ||
                   buf.scalar_type() == at::kUInt16 ||
                   buf.scalar_type() == at::kShort),
              "quantize_rows_inplace expects non-overlapping row-major 2D 2-byte CUDA tensor");
  check_target_exp(target_exp, "quantize_rows_inplace");
  c10::cuda::CUDAGuard device_guard(buf.device());
  const int32_t* active_ptr = nullptr;
  at::Tensor active_c;
  if (active_rows.has_value() && active_rows->defined()) {
    TORCH_CHECK(active_rows->is_cuda() && active_rows->device() == buf.device() &&
                    active_rows->scalar_type() == at::kInt && active_rows->numel() == 1,
                "quantize_rows_inplace: active_rows must be 1-element CUDA int32 tensor on same device");
    active_c = active_rows->contiguous();
    active_ptr = active_c.data_ptr<int32_t>();
  }
  const int64_t max_rows = buf.size(0);
  const int64_t K = buf.size(1);
  auto e_inv = at::empty({max_rows}, buf.options().dtype(at::kShort));
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  check_cuda(
      core::quantize_rows_inplace(
          reinterpret_cast<__nv_bfloat16*>(buf.data_ptr()),
          e_inv.data_ptr<int16_t>(),
          max_rows,
          K,
          buf.stride(0),
          active_ptr,
          static_cast<int>(target_exp),
          stream),
      "quantize_rows_inplace");
  if (auto* impl = buf.unsafeGetTensorImpl()) {
    impl->bump_version();
  }
  return e_inv;
}

at::Tensor op_epilogue_ldexp_f32_cuda(
    const at::Tensor& c_fp32,
    const at::Tensor& ea,
    const std::optional<at::Tensor>& eb,
    const std::optional<at::Tensor>& bias,
    double alpha,
    int64_t eb_scalar) {
  TORCH_CHECK(c_fp32.is_cuda() && c_fp32.scalar_type() == at::kFloat && c_fp32.dim() == 2,
              "epilogue_ldexp_f32 expects 2D CUDA float32 c_fp32");
  c10::cuda::CUDAGuard device_guard(c_fp32.device());
  const int64_t M = c_fp32.size(0);
  const int64_t Nc = c_fp32.size(1);
  TORCH_CHECK(ea.is_cuda() && ea.device() == c_fp32.device() && ea.scalar_type() == at::kShort &&
                  ea.dim() == 1 && ea.size(0) == M,
              "epilogue_ldexp_f32: ea must be 1D int16 CUDA tensor on same device with length M");
  const bool has_eb = eb.has_value() && eb->defined();
  TORCH_CHECK(!(has_eb && eb_scalar != 0),
              "epilogue_ldexp_f32: eb and non-zero eb_scalar are mutually exclusive");
  check_eb_scalar(eb_scalar, "epilogue_ldexp_f32");
  at::Tensor eb_c;
  const int16_t* eb_ptr = nullptr;
  bool eb_is_scalar = false;
  if (has_eb) {
    TORCH_CHECK(eb->is_cuda() && eb->device() == c_fp32.device() && eb->scalar_type() == at::kShort &&
                    eb->dim() == 1 && (eb->size(0) == 1 || eb->size(0) == Nc),
                "epilogue_ldexp_f32: eb must be 1D int16 CUDA tensor on same device with length 1 or Nc");
    eb_is_scalar = (eb->size(0) == 1);
    eb_c = eb->contiguous();
    eb_ptr = eb_c.data_ptr<int16_t>();
  }
  at::Tensor bias_c;
  const __nv_bfloat16* bias_bf16_ptr = nullptr;
  const float* bias_f32_ptr = nullptr;
  if (bias.has_value() && bias->defined()) {
    TORCH_CHECK(bias->is_cuda() && bias->device() == c_fp32.device() &&
                    bias->dim() == 1 && bias->size(0) == Nc &&
                    (bias->scalar_type() == at::kBFloat16 || bias->scalar_type() == at::kFloat),
                "epilogue_ldexp_f32: bias must be 1D bfloat16 or float32 CUDA tensor on same device with length Nc");
    bias_c = bias->contiguous();
    if (bias_c.scalar_type() == at::kBFloat16) {
      bias_bf16_ptr = reinterpret_cast<const __nv_bfloat16*>(bias_c.data_ptr());
    } else {
      bias_f32_ptr = bias_c.data_ptr<float>();
    }
  }
  auto c_contig = c_fp32.contiguous();
  auto ea_contig = ea.contiguous();
  auto out = at::empty({M, Nc}, c_fp32.options().dtype(at::kFloat));
  if (M == 0 || Nc == 0) return out;
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  check_cuda(
      core::epilogue_ldexp_2d_f32(
          c_contig.data_ptr<float>(),
          ea_contig.data_ptr<int16_t>(),
          eb_ptr,
          bias_bf16_ptr,
          bias_f32_ptr,
          out.data_ptr<float>(),
          M, Nc, out.stride(0), out.stride(1),
          static_cast<float>(alpha), stream, static_cast<int>(eb_scalar), eb_is_scalar),
      "epilogue_ldexp_f32");
  return out;
}

std::tuple<at::Tensor, at::Tensor> op_fused_rmsnorm_pack_cuda(
    const at::Tensor& x,
    const at::Tensor& weight,
    double eps,
    bool unit_offset,
    int64_t target_exp) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 2,
              "fused_rmsnorm_pack expects 2D CUDA bfloat16 x");
  TORCH_CHECK(weight.is_cuda() && weight.device() == x.device() &&
                  weight.scalar_type() == at::kBFloat16 && weight.dim() == 1 &&
                  weight.size(0) == x.size(1),
              "fused_rmsnorm_pack: weight must be 1D bfloat16 CUDA tensor on same device matching H");
  check_target_exp(target_exp, "fused_rmsnorm_pack");
  c10::cuda::CUDAGuard device_guard(x.device());
  auto x_use = (x.stride(1) == 1) ? x : x.contiguous();
  auto w_use = weight.contiguous();
  const int64_t M = x_use.size(0);
  const int64_t H = x_use.size(1);
  auto y16 = at::empty({M, H}, x.options().dtype(at::kHalf));
  auto e_inv = at::empty({M}, x.options().dtype(at::kShort));
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  check_cuda(
      core::fused_rmsnorm_pack(
          reinterpret_cast<const __nv_bfloat16*>(x_use.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(w_use.data_ptr()),
          reinterpret_cast<__half*>(y16.data_ptr()),
          e_inv.data_ptr<int16_t>(),
          M, H, x_use.stride(0), H, static_cast<float>(eps), unit_offset,
          static_cast<int>(target_exp), stream),
      "fused_rmsnorm_pack");
  return {y16, e_inv};
}

std::tuple<at::Tensor, at::Tensor> op_fused_add_rmsnorm_pack_cuda(
    const at::Tensor& x,
    at::Tensor residual,
    const at::Tensor& weight,
    double eps,
    bool unit_offset,
    int64_t target_exp) {
  TORCH_CHECK(!residual.requires_grad(),
              "fused_add_rmsnorm_pack does not allow requires_grad=True residual (detach or use .data)");
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 2,
              "fused_add_rmsnorm_pack expects 2D CUDA bfloat16 x");
  TORCH_CHECK(residual.is_cuda() && residual.device() == x.device() &&
                  residual.scalar_type() == at::kBFloat16 && residual.dim() == 2 &&
                  residual.sizes() == x.sizes() && residual.stride(1) == 1 &&
                  (residual.size(0) <= 1 || residual.stride(0) >= residual.size(1)),
              "fused_add_rmsnorm_pack: residual must be non-overlapping row-major 2D bfloat16 CUDA tensor matching x");
  TORCH_CHECK(weight.is_cuda() && weight.device() == x.device() &&
                  weight.scalar_type() == at::kBFloat16 && weight.dim() == 1 &&
                  weight.size(0) == x.size(1),
              "fused_add_rmsnorm_pack: weight must be 1D bfloat16 CUDA tensor on same device matching H");
  check_target_exp(target_exp, "fused_add_rmsnorm_pack");
  c10::cuda::CUDAGuard device_guard(x.device());
  auto x_use = (x.stride(1) == 1) ? x : x.contiguous();
  auto w_use = weight.contiguous();
  const int64_t M = x_use.size(0);
  const int64_t H = x_use.size(1);
  auto y16 = at::empty({M, H}, x.options().dtype(at::kHalf));
  auto e_inv = at::empty({M}, x.options().dtype(at::kShort));
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  check_cuda(
      core::fused_add_rmsnorm_pack(
          reinterpret_cast<const __nv_bfloat16*>(x_use.data_ptr()),
          reinterpret_cast<__nv_bfloat16*>(residual.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(w_use.data_ptr()),
          reinterpret_cast<__half*>(y16.data_ptr()),
          e_inv.data_ptr<int16_t>(),
          M, H, x_use.stride(0), residual.stride(0), H, static_cast<float>(eps), unit_offset,
          static_cast<int>(target_exp), stream),
      "fused_add_rmsnorm_pack");
  if (auto* impl = residual.unsafeGetTensorImpl()) {
    impl->bump_version();
  }
  return {y16, e_inv};
}

std::tuple<at::Tensor, at::Tensor> op_fused_act_mul_pack_cuda(
    const at::Tensor& gate_up,
    int64_t act_type,
    int64_t target_exp) {
  TORCH_CHECK(gate_up.is_cuda() && gate_up.scalar_type() == at::kBFloat16 && gate_up.dim() == 2 &&
                  (gate_up.size(1) % 2 == 0),
              "fused_act_mul_pack expects 2D CUDA bfloat16 gate_up with even width 2*D");
  TORCH_CHECK(act_type == 0 || act_type == 1,
              "fused_act_mul_pack: act_type must be 0 (SiLU) or 1 (GeLU-tanh), got ", act_type);
  check_target_exp(target_exp, "fused_act_mul_pack");
  c10::cuda::CUDAGuard device_guard(gate_up.device());
  auto x_use = (gate_up.stride(1) == 1) ? gate_up : gate_up.contiguous();
  const int64_t M = x_use.size(0);
  const int64_t D = x_use.size(1) / 2;
  auto y16 = at::empty({M, D}, gate_up.options().dtype(at::kHalf));
  auto e_inv = at::empty({M}, gate_up.options().dtype(at::kShort));
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  check_cuda(
      core::fused_act_mul_pack(
          reinterpret_cast<const __nv_bfloat16*>(x_use.data_ptr()),
          reinterpret_cast<__half*>(y16.data_ptr()),
          e_inv.data_ptr<int16_t>(),
          M, D, x_use.stride(0), D, static_cast<int>(act_type),
          static_cast<int>(target_exp), stream),
      "fused_act_mul_pack");
  return {y16, e_inv};
}

std::tuple<at::Tensor, at::Tensor> op_epilogue_act_mul_pack_f32_cuda(
    const at::Tensor& c_fp32,
    const at::Tensor& ea,
    const std::optional<at::Tensor>& eb,
    int64_t eb_scalar,
    int64_t act_type,
    int64_t target_exp) {
  TORCH_CHECK(c_fp32.is_cuda() && c_fp32.scalar_type() == at::kFloat && c_fp32.dim() == 2 &&
                  (c_fp32.size(1) % 2 == 0),
              "epilogue_act_mul_pack_f32 expects 2D CUDA float32 c_fp32 with even width 2*D");
  TORCH_CHECK(act_type == 0 || act_type == 1,
              "epilogue_act_mul_pack_f32: act_type must be 0 (SiLU) or 1 (GeLU-tanh), got ", act_type);
  check_target_exp(target_exp, "epilogue_act_mul_pack_f32");
  check_eb_scalar(eb_scalar, "epilogue_act_mul_pack_f32");
  c10::cuda::CUDAGuard device_guard(c_fp32.device());
  const int64_t M = c_fp32.size(0);
  const int64_t N2 = c_fp32.size(1);
  const int64_t D = N2 / 2;
  TORCH_CHECK(ea.is_cuda() && ea.device() == c_fp32.device() && ea.scalar_type() == at::kShort &&
                  ea.dim() == 1 && ea.size(0) == M,
              "epilogue_act_mul_pack_f32: ea must be 1D int16 CUDA tensor on same device with length M");
  const bool has_eb = eb.has_value() && eb->defined();
  TORCH_CHECK(!(has_eb && eb_scalar != 0),
              "epilogue_act_mul_pack_f32: eb and non-zero eb_scalar are mutually exclusive");
  at::Tensor eb_c;
  const int16_t* eb_ptr = nullptr;
  int eb_len = 0;
  if (has_eb) {
    TORCH_CHECK(eb->is_cuda() && eb->device() == c_fp32.device() && eb->scalar_type() == at::kShort &&
                    eb->dim() == 1 && (eb->size(0) == 1 || eb->size(0) == N2),
                "epilogue_act_mul_pack_f32: eb must be 1D int16 CUDA tensor on same device with length 1 or 2*D");
    eb_c = eb->contiguous();
    eb_ptr = eb_c.data_ptr<int16_t>();
    eb_len = static_cast<int>(eb_c.size(0));
  }
  auto c_contig = c_fp32.contiguous();
  auto ea_contig = ea.contiguous();
  auto y16 = at::empty({M, D}, c_fp32.options().dtype(at::kHalf));
  auto e_inv = at::empty({M}, c_fp32.options().dtype(at::kShort));
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  check_cuda(
      core::epilogue_act_mul_pack_f32(
          c_contig.data_ptr<float>(),
          ea_contig.data_ptr<int16_t>(),
          eb_ptr,
          eb_len,
          static_cast<int>(eb_scalar),
          reinterpret_cast<__half*>(y16.data_ptr()),
          e_inv.data_ptr<int16_t>(),
          M, D, static_cast<int>(act_type), static_cast<int>(target_exp), stream),
      "epilogue_act_mul_pack_f32");
  return {y16, e_inv};
}

// ============================================================================
// Meta (FakeTensor) implementations
// ============================================================================

std::tuple<at::Tensor, at::Tensor> op_quantize_rows_meta(const at::Tensor& x, int64_t) {
  return {at::empty({x.size(0), x.size(1)}, x.options().dtype(at::kHalf)),
          at::empty({x.size(0)}, x.options().dtype(at::kShort))};
}

std::tuple<at::Tensor, at::Tensor> op_quantize_rows_folded_meta(
    const at::Tensor& x, const at::Tensor&, int64_t) {
  return {at::empty({x.size(0), x.size(1)}, x.options().dtype(at::kHalf)),
          at::empty({x.size(0)}, x.options().dtype(at::kShort))};
}

std::tuple<at::Tensor, at::Tensor> op_quantize_cols_meta(
    const at::Tensor& x, int64_t, const std::optional<at::Tensor>&) {
  return {at::empty({x.size(0), x.size(1)}, x.options().dtype(at::kHalf)),
          at::empty({x.size(1)}, x.options().dtype(at::kShort))};
}

at::Tensor op_epilogue_ldexp_meta(
    const at::Tensor& c_fp32,
    const at::Tensor&,
    const std::optional<at::Tensor>&,
    const std::optional<at::Tensor>&,
    double,
    double,
    int64_t) {
  return at::empty({c_fp32.size(0), c_fp32.size(1)}, c_fp32.options().dtype(at::kBFloat16));
}

at::Tensor op_head_amax_meta(const at::Tensor& x) {
  return at::empty({x.size(0), x.size(1)}, x.options().dtype(at::kFloat));
}

at::Tensor op_head_scale_cast_meta(const at::Tensor& x, const at::Tensor&, at::ScalarType out_dtype) {
  return at::empty(x.sizes(), x.options().dtype(out_dtype));
}

void op_sdpa_check_sticky_meta(
    const at::Tensor& amax_q,
    const at::Tensor& amax_k,
    const at::Tensor& eq,
    const at::Tensor& ek,
    at::Tensor sticky_flag,
    int64_t) {
  TORCH_CHECK(amax_k.sizes() == amax_q.sizes() &&
                  eq.sizes() == amax_q.sizes() &&
                  ek.sizes() == amax_q.sizes(),
              "sdpa_check_sticky: amax_q, amax_k, eq, and ek must have identical shapes");
  TORCH_CHECK(sticky_flag.numel() == 1,
              "sdpa_check_sticky: sticky_flag must have exactly 1 element");
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> op_pack_tensor_audit_meta(const at::Tensor& x, int64_t) {
  return {at::empty(x.sizes(), x.options().dtype(at::kHalf)),
          at::empty({1}, x.options().dtype(at::kShort)),
          at::empty({1}, x.options().dtype(at::kLong))};
}

std::tuple<at::Tensor, at::Tensor> op_pack_tensor_inplace_audit_meta(at::Tensor x_buf, int64_t) {
  return {at::empty({1}, x_buf.options().dtype(at::kShort)),
          at::empty({1}, x_buf.options().dtype(at::kLong))};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> op_pack_rows_audit_meta(const at::Tensor& x, int64_t) {
  return {at::empty({x.size(0), x.size(1)}, x.options().dtype(at::kHalf)),
          at::empty({x.size(0)}, x.options().dtype(at::kShort)),
          at::empty({1}, x.options().dtype(at::kLong))};
}

std::tuple<at::Tensor, at::Tensor> op_pack_rows_inplace_audit_meta(at::Tensor x_buf, int64_t) {
  return {at::empty({x_buf.size(0)}, x_buf.options().dtype(at::kShort)),
          at::empty({1}, x_buf.options().dtype(at::kLong))};
}

at::Tensor op_unpack_fp16_embedding_meta(
    const at::Tensor& w16, const at::Tensor&, const at::Tensor& indices, int64_t) {
  std::vector<int64_t> out_sizes(indices.sizes().begin(), indices.sizes().end());
  out_sizes.push_back(w16.size(1));
  return at::empty(out_sizes, w16.options().dtype(at::kBFloat16));
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> op_audit_groups_ro_meta(
    const at::Tensor& x, int64_t num_groups, int64_t) {
  return {at::empty({num_groups}, x.options().dtype(at::kShort)),
          at::empty({1}, x.options().dtype(at::kLong)),
          at::empty({1}, x.options().dtype(at::kFloat)),
          at::empty({1}, x.options().dtype(at::kInt))};
}

void op_convert_groups_inplace_meta(at::Tensor, const at::Tensor&) {}

at::Tensor op_quantize_rows_inplace_meta(
    at::Tensor buf, const std::optional<at::Tensor>&, int64_t) {
  return at::empty({buf.size(0)}, buf.options().dtype(at::kShort));
}

at::Tensor op_epilogue_ldexp_f32_meta(
    const at::Tensor& c_fp32,
    const at::Tensor&,
    const std::optional<at::Tensor>&,
    const std::optional<at::Tensor>&,
    double,
    int64_t) {
  return at::empty({c_fp32.size(0), c_fp32.size(1)}, c_fp32.options().dtype(at::kFloat));
}

std::tuple<at::Tensor, at::Tensor> op_fused_rmsnorm_pack_meta(
    const at::Tensor& x, const at::Tensor&, double, bool, int64_t) {
  return {at::empty({x.size(0), x.size(1)}, x.options().dtype(at::kHalf)),
          at::empty({x.size(0)}, x.options().dtype(at::kShort))};
}

std::tuple<at::Tensor, at::Tensor> op_fused_add_rmsnorm_pack_meta(
    const at::Tensor& x, at::Tensor, const at::Tensor&, double, bool, int64_t) {
  return {at::empty({x.size(0), x.size(1)}, x.options().dtype(at::kHalf)),
          at::empty({x.size(0)}, x.options().dtype(at::kShort))};
}

std::tuple<at::Tensor, at::Tensor> op_fused_act_mul_pack_meta(
    const at::Tensor& gate_up, int64_t, int64_t) {
  TORCH_CHECK(gate_up.size(1) % 2 == 0, "fused_act_mul_pack expects even width 2*D");
  return {at::empty({gate_up.size(0), gate_up.size(1) / 2}, gate_up.options().dtype(at::kHalf)),
          at::empty({gate_up.size(0)}, gate_up.options().dtype(at::kShort))};
}

std::tuple<at::Tensor, at::Tensor> op_epilogue_act_mul_pack_f32_meta(
    const at::Tensor& c_fp32,
    const at::Tensor&,
    const std::optional<at::Tensor>&,
    int64_t,
    int64_t,
    int64_t) {
  TORCH_CHECK(c_fp32.size(1) % 2 == 0, "epilogue_act_mul_pack_f32 expects even width 2*D");
  return {at::empty({c_fp32.size(0), c_fp32.size(1) / 2}, c_fp32.options().dtype(at::kHalf)),
          at::empty({c_fp32.size(0)}, c_fp32.options().dtype(at::kShort))};
}

}  // namespace
}  // namespace volta_bf16

// ============================================================================
// TORCH_LIBRARY registrations
// ============================================================================

TORCH_LIBRARY(volta_bf16, m) {
  m.def("quantize_rows(Tensor x, int target_exp=15) -> (Tensor, Tensor)");
  m.def("quantize_rows_folded(Tensor x, Tensor col_exp, int target_exp=15) -> (Tensor, Tensor)");
  m.def("quantize_cols(Tensor x, int target_exp=15, Tensor? row_exp=None) -> (Tensor, Tensor)");
  m.def("epilogue_ldexp(Tensor c_fp32, Tensor ea, Tensor? eb=None, Tensor? bias=None, float alpha=1.0, float beta=0.0, int eb_scalar=0) -> Tensor");
  m.def("head_amax(Tensor x) -> Tensor");
  m.def("head_scale_cast(Tensor x, Tensor exp_i32, ScalarType out_dtype) -> Tensor");
  m.def("sdpa_check_sticky(Tensor amax_q, Tensor amax_k, Tensor eq, Tensor ek, Tensor(a!) sticky_flag, int limit=30) -> ()");
  m.def("pack_tensor_audit(Tensor x, int target_exp=15) -> (Tensor, Tensor, Tensor)");
  m.def("pack_tensor_inplace_audit(Tensor(a!) x_buf, int target_exp=15) -> (Tensor, Tensor)");
  m.def("pack_rows_audit(Tensor x, int target_exp=15) -> (Tensor, Tensor, Tensor)");
  m.def("pack_rows_inplace_audit(Tensor(a!) x_buf, int target_exp=15) -> (Tensor, Tensor)");
  m.def("unpack_fp16_embedding(Tensor w16, Tensor exp_i16, Tensor indices, int padding_idx=-1) -> Tensor");
  m.def("audit_groups_ro(Tensor x, int num_groups, int target_exp=15) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("convert_groups_inplace(Tensor(a!) x_buf, Tensor ew_in) -> ()");
  m.def("quantize_rows_inplace(Tensor(a!) buf, Tensor? active_rows=None, int target_exp=15) -> Tensor");
  m.def("epilogue_ldexp_f32(Tensor c_fp32, Tensor ea, Tensor? eb=None, Tensor? bias=None, float alpha=1.0, int eb_scalar=0) -> Tensor");
  m.def("fused_rmsnorm_pack(Tensor x, Tensor weight, float eps=1e-6, bool unit_offset=False, int target_exp=15) -> (Tensor, Tensor)");
  m.def("fused_add_rmsnorm_pack(Tensor x, Tensor(a!) residual, Tensor weight, float eps=1e-6, bool unit_offset=False, int target_exp=15) -> (Tensor, Tensor)");
  m.def("fused_act_mul_pack(Tensor gate_up, int act_type=0, int target_exp=15) -> (Tensor, Tensor)");
  m.def("epilogue_act_mul_pack_f32(Tensor c_fp32, Tensor ea, Tensor? eb=None, int eb_scalar=0, int act_type=0, int target_exp=15) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(volta_bf16, CUDA, m) {
  m.impl("quantize_rows", &volta_bf16::quantize_rows_cuda);
  m.impl("quantize_rows_folded", &volta_bf16::quantize_rows_folded_cuda);
  m.impl("quantize_cols", &volta_bf16::quantize_cols_cuda);
  m.impl("epilogue_ldexp", &volta_bf16::op_epilogue_ldexp_cuda);
  m.impl("head_amax", &volta_bf16::head_amax_cuda);
  m.impl("head_scale_cast", &volta_bf16::head_scale_cast_cuda);
  m.impl("sdpa_check_sticky", &volta_bf16::op_sdpa_check_sticky_cuda);
  m.impl("pack_tensor_audit", &volta_bf16::op_pack_tensor_audit_cuda);
  m.impl("pack_tensor_inplace_audit", &volta_bf16::op_pack_tensor_inplace_audit_cuda);
  m.impl("pack_rows_audit", &volta_bf16::op_pack_rows_audit_cuda);
  m.impl("pack_rows_inplace_audit", &volta_bf16::op_pack_rows_inplace_audit_cuda);
  m.impl("unpack_fp16_embedding", &volta_bf16::op_unpack_fp16_embedding_cuda);
  m.impl("audit_groups_ro", &volta_bf16::op_audit_groups_ro_cuda);
  m.impl("convert_groups_inplace", &volta_bf16::op_convert_groups_inplace_cuda);
  m.impl("quantize_rows_inplace", &volta_bf16::op_quantize_rows_inplace_cuda);
  m.impl("epilogue_ldexp_f32", &volta_bf16::op_epilogue_ldexp_f32_cuda);
  m.impl("fused_rmsnorm_pack", &volta_bf16::op_fused_rmsnorm_pack_cuda);
  m.impl("fused_add_rmsnorm_pack", &volta_bf16::op_fused_add_rmsnorm_pack_cuda);
  m.impl("fused_act_mul_pack", &volta_bf16::op_fused_act_mul_pack_cuda);
  m.impl("epilogue_act_mul_pack_f32", &volta_bf16::op_epilogue_act_mul_pack_f32_cuda);
}

TORCH_LIBRARY_IMPL(volta_bf16, Meta, m) {
  m.impl("quantize_rows", &volta_bf16::op_quantize_rows_meta);
  m.impl("quantize_rows_folded", &volta_bf16::op_quantize_rows_folded_meta);
  m.impl("quantize_cols", &volta_bf16::op_quantize_cols_meta);
  m.impl("epilogue_ldexp", &volta_bf16::op_epilogue_ldexp_meta);
  m.impl("head_amax", &volta_bf16::op_head_amax_meta);
  m.impl("head_scale_cast", &volta_bf16::op_head_scale_cast_meta);
  m.impl("sdpa_check_sticky", &volta_bf16::op_sdpa_check_sticky_meta);
  m.impl("pack_tensor_audit", &volta_bf16::op_pack_tensor_audit_meta);
  m.impl("pack_tensor_inplace_audit", &volta_bf16::op_pack_tensor_inplace_audit_meta);
  m.impl("pack_rows_audit", &volta_bf16::op_pack_rows_audit_meta);
  m.impl("pack_rows_inplace_audit", &volta_bf16::op_pack_rows_inplace_audit_meta);
  m.impl("unpack_fp16_embedding", &volta_bf16::op_unpack_fp16_embedding_meta);
  m.impl("audit_groups_ro", &volta_bf16::op_audit_groups_ro_meta);
  m.impl("convert_groups_inplace", &volta_bf16::op_convert_groups_inplace_meta);
  m.impl("quantize_rows_inplace", &volta_bf16::op_quantize_rows_inplace_meta);
  m.impl("epilogue_ldexp_f32", &volta_bf16::op_epilogue_ldexp_f32_meta);
  m.impl("fused_rmsnorm_pack", &volta_bf16::op_fused_rmsnorm_pack_meta);
  m.impl("fused_add_rmsnorm_pack", &volta_bf16::op_fused_add_rmsnorm_pack_meta);
  m.impl("fused_act_mul_pack", &volta_bf16::op_fused_act_mul_pack_meta);
  m.impl("epilogue_act_mul_pack_f32", &volta_bf16::op_epilogue_act_mul_pack_f32_meta);
}

TORCH_LIBRARY_IMPL(aten, CUDA, m) {
  m.impl("mm", &volta_bf16::aten_mm_cuda);
  m.impl("mm.out", &volta_bf16::aten_mm_out_cuda);
  m.impl("addmm", &volta_bf16::aten_addmm_cuda);
  m.impl("addmm.out", &volta_bf16::aten_addmm_out_cuda);
  m.impl("bmm", &volta_bf16::aten_bmm_cuda);
  m.impl("bmm.out", &volta_bf16::aten_bmm_out_cuda);
  m.impl("baddbmm", &volta_bf16::aten_baddbmm_cuda);
  m.impl("baddbmm.out", &volta_bf16::aten_baddbmm_out_cuda);
}

// ============================================================================
// Pybind11 runtime control, introspection, & SWAR verification module
// ============================================================================

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("set_enabled", [](bool v) { volta_bf16::g_enabled.store(v, std::memory_order_release); });
  m.def("is_enabled", []() { return volta_bf16::g_enabled.load(std::memory_order_acquire); });
  m.def("set_force_all_gpus", [](bool v) { volta_bf16::g_force_all_gpus.store(v, std::memory_order_release); });
  m.def("set_config", [](int64_t cache_mb, int64_t chunk_mb, int64_t min_m,
                         int64_t skinny_max_m, int64_t narrow_dim, int64_t gemm_mode) {
    volta_bf16::g_cache_mb.store(cache_mb, std::memory_order_release);
    volta_bf16::g_chunk_mb.store(chunk_mb, std::memory_order_release);
    volta_bf16::g_min_m.store(min_m, std::memory_order_release);
    volta_bf16::g_skinny_max_m.store(skinny_max_m, std::memory_order_release);
    volta_bf16::g_narrow_dim.store(narrow_dim, std::memory_order_release);
    volta_bf16::g_gemm_mode.store(gemm_mode, std::memory_order_release);
    volta_bf16::g_cache.reset_budgets();
  });
  m.def("clear_cache", []() { volta_bf16::g_cache.clear(); });
  m.def("cache_info", [](int64_t device) {
    auto [entries, used, budget, ephem] = volta_bf16::g_cache.info(static_cast<int8_t>(device));
    py::dict d;
    d["entries"] = entries;
    d["used_bytes"] = used;
    d["budget_bytes"] = budget;
    d["ephemeral_bytes"] = ephem;
    return d;
  });
  m.def("get_stats", []() {
    py::dict d;
    d["gemm_tc_calls"] = volta_bf16::g_stats.gemm_tc_calls.load(std::memory_order_relaxed);
    d["gemm_sm75_fused_calls"] = volta_bf16::g_stats.gemm_sm75_fused_calls.load(std::memory_order_relaxed);
    d["gemm_skinny_fma_calls"] = volta_bf16::g_stats.gemm_skinny_fma_calls.load(std::memory_order_relaxed);
    d["gemm_fp32_narrow_calls"] = volta_bf16::g_stats.gemm_fp32_narrow_calls.load(std::memory_order_relaxed);
    d["gemm_native_passthrough_calls"] = volta_bf16::g_stats.gemm_native_passthrough_calls.load(std::memory_order_relaxed);
    d["bmm_tc_calls"] = volta_bf16::g_stats.bmm_tc_calls.load(std::memory_order_relaxed);
    d["cache_hits"] = volta_bf16::g_stats.cache_hits.load(std::memory_order_relaxed);
    d["cache_misses"] = volta_bf16::g_stats.cache_misses.load(std::memory_order_relaxed);
    d["cache_invalidations"] = volta_bf16::g_stats.cache_invalidations.load(std::memory_order_relaxed);
    d["cache_folded_hits"] = volta_bf16::g_stats.cache_folded_hits.load(std::memory_order_relaxed);
    d["ephemeral_hits"] = volta_bf16::g_stats.ephemeral_hits.load(std::memory_order_relaxed);
    d["n_chunked_calls"] = volta_bf16::g_stats.n_chunked_calls.load(std::memory_order_relaxed);
    return d;
  });
  m.def("reset_stats", []() { volta_bf16::g_stats.reset(); });
  m.def("verify_swar_unpack_cuda", []() {
    auto opts = at::TensorOptions().device(at::kCUDA);
    auto e4m3_h = at::empty({256}, opts.dtype(at::kHalf));
    auto e5m2_h = at::empty({256}, opts.dtype(at::kHalf));
    auto e2m1_h = at::empty({16}, opts.dtype(at::kHalf));
    auto e8m0_f = at::empty({256}, opts.dtype(at::kFloat));
    volta_bf16::check_cuda(
        volta_bf16::core::test_swar_unpack_tables(
            reinterpret_cast<__half*>(e4m3_h.data_ptr()),
            reinterpret_cast<__half*>(e5m2_h.data_ptr()),
            reinterpret_cast<__half*>(e2m1_h.data_ptr()),
            e8m0_f.data_ptr<float>(),
            c10::cuda::getCurrentCUDAStream().stream()),
        "verify_swar_unpack_cuda");
    return std::make_tuple(e4m3_h, e5m2_h, e2m1_h, e8m0_f);
  });
  m.def("verify_format_bf16_helpers_cuda", [](
      const at::Tensor& ldexp_in,
      const at::Tensor& ldexp_exp,
      const at::Tensor& vec_in,
      const at::Tensor& target_exps,
      const std::optional<at::Tensor>& f32_pair_bits) {
    TORCH_CHECK(ldexp_in.is_cuda() && ldexp_in.scalar_type() == at::kFloat && ldexp_in.dim() == 1,
                "verify_format_bf16_helpers_cuda: ldexp_in must be 1D CUDA float32");
    TORCH_CHECK(ldexp_exp.is_cuda() && ldexp_exp.device() == ldexp_in.device() &&
                    ldexp_exp.scalar_type() == at::kInt && ldexp_exp.sizes() == ldexp_in.sizes(),
                "verify_format_bf16_helpers_cuda: ldexp_exp must match ldexp_in as CUDA int32");
    TORCH_CHECK(vec_in.is_cuda() && vec_in.device() == ldexp_in.device() &&
                    vec_in.scalar_type() == at::kBFloat16 && vec_in.dim() == 2 && vec_in.size(1) == 8,
                "verify_format_bf16_helpers_cuda: vec_in must be [N, 8] CUDA bfloat16");
    TORCH_CHECK(target_exps.is_cuda() && target_exps.device() == ldexp_in.device() &&
                    target_exps.scalar_type() == at::kInt && target_exps.dim() == 1 &&
                    target_exps.size(0) == vec_in.size(0),
                "verify_format_bf16_helpers_cuda: target_exps must be [N] CUDA int32");
    c10::cuda::CUDAGuard device_guard(ldexp_in.device());
    auto li = ldexp_in.contiguous();
    auto le = ldexp_exp.contiguous();
    auto vi = vec_in.contiguous();
    auto te = target_exps.contiguous();
    const int64_t n_ldexp = li.size(0);
    const int64_t n_vec = vi.size(0);
    auto opts = li.options();
    auto ldexp_out = at::empty({n_ldexp}, opts.dtype(at::kFloat));
    auto fast_ldexp_out = at::empty({n_ldexp}, opts.dtype(at::kFloat));
    auto out_fp16 = at::empty({n_vec, 8}, opts.dtype(at::kHalf));
    auto out_exp = at::empty({n_vec}, opts.dtype(at::kShort));
    auto out_inv_s = at::empty({n_vec}, opts.dtype(at::kFloat));
    auto out_max_abs = at::empty({n_vec}, opts.dtype(at::kInt));
    auto out_packed = at::empty({n_vec}, opts.dtype(at::kInt));
    at::Tensor pair_c;
    const uint32_t* pair_in_ptr = nullptr;
    int64_t n_pairs = 0;
    if (f32_pair_bits.has_value() && f32_pair_bits->defined()) {
      TORCH_CHECK(f32_pair_bits->is_cuda() && f32_pair_bits->device() == ldexp_in.device() &&
                      f32_pair_bits->scalar_type() == at::kInt && f32_pair_bits->dim() == 2 &&
                      f32_pair_bits->size(1) == 2,
                  "verify_format_bf16_helpers_cuda: f32_pair_bits must be [P, 2] CUDA int32");
      pair_c = f32_pair_bits->contiguous();
      pair_in_ptr = reinterpret_cast<const uint32_t*>(pair_c.data_ptr<int32_t>());
      n_pairs = pair_c.size(0);
    }
    auto out_bf16x2 = at::empty({n_pairs}, opts.dtype(at::kInt));
    volta_bf16::check_cuda(
        volta_bf16::core::test_format_bf16_helpers(
            li.data_ptr<float>(),
            le.data_ptr<int32_t>(),
            ldexp_out.data_ptr<float>(),
            fast_ldexp_out.data_ptr<float>(),
            n_ldexp,
            reinterpret_cast<const __nv_bfloat16*>(vi.data_ptr()),
            te.data_ptr<int32_t>(),
            reinterpret_cast<__half*>(out_fp16.data_ptr()),
            out_exp.data_ptr<int16_t>(),
            out_inv_s.data_ptr<float>(),
            reinterpret_cast<uint32_t*>(out_max_abs.data_ptr<int32_t>()),
            reinterpret_cast<uint32_t*>(out_packed.data_ptr<int32_t>()),
            n_vec,
            pair_in_ptr,
            reinterpret_cast<uint32_t*>(out_bf16x2.data_ptr<int32_t>()),
            n_pairs,
            c10::cuda::getCurrentCUDAStream().stream()),
        "verify_format_bf16_helpers_cuda");
    return std::make_tuple(
        ldexp_out, fast_ldexp_out, out_fp16, out_exp, out_inv_s, out_max_abs, out_packed, out_bf16x2);
  }, py::arg("ldexp_in"), py::arg("ldexp_exp"), py::arg("vec_in"), py::arg("target_exps"),
     py::arg("f32_pair_bits") = std::nullopt);
  m.def("epilogue_ldexp_f32_out", [](
      const at::Tensor& c_fp32,
      const at::Tensor& ea,
      const std::optional<at::Tensor>& eb,
      const std::optional<at::Tensor>& bias,
      at::Tensor out,
      double alpha,
      int64_t eb_scalar) {
    TORCH_CHECK(c_fp32.is_cuda() && c_fp32.scalar_type() == at::kFloat && c_fp32.dim() == 2,
                "epilogue_ldexp_f32_out expects 2D CUDA float32 c_fp32");
    TORCH_CHECK(c_fp32.is_contiguous(),
                "epilogue_ldexp_f32_out requires contiguous c_fp32");
    TORCH_CHECK(out.is_cuda() && out.device() == c_fp32.device() &&
                    out.scalar_type() == at::kFloat && out.dim() == 2 &&
                    out.sizes() == c_fp32.sizes(),
                "epilogue_ldexp_f32_out expects 2D CUDA float32 out matching c_fp32 shape");
    TORCH_CHECK(!out.requires_grad(), "epilogue_ldexp_f32_out does not allow requires_grad=True out");
    const int64_t M = c_fp32.size(0);
    const int64_t Nc = c_fp32.size(1);
    TORCH_CHECK(out.stride(0) >= 0 && out.stride(1) >= 0,
                "epilogue_ldexp_f32_out expects non-negative strides for out");
    if (M > 0 && Nc > 0) {
      const int64_t os0 = out.stride(0);
      const int64_t os1 = out.stride(1);
      const bool out_internal_overlap =
          (at::has_internal_overlap(out) == at::MemOverlap::Yes) ||
          (M > 1 && os0 == 0) || (Nc > 1 && os1 == 0) ||
          (M > 1 && Nc > 1 && os0 < Nc * os1 && os1 < M * os0);
      TORCH_CHECK(!out_internal_overlap,
                  "epilogue_ldexp_f32_out does not allow internal memory overlap in out");
      const bool same_ptr = (c_fp32.data_ptr() == out.data_ptr());
      const uintptr_t c_lo = reinterpret_cast<uintptr_t>(c_fp32.data_ptr<float>());
      const uintptr_t c_hi = c_lo + static_cast<size_t>(M) * static_cast<size_t>(Nc) * sizeof(float);
      const uintptr_t o_lo = reinterpret_cast<uintptr_t>(out.data_ptr<float>());
      const size_t o_span =
          static_cast<size_t>(M - 1) * static_cast<size_t>(os0) +
          static_cast<size_t>(Nc - 1) * static_cast<size_t>(os1) + 1u;
      const uintptr_t o_hi = o_lo + o_span * sizeof(float);
      const bool bytes_overlap = (c_lo < o_hi && o_lo < c_hi);
      const auto ov_status = at::get_overlap_status(c_fp32, out);
      const bool aten_overlap =
          (ov_status == at::MemOverlapStatus::Full || ov_status == at::MemOverlapStatus::Partial);
      if (same_ptr || bytes_overlap || aten_overlap) {
        TORCH_CHECK(same_ptr && c_fp32.is_contiguous() && out.is_contiguous() &&
                        c_fp32.strides() == out.strides(),
                    "epilogue_ldexp_f32_out: overlapping c_fp32 and out must be identical "
                    "contiguous tensors with matching data_ptr, sizes, and strides");
      }
    }
    c10::cuda::CUDAGuard device_guard(c_fp32.device());
    TORCH_CHECK(ea.is_cuda() && ea.device() == c_fp32.device() && ea.scalar_type() == at::kShort &&
                    ea.dim() == 1 && ea.size(0) == M,
                "epilogue_ldexp_f32_out: ea must be 1D int16 CUDA tensor with length M");
    const bool has_eb = eb.has_value() && eb->defined();
    TORCH_CHECK(!(has_eb && eb_scalar != 0),
                "epilogue_ldexp_f32_out: eb and non-zero eb_scalar are mutually exclusive");
    volta_bf16::check_eb_scalar(eb_scalar, "epilogue_ldexp_f32_out");
    at::Tensor eb_c;
    const int16_t* eb_ptr = nullptr;
    bool eb_is_scalar = false;
    if (has_eb) {
      TORCH_CHECK(eb->is_cuda() && eb->device() == c_fp32.device() &&
                      eb->scalar_type() == at::kShort && eb->dim() == 1 &&
                      (eb->size(0) == 1 || eb->size(0) == Nc),
                  "epilogue_ldexp_f32_out: eb must be 1D int16 CUDA tensor with length 1 or Nc");
      eb_is_scalar = (eb->size(0) == 1);
      eb_c = eb->contiguous();
      eb_ptr = eb_c.data_ptr<int16_t>();
    }
    at::Tensor bias_c;
    const __nv_bfloat16* bias_bf16_ptr = nullptr;
    const float* bias_f32_ptr = nullptr;
    if (bias.has_value() && bias->defined()) {
      TORCH_CHECK(bias->is_cuda() && bias->device() == c_fp32.device() &&
                      bias->dim() == 1 && bias->size(0) == Nc &&
                      (bias->scalar_type() == at::kBFloat16 || bias->scalar_type() == at::kFloat),
                  "epilogue_ldexp_f32_out: bias must be 1D bf16 or fp32 CUDA tensor with length Nc");
      bias_c = bias->contiguous();
      if (bias_c.scalar_type() == at::kBFloat16) {
        bias_bf16_ptr = reinterpret_cast<const __nv_bfloat16*>(bias_c.data_ptr());
      } else {
        if (M > 0 && Nc > 0 &&
            at::get_overlap_status(bias_c, out) != at::MemOverlapStatus::No) {
          bias_c = bias_c.clone();
        }
        bias_f32_ptr = bias_c.data_ptr<float>();
      }
    }
    auto ea_c = ea.contiguous();
    volta_bf16::check_cuda(
        volta_bf16::core::epilogue_ldexp_2d_f32(
            c_fp32.data_ptr<float>(),
            ea_c.data_ptr<int16_t>(),
            eb_ptr,
            bias_bf16_ptr,
            bias_f32_ptr,
            out.data_ptr<float>(),
            M, Nc, out.stride(0), out.stride(1),
            static_cast<float>(alpha),
            c10::cuda::getCurrentCUDAStream().stream(),
            static_cast<int>(eb_scalar),
            eb_is_scalar),
        "epilogue_ldexp_f32_out");
    if (auto* impl = out.unsafeGetTensorImpl()) {
      impl->bump_version();
    }
    return out;
  });
}
