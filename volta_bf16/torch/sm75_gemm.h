#pragma once

#include <ATen/ATen.h>
#include <optional>

namespace volta_bf16 {

// Turing (sm_75) fused BF16 x FP16 -> BF16 GEMM using mma.m16n8k8 + int16 ldexpf.
bool sm75_fused_gemm_available(
    const at::Tensor& a,
    const at::Tensor& w16_nk,
    const at::Tensor& out,
    const std::optional<at::Tensor>& bias,
    float alpha,
    float beta);

void sm75_fused_gemm_cuda(
    const at::Tensor& a,
    const at::Tensor& ea,
    const at::Tensor& w16_nk,
    const at::Tensor& eb,
    const std::optional<at::Tensor>& bias,
    at::Tensor& out,
    float beta);

}  // namespace volta_bf16
