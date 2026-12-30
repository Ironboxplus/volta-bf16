"""V100 / 2080 Ti shape benchmark & Stage 3b CUTLASS upper-bound experiment.

Measures native BF16, cuBLAS FP16->FP16 (fusion lower bound), cuBLAS FP16->FP32,
and volta-bf16 (uncached & cached) across Dream-7B, ModernBERT-base (K=768, 1152),
LLaMA-7B, small-M (1..32) skinny GEMMs, LoRA narrow layers, and SDPA.

Decision rule (from Plan v2 / R1 review §3.4):
  - If (volta_v2 / cuBLAS_fp16) <= 1.10: Stage 3b CUTLASS fusion has <=10% ceiling -> skip.
  - If (volta_v2 / cuBLAS_fp16) > 1.15 on target K<=1152 shapes: candidate for Stage 3b fusion.
"""

from __future__ import annotations

import argparse
import json

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

import volta_bf16


def _time_cuda_ms(fn, warmup: int = 8, iters: int = 30) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        fn()
    ev1.record()
    torch.cuda.synchronize()
    return ev0.elapsed_time(ev1) / iters


def bench_gemm_shape(label: str, M: int, K: int, N: int, iters: int = 30) -> dict:
    x_bf = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    w_bf = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)
    x_h = x_bf.half()
    w_h = w_bf.half()
    flops = 2.0 * M * N * K

    volta_bf16.disable()
    t_native = _time_cuda_ms(lambda: F.linear(x_bf, w_bf), iters=iters)
    t_fp16 = _time_cuda_ms(lambda: F.linear(x_h, w_h), iters=iters)

    volta_bf16.clear_cache()
    with volta_bf16.enabled(force=True, cache_mb=0):
        t_v2_nocache = _time_cuda_ms(lambda: F.linear(x_bf, w_bf), iters=iters)

    volta_bf16.clear_cache()
    with volta_bf16.enabled(force=True, cache_mb=512):
        # Warm cache
        _ = F.linear(x_bf, w_bf)
        t_v2_cached = _time_cuda_ms(lambda: F.linear(x_bf, w_bf), iters=iters)

    def tf(ms: float) -> float:
        return flops / (ms * 1e-3) / 1e12

    return {
        "label": label,
        "M": M,
        "K": K,
        "N": N,
        "native_ms": round(t_native, 4),
        "native_tf": round(tf(t_native), 2),
        "fp16_ms": round(t_fp16, 4),
        "fp16_tf": round(tf(t_fp16), 2),
        "v2_nocache_ms": round(t_v2_nocache, 4),
        "v2_nocache_tf": round(tf(t_v2_nocache), 2),
        "v2_cached_ms": round(t_v2_cached, 4),
        "v2_cached_tf": round(tf(t_v2_cached), 2),
        "speedup_cached_vs_native": round(t_native / t_v2_cached, 2),
        "speedup_nocache_vs_native": round(t_native / t_v2_nocache, 2),
        "ratio_v2_cached_over_fp16": round(t_v2_cached / t_fp16, 3),
        "ratio_v2_nocache_over_fp16": round(t_v2_nocache / t_fp16, 3),
    }


def bench_sdpa_shape(label: str, B: int, H: int, S: int, D: int, is_causal: bool = False) -> dict:
    q = torch.randn(B, H, S, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(B, H, S, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(B, H, S, D, device="cuda", dtype=torch.bfloat16)
    qh, kh, vh = q.half(), k.half(), v.half()
    qf, kf, vf = q.float(), k.float(), v.float()

    volta_bf16.disable()
    t_native = _time_cuda_ms(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=is_causal), warmup=3, iters=10)
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        t_fp16 = _time_cuda_ms(lambda: F.scaled_dot_product_attention(qh, kh, vh, is_causal=is_causal), warmup=3, iters=10)
        t_fp32_eff = _time_cuda_ms(lambda: F.scaled_dot_product_attention(qf, kf, vf, is_causal=is_causal), warmup=3, iters=10)
    with volta_bf16.enabled(force=True):
        t_v2 = _time_cuda_ms(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=is_causal), warmup=3, iters=10)

    return {
        "label": label,
        "B": B,
        "H": H,
        "S": S,
        "D": D,
        "native_bf16_math_ms": round(t_native, 3),
        "fp32_mem_eff_ms": round(t_fp32_eff, 3),
        "fp16_mem_eff_ms": round(t_fp16, 3),
        "volta_bf16_ms": round(t_v2, 3),
        "speedup_vs_native": round(t_native / t_v2, 2),
        "ratio_vs_fp16": round(t_v2 / t_fp16, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark volta-bf16 v2 shapes & Stage 3b upper bound.")
    parser.add_argument("--json-out", type=str, default=None)
    parser.add_argument("--iters", type=int, default=25)
    args = parser.parse_args()

    dev = torch.cuda.current_device()
    name = torch.cuda.get_device_name(dev)
    cap = torch.cuda.get_device_capability(dev)
    print(f"Device: {name} (sm_{cap[0]}{cap[1]}) | PyTorch {torch.__version__} | CUDA {torch.version.cuda}")

    shapes = [
        # Dream-7B shapes (M=512 & M=2048)
        ("Dream-7B q_proj M=512", 512, 3584, 3584),
        ("Dream-7B gate_proj M=512", 512, 3584, 18944),
        ("Dream-7B down_proj M=512", 512, 18944, 3584),
        ("Dream-7B q_proj M=2048", 2048, 3584, 3584),
        ("Dream-7B down_proj M=2048", 2048, 18944, 3584),
        ("Dream-7B lm_head M=512", 512, 3584, 152064),
        # ModernBERT-base shapes (K=768, 1152 — Stage 3b fusion candidates!)
        ("ModernBERT Wqkv M=2048", 2048, 768, 2304),
        ("ModernBERT Wo M=2048", 2048, 768, 768),
        ("ModernBERT MLP_out M=2048", 2048, 1152, 768),
        ("ModernBERT Wqkv M=4096", 4096, 768, 2304),
        # LLaMA-7B shapes
        ("LLaMA-7B q_proj M=2048", 2048, 4096, 4096),
        ("LLaMA-7B down_proj M=2048", 2048, 11008, 4096),
        # Small-M decode / microbatch sweep
        ("Small-M Dream q M=1", 1, 3584, 3584),
        ("Small-M Dream q M=2", 2, 3584, 3584),
        ("Small-M Dream q M=4", 4, 3584, 3584),
        ("Small-M Dream q M=8", 8, 3584, 3584),
        ("Small-M Dream q M=16", 16, 3584, 3584),
        ("Small-M Dream q M=32", 32, 3584, 3584),
        ("Small-M Dream q M=64", 64, 3584, 3584),
        # LoRA narrow dim
        ("LoRA-r16 M=2048", 2048, 3584, 16),
    ]

    gemm_results = []
    print("\n=== GEMM Shapes & Stage 3b Upper-Bound Ratio (v2_cached / cuBLAS_fp16) ===")
    print(
        f"{'Shape':<28} {'Native':>12} {'FP16':>12} {'v2(nocache)':>13} {'v2(cached)':>13} "
        f"{'Spd(c)':>7} {'Spd(nc)':>8} {'v2/FP16':>8}"
    )
    for label, M, K, N in shapes:
        r = bench_gemm_shape(label, M, K, N, iters=args.iters)
        gemm_results.append(r)
        print(
            f"{label:<28} {r['native_tf']:>6.1f}TF({r['native_ms']:>5.2f}) "
            f"{r['fp16_tf']:>6.1f}TF({r['fp16_ms']:>5.2f}) "
            f"{r['v2_nocache_tf']:>6.1f}TF({r['v2_nocache_ms']:>5.2f}) "
            f"{r['v2_cached_tf']:>6.1f}TF({r['v2_cached_ms']:>5.2f}) "
            f"{r['speedup_cached_vs_native']:>6.2f}x {r['speedup_nocache_vs_native']:>7.2f}x "
            f"{r['ratio_v2_cached_over_fp16']:>7.3f}"
        )

    sdpa_shapes = [
        ("SDPA Dream S=512", 1, 28, 512, 128, False),
        ("SDPA Dream S=1024", 1, 28, 1024, 128, False),
        ("SDPA Dream S=2048", 1, 28, 2048, 128, False),
        ("SDPA Causal S=2048", 1, 32, 2048, 128, True),
    ]
    sdpa_results = []
    print("\n=== SDPA Forward Latency ===")
    print(f"{'Shape':<22} {'Native(BF16)':>13} {'FP32-Eff':>10} {'FP16-Eff':>10} {'v2(BF16)':>10} {'Speedup':>8} {'v2/FP16':>8}")
    for label, B, H, S, D, causal in sdpa_shapes:
        r = bench_sdpa_shape(label, B, H, S, D, is_causal=causal)
        sdpa_results.append(r)
        print(
            f"{label:<22} {r['native_bf16_math_ms']:>10.3f} ms {r['fp32_mem_eff_ms']:>7.3f} ms "
            f"{r['fp16_mem_eff_ms']:>7.3f} ms {r['volta_bf16_ms']:>7.3f} ms "
            f"{r['speedup_vs_native']:>7.2f}x {r['ratio_vs_fp16']:>7.3f}"
        )

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump({"device": name, "cap": list(cap), "gemm": gemm_results, "sdpa": sdpa_results}, f, indent=2)


if __name__ == "__main__":
    main()
