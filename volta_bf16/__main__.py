"""Self-check, zero-sync validation, and quick benchmark CLI (`python -m volta_bf16`)."""

from __future__ import annotations

import time

import torch
import torch.nn.functional as F

import volta_bf16


def _bench(fn, warmup: int = 5, iters: int = 20) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def main() -> None:
    print(f"volta-bf16 {volta_bf16.__version__} | PyTorch {torch.__version__} | CUDA {torch.version.cuda}")
    if not torch.cuda.is_available():
        print("CUDA not available; CPU reference ops only.")
        return

    dev = torch.cuda.current_device()
    name = torch.cuda.get_device_name(dev)
    cap = torch.cuda.get_device_capability(dev)
    print(f"GPU[{dev}]: {name} (sm_{cap[0]}{cap[1]}) | supported={volta_bf16.is_supported_gpu(dev)}")
    print(f"C++ extension available: {volta_bf16._ext.available()}")

    M, K, N = 1024, 3584, 3584
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(N, device="cuda", dtype=torch.bfloat16)

    t_native = _bench(lambda: F.linear(x, w, b))
    with volta_bf16.enabled(force=True):
        # Verify zero host sync on hot path
        y_warm = F.linear(x, w, b)
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            y_nosync = F.linear(x, w, b)
            sync_ok = True
        finally:
            torch.cuda.set_sync_debug_mode("default")
        t_vbf = _bench(lambda: F.linear(x, w, b))
        st = volta_bf16.stats()

    ref = F.linear(x.float(), w.float(), b.float()).bfloat16()
    max_diff = (y_nosync.float() - ref.float()).abs().max().item()
    tf_native = 2 * M * N * K / (t_native * 1e-3) / 1e12
    tf_vbf = 2 * M * N * K / (t_vbf * 1e-3) / 1e12
    print(f"GEMM {M}x{K}x{N}: native={t_native:.3f} ms ({tf_native:.2f} TF) | "
          f"volta-bf16={t_vbf:.3f} ms ({tf_vbf:.2f} TF) | speedup={t_native / t_vbf:.2f}x")
    print(f"max_abs_diff vs FP32->BF16={max_diff:.4g} | zero_sync_check={'PASS' if sync_ok else 'FAIL'}")
    print(f"stats={st}")
    _ = y_warm


if __name__ == "__main__":
    main()
