# volta-bf16

Fast, zero-sync BF16 training and inference on GPUs with FP16-only Tensor Cores (**NVIDIA Volta `sm_70` / Tesla V100** and **Turing `sm_75` / RTX 20xx, T4**).

## Architecture (v2)

- **ATen CUDA Dispatch Overrides (`TORCH_LIBRARY_IMPL(aten, CUDA)`)**: Intercepts `mm`, `mm.out`, `addmm`, `addmm.out`, `bmm`, `bmm.out`, `baddbmm`, and `baddbmm.out` directly in C++. Automatically accelerates `F.linear` forward and backward (including frozen-weight `dX`), `torch.matmul`, `einsum`, `torch.autocast("cuda", dtype=torch.bfloat16)`, `torch.inference_mode()`, and `torch.compile(backend="aot_eager")` with zero hand-written Linear autograd functions and zero per-op Python overhead.
- **Exact Signed Integer Exponents (`int16` E8M0) + `ldexpf`**: Finite-only `amax` reduction with exact IEEE `frexp`/`ldexpf` scaling covers the entire finite BF16 range (including subnormals down to `2^-133` and values `>= 2^126`), preserves NaN/Inf semantics naturally, and eliminates all host synchronizations on the Linear hot path (passes `torch.cuda.set_sync_debug_mode("error")` and CUDA Graph capture).
- **Direct `cublasGemmEx(16F x 16F -> 32F)` + N-Chunked Workspace**: Calls cuBLAS FP16 Tensor Cores with FP32 accumulation directly, natively handles transposed layouts without `.t().contiguous()`, and tiles large output projections (e.g., `lm_head`) to cap peak FP32 workspace (default `128 MiB`).
- **Static Admission Weight Cache + Contraction-Axis Folding**: Version-counter-invalidated static admission cache (auto-budgeted, no LRU thrashing). When a cached weight's scaled axis matches the contraction axis (e.g., backward `dX = dY @ W`), its integer exponents are folded directly into `dY` so `W` is never re-quantized.
- **Small-M & Narrow-Layer Routing**: `M == 1` passes through to native `at::cuda::<op>`, `2 <= M <= 32` uses a zero-quantization BF16xBF16 FP32-FMA skinny kernel, ultra-narrow layers (e.g., LoRA) use FP32 SGEMM, and Turing `sm_75` (`M >= 256`) optionally uses a fused `mma.m16n8k8` kernel.
- **Scaled Memory-Efficient SDPA**: Per-KV-group complementary `Q * 2^a / K * 2^-a` scaling, zero-sync GPU sticky-flag async downgrade to FP32 Memory-Efficient SDPA when `eq + ek > 30`, stride-0 broadcast-preserving mask padding, and balanced training V scaling (`v_exp = 6` train / `13` infer).
- **Coverage Auditor**: Offline `volta_bf16.audit()` (`TorchDispatchMode`) reports any unhandled BF16 CUDA compute ops sorted by GPU time.

## Quick Start

```python
import volta_bf16

volta_bf16.enable()          # Global enable (C++ ATen CUDA overrides + SDPA hook)
# ... run any PyTorch / HuggingFace BF16 training or inference ...
print(volta_bf16.stats())
volta_bf16.disable()
```

Or zero-intrusion via environment variable after installing the `.pth` hook (`volta_bf16.install_pth()`):

```bash
VOLTA_BF16=1 python train.py
```

## Configuration Environment Variables

| Variable | Default | Description |
|---|---|---|
| `VOLTA_BF16` | `0` | Auto-enable via `.pth` hook when `1` |
| `VOLTA_BF16_FORCE` | `0` | Allow enabling on non-`sm_7x` GPUs |
| `VOLTA_BF16_CACHE_MB` | `auto` | Static weight cache budget (`auto`, `0`, or MiB) |
| `VOLTA_BF16_CHUNK_MB` | `128` | Max FP32 GEMM scratch workspace per chunk (MiB) |
| `VOLTA_BF16_MIN_M` | `2` | Minimum `M` intercepted (`M=1` uses native kernel) |
| `VOLTA_BF16_SKINNY_MAX_M` | `32` | Max `M` for zero-quantization BF16xBF16 FMA kernel |
| `VOLTA_BF16_NARROW_DIM` | `64` | Threshold below which narrow GEMMs use FP32 SGEMM |
| `VOLTA_BF16_GEMM` | `auto` | `auto`, `cublas`, or `sm75_fused` |
| `VOLTA_BF16_ATTN_CHECK` | `1` | Overflow retry + FP32 mem-eff fallback in SDPA backward |

> **Platform note:** CUDA 13 removed Volta (`sm_70`) support. Builds for Tesla V100 require CUDA 12.x (`sm_70 + sm_75`), while CUDA 13 builds target Turing (`sm_75`).
