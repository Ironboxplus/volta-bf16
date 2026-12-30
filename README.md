# volta-bf16

Fast, zero-sync BF16 training and inference on GPUs with FP16-only Tensor Cores (**NVIDIA Volta `sm_70` / Tesla V100** and **Turing `sm_75` / RTX 20xx, T4**), matching native BF16 dynamic range and accuracy without FP16 overflow/clamping collapse.

## Verified Highlights (Physical Tesla V100-SXM2-16GB, `v0.2.0`)

- **Dense GEMM (`4096³` / 7B shapes)**: `58.7–77.7 TFLOPS` (**`7.2×–10.2×`** vs PyTorch emulated BF16; **90%–94%** of raw cuBLAS FP16 ceiling).
- **Small-M (`M = 2..8`)**: Zero-quantization BF16×BF16 FP32-FMA skinny kernel hits **`8.5×–15.2×`** (faster than cuBLAS FP16 at `M=2, 4`).
- **Bidirectional / Causal SDPA (`S = 2048`)**: **`4.11×–7.94×`** speedup and **17× lower peak VRAM** (`4.94 GB → 0.29 GB` at `B=4, H=28, S=2048, D=128`).
- **Real HuggingFace Models (V100-16GB)**:
  - **`Dream-v0-Instruct-7B`** (`cache=0, chunk=64MB`): Forward **`4.62×`** (`844.5 → 182.9 ms`), peak VRAM **`14.61 GiB`** (weights `14.23 GiB`), KL **`1.365e-03`**, Top-1 **`96.68%`**, live in-place `weight.add_` invalidation, frozen-backbone `u_params` backward **`1.95×`** (`grad_cos = 0.9932`).
  - **`ModernBERT-base`**: Forward **`2.51×`**, Training **`2.25×`** (`288.6 → 128.2 ms/step`, `grad_cos = 0.9897`).
  - **`Qwen3-0.6B`**: Forward **`1.68×`**, KL vs FP32 **`4.34e-04`** (better than emulated BF16 `4.61e-04`).
- **Accuracy vs Clamped FP16 (`±65504`)**: On `1e6..1e20` outliers, `1e-8..1e-35` tiny gradients, T5 `4e5×` channels, and `2^-130 × 2^125` subnormals, `volta-bf16` matches native BF16 (`~2.88e-03` rel L2 vs FP64, **0 NaN/Inf**) where clamped FP16 suffers `88%–100%` error and naive FP16 explodes.
- **Zero-Sync & CUDA Graph Safe**: Passes `torch.cuda.set_sync_debug_mode("error")` (Linear fwd+bwd, BMM, SDPA fwd) and full Transformer Block CUDA Graph capture & replay; **0 register spills** across all CUDA kernels.

## Quick Start

```bash
# Build C++/CUDA extension (CUDA 12.x builds sm_70 + sm_75; CUDA 13+ builds sm_75 only)
VOLTA_BF16_BUILD_EXT=1 pip install --no-build-isolation -e .

# Self-check (prints TFLOPS, accuracy, zero-sync verification)
python -m volta_bf16
```

### Zero-Intrusion Usage (No Experiment Code Edits)

```bash
# Install .pth startup hook once
python -c "import volta_bf16; volta_bf16.install_pth()"

# Enable for any unmodified PyTorch / HuggingFace / training / eval script
VOLTA_BF16=1 python your_script.py

# Or launch directly without installing .pth
volta-bf16-run python your_script.py
```

### Scoped Python API

```python
import volta_bf16

with volta_bf16.enabled():
    out = model(**inputs)
    loss.backward()

print(volta_bf16.stats())
```

### Coverage Auditor (Offline Diagnostic)

```python
import volta_bf16

with volta_bf16.enabled(), volta_bf16.audit() as auditor:
    out = model(**inputs)
print(auditor.report())
```

## Architecture Summary (v2)

- **L0 C++/CUDA Core (`volta_bf16/csrc/`)**: Exact signed `int16` exponent (`E8M0`) finite-only quantizers + IEEE `ldexpf`, direct `cublasGemmEx(16F × 16F → 32F)` with streaming N/K-chunking (caps FP32 scratch ≤ `128 MiB`), static admission weight cache (`(storage, offset, shape, strides, version)`) with contraction-axis exponent folding for backward `dX`, small-M (`2..8`) BF16×BF16 FP32-FMA skinny kernel, narrow-dim FP32 SGEMM routing (LoRA), and fused `gemm_sm75.cu` (`sm_75`, `M ≥ 256`).
- **L1 ATen CUDA Dispatch Overrides**: `TORCH_LIBRARY_IMPL(aten, CUDA)` intercepts `mm`, `addmm`, `bmm`, `baddbmm` (+ `.out` variants) with zero-recursion `at::cuda::<op>` fallback — automatically covering `F.linear` fwd+bwd, `matmul`, `einsum`, `autocast(bf16)`, `inference_mode`, and `torch.compile(aot_eager)` without hand-written Linear autograd functions.
- **Scaled Memory-Efficient SDPA (`volta_bf16/attention.py`, `sdpa_hook.py`)**: Per-KV-group $Q\cdot 2^a / K\cdot 2^{-a}$ + balanced $V$ scaling (`v_exp=13` infer / `6` train), zero-sync GPU sticky-flag async downgrade to FP32 Memory-Efficient SDPA when `eq + ek > 30`, stride-0 broadcast-preserving mask padding, and backward overflow retry / FP32 fallback.

## Documentation & Handoff Index

- [docs/RESEARCH_AND_DESIGN.md](docs/RESEARCH_AND_DESIGN.md) — Prior-art survey, interception-layer trade-offs, mathematical precision bounds, and full v2 architecture.
- [docs/ADVERSARIAL_REVIEW_AND_JOURNAL.md](docs/ADVERSARIAL_REVIEW_AND_JOURNAL.md) — Adversarial review findings, P0/P1 fixes, rejected directions, bug chronicle, and CI/V100 verification log.
- [docs/BENCHMARKS_AND_ACCURACY.md](docs/BENCHMARKS_AND_ACCURACY.md) — Full V100/2080 Ti baselines, 30+ accuracy scenarios vs FP16 clamp, Volta truncation bias sweep, real HF models, and Stage 3b fusion upper-bound data.
- [docs/VLLM_V100_INTEGRATION_ROADMAP.md](docs/VLLM_V100_INTEGRATION_ROADMAP.md) — Integration blueprint for evolving `vllm-v100`'s DLM/LLM kernels to BF16-native `(fp16, E8M0)` execution and multi-ABI wheel matrix.

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `VOLTA_BF16` | `0` | Enable automatically on startup when `.pth` hook is installed |
| `VOLTA_BF16_CACHE_MB` | `auto` | Static admission weight cache budget (`auto`, `0`, or MiB) |
| `VOLTA_BF16_CHUNK_MB` | `128` | Max FP32 GEMM workspace per chunk (caps `lm_head` peak VRAM) |
| `VOLTA_BF16_MIN_M` | `2` | Minimum `M` to intercept (`M < min_m` passes through to native) |
| `VOLTA_BF16_SKINNY_MAX_M` | `8` | Upper `M` for zero-quantization BF16×BF16 FP32-FMA skinny kernel |
| `VOLTA_BF16_NARROW_DIM` | `64` | Threshold below which ultra-narrow dims (e.g., LoRA) use FP32 SGEMM |
| `VOLTA_BF16_GEMM` | `auto` | `auto`, `cublas`, or `sm75_fused` |
| `VOLTA_BF16_ATTN_CHECK` | `1` | Check SDPA backward for FP16 overflow and retry / fallback to FP32 |
| `VOLTA_BF16_FORCE` | `0` | Force enable on non-`sm_7x` GPUs (cross-architecture testing) |
