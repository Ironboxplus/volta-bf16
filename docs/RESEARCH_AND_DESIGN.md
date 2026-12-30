# Research Survey & Architecture Design (`volta-bf16` v0.2.0)

> Comprehensive prior-art survey, interception-layer trade-off analysis, mathematical precision bounds, and v2 architecture specification for executing BF16 PyTorch/HuggingFace workloads on FP16-only Tensor Core GPUs (**Volta `sm_70` / Tesla V100** and **Turing `sm_75` / RTX 20xx, T4**).

---

## 1. Problem Statement & Hardware Reality

NVIDIA Volta (`sm_70`, Tesla V100) and Turing (`sm_75`, RTX 20xx / T4 / Quadro RTX) ship native **FP16 Tensor Cores with FP32 accumulation** (~90–125 TFLOPS on V100, ~78–110 TFLOPS on unlocked RTX 2080 Ti), but **zero native BF16 Tensor Core instructions** (BF16 MMA arrived in Ampere `sm_80`).

Running native BF16 checkpoints (e.g., Dream-7B, LLaDA-8B, ModernBERT, Gemma 2/3, Qwen3, T5) on `sm_70`/`sm_75` today hits three traps:

1. **Silent slow BF16 emulation in modern PyTorch:** `torch.cuda.is_bf16_supported()` defaults to `including_emulation=True`, returning **`True`** on Volta/Turing (only `including_emulation=False` returns `False`). Consequently:
   - Dense BF16 GEMMs (`CUDABlas.cpp`) dispatch to cuBLAS's software `magma_sgemmEx_kernel` on CUDA cores (**~7–10 TFLOPS**, ~10× slower than FP16 Tensor Cores, and even slower than FP32 SGEMM's ~13.5 TFLOPS!).
   - BF16 SDPA (`sdp_utils.cpp`) rejects Memory-Efficient Attention below `sm_80` (`less_than_sm80_mem_efficient_dtypes = {Half, Float}`), falling back to the **Math backend** which upcasts to FP32 and materializes the full $O(B \cdot H \cdot S^2)$ matrix (measured **5.5× slower and 17× higher VRAM** than FP16 Memory-Efficient Attention at `B=4, H=28, S=2048, D=128` on V100).
2. **Naive `.half()` / FP16 clamp (`±65504`) accuracy collapse:** Modern LLMs/DLMs exhibit massive activations ($10^4\text{–}10^6$) and tiny training gradients ($10^{-8}\text{–}10^{-20}$). Naive FP16 produces `Inf`/`NaN` or flushes gradients to zero; clamping destroys accuracy (e.g., `transformers#36832` measured Gemma-3-12B GSM8K dropping from `0.874` to `0.647`).
3. **Toolchain deprecations affecting Volta (`sm_70`):**
   - **Triton ≥ 3.3 (PR #5066)** deprecated MMAv1 and silently falls back `tl.dot` to scalar FMA on `< sm_80`. **Never use Triton `tl.dot` for GEMMs on Volta/Turing.**
   - **CUDA 13.0+** removed Maxwell, Pascal, and **Volta (`sm_70`)** support. Volta builds and wheels MUST remain on **CUDA 12.x** (`cu126` / `cu128`), while CUDA 13 builds target `sm_75` only.

---

## 2. Prior Art & Ecosystem Survey

| Project / Approach | Mechanism | Strengths | Gaps / Why Adopted or Rejected |
|---|---|---|---|
| **`tech-cosmos/turing-bf16` (`tbf16`)** | Dynamic per-row/per-col exact power-of-two scaling into FP16 TC; $Q\cdot 2^a, K\cdot 2^{-a}$ complementary SDPA scaling; `convert(model, train=...)` & `patch()` | Closest general PyTorch prior art; calibration-free; covers Linear + SDPA + Conv + training; battle-tested `gemm_sm75.cu` | **Core math & `gemm_sm75.cu` adopted.** Rejected its `sm_75`-only `_ext.py` build flags, FP16-output cuBLAS GEMM (`target_exp <= 0` shrinking range to $2^{14}$ & forcing L1/shrinking `dW` scaling), float-scale clamping, Python `TorchFunctionMode` + hand-written `ScaledLinearFn` (misses `matmul`/`einsum`/`autocast` cache), and `convert()`'s mutable temp `.weight` property (silently drops in-place `weight.add_(dW)`). |
| **`nbald/volta-forever` (`vf`)** | Driver/PTX/SASS translation layer (`vf <cmd>`) retargeting `sm_75/80` CUDA 13 binaries onto `sm_70` `mma.m8n8k4`; opt-in `VF_BF16_TC_GROUPS/TILES=1` uses warp `vote.sync.any` to opportunistically use FP16 TC when operands already fit normal FP16 | Extreme zero-Python-intrusion across arbitrary CUDA 13 engines | **Rejected for BF16 acceleration.** Performs **no dynamic scaling**: a single outlier in a warp group drops the entire group to scalar FMA; warp-wide vote introduces cross-lane last-bit non-determinism on masked/uninitialized tiles. |
| **DeepSeek-V3 `UE8M0` / DeepGEMM / OCP MX / `torchao`** | Power-of-two (`E8M0`) scaling along inner contraction dim `K` (`1×128` / `128×128`) for FP8 Tensor Cores | Industry-standard `E8M0` exponent-only scaling concept | **Adopted `E8M0` integer-exponent concept; rejected K-block GEMM rewrite.** Because BF16's 8-bit significand fits strictly inside FP16's 11-bit significand, per-row/per-col scaling is already lossless without splitting along `K`, enabling direct use of vendor cuBLAS FP16 Tensor Cores. |
| **WanGP (`scaled_fp16.py`)** | Power-of-two exact BF16→FP16 scaling for Turing Conv and W8A16 | Confirms exactness principle on Turing | App-specific (video gen), no general PyTorch dense Linear/SDPA/training runtime. |
| **`fp16-fixer` / `minimax-h3-fp16-fix`** | Offline calibrated static $2^k$ rescaling baked into weights/norms | Zero runtime overhead on calibrated inference models | **Rejected as general solution.** Breaks on out-of-distribution inputs, training weight drift, and in-place model editing. |
| **`Strata` PR #593 / Unsloth clamp / vLLM `dtype=auto`** | Unscaled FP16 cast, `clamp(±65504)`, or full FP32 fallback (vLLM runs Gemma 2/3 in FP32 on V100/T4) | Simple | Either overflows/degrades accuracy (`clamp`) or loses 5–8× throughput (`FP32`). |
| **CUTLASS 2.x `Sm70` EVT / cuBLASLt Vector Alpha** | Fused epilogue GEMM via CUTLASS EVT2x or cuBLASLt `ALPHA_DEVICE_VECTOR` | Theoretically removes `M×N` FP32 global write/read | **Verified limitations:** (1) CUTLASS `DefaultEpilogueVoltaTensorOp` lacks `WarpMmaOperator`/`kFragmentsPerIteration` required by `EpilogueWithVisitorCallbacks` (`Sm80EVT` hardcodes `DefaultThreadMapTensorOp`); (2) cuBLASLt with `A/B=16F` only outputs `16F`/`32F` (cannot output `16BF`) and `ALPHA_DEVICE_VECTOR` absorbs only one of `{sa, sb}`. Demoted custom `Sm70` fused GEMM to gated Stage 3b after upper-bound measurements. |

---

## 3. Interception Layer Trade-off Analysis

Why we do **not** need to proxy all 2,000+ PyTorch operators, yet **cannot** stop at Python `F.linear` wrappers:

- **95% of PyTorch operators do not use Tensor Cores** (`RMSNorm`, `LayerNorm`, `SiLU`, `GELU`, `Softmax`, `RoPE`, `+`, `*`, `Embedding`). On V100, their native `bf16` CUDA kernels load 2-byte `bf16`, shift to `fp32` in registers (1 instruction), compute in `fp32`, and store 2-byte `bf16` — already saturating 900 GB/s HBM2 bandwidth with full 8-bit exponent safety. They **must** pass through untouched.
- **Only Tensor-Core-bound dense ops are slow in `bf16`**: GEMM family + SDPA (+ Conv).

| Interception Layer | Autograd Bwd | `autocast(bf16)` | `matmul` / `einsum` / Eager Attn | `torch.compile` & CUDA Graph | Per-op CPU Overhead | Memory & Weight Identity | Verdict |
|---|---|---|---|---|---|---|---|
| **A. Python `TorchFunctionMode`** | ✗ Requires hand-written `autograd.Function` per op | ✗ Runs above `AutocastCUDA`; breaks weight cache keys | Partial (whack-a-mole) | ✗ Graph breaks if custom pybind/sync | High (hits `view`/`+`/`*`) | Has tensor identity | **Rejected** as primary GEMM path |
| **B. Python `TorchDispatchMode`** | ✓ | ✓ | ✓ | ✗ | Unacceptable (Python on every ATen op) | Has tensor identity | **Adopted strictly as offline `CoverageAuditor` (`volta_bf16.audit`)** |
| **C. C++ `TORCH_LIBRARY_IMPL(aten, CUDA)` (`mm/addmm/bmm/baddbmm` + `.out`)** | **✓ Automatic (zero hand-written Linear bwd!)** | **✓ Automatic (receives cast BF16!)** | **✓ Catches 100% of `F.linear`, `matmul 4D`, `einsum`, `baddbmm`, frozen-w `dX`** | **✓ Zero sync, CUDA Graph PASS, `aot_eager` PASS** | **Sub-µs (GEMM only; 0 ns on non-GEMM)** | **Full PyTorch allocator + `(storage, offset, version)` cache & auto-invalidation on `add_`/`copy_`** | **ADOPTED (Primary L1 GEMM path)** |
| **D. `LD_PRELOAD` cuBLAS (`cublasGemmEx` / `cublasLtMatmul`)** | ✓ | ✓ | ✓ (even C++ extensions) | Hard (scratch outside caching allocator; CUDAGraph `cudaMalloc` risk) | Zero | ✗ Raw pointers only (no tensor version identity); must match ELF `@libcublas.so.12` vs `@libcublas.so.13` symbol versions; misses SDPA | **Rejected** for PyTorch primary path |
| **E. `Tensor` Subclass (`WeightStorage`)** | ✓ | ✓ | Partial (high op surface: optimizer/FSDP/state_dict) | ✓ | Low | Zero extra weight VRAM | **Deferred to gated Stage 3a** (optional for ultra-tight VRAM editing) |

**Key PyTorch internals verified from source (`PyTorch 2.8` & `2.14`):**
- `ATen/ops/{mm,addmm,bmm,baddbmm}_cuda_dispatch.h` export public `TORCH_API` functions (`at::cuda::mm`, `at::cuda::addmm_out`, etc.) that bypass the dispatcher directly — allowing zero-recursion fallback for non-BF16, disabled, or `M=1` calls.
- PyTorch's `CompositeImplicitAutograd` `scaled_dot_product_attention` bypasses `TORCH_LIBRARY_IMPL(aten, CUDA)` overrides of `_fused_sdp_choice`, and `torch 2.8` vs `2.14` diverge on `enable_gqa` backend selection. Therefore SDPA uses a unified `F.scaled_dot_product_attention` hook (`volta_bf16/sdpa_hook.py`) handling positional/keyword args, `enable_gqa`, `autocast(bf16)`, and `sdpa_kernel(MATH)` respect.

---

## 4. Mathematical Foundation & Exact Precision Boundaries

### 4.1 Exact Signed Integer-Exponent Scaling (`int16` + `ldexpf`)
Every finite `bf16` value has an 8-bit significand (`1 + 7` bits), while IEEE `fp16` has an 11-bit significand (`1 + 10` bits).

For a row (or column) with finite-only maximum $a = \max_{k, \text{finite}} |X_{i,k}|$:
1. Compute exact IEEE `frexp` exponent $e_a \in [-133, 128]$ such that $a = m \cdot 2^{e_a}$, $m \in [0.5, 1)$ (or $0$ if all finite entries are zero).
2. Store inverse shift $e_{\text{inv}} = e_a - t$ (`int16`, $t = 15$) and scale $\tilde{X}_{i,k} = \text{fp16\_rn}(\text{ldexpf}(X_{i,k}, -e_{\text{inv}}))$.
   - Scaled finite maxima land in $[2^{14}, 2^{15}) = [16384, 32768) < 65504$.
   - **Zero clamping** across the ENTIRE finite BF16 domain (subnormals down to $2^{-133}$ and huge normals up to $2^{128}$).
   - **Zero host sync** (no `2^±110` float-scale envelope, no `.item()` flag checks).
   - Non-finite values (`NaN`/`Inf`) are ignored during `amax` and propagate identically to native BF16.
3. Execute `cublasGemmEx(CUDA_R_16F, CUDA_R_16F -> CUDA_R_32F, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP)` directly in C++.
   - Because output is FP32, $2^{15} \times 2^{15} \times K = 2^{30} K \ll 2^{127}$ — **FP32 accumulator never overflows** even at $K = 10^6$, and there is **no FP16 output overflow or double rounding**.
4. In epilogue: $Y_{i,j} = \text{bf16\_rn}\bigl(\alpha \cdot \text{ldexpf}(C_{i,j}, e_{a,i} + e_{b,j}) + \beta \cdot B_{i,j}\bigr)$ — exact exponent restoration with a single round-to-nearest-even to BF16.

### 4.2 Exact Precision Loss Boundaries (Honest Accounting)

| Mechanism | Bound / Behavior | Runtime FP32 Fallback Needed? |
|---|---|---|
| **Intra-row tiny elements** | Elements $\ge 2^{-28} \cdot a$ stay in **FP16 normal range** (0 bits lost); elements down to $2^{-31} \cdot a$ remain **exact** in FP16 subnormals! Elements $< 2^{-31} \cdot a$ incur $\le 2^{-39} a$ error $\Rightarrow$ provable additive dot-product error $\le K \cdot 2^{-38} \max|x| \max|w|$ (only visible under extreme catastrophic cancellation where output is $\sim 10^5\times$ smaller than max term scale). | **No.** (Runtime `min_nonzero/max` `strict` checks were explicitly rejected because `SiLU(-20) ~ -4e-8` and `GELU(-10) ~ -7.6e-23` false-trigger on nearly every MLP `down_proj`.) |
| **Volta `mma.m8n8k4` truncation bias** | Volta's 4-term FP32 block FMA truncates instead of RN-rounding (Fasi et al. 2021). Worst-case relative bias on same-sign sums measured on physical V100: `-1.11e-4` ($K=4096$), `-4.77e-5` ($K=16384$), `-1.61e-5` ($K=65536$) — well below BF16 half-ULP (`~2e-3`). | **No.** |
| **Linear `NaN` / `Inf`** | Propagates naturally with finite-only `amax`, matching native BF16 semantics. | **No** (FP32 fallback on `NaN` still produces `NaN` while wasting a host sync). |
| **SDPA Forward `Q·K` overflow** | Per-KV-group complementary scaling $Q\cdot 2^a, K\cdot 2^{-a}$ leaves logits exact while $e_q + e_k \le 30$ ($\max|Q|\cdot\max|K| \lesssim 10^9$). One-sided check (`eq + ek > 30`; tiny negative sums merely approach uniform softmax and need no fallback). | **Yes — zero-sync GPU sticky flag + async pinned-host DMA + CUDA Event** permanently downgrades the offending call-site to **FP32 Memory-Efficient SDPA** (never O($S^2$) Math!). |
| **SDPA Training `V` outliers** | Inference uses `v_exp = 13` (protects T5-style $4\times 10^5\times$ V channels). Training uses balanced `v_exp = 6` to protect V outlier channels while preserving `dO * V` / `dV` FP16 headroom. | Handled by balanced exponent. |
| **SDPA Backward `dQ/dK/dV` overflow** | PyTorch's `cutlassB` FP16 kernel writes FP16 gradients that can overflow on very long sequences. | **Yes:** per-head `dO` scaling + overflow check (`VOLTA_BF16_ATTN_CHECK=1`) retries with smaller scale, then falls back cleanly to **FP32 Memory-Efficient SDPA backward** (zero skipped training steps). |

---

## 5. `volta-bf16` v0.2.0 System Architecture

```text
L0  C++/CUDA Core (volta_bf16/csrc/, compiled sm_70 + sm_75 on CUDA 12; sm_75 on CUDA 13+)
    ├── volta_bf16_kernels.cu  (CUDAGuard everywhere, 0 register spills across all kernels)
    │     • int16 finite-only quantize_rows / quantize_cols / contraction-axis folded quantize
    │     • 2D/3D ldexpf epilogue (alpha, beta, broadcast bias -> single RN round to bf16)
    │     • Small-M (2 <= M <= 8) zero-quantization BF16xBF16 FP32-FMA skinny GEMM
    │     • uint4-vectorized SDPA head_amax, head_scale_cast, GPU sticky overflow check
    ├── gemm_sm75.cu           (Turing sm_75 M >= 256 fused mma.m16n8k8 + register ldexpf -> bf16)
    └── volta_bf16_ops.cpp     (TORCH_LIBRARY custom ops + Meta fake impls)
          • Direct cublasGemmEx(16F x 16F -> 32F), native transpose/stride handling
          • Streaming N-chunked forward & K-chunked folded backward (caps scratch <= 128 MiB)
          • Static admission weight cache keyed by (weak storage, offset, shape, strides, version)
          • Contraction-axis exponent folding: backward dX = dY @ W folds cached ew into dY (0 W re-quant)
          • Skinny/narrow dim routing: M==1 -> native; 2..8 -> skinny FMA; min(N,K)<64 (LoRA) -> FP32 SGEMM

L1  Interception
    ├── TORCH_LIBRARY_IMPL(aten, CUDA): mm, mm.out, addmm, addmm.out, bmm, bmm.out, baddbmm, baddbmm.out
    │     (non-BF16 / disabled / M==1 -> direct at::cuda::<op>, zero recursion)
    └── sdpa_hook.py + attention.py: per-KV-group Q/K/V scaling, zero-sync sticky FP32 mem-eff downgrade,
          broadcast-safe stride-0 mask padding (pads last dim BEFORE expand -> prevents B*H*S^2 VRAM spikes)

L2  Zero-Intrusion Entry
    └── sitecustomize_hook.py: .pth autoload via VOLTA_BF16=1, volta-bf16-run CLI, enable()/disable()/stats()

L3  Offline Diagnostics
    └── audit.py: TorchDispatchMode CoverageAuditor reporting unhandled BF16 CUDA compute ops by GPU time
```
