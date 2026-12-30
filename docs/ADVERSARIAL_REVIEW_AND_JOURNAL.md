# Adversarial Review & Engineering Journal (`volta-bf16` v0.2.0)

> Complete record of architectural iterations, independent adversarial review findings (Opus 5.5 + main architect cross-examination), V100/2080 Ti empirical discoveries, bug fixes, and CI verification history.

---

## 1. Chronological Milestone Log

### Phase 0: Initial Survey & Hardware Probes (2026-12-30)
- Cloned and audited `tech-cosmos/turing-bf16`, `nbald/volta-forever`, PyTorch `CUDABlas.cpp` & `sdp_utils.cpp`, and NVIDIA CUTLASS v3.9.2 (`default_epilogue_volta_tensor_op.h`, `default_epilogue_with_broadcast.h`, `epilogue_with_visitor_callbacks.h`).
- Verified critical production facts on Volta (`sm_70`) & Turing (`sm_75`):
  - `torch.cuda.is_bf16_supported()` returns **`True`** by default (`including_emulation=True`), silently trapping BF16 workloads on `sm_70` in cuBLAS `magma_sgemmEx_kernel` (99.29% of CUDA time on `F.linear` fwd+bwd) and O($S^2$) Math SDPA.
  - `torch.mm(a16, b16, out_dtype=torch.float32)` hits **84.75 TF** (94.4% of `89.82 TF` `fp16→fp16`, **8.8×** vs `9.64 TF` emulated BF16) on Tesla V100-SXM2-16GB (`torch 2.8+cu128`), and **77.16 TF** (97.7% of `78.95 TF`, **10.1×** vs `7.66 TF`) on RTX 2080 Ti (`torch 2.14+cu130`).
  - Bidirectional SDPA (`B=4, H=28, S=2048, D=128`) on V100: FP16 Memory-Efficient = **`6.79 ms` / `0.29 GB`** vs native BF16 Math = **`37.33 ms` / `4.94 GB`** (**5.50× faster, 17× less VRAM**); even FP32 Memory-Efficient fallback = **`23.17 ms` / `0.60 GB`** (**1.61× faster, 8× less VRAM** than native BF16).

### Phase 1: Joint Adversarial Review (Plan v1 → Plan v2)
An independent adversarial review (Opus 5.5) combined with our own primary-source probes exposed **6 P0 architectural flaws** in the v1 draft before any code was merged:

| # | Flaw in v1 Draft | Root Cause | Resolution in v2 (`v0.2.0`) |
|---|---|---|---|
| **P0-1** | Python `TorchFunctionMode` + hand-written `ScaledLinearFn` | Sat *above* autograd & `AutocastCUDA`; missed `matmul`/`einsum`/`baddbmm`/Eager Attn/C++ MHA; caused 0% autocast cache hits and per-op Python overhead on `view`/`+`/`*`. | **Replaced with C++ `TORCH_LIBRARY_IMPL(aten, CUDA)`** on `mm/addmm/bmm/baddbmm` (+ `.out`), delegating non-BF16 to exported `TORCH_API` `at::cuda::<op>`. Zero hand-written Linear backward needed. Verified on physical V100 (`torch 2.8`) and 2080 Ti (`torch 2.14`). |
| **P0-2** | ~336 implicit host syncs per 7B forward (`flag.item()`); breaks CUDA Graphs | Float scales required clamping at $2^{\pm 110}$ and per-call host flag checks. | **Switched to signed `int16` exponents + finite-only `amax` + IEEE `ldexpf`**: zero clamping, zero host sync on Linear; SDPA forward uses GPU sticky flag + async pinned-host DMA + CUDA Event. Enforced via `torch.cuda.set_sync_debug_mode("error")` and CUDA Graph tests. |
| **P0-3** | `strict` runtime ratio fallback (`min_nonzero/max > 2^28`) | `SiLU(-20) ≈ -4e-8`, `SiLU(-90) ≈ -1e-37`, `GELU(-10) ≈ -7.6e-23` naturally occur in MLP `down_proj` inputs, causing near-100% false FP32 fallback. | **Deleted `strict` runtime fallback.** Replaced with provable additive error bound ($\le K\cdot 2^{-38}\max|x|\max|w|$) + comprehensive accuracy regression tests. |
| **P0-4** | Two VRAM bombs: `lm_head` FP32 `C` (**2.49 GB** at `M=4096`) and expanded training `_attn_bias` (**13.2 GB** across 28 layers) | Unchunked full-width `C_fp32` allocation; expanding mask before padding materialized `B*H*S^2`. | **Added streaming N-chunked forward & K-chunked backward** (default scratch cap `128 MiB`); **pad mask last dim BEFORE expand** to preserve stride-0 broadcasts. |
| **P0-5** | 256 MB LRU weight cache = **0% hit rate** on cyclic layers; `convert().weight` temp property silently dropped `mod.weight.add_(dW)` | Cyclic 28-layer traversal evicts every entry before reuse; property returned freshly dequantized temp tensor. | **Implemented static admission cache** keyed by `(weak storage, offset, shape, strides, version)` (no LRU thrashing; auto-invalidates on `add_`/`copy_`) + **contraction-axis exponent folding** for backward `dX = dY @ W`. Removed unsafe `convert()` wrapper. |
| **P0-6** | Premature CUTLASS 2.x `Sm70` EVT fusion & CUDA 13 Volta drop | CUTLASS `DefaultEpilogueVoltaTensorOp` cannot instantiate `EpilogueWithVisitorCallbacks`; CUDA 13 dropped `sm_70`; 7B epilogue overhead is only 2–12%. | **Demoted CUTLASS `Sm70` fusion to gated Stage 3b** pending upper-bound measurement (confirmed `1.06–1.11×` on 7B, `1.18–1.84×` on ModernBERT `K<=1152`). Reused `gemm_sm75.cu` for Turing `sm_75`. Pinned Volta CI to `ubuntu-22.04` + CUDA 12.8.1. |

### Phase 2: Implementation, Real-V100 Discoveries & Fixes (`dev/phase1-2` → `main` @ `09b19c6`)
Key bugs discovered and fixed during CI parallel compilation and physical V100-16GB testing:

1. **Commit `a9eb7ba`**: Fixed `weak_intrusive_ptr` cache insertion (`insert_or_assign`) and automatic discovery of pip-installed `nvidia-*` CUDA headers/libs.
2. **Commit `247a531`**:
   - Fixed cuBLAS `ldb` stride calculation for transposed inputs.
   - **CUDA Graph capture bug**: warmup populated ephemeral row cache (`x16`), causing graph capture to bake stale input pointers instead of recording `quantize_rows(static_x)`. Fixed by bypassing ephemeral row cache when `cudaStreamIsCapturing` is active.
   - Balanced SDPA backward `t_do` exponent scaling (`SDPA_V_EXP_TRAIN = 6`).
   - Fixed CPU/Python reference `torch.ldexp(f32, 147)` overflow (PyTorch internally computes `2^147 -> Inf` in float32) by using `torch.ldexp(x.double(), shift).float()` to match CUDA IEEE `ldexpf` bit-for-bit.
3. **Commit `0565019`**: Vectorized `head_amax` and `head_scale_cast` with 16-byte `uint4` loads/stores (boosting V100 SDPA `S=2048` speedup to `4.11×` bidirectional / `7.94×` causal) and tuned V100 small-M crossover to `skinny_max_m = 8` (`M=2..8` skinny FMA hits `8.5×–15.2×`; `M>=16` Tensor Cores hit `9.6×–10.6×`).
4. **Commits `730eeaa` & `09b19c6`**: When loading full **Dream-v0-Instruct-7B** (`14.23 GiB` weights) on a single **16 GB V100** (only ~860 MiB free!), uncached quantization of `lm_head.weight` (`3584 × 152064`, `1.02 GiB`) triggered OOM in both forward and backward `dX`. Implemented **streaming N-chunked forward weight quantization** and **streaming K-chunked folded backward `dX` accumulation**, holding full Dream-7B peak VRAM to **`14.61 GiB`** (forward) and **`14.48 GiB`** (`u_params` backward) on a 16 GB V100!
5. **Cross-version SDPA dispatch finding**: Empirically confirmed on both PyTorch 2.8+cu128 (`sm_70`) and PyTorch 2.14+cu130 (`sm_75`) that `CompositeImplicitAutograd` `scaled_dot_product_attention` does not invoke `TORCH_LIBRARY_IMPL(aten, CUDA)` overrides of `_fused_sdp_choice`, and 2.8 vs 2.14 diverge on `enable_gqa` backend selection. Documented in `volta_bf16/sdpa_hook.py` and unified via `F.scaled_dot_product_attention` hook.

---

## 2. Rejected / Cancelled Directions (Do Not Repeat)

| Direction | Reason Rejected |
|---|---|
| Python `TorchFunctionMode` + hand-written `ScaledLinearFn` | Sits above autograd & autocast; incomplete op coverage; replaced by C++ `TORCH_LIBRARY_IMPL(aten, CUDA)` |
| Runtime `strict` `min_nonzero/max > 2^28` FP32 fallback | False-triggers on SiLU/GELU negative tails; replaced by provable output-relative error bound |
| Float scales with $2^{\pm 110}$ clamping + `.item()` sync guard | ~336 host syncs/fwd breaks CUDA Graphs; eliminated by `int16` exponent + `ldexpf` |
| Non-finite (`NaN`/`Inf`) Linear FP32 fallback | Returning `NaN` from FP32 matches `NaN` from scaled FP16 while wasting a host sync |
| 256 MB LRU weight cache | 0% hit rate under cyclic layer sweeps; replaced by static admission cache |
| Mutable `.weight` property in `convert()` | Silently discards in-place `mod.weight.add_(dW)` edits |
| Triton fallback kernels (`tl.dot` or elementwise) | Triton ≥ 3.3 dropped `sm_70/75` MMAv1; ~45 µs Python launch latency; pure CUDA + PyTorch ref is cleaner and faster |
| `LD_PRELOAD` cuBLAS as primary PyTorch path | Separate allocator fragmentation, `@libcublas.so.12/.13` ELF version split, loses tensor version identity, misses SDPA |
| Mandatory CUTLASS `Sm70` EVT for 7B backbones | EVT2x incompatible with Volta; 7B already hits 90–94% of cuBLAS FP16 ceiling (`1.06–1.11×`) |

---

## 3. Release Verification Record (`v0.2.0` @ `09b19c6918a7fbe6ce8937c0f5da444daeaf4874`)

- **Double CI Full Gate (exact same commit `09b19c6`)**:
  - Run 1 (`push`): **`52732375215`** — `lint-and-cpu-tests: success` (ruff + hygiene + 10/10 CPU tests), `compile-cuda-sm70-sm75: success` (`ubuntu-22.04`, CUDA 12.8.1, `torch==2.8.0+cu128`, `cuobjdump --list-elf` verified `sm_70` + `sm_75` SASS).
  - Run 2 (`workflow_dispatch` full rerun): **`52733354214`** — both jobs `success`.
  - Pinned artifact: `volta-bf16-ext-cu128-sm70-sm75` (`id=18233474428`, zip `sha256:ef70912d17158b17b706ede23350799f9993897795c3e80474695a7b4a4f1632`); `_C.cpython-311-x86_64-linux-gnu.so` (`14,506,440 bytes`, `sha256:b8fff3d9e3c9b1e9aeb73c044577fdf13532e1cc0a68e6d67e281a342cc227cd`).
- **Independent Clean-Clone Physical V100-16GB Acceptance** (loading the exact GitHub Actions Ubuntu 22.04 `.so` directly onto Ubuntu 22.04 V100 host):
  - `pytest -v tests/`: **`53 passed, 1 skipped, 0 failed in 5.90s`** (1 skipped = non-square causal SDPA case).
  - `python -m volta_bf16`: `1024×3584×3584`: `native=2.880 ms (9.13 TF)` → `volta-bf16=0.435 ms (60.42 TF)` (**`6.62×`**), `zero_sync_check=PASS`.
  - `ptxas -v`: `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads` across all kernels.
- **Unverified gaps explicitly noted for follow-up**:
  - `Python 3.13 + PyTorch 2.14.0+cu126` (`sm_70`) wheel not yet built in CI matrix.
  - `Python 3.12 + PyTorch 2.14.0+cu130` (`sm_75`) compiled `_C.so` not yet benchmarked on live Turing silicon (only Python/SDPA fallback paths verified on live RTX 2080 Ti; `sm_75` SASS verified via CI `cuobjdump`).
