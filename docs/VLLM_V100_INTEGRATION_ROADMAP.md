# Handoff & `vllm-v100` BF16-Native Kernel Evolution Roadmap

> Architectural handoff guide for maintaining `volta-bf16` and `vllm-v100` together, migrating `vllm-v100`'s kernel optimization track from FP16-only to **BF16-native semantics executed on V100 FP16 Tensor Cores**.

---

## 1. Repository Separation & Responsibilities

Keep **`volta-bf16`** and **`vllm-v100`** as **two decoupled repositories**:

- **`volta-bf16` (this repo — general PyTorch/HF foundation & numerical oracle):**
  - Zero vLLM dependency; serves all vanilla PyTorch, HuggingFace `transformers`, training/fine-tuning, model editing (`Dream`, `LLaDA`, `ModernBERT`), and evaluation workloads via `VOLTA_BF16=1` / `volta_bf16.enable()`.
  - Exposes reusable low-level C++ custom ops (`torch.ops.volta_bf16.*`: `quantize_rows`, `quantize_rows_folded`, `quantize_cols`, `epilogue_ldexp`, `head_amax`, `head_scale_cast`, `sdpa_check_sticky`).
  - Owns the **30+ scenario numerical accuracy & Volta truncation-bias test suite** (`tests/test_accuracy_comprehensive.py`), which acts as the numerical acceptance oracle for every future BF16 kernel in `vllm-v100`.
- **`vllm-v100` (dedicated inference engine):**
  - Optionally depends on `volta-bf16` for standard dense Linear/SDPA scaling primitives while evolving its hand-written CUDA kernels to natively speak `(fp16, int8/int16 E8M0 exponent)` for maximum fusion and zero redundant HBM round-trips.

---

## 2. Exact Interception Boundary (What `volta-bf16` Does & Does Not Intercept)

- **Intercepted automatically:** `aten::mm`, `aten::addmm`, `aten::bmm`, `aten::baddbmm` (+ `.out` variants) at `DispatchKey::CUDA`, plus `F.scaled_dot_product_attention`.
- **Intentionally untouched (already full-speed & safe in native `bf16`):** `RMSNorm`, `LayerNorm`, `SiLU`, `GELU`, `RoPE`, `Softmax`, `+`, `*`, `Embedding`.
- **NOT intercepted (must be handled in `vllm-v100` directly):** custom CUDA extensions (`vllm._C`, `_attpatt_v100_ops_C`, `v100_decode_attn.cu`, `v100_skinny_gemm.cu`, `v100_moe_decode.cu`, `sm70_fa`, `PagedAttention`, `FusedMoE`, Triton attention/GEMM kernels).

---

## 3. Immediate Next Steps (Handoff Checklist)

### Step 0 — Multi-ABI Prebuilt Wheel Matrix in `volta-bf16` CI (High Priority, ~15 min)
Current CI builds `Python 3.11 + PyTorch 2.8.0+cu128` (`sm_70 + sm_75`). Add matrix legs in `.github/workflows/ci.yml` + GitHub Release packaging for:
1. **`Python 3.13 + PyTorch 2.14.0+cu126` (`sm_70 + sm_75`, CUDA 12.8.1 toolkit on `ubuntu-22.04`)**: matches `vllm-v100`'s wheel toolchain (`attpatt-v100-wheel.yml`) and PyTorch 2.14 / Transformers 5.x V100 servers.
2. **`Python 3.12 + PyTorch 2.14.0+cu130` (`sm_75` only, CUDA 13.0 toolkit on `ubuntu-22.04`)**: enables zero-nvcc install and live `gemm_sm75.cu` benchmarking on RTX 2080 Ti hosts running `cu130`.
3. Smoke-test the `py313 + torch 2.14+cu126` wheel on a physical V100 with `Transformers 5.x` (`Dream-7B` + `LLaDA-8B` + `ModernBERT`) to confirm zero version skew.

### Step 1 — Zero-CUDA-Rewrite BF16 Enablement in `vllm-v100` (DLM + LLM Prefill + Dense Linear)
Audit of `vllm-v100` (`v0.33.0`, Model Runner V2) confirmed that **most LLM Prefill and DLM (`LLaDA` / `Dream`) compute does NOT run hand-written CUDA**:
- **DLM (`LLaDA-8B` / `Dream-7B`)**: full-sequence bidirectional steps (no KV cache); attention runs libtorch's `torch.ops.aten._efficient_attention_forward` (`sm_70` CUTLASS non-causal encoder attention); `lm_head` already defaults to `float32`; Linear runs `F.linear` / `gemm.py`.
- **LLM Prefill (`ATTPATT_V100_PREFILL=2`)**: also runs libtorch's `aten._efficient_attention_forward` (`sm_70` CUTLASS).
- **Minimal glue needed in `vllm-v100`**:
  1. Add opt-in switch (e.g. `ATTPATT_V100_BF16=1`) relaxing `vllm/config/model.py`'s `< sm_80` `bfloat16` rejection when `volta_bf16` is installed.
  2. Dense Linear: either let `volta_bf16` ATen overrides intercept `F.linear`, or add a ~60-line `VoltaBF16LinearMethod` storing read-only weights in-place as `(w_fp16, ew_int16)` (**1× VRAM, zero runtime weight quantization, CUDA-Graph safe**).
  3. Prefill & DLM Attention (`vllm/attpatt_v100/prefill_attention.py` & DLM non-causal encoder attention): wrap `aten._efficient_attention_forward` with `volta_bf16`'s `head_amax` + `Q·2^a / K·2^-a` + `V` scaling, passing safe `fp16` into libtorch's existing `sm_70` CUTLASS kernel.
  4. Verify `vllm._C` elementwise kernels (`rms_norm`, `rotary_embedding`, `silu_and_mul`, `reshape_and_cache`) have `BFloat16` templates enabled under `sm_70` build flags (or route to native PyTorch `bf16` ops).

### Step 2 — Native `(fp16, E8M0)` Fusion Across `vllm-v100`'s 3 Hand-Written `.cu` Kernels + Upstream Norm
Only **3 custom `.cu` files** exist in `csrc/attpatt_v100/ops/`. Upgrading them eliminates the remaining HBM overhead that an external shim cannot avoid:

1. **Upstream Activation Fusion (`RMSNorm` & `SiLU·up` → `(x_fp16, ex_int16)`)**:
   - Compute per-row `amax` and emit `(x_fp16, ex_int16)` directly inside the norm/activation epilogue while data is already in registers, eliminating the separate `bf16` writeback + `quantize_rows` read pass.
2. **Decode Linear & MoE (`v100_skinny_gemm.cu`, `v100_moe_decode.cu`)**:
   - Keep existing 0-spill WMMA/FMA tiling untouched; store weights as `(w_fp16, ew_int16)` and add a single `ldexpf(acc, ew[n])` before final output store.
3. **Decode Attention & Paged KV Cache (`reshape_and_cache` + `v100_decode_attn.cu`)**:
   - Store per-page/block (or per-head) `int16` `E8M0` scales alongside `fp16` KV pages during `reshape_and_cache` (data already in registers; KV cache itself becomes immune to FP16 overflow).
   - Fold Q/K exponent shifts directly into `softmax_scale` and apply `ldexpf` on output inside `v100_decode_attn.cu` / `sm70_fa`, closing the remaining `1.31–1.89×` external SDPA scaling gap down to raw FP16 speed.

### Step 3 — Gated Research Tracks (Only Open If Profiling Clears Gate)

| Track | Scope | Measured Entry Gate |
|---|---|---|
| **Stage 3a (PyTorch VRAM-tight editing)** | `WeightStorage` Tensor subclass replacing BF16 `nn.Parameter` in-place with `(fp16, int8 exp)` + exact `add_`/`copy_` | End-to-end ≥ 20% gain on Dream-7B / LLaDA-8B over static admission cache |
| **Stage 3b (Small-`K` Fused `Sm70` GEMM)** | Custom `mma.m8n8k4` kernel fusing A-side `bf16→fp16` + register `ldexpf(acc, ea+eb)+bias → bf16` specifically for **`K ≤ 1152` (ModernBERT / small MoE experts) and `lm_head`** (NOT 7B `K ≥ 3584` where cuBLAS already hits 90–94% ceiling) | Upper-bound already cleared on ModernBERT (`1.18–1.84×`); gate: ≥ 15% ModernBERT step-time reduction & ≥ 1.15× vs cuBLAS+epilogue on MoE small experts |
| **Stage 3c (FP32-output `cutlassB` Sm70 backward)** | Fork PyTorch `cutlassB` Sm70 backward to emit FP32 gradients directly, removing SDPA backward overflow sync/retry | Profile shows SDPA backward sync/retry ≥ 5% of training step |
