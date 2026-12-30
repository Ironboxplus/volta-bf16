# Benchmarks & Comprehensive Accuracy Results (`volta-bf16` v0.2.0)

All V100 numbers below were measured on a physical **Tesla V100-SXM2-16GB (`sm_70`)** with `PyTorch 2.8.0+cu128` using commit `09b19c6` (`v0.2.0`). All 2080 Ti baseline numbers were measured on an **RTX 2080 Ti 22GB (`sm_75`)** with `PyTorch 2.14.0+cu130`.

---

## 1. Raw Hardware Baselines (`4096³` GEMM & Bidirectional SDPA)

### Dense GEMM (`4096 × 4096 × 4096`)
| Operation | V100-SXM2-16GB (`torch 2.8+cu128`) | RTX 2080 Ti 22GB (`torch 2.14+cu130`) | Notes |
|---|---:|---:|---|
| `fp16 -> fp16` | `89.82 TF` (`1.53 ms`) | `78.95 TF` (`1.74 ms`) | Hardware ceiling |
| **`fp16 -> fp32` (`out_dtype=float32`)** | **`84.75 TF` (`1.62 ms`)** | **`77.16 TF` (`1.78 ms`)** | **94.4%–97.7% of FP16 ceiling!** |
| `bf16 -> bf16` (PyTorch emulated) | `9.64 TF` (`14.26 ms`) | `7.66 TF` (`17.95 ms`) | `magma_sgemmEx_kernel` (8.8–10.1× slower) |
| `fp32 -> fp32` | `13.30 TF` (`10.33 ms`) | `13.79 TF` (`9.97 ms`) | 1.4–1.8× faster than emulated BF16! |
| `M=1` (`1×4096×11008`) `bf16` vs `fp16` | `165.5 us` vs `168.3 us` | — | Pure HBM bandwidth → bypass `M=1` to native |

### Bidirectional SDPA on V100 (`B=4, H=28, S=2048, D=128`, Dream-7B geometry)
| Backend / Dtype | Throughput | Latency | Peak VRAM | vs Native BF16 |
|---|---:|---:|---:|---|
| `bf16` (Math fallback) | `6.44 TF` | `37.33 ms` | **`4.94 GB`** | `1.00×` |
| `fp32` (Mem-Efficient fallback) | `10.38 TF` | `23.17 ms` | **`0.60 GB`** | **1.61× faster, 8.2× less VRAM** |
| **`fp16` (Mem-Efficient target)** | **`35.43 TF`** | **`6.79 ms`** | **`0.29 GB`** | **5.50× faster, 17.0× less VRAM** |

---

## 2. Comprehensive Accuracy Matrix (Physical V100, vs FP64 Ground Truth)

Measured by `tests/test_accuracy_comprehensive.py` (`NF` = count of `NaN`/`Inf` elements):

| Scenario | **`volta-bf16` rel_L2 (NF)** | `native_bf16` rel_L2 | `clamp_fp16` (`±65504`) | `naive_fp16` rel_L2 (NF) | Finding |
|---|---:|---:|---:|---:|---|
| `gaussian_normal` | `2.882e-03` (0) | `2.882e-03` | `2.900e-03` | `2.900e-03` (0) | Matches native BF16 to 4 sig figs |
| `outlier_1e4` | `2.918e-03` (0) | `2.919e-03` | `2.954e-03` | `2.954e-03` (0) | Matches native BF16 |
| `outlier_1e6` | **`2.876e-03` (0)** | `2.876e-03` | `9.514e-01` | `inf` (65536) | Clamped FP16 = 95% error; naive FP16 explodes |
| `outlier_1e10` | **`2.901e-03` (0)** | `2.901e-03` | `1.000e+00` | `inf` (65536) | Matches native BF16 |
| `outlier_1e20` | **`2.854e-03` (0)** | `2.854e-03` | `1.000e+00` | `inf` (65536) | Matches native BF16 |
| `tiny_grad_1e-8` | **`2.859e-03` (0)** | `2.859e-03` | `1.000e+00` | `1.000e+00` (0) | FP16 flushes 100% to zero; `volta-bf16` exact |
| `tiny_grad_1e-15` | **`2.886e-03` (0)** | `2.886e-03` | `1.000e+00` | `1.000e+00` (0) | Matches native BF16 |
| `tiny_grad_1e-20` | **`2.882e-03` (0)** | `2.882e-03` | `1.000e+00` | `1.000e+00` (0) | Matches native BF16 |
| `tiny_grad_1e-35 × 1e10` | **`2.892e-03` (0)** | `2.892e-03` | `1.000e+00` | `inf` (65536) | `int16 + ldexpf` recovers exact product |
| `subnormal_x_huge_w` (`2^-130 × 2^125`) | **`3.617e-02` (0)** | `3.617e-02` | `1.000e+00` | `inf` (65536) | Matches native subnormal BF16 bit-for-bit |
| `huge_normal_2p126` (`2^126 × 2^-120`) | **`2.867e-03` (0)** | `2.867e-03` | `1.000e+00` | `inf` (65536) | Zero clamping, zero overflow |
| `t5_4e5_channel_ratio` (`4×10^5` outlier) | **`2.806e-03` (0)** | `2.806e-03` | `8.815e-01` | `inf` (65536) | Preserves T5-style outlier channels cleanly |
| 12-layer Transformer + `1e5` residual outliers | **`2.722e-02` (`cos=0.99963`, 0)** | — | `inf` (32768) | — | Clamped FP16 diverges; `volta-bf16` fwd+bwd finite |

### Volta `mma.m8n8k4` Signed Truncation Bias Sweep (Same-Sign Positive Inputs)
| Contraction `K` | `native_bf16` mean signed rel err | `volta-bf16` mean signed rel err | `volta-bf16` rel_L2 |
|---:|---:|---:|---:|
| `4,096` | `-1.114e-04` | `-1.109e-04` | `1.547e-03` |
| `16,384` | `-4.389e-05` | `-4.772e-05` | `1.165e-03` |
| `65,536` | `-9.870e-06` | `-1.609e-05` | `1.112e-03` |

### Specialized Stress Tests (All Passing on Physical V100)
- **SiLU / GELU negative tails (`down_proj`)**: zero false fallback, matches native BF16.
- **MoE Router Top-2 flip rate vs FP32**: `native_bf16 = 0.0146`, `volta-bf16 = 0.0146`; FP32 router calls intercepted = `0`.
- **Gemma2 logit softcap (eager `matmul`/`bmm`) + `(1+w)` RMSNorm**: passes and accelerates `bmm`.
- **200-step AdamW (with grad accumulation) + Adafactor `1e-20` tiny grads**: loss `1.0369 → 0.0001`, tracking native BF16.
- **Catastrophic cancellation**: `volta_rel = 1.656e-03` vs `native_rel = 1.675e-03`.
- **Dream-style completely-masked padding rows (`bool` / `-inf` / `finfo(bf16).min`)**: `valid_rows_nan=False`, `pad_rows_nan=False`, `pad_rows_absmax=0` on physical `sm_70`.
- **Training SDPA with `4×10^5` V outliers & per-token gradient dynamic range**: finite and accurate.
- **Zero-sync (`set_sync_debug_mode("error")`) & CUDA Graph capture/replay**: PASS.

---

## 3. Real HuggingFace Model Benchmarks (Physical V100-16GB)

| Model & Workload | Latency (`native_bf16 → volta-bf16`) | Speedup | Accuracy & Integrity Checks |
|---|---|---:|---|
| **`Dream-v0-Instruct-7B`** (`B=1, S=512, cache=0, chunk=64MB`, 16 GB V100) | Fwd `844.5 → 182.9 ms`<br>`u_params` Fwd+Bwd (`S=32`): `643.0 → 329.1 ms` | Fwd **`4.62×`**<br>Bwd **`1.95×`** | vs native BF16: KL **`1.365e-03`**, Top-1 **`96.68%`**; peak VRAM **`14.61 GiB`** (weights `14.23 GiB`, +0.38 GiB overhead); `mod.weight.add_` live (`cos=0.999032`); full 28-layer `u_params` `grad_cos=0.993167` (`14.48 GiB` peak) |
| **`ModernBERT-base`** (`B=4, S=512, cache=512MB`) | Fwd `96.29 → 38.31 ms`<br>Train 10 steps `288.6 → 128.2 ms/step` | Fwd **`2.51×`**<br>Train **`2.25×`** | vs FP32: KL `5.992e-02` (native `5.562e-02`), Cos `0.992867`; 10-step loss `14.57→11.17` (native `14.44→10.90`); `grad_cos(volta, native)=0.989656`; CoverageAuditor = 0 unhandled heavy ops |
| **`Qwen3-0.6B`** (`B=1, S=512, cache=512MB`) | Fwd `100.67 → 59.95 ms` | **`1.68×`** | vs FP32: KL **`4.339e-04`** (better than native `4.612e-04`), Top-1 `96.88%`, Cos `0.999884`; `add_` live; `u_params` `grad_cos=0.999190`; CoverageAuditor = 0 unhandled heavy ops |
| **`LLaDA-1.5 / LLaDA-8B`** (source audit of `modeling_llada.py`) | Ready (16.06 GB BF16 weights require 22–32 GB GPU for full model; expected **5×–7×** on 32 GB V100 with weight cache) | — | Standard `nn.Linear` (`d=4096, mlp=12288, vocab=126464`), `F.scaled_dot_product_attention(..., is_causal=False)`, `flash_attention=False`, FP32 RoPE/RMSNorm, `precision="amp_bf16"` — 100% compatible |

---

## 4. V100 Per-Shape Throughput & Stage 3b Fusion Upper-Bound Table

Measured by `bench/bench_v100_shapes_and_upper_bound.py` on Tesla V100-SXM2-16GB:

| Shape | Native BF16 | cuBLAS FP16 (Lower Bound) | `v2` (nocache) | `v2` (cached) | Speedup (cached / nocache) | **`v2_cached / cuBLAS_fp16`** | Stage 3b Fusion Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| Dream-7B `q_proj M=512` | 8.1 TF (1.62 ms) | 63.0 TF (0.21 ms) | 42.9 TF (0.31 ms) | **58.7 TF (0.22 ms)** | **7.25×** / 5.30× | **`1.074`** | ≤ 1.10 → no fusion ROI |
| Dream-7B `gate_proj M=512` | 9.5 TF (7.31 ms) | 89.5 TF (0.78 ms) | 51.6 TF (1.35 ms) | **76.5 TF (0.91 ms)** | **8.04×** / 5.43× | `1.170` | ~12% epilogue only |
| Dream-7B `down_proj M=512` | 7.6 TF (9.13 ms) | 86.5 TF (0.80 ms) | 50.4 TF (1.38 ms) | **77.7 TF (0.90 ms)** | **10.20×** / 6.62× | `1.114` | Near 1.10 ceiling |
| Dream-7B `down_proj M=2048` | 10.1 TF (27.68 ms) | 81.6 TF (3.41 ms) | 66.3 TF (4.20 ms) | **74.1 TF (3.75 ms)** | **7.38×** / 6.59× | **`1.100`** | ≤ 1.10 → no fusion ROI |
| Dream-7B `lm_head M=512` | 10.0 TF (55.60 ms) | 79.9 TF (6.99 ms) | 52.9 TF (10.55 ms) | **53.0 TF (10.54 ms)** | **5.27×** / 5.27× | `1.509` | Streaming N-chunk candidate |
| LLaMA-7B `q_proj M=2048` | 9.8 TF (7.00 ms) | 78.4 TF (0.88 ms) | 67.7 TF (1.02 ms) | **73.8 TF (0.93 ms)** | **7.52×** / 6.90× | **`1.063`** | 94% of FP16 ceiling |
| LLaMA-7B `down_proj M=2048` | 9.8 TF (18.79 ms) | 84.9 TF (2.18 ms) | 66.5 TF (2.78 ms) | **76.5 TF (2.42 ms)** | **7.78×** / 6.76× | `1.110` | Near 1.10 ceiling |
| **ModernBERT `Wqkv M=2048`** | 8.6 TF (0.85 ms) | 68.1 TF (0.11 ms) | 35.3 TF (0.21 ms) | **36.9 TF (0.20 ms)** | **4.32×** / 4.12× | **`1.844`** | **Primary Stage 3b target (`K=768`)** |
| **ModernBERT `Wqkv M=4096`** | 8.9 TF (1.63 ms) | 72.1 TF (0.20 ms) | 46.1 TF (0.31 ms) | **47.9 TF (0.30 ms)** | **5.40×** / 5.20× | **`1.505`** | **Primary Stage 3b target (`K=768`)** |
| **ModernBERT `Wo M=2048`** | 6.7 TF (0.36 ms) | 44.2 TF (0.05 ms) | 32.4 TF (0.07 ms) | **34.7 TF (0.07 ms)** | **5.14×** / 4.81× | **`1.274`** | **Stage 3b target (`K=768`)** |
| **ModernBERT `MLP_out M=2048`** | 7.2 TF (0.50 ms) | 46.9 TF (0.08 ms) | 37.3 TF (0.10 ms) | **39.7 TF (0.09 ms)** | **5.49×** / 5.16× | **`1.182`** | **Stage 3b target (`K=1152`)** |
| Small-M `M=1` (native passthrough) | 0.04 ms | 0.04 ms | 0.04 ms | 0.04 ms | 1.01× | `1.002` | Optimal |
| Small-M `M=2 / 4` (skinny FMA) | 0.64 ms | 0.05 ms | **0.04 ms** | **0.04 ms** | **15.15× / 14.68×** | **`0.807 / 0.824`** | Beats cuBLAS FP16! |
| Small-M `M=8` (skinny FMA) | 0.63 ms | 0.05 ms | 0.07 ms | 0.07 ms | **8.53×** | `1.410` | Optimal crossover |
| Small-M `M=16 / 32` (TC) | 0.64 ms | 0.05 / 0.06 ms | 0.15 ms | **0.06 ms** | **10.62× / 9.61×** | `1.123 / 1.153` | Near FP16 ceiling |
| LoRA `r=16 M=2048` (FP32 SGEMM) | 0.56 ms | 0.03 ms | 0.14 ms | 0.14 ms | **3.93×** | `4.526` | Exact FP32 narrow path |
| SDPA Dream `S=1024 / 2048` | 2.43 / 9.02 ms | 0.40 / 1.67 ms | — | **0.77 / 2.20 ms** | **3.17× / 4.11×** | `1.894 / 1.314` | Fusing Q/K/V scaling closes gap |
| SDPA Causal `S=2048` | 12.59 ms | 1.08 ms | — | **1.59 ms** | **7.94×** | `1.468` | Fusing Q/K/V scaling closes gap |
