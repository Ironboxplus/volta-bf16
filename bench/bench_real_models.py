"""Real HuggingFace model accuracy, latency, training, & coverage benchmark (CLI-configured).

No hardcoded private paths; pass `--model-path <local_or_hf_id>` explicitly.
Evaluates logits KL divergence, top-1 agreement, cosine similarity, and latency comparing:
  - FP32 -> BF16 reference
  - Native BF16 (emulated on Volta/Turing)
  - Naive FP16 (.half())
  - Clamped FP16
  - volta-bf16 v2
Optionally tests in-place weight edits (`add_`/`copy_`), frozen-weight input gradients,
multi-step fine-tuning loss parity, and `volta_bf16.audit()` uncovered BF16 op report.
"""

from __future__ import annotations

import argparse
import copy
import time

import torch
import torch.nn.functional as F

import volta_bf16


def _logits_metrics(logits: torch.Tensor, ref_f32: torch.Tensor) -> dict[str, float]:
    lf = logits.float()
    if not torch.isfinite(lf).all():
        return {"kl": float("inf"), "top1": 0.0, "cos": float("nan"), "max_abs": float("inf"), "nonfinite": int((~torch.isfinite(lf)).sum().item())}
    p_ref = F.softmax(ref_f32, dim=-1).clamp_min(1e-12)
    log_p = F.log_softmax(lf, dim=-1)
    kl = (p_ref * (p_ref.log() - log_p)).sum(dim=-1).mean().item()
    top1 = (lf.argmax(dim=-1) == ref_f32.argmax(dim=-1)).float().mean().item()
    cos = F.cosine_similarity(lf.flatten(), ref_f32.flatten(), dim=0).item()
    max_abs = (lf - ref_f32).abs().max().item()
    return {"kl": kl, "top1": top1, "cos": cos, "max_abs": max_abs, "nonfinite": 0}


def _load_model(model_path: str, kind: str, dtype: torch.dtype, trust_remote_code: bool):
    from transformers import AutoModel, AutoModelForCausalLM, AutoModelForMaskedLM

    kwargs = {"torch_dtype": dtype, "trust_remote_code": trust_remote_code}
    if kind == "causal_lm":
        return AutoModelForCausalLM.from_pretrained(model_path, **kwargs).cuda().eval()
    if kind == "masked_lm":
        return AutoModelForMaskedLM.from_pretrained(model_path, **kwargs).cuda().eval()
    return AutoModel.from_pretrained(model_path, **kwargs).cuda().eval()


def _extract_logits(out):
    if hasattr(out, "logits"):
        return out.logits
    if hasattr(out, "last_hidden_state"):
        return out.last_hidden_state
    return out[0]


def _bench_fwd(model, inputs, iters: int = 10) -> tuple[torch.Tensor, float]:
    with torch.no_grad():
        for _ in range(3):
            out = _extract_logits(model(**inputs))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            out = _extract_logits(model(**inputs))
        torch.cuda.synchronize()
    return out, (time.perf_counter() - t0) * 1000.0 / iters


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark real HF models with volta-bf16 v2.")
    p.add_argument("--model-path", type=str, required=True)
    p.add_argument("--model-kind", choices=["causal_lm", "masked_lm", "auto"], default="causal_lm")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--iters", type=int, default=8)
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--skip-fp32-ref", action="store_true", help="Use native BF16 as ref on giant models")
    p.add_argument("--train-steps", type=int, default=0)
    p.add_argument("--test-inplace-edit", action="store_true")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--cache-mb", type=int, default=-1)
    args = p.parse_args()

    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(args.model_path, trust_remote_code=args.trust_remote_code)
    vocab = getattr(cfg, "vocab_size", 32000)
    torch.manual_seed(0)
    input_ids = torch.randint(10, min(vocab, 10000), (args.batch_size, args.seq_len), device="cuda")
    inputs = {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}

    print(f"Model: {args.model_path} ({args.model_kind}) | shape=({args.batch_size}, {args.seq_len})")

    ref_logits = None
    if not args.skip_fp32_ref:
        m_fp32 = _load_model(args.model_path, args.model_kind, torch.float32, args.trust_remote_code)
        with torch.no_grad():
            ref_logits = _extract_logits(m_fp32(**inputs)).float().clone()
        del m_fp32
        torch.cuda.empty_cache()

    # Load BF16 model
    m_bf16 = _load_model(args.model_path, args.model_kind, torch.bfloat16, args.trust_remote_code)
    volta_bf16.disable()
    out_native, ms_native = _bench_fwd(m_bf16, inputs, iters=args.iters)
    if ref_logits is None:
        ref_logits = out_native.float().clone()

    volta_bf16.clear_cache()
    volta_bf16.reset_stats()
    with volta_bf16.enabled(force=True, cache_mb=args.cache_mb):
        out_vbf, ms_vbf = _bench_fwd(m_bf16, inputs, iters=args.iters)
        st_vbf = volta_bf16.stats()
        cinfo = volta_bf16.cache_info()

    # Audit coverage if requested
    if args.audit:
        with volta_bf16.enabled(force=True, cache_mb=args.cache_mb):
            with volta_bf16.audit(time_ops=True) as aud:
                with torch.no_grad():
                    _ = m_bf16(**inputs)
            print("\n" + aud.summary(top_k=15))

    # Optional in-place add_/copy_ & frozen-weight input gradient verification
    if args.test_inplace_edit:
        first_lin = next(m for m in m_bf16.modules() if isinstance(m, torch.nn.Linear))
        orig_w = first_lin.weight.detach().clone()
        with volta_bf16.enabled(force=True, cache_mb=args.cache_mb):
            with torch.no_grad():
                y0 = _extract_logits(m_bf16(**inputs)).float().clone()
                first_lin.weight.add_(0.05 * torch.randn_like(first_lin.weight))
                y1_vbf = _extract_logits(m_bf16(**inputs)).float().clone()
        volta_bf16.disable()
        with torch.no_grad():
            y1_nat = _extract_logits(m_bf16(**inputs)).float().clone()
            first_lin.weight.copy_(orig_w)
        diff_edit = (y1_vbf - y1_nat).abs().max().item()
        moved = (y1_vbf - y0).abs().max().item()
        print(f"\n[In-place add_ check] output_moved={moved:.4g} | diff_vs_native_after_edit={diff_edit:.4g}")

        # Frozen-weight input embedding gradient parity (u_params pattern)
        emb = m_bf16.get_input_embeddings()
        with torch.no_grad():
            base_emb = emb(input_ids).detach()
        for p_mod in m_bf16.parameters():
            p_mod.requires_grad_(False)

        e_nat = base_emb.clone().requires_grad_(True)
        volta_bf16.disable()
        _extract_logits(m_bf16(inputs_embeds=e_nat, attention_mask=inputs["attention_mask"])).float().mean().backward()

        e_vbf = base_emb.clone().requires_grad_(True)
        with volta_bf16.enabled(force=True, cache_mb=args.cache_mb):
            _extract_logits(m_bf16(inputs_embeds=e_vbf, attention_mask=inputs["attention_mask"])).float().mean().backward()
        grad_cos = F.cosine_similarity(e_vbf.grad.float().flatten(), e_nat.grad.float().flatten(), dim=0).item()
        print(f"[Frozen-weight input-grad check] grad_cos={grad_cos:.6f}")

    # Optional multi-step training comparison
    if args.train_steps > 0:
        for p_mod in m_bf16.parameters():
            p_mod.requires_grad_(True)
        m_nat_tr = copy.deepcopy(m_bf16).train()
        m_vbf_tr = copy.deepcopy(m_bf16).train()
        opt_n = torch.optim.AdamW(m_nat_tr.parameters(), lr=1e-5)
        opt_v = torch.optim.AdamW(m_vbf_tr.parameters(), lr=1e-5)
        ln, lv = [], []
        volta_bf16.disable()
        t0 = time.perf_counter()
        for _ in range(args.train_steps):
            opt_n.zero_grad()
            loss = _extract_logits(m_nat_tr(**inputs)).float().pow(2).mean()
            loss.backward()
            opt_n.step()
            ln.append(loss.item())
        torch.cuda.synchronize()
        ms_tr_nat = (time.perf_counter() - t0) * 1000.0 / args.train_steps

        with volta_bf16.enabled(force=True, cache_mb=args.cache_mb):
            t0 = time.perf_counter()
            for _ in range(args.train_steps):
                opt_v.zero_grad()
                loss = _extract_logits(m_vbf_tr(**inputs)).float().pow(2).mean()
                loss.backward()
                opt_v.step()
                lv.append(loss.item())
            torch.cuda.synchronize()
            ms_tr_vbf = (time.perf_counter() - t0) * 1000.0 / args.train_steps
        print(
            f"\n[Train {args.train_steps} steps] native={ms_tr_nat:.1f} ms/step (loss {ln[0]:.4f}->{ln[-1]:.4f}) | "
            f"volta={ms_tr_vbf:.1f} ms/step (loss {lv[0]:.4f}->{lv[-1]:.4f}) | speedup={ms_tr_nat / ms_tr_vbf:.2f}x"
        )
        del m_nat_tr, m_vbf_tr

    del m_bf16
    torch.cuda.empty_cache()

    # Naive FP16 comparison
    m_fp16 = _load_model(args.model_path, args.model_kind, torch.float16, args.trust_remote_code)
    volta_bf16.disable()
    out_fp16, ms_fp16 = _bench_fwd(m_fp16, inputs, iters=args.iters)
    del m_fp16
    torch.cuda.empty_cache()

    mn = _logits_metrics(out_native, ref_logits)
    mv = _logits_metrics(out_vbf, ref_logits)
    mh = _logits_metrics(out_fp16, ref_logits)

    print("\n=== Forward Quality & Speed Summary ===")
    print(f"{'Mode':<16} {'ms':>8} {'Speedup':>8} {'KL':>11} {'Top-1':>8} {'Cosine':>10} {'MaxAbs':>10} {'NonFin':>7}")
    print(f"{'native_bf16':<16} {ms_native:>8.2f} {1.00:>7.2f}x {mn['kl']:>11.3e} {mn['top1']:>8.4f} {mn['cos']:>10.6f} {mn['max_abs']:>10.4g} {mn['nonfinite']:>7}")
    print(f"{'volta_bf16':<16} {ms_vbf:>8.2f} {ms_native / ms_vbf:>7.2f}x {mv['kl']:>11.3e} {mv['top1']:>8.4f} {mv['cos']:>10.6f} {mv['max_abs']:>10.4g} {mv['nonfinite']:>7}")
    print(f"{'naive_fp16':<16} {ms_fp16:>8.2f} {ms_native / ms_fp16:>7.2f}x {mh['kl']:>11.3e} {mh['top1']:>8.4f} {mh['cos']:>10.6f} {mh['max_abs']:>10.4g} {mh['nonfinite']:>7}")
    print(f"stats={st_vbf}")
    print(f"cache_info={cinfo}")


if __name__ == "__main__":
    main()
