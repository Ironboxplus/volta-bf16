"""Zero-sync regression, CUDA Graph capture, static cache invalidation, folding, & VRAM guards."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import volta_bf16

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(autouse=True)
def _clean_state():
    volta_bf16.disable()
    volta_bf16.clear_cache()
    volta_bf16.reset_stats()
    volta_bf16.reset_sdpa_downgrades()
    yield
    torch.cuda.set_sync_debug_mode("default")
    volta_bf16.disable()
    volta_bf16.clear_cache()
    volta_bf16.reset_sdpa_downgrades()


def test_zero_host_sync_linear_fwd_bwd_bmm_and_sdpa_fwd():
    torch.manual_seed(0)
    lin1 = nn.Linear(512, 512).cuda().bfloat16()
    lin2 = nn.Linear(512, 512).cuda().bfloat16()
    x = torch.randn(4, 64, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    q = torch.randn(2, 8, 64, 64, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(2, 8, 64, 64, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(2, 8, 64, 64, device="cuda", dtype=torch.bfloat16)
    b1 = torch.randn(4, 64, 128, device="cuda", dtype=torch.bfloat16)
    b2 = torch.randn(4, 128, 64, device="cuda", dtype=torch.bfloat16)

    with volta_bf16.enabled(force=True, cache_mb=64):
        # Warmup once so lazy CUDA/cuBLAS handles and pinned sticky flags are initialized
        _ = lin2(F.silu(lin1(x)))
        _ = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        torch.cuda.synchronize()

        # STRICT ZERO-SYNC CHECK: any .item() / cudaStreamSynchronize raises RuntimeError!
        torch.cuda.set_sync_debug_mode("error")
        try:
            # Linear fwd + bwd (both cache hits & contraction-axis folded backward!)
            h = lin2(F.silu(lin1(x)))
            loss = h.float().sum()
            loss.backward()

            # Uncached fresh weight (cache miss!) must ALSO have zero host sync
            w_fresh = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
            _ = F.linear(x.detach(), w_fresh)

            # BMM must have zero host sync
            _ = torch.bmm(b1, b2)

            # SDPA forward must have zero host sync
            _ = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        finally:
            torch.cuda.set_sync_debug_mode("default")

        torch.cuda.synchronize()
        st = volta_bf16.stats()
        assert st["cache_hits"] >= 1
        assert st["cache_folded_hits"] >= 1
        assert st["sdpa_fp16_fwd"] >= 2


def test_cuda_graph_capture_and_replay():
    torch.manual_seed(1)

    class MiniBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = nn.Linear(256, 768, bias=False)
            self.o = nn.Linear(256, 256, bias=True)
            self.mlp1 = nn.Linear(256, 512, bias=False)
            self.mlp2 = nn.Linear(512, 256, bias=False)

        def forward(self, x):
            B, S, D = x.shape
            qkv = self.qkv(x).view(B, S, 3, 4, 64).permute(2, 0, 3, 1, 4)
            attn = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], is_causal=True)
            attn = attn.transpose(1, 2).reshape(B, S, D)
            x = x + self.o(attn)
            x = x + self.mlp2(F.silu(self.mlp1(x)))
            return x

    block = MiniBlock().cuda().bfloat16().eval()
    static_x = torch.randn(2, 64, 256, device="cuda", dtype=torch.bfloat16)

    with volta_bf16.enabled(force=True, cache_mb=64), torch.no_grad():
        # Warmup on side stream (standard PyTorch CUDA Graph capture requirement)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                _ = block(static_x)
        torch.cuda.current_stream().wait_stream(s)

        eager_out = block(static_x).clone()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            graph_out = block(static_x)

        # Replay with new input values
        new_x = torch.randn_like(static_x)
        static_x.copy_(new_x)
        g.replay()
        torch.cuda.synchronize()

        expected_new = block(new_x)
        assert torch.allclose(graph_out.float(), expected_new.float(), rtol=1e-2, atol=1e-2)
        _ = eager_out


def test_static_admission_cache_invalidation_and_folding():
    torch.manual_seed(2)
    # 4 weights of size (512, 512) -> each fp16 copy is 512*512*2 = 0.5 MiB.
    # Set cache_mb=1 -> holds 2 weights statically (NO LRU thrashing across cyclic 4-layer traversal!).
    # Note: config min cache_mb accepts positive ints (1 MiB = 1,048,576 bytes).
    # Make weights (1024, 512) -> each fp16 copy = 1.0 MiB + 2 KB; set cache_mb=2 -> admits 1 weight (actually 2 MiB holds 1.99).
    ws = [torch.randn(512, 1024, device="cuda", dtype=torch.bfloat16) for _ in range(4)]
    # Each weight fp16 is 512*1024*2 = 1 MiB + 1 KB -> with cache_mb=2, 1 fits cleanly; make (512, 512) -> 0.5 MiB each, 4 weights = 2 MiB; cache_mb=1 admits 1 (since 0.5MB + 1KB * 2 > 1MB).
    # Better: use 4 weights of (1024, 1024) = 2 MiB each, cache_mb = 5 -> admits exactly 2 of the 4!
    ws = [torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16) for _ in range(4)]
    x = torch.randn(64, 1024, device="cuda", dtype=torch.bfloat16)

    with volta_bf16.enabled(force=True, cache_mb=5):
        # Pass 1: admits ws[0], ws[1]; ws[2], ws[3] stay uncached (static admission, no eviction!)
        for w in ws:
            _ = F.linear(x, w)
        info = volta_bf16.cache_info()
        assert info["entries"] == 2

        # Pass 2 & 3: cyclic traversal MUST get 2 hits/pass (50% hit rate, vs 0% under LRU!)
        volta_bf16.reset_stats()
        for _ in range(2):
            for w in ws:
                _ = F.linear(x, w)
        st = volta_bf16.stats()
        assert st["cache_hits"] == 4
        assert st["cache_misses"] == 4

        # In-place add_ MUST immediately invalidate ws[0]!
        y_before = F.linear(x, ws[0]).clone()
        delta = torch.randn_like(ws[0]) * 5.0
        ws[0].add_(delta)
        y_after = F.linear(x, ws[0])
        ref_after = F.linear(x.float(), ws[0].float()).bfloat16()
        assert volta_bf16.stats()["cache_invalidations"] >= 1
        assert not torch.allclose(y_before.float(), y_after.float(), atol=1.0)
        assert torch.allclose(y_after.float(), ref_after.float(), rtol=3e-2, atol=5e-2)

        # In-place copy_ MUST immediately invalidate ws[1]!
        new_w1 = torch.randn_like(ws[1]) * 3.0
        ws[1].copy_(new_w1)
        y1_after = F.linear(x, ws[1])
        ref1_after = F.linear(x.float(), new_w1.float()).bfloat16()
        assert volta_bf16.stats()["cache_invalidations"] >= 2
        assert torch.allclose(y1_after.float(), ref1_after.float(), rtol=3e-2, atol=5e-2)

        # Tied embeddings invalidation test
        embed = nn.Embedding(1024, 1024).cuda().bfloat16()
        lm_head = nn.Linear(1024, 1024, bias=False).cuda().bfloat16()
        lm_head.weight = embed.weight  # tied!
        volta_bf16.clear_cache()
        volta_bf16.reset_stats()
        _ = lm_head(x)
        _ = lm_head(x)
        assert volta_bf16.stats()["cache_hits"] >= 1
        with torch.no_grad():
            embed.weight.add_(2.0)
        y_tied = lm_head(x)
        ref_tied = F.linear(x.float(), embed.weight.float()).bfloat16()
        assert volta_bf16.stats()["cache_invalidations"] >= 1
        assert torch.allclose(y_tied.float(), ref_tied.float(), rtol=3e-2, atol=5e-2)

        # Contraction-axis folding on backward dX = dY @ W
        volta_bf16.clear_cache()
        volta_bf16.reset_stats()
        xr = x.clone().requires_grad_(True)
        w_fold = ws[0]
        yf = F.linear(xr, w_fold)
        yf.sum().backward()
        assert volta_bf16.stats()["cache_folded_hits"] >= 1


def test_lm_head_n_chunk_vram_guard():
    # Dream-7B lm_head shape: M=4096, K=3584, N=152064.
    # Unchunked FP32 C would be 4096 * 152064 * 4 = 2.49 GB!
    # With chunk_mb=64, FP32 scratch must stay <= 64 MiB (total peak overhead bounded).
    M, K, N = 4096, 512, 152064  # Keep K=512 so weight fits comfortably on 16GB GPU while M*N is full Dream lm_head!
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)

    with volta_bf16.enabled(force=True, cache_mb=0, chunk_mb=64):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        base_mem = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()

        y = F.linear(x, w)
        torch.cuda.synchronize()
        peak_delta_mb = (torch.cuda.max_memory_allocated() - base_mem) / (1024**2)
        st = volta_bf16.stats()

    # Output bf16 alone is 4096 * 152064 * 2 = 1188 MiB, w16 is 148 MiB, scratch is 64 MiB (~1400 MiB total)
    # vs unchunked 1188 + 2490 + 148 = ~3826 MiB!
    assert st["n_chunked_calls"] >= 1
    assert peak_delta_mb < 1700.0, f"Expected chunked peak delta < 1700 MiB, got {peak_delta_mb:.1f} MiB"

    # Spot-check numerical accuracy on sample rows & columns
    ref_sample = F.linear(x[:8].float(), w[:256].float()).bfloat16()
    assert torch.allclose(y[:8, :256].float(), ref_sample.float(), rtol=3e-2, atol=5e-2)
    del y, x, w
    torch.cuda.empty_cache()


def test_sdpa_stride0_mask_vram_guard():
    # B=4, H=28, S=1024, D=64 with (B, 1, S, S) bool mask.
    # Materializing (B, H, S, S) fp16 bias would allocate 4*28*1024*1024*2 = 224 MiB (and 13.2 GB across 28 layers saved!).
    # Stride-0 broadcast keeps mask allocation at 4*1*1024*1024*2 = 8 MiB!
    B, H, S, D = 4, 28, 1024, 64
    q = torch.randn(B, H, S, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(B, H, S, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(B, H, S, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    mask = torch.ones(B, 1, S, S, device="cuda", dtype=torch.bool)

    with volta_bf16.enabled(force=True):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        torch.cuda.synchronize()
        # Retained memory for forward output + saved tensors (q16, k16, v16, out16, lse, stride-0 bias)
        # q16/k16/v16/out16/out = 5 * 14.3 MiB = 72 MiB + 8 MiB bias = ~85 MiB (NOT +224 MiB!)
        retained_mb = (torch.cuda.memory_allocated() - base) / (1024**2)
        assert retained_mb < 160.0, f"Mask appears materialized! retained_mb={retained_mb:.1f} MiB"
        out.float().sum().backward()
    del out, q, k, v, mask
    torch.cuda.empty_cache()


def test_coverage_auditor_detects_unhandled_bf16_ops():
    x_lin = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)
    w_lin = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16)
    x_conv = torch.randn(2, 16, 16, 16, device="cuda", dtype=torch.bfloat16)
    w_conv = torch.randn(16, 16, 3, 3, device="cuda", dtype=torch.bfloat16)

    with volta_bf16.enabled(force=True):
        with volta_bf16.audit(time_ops=True) as aud:
            _ = F.linear(x_lin, w_lin)
            _ = F.conv2d(x_conv, w_conv, padding=1)
        summary = aud.summary()
        unhandled_names = [r.op_name for r in aud.unhandled()]
        handled_names = [r.op_name for r in aud.handled()]

    assert any("mm" in n for n in handled_names)
    assert any("convolution" in n for n in unhandled_names)
    assert "volta-bf16 Coverage Audit" in summary
