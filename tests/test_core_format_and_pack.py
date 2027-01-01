"""Core format, lossless BF16->FP16 packing audit, embedding unpack, eb_scalar, SWAR PRMT, and SASS audit tests."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import shutil
import struct
import subprocess
import sys

import pytest
import torch

import volta_bf16

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_sass_audit():
    tool_path = REPO_ROOT / "tools" / "sass_audit.py"
    assert tool_path.is_file(), f"Missing {tool_path}"
    spec = importlib.util.spec_from_file_location("sass_audit", tool_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_core_headers_have_zero_pytorch_includes():
    core_dir = REPO_ROOT / "volta_bf16" / "core"
    assert not (core_dir / "kernels.cu").exists(), "Legacy monolithic kernels.cu must be split and removed"
    assert not (REPO_ROOT / "volta_bf16" / "csrc").exists(), "Legacy volta_bf16/csrc/ must be removed"

    expected_files = [
        core_dir / "format.cuh",
        core_dir / "kernels.cuh",
        core_dir / "train_kernels.cuh",
        core_dir / "pack.cu",
        core_dir / "act_pack.cu",
        core_dir / "epilogue.cu",
        core_dir / "train_kernels.cu",
    ]
    for path in expected_files:
        assert path.is_file(), f"Missing split core file: {path}"

    forbidden = [
        "<ATen/",
        "<torch/",
        "<c10/",
        "<Python.h>",
        "TORCH_LIBRARY",
        "ldmatrix",
        "mma.sync.aligned.m16n8k8",
        "IMMA",
    ]
    for path in expected_files:
        text = path.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in text, f"Forbidden token {token!r} found in {path}"

    format_text = (core_dir / "format.cuh").read_text(encoding="utf-8")
    assert "defined(__FAST_MATH__)" not in format_text, "Dead __FAST_MATH__ macro must be removed"
    required_helpers = [
        "kBf16ZeroRowExp",
        "bf16_pow2_f32",
        "bf16_ldexp_3step",
        "fast_ldexp_bf16",
        "f32x2_to_bf16x2_rn",
        "f32_to_bf16_rn",
        "bf16_u4_max_abs",
        "bf16_u4_scan_max_and_nf",
        "bf16_combine_max_nf",
        "bf16_packed_to_row_exp",
        "bf16_u4_scale_single_mul",
        "bf16_prepare_cold_scale",
        "bf16x2_ldexp_to_half2_bits",
    ]
    for sym in required_helpers:
        assert sym in format_text, f"Missing numeric primitive {sym!r} in format.cuh"

    kernels_text = (core_dir / "kernels.cuh").read_text(encoding="utf-8")
    assert "#define VOLTA_BF16_CORE_ABI 4" in kernels_text
    for path in expected_files:
        assert "inline namespace v0_4" in path.read_text(encoding="utf-8"), (
            f"Missing ABI inline namespace v0_4 in {path}"
        )


def test_sass_audit_ptxas_and_sass_parsers():
    sa = _load_sass_audit()

    good_ptxas = """
ptxas info    : Compiling entry function '_ZN10volta_bf164core10ok_kernel1Ev' for 'sm_70'
ptxas info    : Function properties for _ZN10volta_bf164core10ok_kernel1Ev
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 38 registers, 256 bytes smem, 416 bytes cmem[0]
ptxas info    : Compiling entry function '_ZN10volta_bf164core10ok_kernel2Ev' for 'sm_75'
ptxas info    : Function properties for _ZN10volta_bf164core10ok_kernel2Ev
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 64 registers, used 1 barriers, 49152 bytes smem, 400 bytes cmem[0]
"""
    res = sa.audit_ptxas_log_text(good_ptxas, max_smem_bytes=48 * 1024)
    assert res.ok, res.errors
    assert len(res.kernels) == 2
    assert res.max_smem_bytes == 49152

    bad_spill = """
ptxas info    : Compiling entry function '_ZN10volta_bf164core9bad_spillEv' for 'sm_70'
ptxas info    : Function properties for _ZN10volta_bf164core9bad_spillEv
    16 bytes stack frame, 8 bytes spill stores, 8 bytes spill loads
ptxas info    : Used 64 registers, 128 bytes smem, 416 bytes cmem[0]
"""
    res_spill = sa.audit_ptxas_log_text(bad_spill, max_smem_bytes=48 * 1024)
    assert not res_spill.ok
    assert any("spill" in e.lower() for e in res_spill.errors)

    bad_smem = """
ptxas info    : Compiling entry function '_ZN10volta_bf164core8bad_smemEv' for 'sm_70'
ptxas info    : Function properties for _ZN10volta_bf164core8bad_smemEv
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 32 registers, 49168 bytes smem, 416 bytes cmem[0]
"""
    res_smem = sa.audit_ptxas_log_text(bad_smem, max_smem_bytes=48 * 1024)
    assert not res_smem.ok
    assert any("smem" in e.lower() for e in res_smem.errors)

    empty_res = sa.audit_ptxas_log_text("", max_smem_bytes=48 * 1024)
    assert not empty_res.ok

    # Comments and symbol names containing STL/LDL must NOT trigger false positives.
    clean_sass = """
Fatbin elf code:
================
arch = sm_70
code version = [1,7]
\tcode for sm_70
\t\tFunction : _ZN10volta_bf164core18STL_LDL_name_checkEv
\t// Comment mentioning STL and LDL instructions
        /*0000*/                   MOV R1, c[0x0][0x28] ;
        /*0010*/                   LDG.E.128.SYS R4, [R2] ;
        /*0020*/                   STS.128 [R6], R4 ;
        /*0030*/                   HMMA.884.F32.F32.STEP0 R8, R4.reuse, R12.reuse, R8 ;
        /*0040*/                   STG.E.SYS [R2], R8 ;
        /*0050*/                   EXIT ;
"""
    sass_ok = sa.audit_sass_text(clean_sass, require_archs=["sm_70"])
    assert sass_ok.ok, sass_ok.errors
    assert sass_ok.stl_count == 0
    assert sass_ok.ldl_count == 0
    assert "sm_70" in sass_ok.archs_seen

    dirty_sass = """
Fatbin elf code:
================
arch = sm_70
\tcode for sm_70
\t\tFunction : _ZN10volta_bf164core10spilling_kEv
        /*0000*/                   MOV R1, c[0x0][0x28] ;
        /*0010*/              @P0  STL.E [R1+0x10], R4 ;
        /*0020*/                   LDL.64 R4, [R1+0x10] ;
        /*0030*/                   EXIT ;
"""
    sass_bad = sa.audit_sass_text(dirty_sass, require_archs=["sm_70"])
    assert not sass_bad.ok
    assert sass_bad.stl_count == 1
    assert sass_bad.ldl_count == 1

    # Predicated @PT / @!PT / @UPT / @!UPT spill instructions must be caught
    pred_sass = """
Fatbin elf code:
================
arch = sm_75
\tcode for sm_75
\t\tFunction : _ZN10volta_bf164core12pred_spillsEv
        /*0000*/              @PT  STL [R1], R4 ;
        /*0010*/             @!PT  LDL.128 R4, [R1+0x10] ;
        /*0020*/             @UPT  STL.E [R2], R8 ;
        /*0030*/            @!UPT  LDL.64 R6, [R1] ;
        /*0040*/                   EXIT ;
"""
    sass_pred = sa.audit_sass_text(pred_sass, require_archs=["sm_75"])
    assert not sass_pred.ok
    assert sass_pred.stl_count == 2
    assert sass_pred.ldl_count == 2

    # ptxas line with lmem before smem must still detect SMEM > 48 KiB
    lmem_smem_ptxas = """
ptxas info    : Compiling entry function '_ZN10volta_bf164core9lmem_smemEv' for 'sm_70'
ptxas info    : Function properties for _ZN10volta_bf164core9lmem_smemEv
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 40 registers, 16 bytes lmem, 65536 bytes smem, 416 bytes cmem[0]
"""
    res_lmem = sa.audit_ptxas_log_text(lmem_smem_ptxas, max_smem_bytes=48 * 1024)
    assert not res_lmem.ok
    assert res_lmem.max_smem_bytes == 65536
    assert any("smem" in e.lower() for e in res_lmem.errors)

    # Missing required arch must fail in BOTH ptxas and SASS audits
    res_missing_ptxas_arch = sa.audit_ptxas_log_text(
        good_ptxas, max_smem_bytes=48 * 1024, require_archs=["sm_70", "sm_75", "sm_80"]
    )
    assert not res_missing_ptxas_arch.ok
    assert any("sm_80" in e for e in res_missing_ptxas_arch.errors)

    res_missing_sass_arch = sa.audit_sass_text(clean_sass, require_archs=["sm_70", "sm_75"])
    assert not res_missing_sass_arch.ok
    assert any("sm_75" in e for e in res_missing_sass_arch.errors)

    # Zero SASS functions must fail
    res_zero_funcs = sa.audit_sass_text("arch = sm_70\n", require_archs=["sm_70"])
    assert not res_zero_funcs.ok
    assert res_zero_funcs.functions_seen == 0

    # Disallowed FP32 .FTZ arithmetic opcodes (FMUL.FTZ / FADD.FTZ / FFMA.FTZ / FMNMX.FTZ) must fail
    ftz_sass = """
Fatbin elf code:
================
arch = sm_70
\tcode for sm_70
\t\tFunction : _ZN10volta_bf164core4v0_412fast_math_fnEv
        /*0000*/                   FMUL.FTZ R4, R2, R3 ;
        /*0010*/                   FADD.FTZ R5, R4, R2 ;
        /*0020*/                   FFMA.FTZ R6, R4, R5, R2 ;
        /*0030*/                   FMNMX.FTZ R7, R6, R2, !PT ;
        /*0040*/                   EXIT ;
"""
    res_ftz = sa.audit_sass_text(ftz_sass, require_archs=["sm_70"])
    assert not res_ftz.ok
    assert res_ftz.ftz_count == 4
    assert any("FTZ" in e for e in res_ftz.errors)

    # Strict IEEE div.rn.f32 / sqrt.rn.f32 internal ptxas FTZ idioms (with MUFU.RCP/RSQ + non-FTZ user ops) pass
    ieee_div_sqrt_sass = """
Fatbin elf code:
================
arch = sm_70
\tcode for sm_70
\t\tFunction : _ZN10volta_bf164core4v0_414ieee_div_sqrtEv
        /*0000*/                   FMUL R4, R2, R3 ;
        /*0010*/                   FADD R5, R4, R2 ;
        /*0020*/                   MUFU.RSQ R6, R5 ;
        /*0030*/                   FMUL.FTZ R7, R5, R6 ;
        /*0040*/                   MUFU.RCP R8, R7 ;
        /*0050*/                   FADD.FTZ R9, -R8, -RZ ;
        /*0060*/                   FFMA R10, R8, R9, R8 ;
        /*0070*/                   EXIT ;
"""
    res_ieee_div = sa.audit_sass_text(ieee_div_sqrt_sass, require_archs=["sm_70"])
    assert res_ieee_div.ok, res_ieee_div.errors
    assert res_ieee_div.ftz_count == 0

    # Even with MUFU.RSQ/RCP, 100% FTZ FMUL/FADD (as under --use_fast_math / --ftz=true) must fail
    fast_div_sass = """
Fatbin elf code:
================
arch = sm_70
\tcode for sm_70
\t\tFunction : _ZN10volta_bf164core4v0_413fast_math_divEv
        /*0000*/                   MUFU.RCP R6, R3 ;
        /*0010*/                   FMUL.FTZ R4, R2, R6 ;
        /*0020*/                   FADD.FTZ R5, R4, R2 ;
        /*0030*/                   EXIT ;
"""
    res_fast_div = sa.audit_sass_text(fast_div_sass, require_archs=["sm_70"])
    assert not res_fast_div.ok
    assert res_fast_div.ftz_count == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_pack_tensor_audit_lossless_and_extreme_ranges():
    volta_bf16._ext.ext()
    torch.manual_seed(10)

    # Normal aligned & unaligned tensors
    for shape in ((64, 256), (37, 131), (1, 7)):
        x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
        y16, exp_i16, loss_count = torch.ops.volta_bf16.pack_tensor_audit(x, 15)
        assert y16.shape == x.shape and y16.dtype == torch.float16
        assert exp_i16.shape == (1,) and exp_i16.dtype == torch.int16
        assert loss_count.shape == (1,) and loss_count.dtype == torch.int64
        assert int(loss_count.item()) == 0
        recon = torch.ldexp(y16.double(), exp_i16.to(torch.int32)).float().bfloat16()
        assert torch.equal(recon.view(torch.uint16), x.view(torch.uint16))

    # Extreme scales: 1e20, 2^-120, 2^-133 (BF16 subnormal min), BF16 max
    for val in (1e20, 2.0**-120, 2.0**-133, float(torch.finfo(torch.bfloat16).max)):
        x = torch.full((32, 64), val, device="cuda", dtype=torch.bfloat16)
        x[0, 1] = -val
        x[0, 2] = 0.0
        y16, exp_i16, loss_count = torch.ops.volta_bf16.pack_tensor_audit(x, 15)
        assert int(loss_count.item()) == 0
        assert torch.isfinite(y16).all()
        recon = torch.ldexp(y16.double(), exp_i16.to(torch.int32)).float().bfloat16()
        assert torch.equal(recon.view(torch.uint16), x.view(torch.uint16))

    # All-zero tensor
    xz = torch.zeros((16, 32), device="cuda", dtype=torch.bfloat16)
    yz, ez, lz = torch.ops.volta_bf16.pack_tensor_audit(xz, 15)
    assert int(ez.item()) == 0 and int(lz.item()) == 0
    assert (yz == 0).all()

    # Zero-length tensor
    xe = torch.empty((0, 64), device="cuda", dtype=torch.bfloat16)
    ye, ee, le = torch.ops.volta_bf16.pack_tensor_audit(xe, 15)
    assert ye.shape == (0, 64) and int(ee.item()) == 0 and int(le.item()) == 0

    # Non-finite values must be counted as lossy
    xnf = torch.ones((8, 16), device="cuda", dtype=torch.bfloat16)
    xnf[0, 0] = float("nan")
    xnf[1, 3] = float("inf")
    xnf[2, 5] = float("-inf")
    _, _, lnf = torch.ops.volta_bf16.pack_tensor_audit(xnf, 15)
    assert int(lnf.item()) == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_pack_tensor_dynamic_range_gt_2pow32_and_per_row_fallback():
    volta_bf16._ext.ext()

    # Row 0 ~ 1e20, Row 1 ~ 1.0 -> intra-tensor range > 2^66 >> 2^32, but intra-row range == 1.
    x = torch.empty((4, 64), device="cuda", dtype=torch.bfloat16)
    x[0, :] = 1e20
    x[1, :] = 1.0
    x[2, :] = 2.0**-120
    x[3, :] = 0.0

    _, _, tensor_loss = torch.ops.volta_bf16.pack_tensor_audit(x, 15)
    assert int(tensor_loss.item()) == 128  # rows 1 and 2 underflow under row 0's exponent

    # Per-row fallback recovers lossless 0-loss packing!
    y_row, e_row, row_loss = torch.ops.volta_bf16.pack_rows_audit(x, 15)
    assert int(row_loss.item()) == 0
    assert e_row.shape == (4,) and e_row.dtype == torch.int16
    recon = torch.ldexp(y_row.double(), e_row.to(torch.int32)[:, None]).float().bfloat16()
    assert torch.equal(recon.view(torch.uint16), x.view(torch.uint16))

    # Intra-row dynamic range > 2^32 must report loss_count > 0 even per-row
    x_bad_row = torch.full((2, 32), 1e20, device="cuda", dtype=torch.bfloat16)
    x_bad_row[0, 5] = 1.0
    x_bad_row[1, 7] = 1.0
    _, _, bad_row_loss = torch.ops.volta_bf16.pack_rows_audit(x_bad_row, 15)
    assert int(bad_row_loss.item()) == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_pack_inplace_bitwise_identical_to_out_of_place():
    volta_bf16._ext.ext()
    torch.manual_seed(20)

    # 1. Per-tensor in-place vs out-of-place (aligned, unaligned, lossy, all-zero, empty)
    cases = [
        torch.randn((64, 256), device="cuda", dtype=torch.bfloat16),
        torch.randn((37, 131), device="cuda", dtype=torch.bfloat16),
        torch.zeros((16, 48), device="cuda", dtype=torch.bfloat16),
        torch.empty((0, 32), device="cuda", dtype=torch.bfloat16),
    ]
    lossy = torch.full((16, 64), 1e20, device="cuda", dtype=torch.bfloat16)
    lossy[3, 7] = 1.0
    cases.append(lossy)

    for src in cases:
        y_oop, e_oop, l_oop = torch.ops.volta_bf16.pack_tensor_audit(src, 15)
        buf = src.clone()
        e_ip, l_ip = torch.ops.volta_bf16.pack_tensor_inplace_audit(buf, 15)
        assert torch.equal(e_ip, e_oop)
        assert torch.equal(l_ip, l_oop)
        assert torch.equal(buf.view(torch.uint16), y_oop.view(torch.uint16))

    # 2. Per-row in-place vs out-of-place (aligned vec path, unaligned general path, extreme, lossy, empty)
    row_cases = [
        torch.randn((64, 256), device="cuda", dtype=torch.bfloat16),
        torch.randn((37, 131), device="cuda", dtype=torch.bfloat16),
        torch.randn((5, 3), device="cuda", dtype=torch.bfloat16),
        torch.empty((0, 64), device="cuda", dtype=torch.bfloat16),
        torch.empty((8, 0), device="cuda", dtype=torch.bfloat16),
    ]
    ext_rows = torch.randn((8, 128), device="cuda", dtype=torch.bfloat16)
    ext_rows[0, :] = 2.0**-133
    ext_rows[1, :] = float(torch.finfo(torch.bfloat16).max)
    ext_rows[2, :] = 0.0
    ext_rows[3, 0] = 1e20
    ext_rows[3, 1] = 1.0
    row_cases.append(ext_rows)

    for src in row_cases:
        y_oop, e_oop, l_oop = torch.ops.volta_bf16.pack_rows_audit(src, 15)
        buf = src.clone()
        e_ip, l_ip = torch.ops.volta_bf16.pack_rows_inplace_audit(buf, 15)
        assert torch.equal(e_ip, e_oop)
        assert torch.equal(l_ip, l_oop)
        assert torch.equal(buf.view(torch.uint16), y_oop.view(torch.uint16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_unpack_fp16_embedding_i32_i64_padding_nosync_and_graph():
    volta_bf16._ext.ext()
    torch.manual_seed(30)

    for H in (256, 131):  # 16B aligned vectorized path & unaligned general path
        V = 128
        w = torch.randn((V, H), device="cuda", dtype=torch.bfloat16)
        w[1, :] = 2.0**-130
        w[2, :] = 2.0**100
        w[3, :] = 123.0  # will test as padding_idx

        # Per-row packed embedding (lossless across extreme rows)
        w16_row, exp_row, loss_row = torch.ops.volta_bf16.pack_rows_audit(w, 15)
        assert int(loss_row.item()) == 0

        # Per-tensor packed embedding (normal range rows)
        w_norm = torch.randn((V, H), device="cuda", dtype=torch.bfloat16)
        w16_ten, exp_ten, loss_ten = torch.ops.volta_bf16.pack_tensor_audit(w_norm, 15)
        assert int(loss_ten.item()) == 0

        for idx_dtype in (torch.int32, torch.int64):
            # Include valid indices, padding_idx=3, and out-of-bounds (<0 and >=V)
            idx_1d = torch.tensor([0, 1, 2, 3, 17, -1, V, V + 5, 127], device="cuda", dtype=idx_dtype)
            out_row = torch.ops.volta_bf16.unpack_fp16_embedding(w16_row, exp_row, idx_1d, 3)
            assert out_row.shape == (9, H) and out_row.dtype == torch.bfloat16
            for pos, tok in enumerate(idx_1d.tolist()):
                if tok == 3 or tok < 0 or tok >= V:
                    assert (out_row[pos] == 0).all()
                else:
                    assert torch.equal(out_row[pos].view(torch.uint16), w[tok].view(torch.uint16))

            # 2D indices with per-tensor exponent and padding_idx=-1 (disabled)
            idx_2d = torch.randint(0, V, (4, 11), device="cuda", dtype=idx_dtype)
            out_ten = torch.ops.volta_bf16.unpack_fp16_embedding(w16_ten, exp_ten, idx_2d, -1)
            assert out_ten.shape == (4, 11, H) and out_ten.dtype == torch.bfloat16
            expected = w_norm[idx_2d.long()]
            assert torch.equal(out_ten.view(torch.uint16), expected.view(torch.uint16))

    # Zero host sync + CUDA Graph capture & replay
    V, H = 256, 256
    w = torch.randn((V, H), device="cuda", dtype=torch.bfloat16)
    w16, exp_t, loss_t = torch.ops.volta_bf16.pack_tensor_audit(w, 15)
    assert int(loss_t.item()) == 0
    static_idx = torch.randint(0, V, (32,), device="cuda", dtype=torch.int32)

    # Warmup
    _ = torch.ops.volta_bf16.unpack_fp16_embedding(w16, exp_t, static_idx, -1)
    torch.cuda.synchronize()

    # Strict zero-sync check
    torch.cuda.set_sync_debug_mode("error")
    try:
        out_nosync = torch.ops.volta_bf16.unpack_fp16_embedding(w16, exp_t, static_idx, -1)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()
    assert torch.equal(out_nosync.view(torch.uint16), w[static_idx.long()].view(torch.uint16))

    # CUDA Graph capture & replay
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            _ = torch.ops.volta_bf16.unpack_fp16_embedding(w16, exp_t, static_idx, -1)
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        graph_out = torch.ops.volta_bf16.unpack_fp16_embedding(w16, exp_t, static_idx, -1)

    new_idx = torch.randint(0, V, (32,), device="cuda", dtype=torch.int32)
    static_idx.copy_(new_idx)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(graph_out.view(torch.uint16), w[new_idx.long()].view(torch.uint16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_epilogue_ldexp_eb_scalar_and_extreme_1e35_times_1e_minus35():
    volta_bf16._ext.ext()
    torch.manual_seed(40)

    # Parity between eb=None + eb_scalar and explicit eb vector on aligned & unaligned shapes
    for M, N in ((32, 128), (17, 131)):
        c = torch.randn((M, N), device="cuda", dtype=torch.float32)
        ea = torch.randint(-30, 30, (M,), device="cuda", dtype=torch.int16)
        eb_scalar = -19
        eb_vec = torch.full((N,), eb_scalar, device="cuda", dtype=torch.int16)
        bias = torch.randn((N,), device="cuda", dtype=torch.bfloat16)

        out_scalar = torch.ops.volta_bf16.epilogue_ldexp(c, ea, None, bias, 0.75, 1.25, eb_scalar)
        out_vec = torch.ops.volta_bf16.epilogue_ldexp(c, ea, eb_vec, bias, 0.75, 1.25)
        assert torch.equal(out_scalar.view(torch.uint16), out_vec.view(torch.uint16))

    # Extreme range: 1e35 * 1e-35 = 1.0 (summed over K=64 -> ~64.0) with ZERO FP32 overflow/underflow!
    M, K, N = 32, 64, 128
    a = torch.full((M, K), 1e35, device="cuda", dtype=torch.bfloat16)
    w = torch.full((N, K), 1e-35, device="cuda", dtype=torch.bfloat16)

    a16, ea, loss_a = torch.ops.volta_bf16.pack_rows_audit(a, 15)
    w16, ew, loss_w = torch.ops.volta_bf16.pack_tensor_audit(w, 15)
    assert int(loss_a.item()) == 0 and int(loss_w.item()) == 0

    c_fp32 = a16.float() @ w16.float().t()
    out = torch.ops.volta_bf16.epilogue_ldexp(c_fp32, ea, None, None, 1.0, 0.0, int(ew.item()))
    assert torch.isfinite(out).all()
    exact_elem = float(a[0, 0].double().item() * w[0, 0].double().item() * K)
    expected = torch.full((M, N), exact_elem, device="cuda", dtype=torch.bfloat16)
    assert torch.equal(out.view(torch.uint16), expected.view(torch.uint16))


def _ref_e4m3fn_to_fp16_bits(code: int) -> int | None:
    """Exact OCP E4M3FN byte -> FP16 uint16 bit pattern (None for NaN codes 0x7F/0xFF)."""
    sign = (code >> 7) & 1
    exp = (code >> 3) & 0xF
    mant = code & 0x7
    if exp == 15 and mant == 7:
        return None
    if exp == 0:
        if mant == 0:
            return sign << 15
        val = (mant / 512.0) * (-1.0 if sign else 1.0)
    else:
        val = (1.0 + mant / 8.0) * (2.0 ** (exp - 7)) * (-1.0 if sign else 1.0)
    return int(torch.tensor(val, dtype=torch.float16).view(torch.uint16).item())


def _ref_e8m0_to_fp32_bits(code: int) -> int | None:
    """Exact OCP MX v1.0 UE8M0 byte -> FP32 uint32 bit pattern (None for NaN code 255)."""
    if code == 255:
        return None
    if code == 0:
        return 0x00400000  # 2^-127 exact IEEE FP32 subnormal
    return code << 23


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_swar_prmt_unpack_tables_bitwise_on_cuda():
    mod = volta_bf16._ext.ext()
    e4m3_h, e5m2_h, e2m1_h, e8m0_f = mod.verify_swar_unpack_cuda()

    assert e4m3_h.shape == (256,) and e4m3_h.dtype == torch.float16
    assert e5m2_h.shape == (256,) and e5m2_h.dtype == torch.float16
    assert e2m1_h.shape == (16,) and e2m1_h.dtype == torch.float16
    assert e8m0_f.shape == (256,) and e8m0_f.dtype == torch.float32

    e4m3_bits = e4m3_h.cpu().view(torch.uint16).tolist()
    e4m3_nan = torch.isnan(e4m3_h.cpu()).tolist()
    for code in range(256):
        ref = _ref_e4m3fn_to_fp16_bits(code)
        if ref is None:
            assert e4m3_nan[code], f"E4M3FN code 0x{code:02X} expected NaN"
        else:
            assert e4m3_bits[code] == ref, (
                f"E4M3FN mismatch at 0x{code:02X}: got 0x{e4m3_bits[code]:04X}, expected 0x{ref:04X}"
            )

    e5m2_bits = e5m2_h.cpu().view(torch.uint16).tolist()
    for code in range(256):
        assert e5m2_bits[code] == (code << 8), (
            f"E5M2 mismatch at 0x{code:02X}: got 0x{e5m2_bits[code]:04X}, expected 0x{code << 8:04X}"
        )

    e2m1_expected_vals = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ]
    e2m1_bits = e2m1_h.cpu().view(torch.uint16).tolist()
    for code, expected_val in enumerate(e2m1_expected_vals):
        ref_bits = struct.unpack("<H", struct.pack("<e", expected_val))[0]
        assert e2m1_bits[code] == ref_bits, (
            f"E2M1 mismatch at 0x{code:X}: got 0x{e2m1_bits[code]:04X}, expected 0x{ref_bits:04X}"
        )

    e8m0_bits = e8m0_f.cpu().view(torch.int32).tolist()
    e8m0_nan = torch.isnan(e8m0_f.cpu()).tolist()
    for code in range(256):
        ref = _ref_e8m0_to_fp32_bits(code)
        if ref is None:
            assert e8m0_nan[code], f"E8M0 code {code} expected NaN"
        else:
            got_u32 = e8m0_bits[code] & 0xFFFFFFFF
            assert got_u32 == ref, f"E8M0 mismatch at {code}: got 0x{got_u32:08X}, expected 0x{ref:08X}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_meta_fake_tensors_for_new_ops():
    volta_bf16._ext.ext()

    xm = torch.empty((16, 64), device="meta", dtype=torch.bfloat16)
    y16, exp_t, loss_t = torch.ops.volta_bf16.pack_tensor_audit(xm, 15)
    assert y16.shape == (16, 64) and y16.dtype == torch.float16
    assert exp_t.shape == (1,) and exp_t.dtype == torch.int16
    assert loss_t.shape == (1,) and loss_t.dtype == torch.int64

    exp_ip, loss_ip = torch.ops.volta_bf16.pack_tensor_inplace_audit(xm, 15)
    assert exp_ip.shape == (1,) and exp_ip.dtype == torch.int16
    assert loss_ip.shape == (1,) and loss_ip.dtype == torch.int64

    yr, er, lr = torch.ops.volta_bf16.pack_rows_audit(xm, 15)
    assert yr.shape == (16, 64) and yr.dtype == torch.float16
    assert er.shape == (16,) and er.dtype == torch.int16
    assert lr.shape == (1,) and lr.dtype == torch.int64

    er_ip, lr_ip = torch.ops.volta_bf16.pack_rows_inplace_audit(xm, 15)
    assert er_ip.shape == (16,) and er_ip.dtype == torch.int16
    assert lr_ip.shape == (1,) and lr_ip.dtype == torch.int64

    wm = torch.empty((100, 64), device="meta", dtype=torch.float16)
    em = torch.empty((1,), device="meta", dtype=torch.int16)
    idx_m = torch.empty((2, 7), device="meta", dtype=torch.int32)
    emb_m = torch.ops.volta_bf16.unpack_fp16_embedding(wm, em, idx_m, -1)
    assert emb_m.shape == (2, 7, 64) and emb_m.dtype == torch.bfloat16

    cm = torch.empty((16, 32), device="meta", dtype=torch.float32)
    eam = torch.empty((16,), device="meta", dtype=torch.int16)
    out_m = torch.ops.volta_bf16.epilogue_ldexp(cm, eam, None, None, 1.0, 0.0, -5)
    assert out_m.shape == (16, 32) and out_m.dtype == torch.bfloat16

    ew_m, loss_m, err_m, nf_m = torch.ops.volta_bf16.audit_groups_ro(xm, 16, 15)
    assert ew_m.shape == (16,) and ew_m.dtype == torch.int16
    assert loss_m.shape == (1,) and loss_m.dtype == torch.int64
    assert err_m.shape == (1,) and err_m.dtype == torch.float32
    assert nf_m.shape == (1,) and nf_m.dtype == torch.int32

    torch.ops.volta_bf16.convert_groups_inplace(xm, ew_m)

    ei_m = torch.ops.volta_bf16.quantize_rows_inplace(xm, None, 15)
    assert ei_m.shape == (16,) and ei_m.dtype == torch.int16

    out_f32_m = torch.ops.volta_bf16.epilogue_ldexp_f32(cm, eam, None, None, 1.0, -5)
    assert out_f32_m.shape == (16, 32) and out_f32_m.dtype == torch.float32

    wm_norm = torch.empty((64,), device="meta", dtype=torch.bfloat16)
    rm_y16, rm_e = torch.ops.volta_bf16.fused_rmsnorm_pack(xm, wm_norm, 1e-6, False, 15)
    assert rm_y16.shape == (16, 64) and rm_y16.dtype == torch.float16
    assert rm_e.shape == (16,) and rm_e.dtype == torch.int16

    res_m = torch.empty((16, 64), device="meta", dtype=torch.bfloat16)
    arm_y16, arm_e = torch.ops.volta_bf16.fused_add_rmsnorm_pack(xm, res_m, wm_norm, 1e-6, True, 15)
    assert arm_y16.shape == (16, 64) and arm_y16.dtype == torch.float16
    assert arm_e.shape == (16,) and arm_e.dtype == torch.int16

    gu_m = torch.empty((16, 128), device="meta", dtype=torch.bfloat16)
    am_y16, am_e = torch.ops.volta_bf16.fused_act_mul_pack(gu_m, 0, 15)
    assert am_y16.shape == (16, 64) and am_y16.dtype == torch.float16
    assert am_e.shape == (16,) and am_e.dtype == torch.int16

    c2d_m = torch.empty((16, 128), device="meta", dtype=torch.float32)
    ep_y16, ep_e = torch.ops.volta_bf16.epilogue_act_mul_pack_f32(c2d_m, eam, None, -3, 1, 15)
    assert ep_y16.shape == (16, 64) and ep_y16.dtype == torch.float16
    assert ep_e.shape == (16,) and ep_e.dtype == torch.int16


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_pack_neg_zero_all_nan_all_inf_and_subnormal_2pow_minus17_vs_minus18():
    volta_bf16._ext.ext()

    # 1. Signed -0.0 (0x8000) preservation with loss_count == 0
    neg_zero_u16 = torch.tensor([0x8000, 0x0000, 0x3F80, 0xBF80] * 16, device="cuda", dtype=torch.uint16)
    x_nz = neg_zero_u16.view(torch.bfloat16).view(8, 8)
    for pack_fn in (volta_bf16.pack_tensor_audit, volta_bf16.pack_rows_audit):
        y16, exp_i16, loss = pack_fn(x_nz, 15)
        assert int(loss.item()) == 0
        # -0.0 in BF16 (0x8000) must map to -0.0 in FP16 (0x8000)
        assert torch.equal(y16.view(torch.uint16)[:, 0], torch.full((8,), 0x8000, device="cuda", dtype=torch.uint16))
        shift = exp_i16.to(torch.int32) if exp_i16.numel() == 1 else exp_i16.to(torch.int32)[:, None]
        recon = torch.ldexp(y16.double(), shift).float().bfloat16()
        assert torch.equal(recon.view(torch.uint16), x_nz.view(torch.uint16))

    # 2. All-NaN and all-Inf tensors: exp == 0, loss_count == numel
    x_all_nan = torch.full((8, 8), float("nan"), device="cuda", dtype=torch.bfloat16)
    x_all_inf = torch.full((8, 8), float("inf"), device="cuda", dtype=torch.bfloat16)
    x_all_inf[4:, :] = float("-inf")
    for bad in (x_all_nan, x_all_inf):
        _, e_t, l_t = volta_bf16.pack_tensor_audit(bad, 15)
        assert int(e_t.item()) == 0 and int(l_t.item()) == bad.numel()
        _, e_r, l_r = volta_bf16.pack_rows_audit(bad, 15)
        assert (e_r == 0).all() and int(l_r.item()) == bad.numel()

    # 3. Exact subnormal-precision boundary with max = 2^14 (shift = 0):
    #    - [2^-17, 2^-16): all 128 BF16 mantissas are exact multiples of 2^-24 (FP16 min subnormal) -> loss == 0
    #    - [2^-18, 2^-17): 64 even mantissas lossless, 64 odd mantissas lose 1 bit -> loss == 64
    max_u16 = torch.tensor([((127 + 14) << 7)], device="cuda", dtype=torch.uint16)  # exact 2^14 = 16384.0
    m = torch.arange(128, device="cuda", dtype=torch.int32)
    vals_m17 = (((127 - 17) << 7) | m).to(torch.uint16).view(torch.bfloat16)
    vals_m18 = (((127 - 18) << 7) | m).to(torch.uint16).view(torch.bfloat16)
    row_m17 = torch.cat([max_u16.view(torch.bfloat16), vals_m17]).view(1, 129)
    row_m18 = torch.cat([max_u16.view(torch.bfloat16), vals_m18]).view(1, 129)

    for pack_fn in (volta_bf16.pack_tensor_audit, volta_bf16.pack_rows_audit):
        _, e17, l17 = pack_fn(row_m17, 15)
        assert int(e17.item()) == 0 and int(l17.item()) == 0
        _, e18, l18 = pack_fn(row_m18, 15)
        assert int(e18.item()) == 0 and int(l18.item()) == 64


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_pack_rows_inplace_unaligned_and_padded_stride_zero_clobber():
    volta_bf16._ext.ext()
    torch.manual_seed(50)

    # 1. K % 8 == 0 but unaligned base pointer (x[:, 1:65]) + padded stride(0) == 80 > K == 64
    full = torch.randn((16, 80), device="cuda", dtype=torch.bfloat16)
    full[:, 0] = 42.0
    full[:, 65:] = -77.5
    sub = full[:, 1:65]
    assert sub.shape == (16, 64) and sub.stride() == (80, 1) and (sub.data_ptr() % 16 != 0)
    y_oop, e_oop, l_oop = volta_bf16.pack_rows_audit(sub, 15)
    e_ip, l_ip = volta_bf16.pack_rows_inplace_audit(sub, 15)
    assert torch.equal(e_ip, e_oop)
    assert torch.equal(l_ip, l_oop)
    assert torch.equal(sub.view(torch.uint16), y_oop.view(torch.uint16))
    assert (full[:, 0] == 42.0).all()
    assert (full[:, 65:] == -77.5).all()

    # 2. 16B-aligned vectorized path with padded stride(0) == 72 > K == 64
    full2 = torch.randn((16, 72), device="cuda", dtype=torch.bfloat16)
    full2[:, 64:] = 19.25
    sub2 = full2[:, :64]
    assert sub2.shape == (16, 64) and sub2.stride() == (72, 1) and (sub2.data_ptr() % 16 == 0)
    y_oop2, e_oop2, l_oop2 = volta_bf16.pack_rows_audit(sub2, 15)
    e_ip2, l_ip2 = volta_bf16.pack_rows_inplace_audit(sub2, 15)
    assert torch.equal(e_ip2, e_oop2)
    assert torch.equal(l_ip2, l_oop2)
    assert torch.equal(sub2.view(torch.uint16), y_oop2.view(torch.uint16))
    assert (full2[:, 64:] == 19.25).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_pack_inplace_version_bump_reuse_nosync_graph_and_validation():
    volta_bf16._ext.ext()
    torch.manual_seed(60)

    # 1. Version bump on in-place pack + inference_mode compatibility
    buf_t = torch.randn((32, 64), device="cuda", dtype=torch.bfloat16)
    ver_t0 = buf_t._version
    volta_bf16.pack_tensor_inplace_audit(buf_t, 15)
    assert buf_t._version == ver_t0 + 1

    buf_r = torch.randn((32, 64), device="cuda", dtype=torch.bfloat16)
    ver_r0 = buf_r._version
    volta_bf16.pack_rows_inplace_audit(buf_r, 15)
    assert buf_r._version == ver_r0 + 1

    with torch.inference_mode():
        buf_inf = torch.randn((16, 64), device="cuda", dtype=torch.bfloat16)
        _, l_inf = volta_bf16.pack_tensor_inplace_audit(buf_inf, 15)
        assert int(l_inf.item()) == 0

    # 2. Repeated reuse across lossy -> lossless inputs has zero stale state
    lossy = torch.full((8, 64), 1e20, device="cuda", dtype=torch.bfloat16)
    lossy[:, 0] = 1.0
    clean = torch.randn((8, 64), device="cuda", dtype=torch.bfloat16)
    _, _, l1 = volta_bf16.pack_tensor_audit(lossy, 15)
    _, _, l2 = volta_bf16.pack_tensor_audit(clean, 15)
    assert int(l1.item()) == 8 and int(l2.item()) == 0
    _, _, lr1 = volta_bf16.pack_rows_audit(lossy, 15)
    _, _, lr2 = volta_bf16.pack_rows_audit(clean, 15)
    assert int(lr1.item()) == 8 and int(lr2.item()) == 0

    # 3. Zero host sync & CUDA Graph capture/replay for pack ops + top-level wrappers
    static_x = torch.randn((32, 128), device="cuda", dtype=torch.bfloat16)
    static_ip = static_x.clone()
    _ = volta_bf16.pack_tensor_audit(static_x, 15)
    _ = volta_bf16.pack_rows_audit(static_x, 15)
    torch.cuda.synchronize()

    torch.cuda.set_sync_debug_mode("error")
    try:
        y_ns, e_ns, l_ns = volta_bf16.pack_tensor_audit(static_x, 15)
        _ = volta_bf16.pack_rows_audit(static_x, 15)
        _ = volta_bf16.pack_tensor_inplace_audit(static_ip, 15)
        _ = volta_bf16.unpack_fp16_embedding(y_ns, e_ns, torch.arange(4, device="cuda", dtype=torch.int32))
        c_ns = torch.randn((32, 64), device="cuda", dtype=torch.float32)
        ea_ns = torch.zeros((32,), device="cuda", dtype=torch.int16)
        _ = volta_bf16.epilogue_ldexp(c_ns, ea_ns, None, None, 1.0, 0.0, -3)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()
    assert int(l_ns.item()) == 0

    # CUDA Graph capture/replay for pack_tensor_audit & pack_rows_inplace_audit
    g_src = torch.randn((16, 64), device="cuda", dtype=torch.bfloat16)
    g_ip = g_src.clone()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            _ = volta_bf16.pack_tensor_audit(g_src, 15)
            _ = volta_bf16.pack_rows_inplace_audit(g_ip, 15)
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        gy, ge, gl = volta_bf16.pack_tensor_audit(g_src, 15)
        ge_ip, gl_ip = volta_bf16.pack_rows_inplace_audit(g_ip, 15)

    fresh = torch.randn((16, 64), device="cuda", dtype=torch.bfloat16) * 100.0
    g_src.copy_(fresh)
    g_ip.copy_(fresh)
    g.replay()
    torch.cuda.synchronize()
    ry, re_ref, rl = volta_bf16.pack_tensor_audit(fresh, 15)
    ry_r, re_r, rl_r = volta_bf16.pack_rows_audit(fresh, 15)
    assert torch.equal(gy.view(torch.uint16), ry.view(torch.uint16))
    assert torch.equal(ge, re_ref) and torch.equal(gl, rl)
    assert torch.equal(g_ip.view(torch.uint16), ry_r.view(torch.uint16))
    assert torch.equal(ge_ip, re_r) and torch.equal(gl_ip, rl_r)

    # 4. Input validation rejections
    req_grad = torch.randn((8, 16), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    with pytest.raises(RuntimeError, match="requires_grad"):
        volta_bf16.pack_tensor_inplace_audit(req_grad, 15)
    with pytest.raises(RuntimeError, match="requires_grad"):
        volta_bf16.pack_rows_inplace_audit(req_grad, 15)

    c = torch.randn((8, 16), device="cuda", dtype=torch.float32)
    ea = torch.zeros((8,), device="cuda", dtype=torch.int16)
    eb = torch.zeros((16,), device="cuda", dtype=torch.int16)
    with pytest.raises(RuntimeError, match="mutually exclusive"):
        volta_bf16.epilogue_ldexp(c, ea, eb, None, 1.0, 0.0, 3)
    with pytest.raises(ValueError, match="mutually exclusive"):
        volta_bf16.ops.epilogue_ldexp_ref(c.cpu(), ea.cpu(), eb.cpu(), None, 1.0, 0.0, 3)

    with pytest.raises(RuntimeError, match="target_exp"):
        volta_bf16.pack_tensor_audit(clean, 1001)
    with pytest.raises(RuntimeError, match="target_exp"):
        volta_bf16.pack_rows_audit(clean, -1001)

    w16_ok = torch.zeros((16, 32), device="cuda", dtype=torch.float16)
    exp_cpu = torch.zeros((1,), device="cpu", dtype=torch.int16)
    idx_cuda = torch.zeros((4,), device="cuda", dtype=torch.int32)
    idx_cpu = torch.zeros((4,), device="cpu", dtype=torch.int32)
    exp_cuda = torch.zeros((1,), device="cuda", dtype=torch.int16)
    with pytest.raises(RuntimeError):
        volta_bf16.unpack_fp16_embedding(w16_ok, exp_cpu, idx_cuda)
    with pytest.raises(RuntimeError):
        volta_bf16.unpack_fp16_embedding(w16_ok, exp_cuda, idx_cpu)


def _ref_audit_groups(x: torch.Tensor, num_groups: int, target_exp: int = 15):
    """Exact CPU reference for grouped BF16->FP16 read-only audit."""
    x_cpu = x.detach().cpu().contiguous()
    if num_groups == 0:
        return torch.empty((0,), dtype=torch.int16), 0, 0.0, 0
    group_elems = x_cpu.numel() // num_groups
    if group_elems == 0:
        return torch.zeros((num_groups,), dtype=torch.int16), 0, 0.0, 0
    xg = x_cpu.view(num_groups, group_elems)
    xf = xg.float()
    finite = torch.isfinite(xf)
    has_nf = int((~finite).any().item())
    abs_fin = torch.where(finite, xf.abs(), torch.zeros_like(xf))
    amax = abs_fin.amax(dim=1)
    has_nz = amax > 0
    safe_amax = torch.where(has_nz, amax, torch.ones_like(amax))
    _, frexp_e = torch.frexp(safe_amax)
    ew = torch.where(has_nz, frexp_e.to(torch.int32) - target_exp, torch.zeros_like(frexp_e, dtype=torch.int32))
    ew_i16 = ew.to(torch.int16)

    shift = (-ew).to(torch.int32)[:, None]
    y16 = torch.ldexp(xf.double(), shift).float().to(torch.float16)
    recon = torch.ldexp(y16.double(), (-shift)).float().to(torch.bfloat16)
    mismatch = (~finite) | (recon.view(torch.uint16) != xg.view(torch.uint16))
    loss_count = int(mismatch.sum().item())
    fin_mismatch = finite & (recon.view(torch.uint16) != xg.view(torch.uint16))
    if fin_mismatch.any():
        max_abs_err = float((xf[fin_mismatch] - recon.float()[fin_mismatch]).abs().max().item())
    else:
        max_abs_err = 0.0
    return ew_i16, loss_count, max_abs_err, has_nf


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_audit_groups_ro_all_modes_exact_and_non_mutating():
    volta_bf16._ext.ext()
    torch.manual_seed(70)

    # 1. All 4 grouping modes + multi-CTA large G=1 & G=E + unaligned group_elems
    cases = [
        ("G=1 2D", torch.randn((64, 256), device="cuda", dtype=torch.bfloat16), 1),
        ("G=1 large multi-CTA", torch.randn((16384, 512), device="cuda", dtype=torch.bfloat16), 1),
        ("G=E 3D experts", torch.randn((8, 32, 128), device="cuda", dtype=torch.bfloat16), 8),
        ("G=E large multi-CTA", torch.randn((4, 512, 256), device="cuda", dtype=torch.bfloat16), 4),
        ("G=R 2D rows", torch.randn((128, 256), device="cuda", dtype=torch.bfloat16), 128),
        ("G=R large", torch.randn((4096, 128), device="cuda", dtype=torch.bfloat16), 4096),
        ("G=E*R 3D expert-rows", torch.randn((4, 32, 128), device="cuda", dtype=torch.bfloat16), 128),
        ("G=1 unaligned small", torch.randn((1, 131), device="cuda", dtype=torch.bfloat16), 1),
        ("G=1 unaligned multi-CTA", torch.randn((1, 70003), device="cuda", dtype=torch.bfloat16), 1),
        ("G=R unaligned", torch.randn((19, 131), device="cuda", dtype=torch.bfloat16), 19),
    ]
    for label, x, g in cases:
        orig_bits = x.view(torch.uint16).clone()
        ver0 = x._version
        ew, loss_c, max_err, has_nf = torch.ops.volta_bf16.audit_groups_ro(x, g, 15)
        # Strictly read-only: bitwise unmodified & version counter untouched
        assert torch.equal(x.view(torch.uint16), orig_bits), f"{label}: input mutated!"
        assert x._version == ver0, f"{label}: version counter bumped!"
        ref_ew, ref_loss, ref_err, ref_nf = _ref_audit_groups(x, g, 15)
        assert torch.equal(ew.cpu(), ref_ew), f"{label}: ew mismatch"
        assert int(loss_c.item()) == ref_loss, f"{label}: loss_count mismatch"
        assert float(max_err.item()) == ref_err, f"{label}: max_abs_err mismatch"
        assert int(has_nf.item()) == ref_nf, f"{label}: has_nonfinite mismatch"

    # 2. Lossy case verifying exact loss_count AND exact max_abs_err (both 1-CTA & multi-CTA)
    for shape, g in (((8, 128), 8), ((1, 80000), 1)):
        x_lossy = torch.full(shape, 1e20, device="cuda", dtype=torch.bfloat16)
        x_lossy.view(-1)[3] = 1.25
        x_lossy.view(-1)[17] = -3.5
        orig_bits = x_lossy.view(torch.uint16).clone()
        ew, loss_c, max_err, has_nf = torch.ops.volta_bf16.audit_groups_ro(x_lossy, g, 15)
        assert torch.equal(x_lossy.view(torch.uint16), orig_bits)
        ref_ew, ref_loss, ref_err, ref_nf = _ref_audit_groups(x_lossy, g, 15)
        assert torch.equal(ew.cpu(), ref_ew)
        assert int(loss_c.item()) == ref_loss == 2
        assert float(max_err.item()) == ref_err == 3.5
        assert int(has_nf.item()) == 0

    # 3. NaN / +Inf / -Inf detection (both 1-CTA and multi-CTA) + finite error not polluted
    for shape, g in (((8, 64), 8), ((1, 70000), 1)):
        x_nf = torch.full(shape, 1e20, device="cuda", dtype=torch.bfloat16)
        x_nf.view(-1)[0] = float("nan")
        x_nf.view(-1)[5] = float("inf")
        x_nf.view(-1)[9] = float("-inf")
        x_nf.view(-1)[11] = 2.5  # finite underflow error = 2.5
        orig_bits = x_nf.view(torch.uint16).clone()
        ew, loss_c, max_err, has_nf = torch.ops.volta_bf16.audit_groups_ro(x_nf, g, 15)
        assert torch.equal(x_nf.view(torch.uint16), orig_bits)
        ref_ew, ref_loss, ref_err, ref_nf = _ref_audit_groups(x_nf, g, 15)
        assert torch.equal(ew.cpu(), ref_ew)
        assert int(loss_c.item()) == ref_loss == 4
        assert float(max_err.item()) == ref_err == 2.5
        assert int(has_nf.item()) == 1

    # 4. Zero groups & empty tensors
    x_zero = torch.zeros((16, 64), device="cuda", dtype=torch.bfloat16)
    x_zero[3, :] = 4.0
    ew_z, l_z, e_z, nf_z = torch.ops.volta_bf16.audit_groups_ro(x_zero, 16, 15)
    ref_ew_z, ref_l_z, ref_e_z, ref_nf_z = _ref_audit_groups(x_zero, 16, 15)
    assert torch.equal(ew_z.cpu(), ref_ew_z)
    assert int(l_z.item()) == ref_l_z == 0 and float(e_z.item()) == 0.0 and int(nf_z.item()) == 0

    x_empty0 = torch.empty((0, 64), device="cuda", dtype=torch.bfloat16)
    ew0, l0, e0, nf0 = torch.ops.volta_bf16.audit_groups_ro(x_empty0, 0, 15)
    assert ew0.shape == (0,) and int(l0.item()) == 0 and float(e0.item()) == 0.0 and int(nf0.item()) == 0

    x_empty_ge = torch.empty((8, 0), device="cuda", dtype=torch.bfloat16)
    ew_ge, l_ge, e_ge, nf_ge = torch.ops.volta_bf16.audit_groups_ro(x_empty_ge, 8, 15)
    assert ew_ge.shape == (8,) and (ew_ge == 0).all()
    assert int(l_ge.item()) == 0 and float(e_ge.item()) == 0.0 and int(nf_ge.item()) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_convert_groups_inplace_bitwise_all_modes():
    volta_bf16._ext.ext()
    torch.manual_seed(80)

    cases = [
        ("G=1 2D", (64, 256), 1),
        ("G=1 large 16384x512", (16384, 512), 1),
        ("G=E 3D experts", (8, 32, 128), 8),
        ("G=R 2D rows", (128, 256), 128),
        ("G=R large 4096x128", (4096, 128), 4096),
        ("G=E*R 3D expert-rows", (4, 32, 128), 128),
        ("G=1 unaligned", (1, 70003), 1),
        ("G=R unaligned", (73, 131), 73),
    ]
    for label, shape, g in cases:
        src = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
        ew, loss_c, _, _ = torch.ops.volta_bf16.audit_groups_ro(src, g, 15)
        assert int(loss_c.item()) == 0
        buf = src.clone()
        ver0 = buf._version
        torch.ops.volta_bf16.convert_groups_inplace(buf, ew)
        assert buf._version == ver0 + 1

        # Exact FP32/FP64 reference
        src_g = src.cpu().view(g, -1)
        shift = (-ew.cpu().to(torch.int32))[:, None]
        ref_fp16 = torch.ldexp(src_g.double(), shift).float().to(torch.float16).view(shape)
        assert torch.equal(buf.cpu().view(torch.uint16), ref_fp16.view(torch.uint16)), f"{label}: bitwise mismatch"

    # Reject requires_grad=True
    req_grad = torch.randn((8, 16), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    ew_dummy = torch.zeros((1,), device="cuda", dtype=torch.int16)
    with pytest.raises(RuntimeError, match="requires_grad"):
        torch.ops.volta_bf16.convert_groups_inplace(req_grad, ew_dummy)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_quantize_rows_inplace_parity_active_rows_and_graph():
    volta_bf16._ext.ext()
    torch.manual_seed(90)

    # 1. Bitwise parity vs quantize_rows across K (1-pass <=2048, 1-pass <=4096, 2-pass >4096, unaligned)
    for K in (128, 768, 2048, 4096, 8192, 131):
        R = 37
        x = torch.randn((R, K), device="cuda", dtype=torch.bfloat16)
        x[0, :] = 0.0
        x[1, :] = 1e35
        x[2, :] = 2.0**-133
        x[3, 0] = float("nan")
        x[3, 1] = 3.5

        y_ref, e_ref = torch.ops.volta_bf16.quantize_rows(x, 15)
        buf = x.clone()
        ver0 = buf._version
        e_ip = torch.ops.volta_bf16.quantize_rows_inplace(buf, None, 15)
        assert buf._version == ver0 + 1
        assert torch.equal(e_ip, e_ref), f"K={K}: e_inv mismatch"
        assert torch.equal(buf.view(torch.uint16), y_ref.view(torch.uint16)), f"K={K}: FP16 bits mismatch"

    # 2. Padded stride0 > K (aligned and unaligned base ptr) without clobbering padding columns
    full = torch.randn((16, 80), device="cuda", dtype=torch.bfloat16)
    full[:, 0] = 11.5
    full[:, 65:] = -23.25
    sub = full[:, 1:65]
    y_sub_ref, e_sub_ref = torch.ops.volta_bf16.quantize_rows(sub, 15)
    e_sub_ip = torch.ops.volta_bf16.quantize_rows_inplace(sub, None, 15)
    assert torch.equal(e_sub_ip, e_sub_ref)
    assert torch.equal(sub.view(torch.uint16), y_sub_ref.view(torch.uint16))
    assert (full[:, 0] == 11.5).all() and (full[:, 65:] == -23.25).all()

    # 3. active_rows_ptr leaves rows >= active_rows 100% bitwise untouched even when filled with NaN
    for K in (256, 4096, 8192, 131):
        max_rows = 24
        active = 9
        x = torch.randn((max_rows, K), device="cuda", dtype=torch.bfloat16)
        # Fill inactive rows with distinct non-canonical NaN bit patterns (0x7FC1..0x7FFF)
        nan_bits = (0x7FC1 + (torch.arange(K, device="cuda", dtype=torch.int32) % 30)).to(torch.uint16)
        x[active:, :].view(torch.uint16).copy_(nan_bits.unsqueeze(0).expand(max_rows - active, K))
        inactive_orig = x[active:, :].view(torch.uint16).clone()

        y_act_ref, e_act_ref = torch.ops.volta_bf16.quantize_rows(x[:active], 15)
        active_t = torch.tensor([active], device="cuda", dtype=torch.int32)
        buf = x.clone()
        e_ip = torch.ops.volta_bf16.quantize_rows_inplace(buf, active_t, 15)

        assert torch.equal(e_ip[:active], e_act_ref), f"K={K}: active e_inv mismatch"
        assert torch.equal(buf[:active].view(torch.uint16), y_act_ref.view(torch.uint16)), f"K={K}: active bits mismatch"
        assert torch.equal(buf[active:].view(torch.uint16), inactive_orig), f"K={K}: inactive NaN rows clobbered!"

    # 4. Overlapping strided tensor must be rejected
    base = torch.randn((1024,), device="cuda", dtype=torch.bfloat16)
    overlap = base.as_strided((8, 64), (16, 1))
    with pytest.raises(RuntimeError):
        torch.ops.volta_bf16.quantize_rows_inplace(overlap, None, 15)

    # 5. CUDA Graph capture & replay with dynamic GPU active_rows_ptr
    max_rows, K = 32, 2048
    g_buf = torch.randn((max_rows, K), device="cuda", dtype=torch.bfloat16)
    g_active = torch.tensor([5], device="cuda", dtype=torch.int32)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            _ = torch.ops.volta_bf16.quantize_rows_inplace(g_buf, g_active, 15)
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        g_e = torch.ops.volta_bf16.quantize_rows_inplace(g_buf, g_active, 15)

    for dyn_active in (0, 7, 19):
        fresh = torch.randn((max_rows, K), device="cuda", dtype=torch.bfloat16)
        fresh[dyn_active:, :] = float("nan")
        tail_bits = fresh[dyn_active:, :].view(torch.uint16).clone()
        g_buf.copy_(fresh)
        g_active.fill_(dyn_active)
        g.replay()
        torch.cuda.synchronize()
        if dyn_active > 0:
            y_r, e_r = torch.ops.volta_bf16.quantize_rows(fresh[:dyn_active], 15)
            assert torch.equal(g_e[:dyn_active], e_r)
            assert torch.equal(g_buf[:dyn_active].view(torch.uint16), y_r.view(torch.uint16))
        assert torch.equal(g_buf[dyn_active:].view(torch.uint16), tail_bits)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_epilogue_ldexp_f32_exact_biases_and_extreme_range():
    volta_bf16._ext.ext()
    torch.manual_seed(100)

    for M, N in ((32, 128), (17, 131)):
        c = torch.randn((M, N), device="cuda", dtype=torch.float32)
        ea = torch.randint(-30, 30, (M,), device="cuda", dtype=torch.int16)
        eb = torch.randint(-30, 30, (N,), device="cuda", dtype=torch.int16)
        bias_bf16 = torch.randn((N,), device="cuda", dtype=torch.bfloat16)
        bias_f32 = torch.randn((N,), device="cuda", dtype=torch.float32)

        for alpha in (1.0, 0.375):
            # 1. eb_rows + no bias, bf16 bias, f32 bias
            for bias in (None, bias_bf16, bias_f32):
                out = torch.ops.volta_bf16.epilogue_ldexp_f32(c, ea, eb, bias, alpha, 0)
                assert out.dtype == torch.float32 and out.shape == (M, N)
                exp_sum = ea.to(torch.int32)[:, None] + eb.to(torch.int32)[None, :]
                ref = torch.ldexp((c * alpha).double(), exp_sum).float()
                if bias is not None:
                    ref = ref + bias.float()[None, :]
                assert torch.equal(out, ref), f"Mismatch for M={M}, N={N}, alpha={alpha}, bias={bias.dtype if bias is not None else None}"

            # 2. eb_scalar + f32 bias
            eb_scalar = -13
            out_s = torch.ops.volta_bf16.epilogue_ldexp_f32(c, ea, None, bias_f32, alpha, eb_scalar)
            exp_sum_s = ea.to(torch.int32)[:, None] + eb_scalar
            ref_s = torch.ldexp((c * alpha).double(), exp_sum_s).float() + bias_f32[None, :]
            assert torch.equal(out_s, ref_s)

    # 3. Extreme range: 1e35 * 1e-35 = 1.0 (summed over K=64 -> ~64.0) exact in FP32
    M, K, N = 16, 64, 128
    a = torch.full((M, K), 1e35, device="cuda", dtype=torch.bfloat16)
    w = torch.full((N, K), 1e-35, device="cuda", dtype=torch.bfloat16)
    a16, ea, la = torch.ops.volta_bf16.pack_rows_audit(a, 15)
    w16, ew, lw = torch.ops.volta_bf16.pack_tensor_audit(w, 15)
    assert int(la.item()) == 0 and int(lw.item()) == 0
    c_fp32 = a16.float() @ w16.float().t()
    out = torch.ops.volta_bf16.epilogue_ldexp_f32(c_fp32, ea, None, None, 1.0, int(ew.item()))
    assert out.dtype == torch.float32 and torch.isfinite(out).all()
    exact_val = float(a[0, 0].double().item() * w[0, 0].double().item() * K)
    expected = torch.full((M, N), exact_val, device="cuda", dtype=torch.float32)
    assert torch.equal(out, expected)

    # 4. Mutually exclusive eb and eb_scalar rejected
    c_small = torch.randn((4, 8), device="cuda", dtype=torch.float32)
    ea_small = torch.zeros((4,), device="cuda", dtype=torch.int16)
    eb_small = torch.zeros((8,), device="cuda", dtype=torch.int16)
    with pytest.raises(RuntimeError, match="mutually exclusive"):
        torch.ops.volta_bf16.epilogue_ldexp_f32(c_small, ea_small, eb_small, None, 1.0, 5)


def _ref_f32_bits_to_bf16_u16(u32: int) -> int:
    """Exact IEEE-754 RNE FP32 uint32 -> BF16 uint16 (canonical qNaN 0x7FC0 for all NaNs)."""
    exp = (u32 >> 23) & 0xFF
    mant = u32 & 0x7FFFFF
    if exp == 0xFF and mant != 0:
        return 0x7FC0
    rounded = (u32 + 0x7FFF + ((u32 >> 16) & 1)) & 0xFFFFFFFF
    return (rounded >> 16) & 0xFFFF


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_format_bf16_helpers_gpu_self_test():
    mod = volta_bf16._ext.ext()
    bf16_max = float(torch.finfo(torch.bfloat16).max)
    bf16_sub_min = 2.0**-133

    # 1. bf16_ldexp_3step & fast_ldexp_bf16 across e in [-300, 300] + extreme/special cases
    ldexp_cases = [
        (1.5, 0),
        (1.5, 126),
        (1.5, -126),
        (1.5, 127),
        (1.5, -127),
        (1.5, 128),
        (1.5, -128),
        (bf16_sub_min, 147),
        (bf16_sub_min, 192),
        (bf16_sub_min, 253),
        (bf16_sub_min, 378),
        (bf16_max, -128),
        (bf16_max, -253),
        (bf16_max, -378),
        (-bf16_max, -378),
        (0.0, 200),
        (-0.0, -200),
        (float("inf"), -200),
        (float("-inf"), 200),
        (float("nan"), 15),
        (float("nan"), 200),
    ]
    for e in range(-300, 301):
        ldexp_cases.append((1.375, e))
        ldexp_cases.append((-bf16_sub_min, e))
    ldexp_in = torch.tensor([x for x, _ in ldexp_cases], device="cuda", dtype=torch.float32)
    ldexp_exp = torch.tensor([e for _, e in ldexp_cases], device="cuda", dtype=torch.int32)

    # 2. Vector helpers & bf16_prepare_cold_scale across target_exp = 15, 0, 60, -200, +200
    neg_zero = torch.tensor([0x8000], dtype=torch.uint16).view(torch.bfloat16).item()
    vec_specs = [
        # (target_exp, 8 bf16 values)
        (15, [1.5, -2.25, 0.0, neg_zero, 4.0, -0.5, 0.125, -3.5]),
        (15, [0.0, neg_zero, 0.0, neg_zero, 0.0, 0.0, neg_zero, 0.0]),  # strictly all-zero -> kBf16ZeroRowExp
        (15, [bf16_sub_min, -bf16_sub_min, 0.0, neg_zero, bf16_sub_min, 0.0, 0.0, 0.0]),  # shift=+147
        (15, [bf16_max, -bf16_max, 0.0, neg_zero, 2.0**120, -2.0**120, 1.0, 0.0]),
        (15, [1.0, float("nan"), -4.0, float("inf"), float("-inf"), 0.0, neg_zero, 2.0]),  # mixed finite + nf
        (15, [float("nan"), float("inf"), float("-inf"), float("nan"), float("inf"), float("-inf"), float("nan"), float("inf")]),
        (0, [bf16_max, -bf16_max, 0.0, neg_zero, 2.0**120, -2.0**120, 2.0**127, 0.0]),  # e=+128, shift=-128 < -126!
        (0, [bf16_sub_min, -bf16_sub_min, 0.0, neg_zero, bf16_sub_min, 0.0, 0.0, 0.0]),  # e=-132, shift=+132 > 126!
        (0, [1.5, -2.0, 0.0, neg_zero, 0.5, -0.25, 3.0, -1.0]),
        (60, [bf16_sub_min, -bf16_sub_min, 0.0, neg_zero, bf16_sub_min, 0.0, 0.0, 0.0]),  # e=-192, shift=+192 (2 steps!)
        (60, [bf16_max, -bf16_max, 0.0, neg_zero, 2.0**120, 0.0, 0.0, 0.0]),  # e=+68, shift=-68
        (-200, [bf16_max, -bf16_max, 0.0, neg_zero, float("inf"), float("-inf"), float("nan"), 1.0]),  # shift=-328 -> clamp -318
        (200, [bf16_sub_min, -bf16_sub_min, 0.0, neg_zero, float("inf"), float("-inf"), float("nan"), bf16_sub_min]),  # shift=+332 -> clamp +318
    ]
    vec_in = torch.tensor([vals for _, vals in vec_specs], device="cuda", dtype=torch.bfloat16)
    # Preserve exact -0.0 bit pattern in lane 3 (and lane 1 of all-zero row)
    for row_idx, (_, vals) in enumerate(vec_specs):
        bits = [
            0x8000 if (v == 0.0 and struct.pack("<f", v)[3] == 0x80) else int(torch.tensor(v, dtype=torch.bfloat16).view(torch.uint16).item())
            for v in vals
        ]
        vec_in[row_idx].view(torch.uint16).copy_(torch.tensor(bits, device="cuda", dtype=torch.uint16))
    target_exps = torch.tensor([te for te, _ in vec_specs], device="cuda", dtype=torch.int32)

    # 3. f32x2_to_bf16x2_rn exact bit-level edge cases (NaNs, ties, max finite overflow, subnormals, +-0/+-Inf)
    f32_pair_u32 = [
        (0x7F800001, 0xFFFFFFFF),  # signaling NaN & all-ones negative qNaN -> 0x7FC0 / 0x7FC0
        (0x7FC00000, 0xFF800001),  # canonical qNaN & negative sNaN
        (0x7FFFFFFF, 0x3F800000),  # NaN paired with +1.0
        (0xBF800000, 0xFFC00001),  # -1.0 paired with negative qNaN
        (0x3F808000, 0x3F808001),  # tie-to-even (even LSB stays 0x3F80) vs > half (rounds up to 0x3F81)
        (0x3F818000, 0x3F817FFF),  # tie-to-even (odd LSB rounds to 0x3F82) vs < half (stays 0x3F81)
        (0xBF808000, 0xBF818000),  # negative ties-to-even
        (0x7F7F7FFF, 0x7F7F8000),  # max finite BF16 vs overflow to +Inf on tie
        (0x7F7FFFFF, 0xFF7F7FFF),  # FP32 max finite -> +Inf vs -max finite BF16
        (0xFF7F8000, 0xFF7FFFFF),  # negative max finite overflow to -Inf
        (0x00000000, 0x80000000),  # +0.0 and -0.0
        (0x00000001, 0x80000001),  # +/- FP32 min subnormal -> +0.0 / -0.0
        (0x00008000, 0x00008001),  # subnormal tie to 0 vs round up to BF16 min subnormal (0x0001)
        (0x00018000, 0x003F8000),  # subnormal odd tie -> 0x0002 & 0x0040
        (0x00400000, 0x00408000),  # exact subnormal & even tie
        (0x007F7FFF, 0x007F8000),  # subnormal->normal boundary (0x007F vs carry to 0x0080)
        (0x7F800000, 0xFF800000),  # +Inf and -Inf
    ]
    torch.manual_seed(105)
    rand_f32 = torch.randn((128, 2), dtype=torch.float32) * 1e4
    rand_u32 = rand_f32.view(torch.int32).tolist()
    for a_i, b_i in rand_u32:
        f32_pair_u32.append((a_i & 0xFFFFFFFF, b_i & 0xFFFFFFFF))
    pair_i32 = torch.tensor(
        [[struct.unpack("<i", struct.pack("<I", a))[0], struct.unpack("<i", struct.pack("<I", b))[0]]
         for a, b in f32_pair_u32],
        device="cuda",
        dtype=torch.int32,
    )

    ldexp_out, fast_ldexp_out, out_fp16, out_exp, out_inv_s, out_max_abs, out_packed, out_bf16x2 = (
        mod.verify_format_bf16_helpers_cuda(ldexp_in, ldexp_exp, vec_in, target_exps, pair_i32)
    )

    # Verify bf16_ldexp_3step & fast_ldexp_bf16 (both bit-exact vs FP64 ldexp and vs each other)
    ldexp_out_cpu = ldexp_out.cpu()
    fast_ldexp_out_cpu = fast_ldexp_out.cpu()
    for i, (x, e) in enumerate(ldexp_cases):
        got = ldexp_out_cpu[i]
        got_fast = fast_ldexp_out_cpu[i]
        ref = torch.ldexp(torch.tensor(x, dtype=torch.float64), torch.tensor(e, dtype=torch.int32)).float()
        if torch.isnan(ref):
            assert torch.isnan(got), f"ldexp case {i} expected NaN, got {got}"
            assert torch.isnan(got_fast), f"fast_ldexp case {i} expected NaN, got {got_fast}"
        else:
            ref_bits = ref.view(torch.int32).item()
            assert got.view(torch.int32).item() == ref_bits, (
                f"ldexp case {i} ({x}, {e}): got {got.item()}, ref {ref.item()}"
            )
            assert got_fast.view(torch.int32).item() == ref_bits, (
                f"fast_ldexp case {i} ({x}, {e}): got {got_fast.item()}, ref {ref.item()}"
            )

    # Verify f32x2_to_bf16x2_rn exact bit-for-bit parity (including canonical 0x7FC0 NaNs)
    got_bf16x2_cpu = out_bf16x2.cpu().tolist()
    for i, (ua, ub) in enumerate(f32_pair_u32):
        got_u32 = got_bf16x2_cpu[i] & 0xFFFFFFFF
        ref_lo = _ref_f32_bits_to_bf16_u16(ua)
        ref_hi = _ref_f32_bits_to_bf16_u16(ub)
        ref_u32 = ref_lo | (ref_hi << 16)
        assert got_u32 == ref_u32, (
            f"f32x2_to_bf16x2_rn pair {i} (0x{ua:08X}, 0x{ub:08X}): "
            f"got 0x{got_u32:08X}, expected 0x{ref_u32:08X}"
        )

    # Verify bf16_u4_max_abs, bf16_u4_scan_max_and_nf, bf16_combine_max_nf, bf16_packed_to_row_exp,
    # bf16_prepare_cold_scale, and bf16_u4_scale_single_mul
    assert torch.isfinite(out_inv_s).all(), f"Non-finite inv_s returned: {out_inv_s.cpu().tolist()}"
    assert (out_packed != -1).all(), "bf16_combine_max_nf disagreed with bf16_u4_scan_max_and_nf"

    vec_cpu = vec_in.cpu()
    fp16_cpu = out_fp16.cpu()
    exp_cpu = out_exp.cpu().tolist()
    max_abs_cpu = out_max_abs.cpu().tolist()
    packed_cpu = out_packed.cpu().tolist()

    for r, (te, _) in enumerate(vec_specs):
        raw_u16 = vec_cpu[r].view(torch.uint16).tolist()
        abs_u16 = [u & 0x7FFF for u in raw_u16]
        assert max_abs_cpu[r] == max(abs_u16), f"row {r}: max_abs mismatch"

        fin_abs = [a for a in abs_u16 if a < 0x7F80]
        has_nf = 1 if any(a >= 0x7F80 for a in abs_u16) else 0
        expected_max_fin = max(fin_abs) if fin_abs else 0
        assert packed_cpu[r] == (expected_max_fin | (has_nf << 16)), f"row {r}: packed mismatch"

        if expected_max_fin == 0:
            expected_e = 0 if has_nf else -32768
            shift_ref = 0
        else:
            amax_f32 = struct.unpack("<f", struct.pack("<I", expected_max_fin << 16))[0]
            _, frexp_e = torch.frexp(torch.tensor(amax_f32, dtype=torch.float32))
            expected_e = int(frexp_e.item()) - te
            shift_ref = -expected_e
        assert exp_cpu[r] == expected_e, f"row {r} (te={te}): exp got {exp_cpu[r]}, expected {expected_e}"

        ref_h = torch.ldexp(vec_cpu[r].double(), torch.tensor(shift_ref, dtype=torch.int32)).float().to(torch.float16)
        got_h = fp16_cpu[r]
        for c in range(8):
            if torch.isnan(ref_h[c]):
                assert torch.isnan(got_h[c]), f"row {r} col {c}: expected NaN"
            else:
                assert got_h[c].view(torch.uint16).item() == ref_h[c].view(torch.uint16).item(), (
                    f"row {r} col {c} (te={te}): got 0x{got_h[c].view(torch.uint16).item():04X} "
                    f"({got_h[c].item()}), ref 0x{ref_h[c].view(torch.uint16).item():04X} ({ref_h[c].item()})"
                )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_epilogue_ldexp_f32_inplace_strided_and_extreme_alpha():
    mod = volta_bf16._ext.ext()
    torch.manual_seed(110)

    # 1. In-place c == out (both vec Nc%4==0 and scalar Nc%4!=0, all bias modes, eb & eb_scalar)
    for M, N in ((32, 128), (17, 131)):
        c = torch.randn((M, N), device="cuda", dtype=torch.float32)
        ea = torch.randint(-20, 20, (M,), device="cuda", dtype=torch.int16)
        eb = torch.randint(-20, 20, (N,), device="cuda", dtype=torch.int16)
        b_bf16 = torch.randn((N,), device="cuda", dtype=torch.bfloat16)
        b_f32 = torch.randn((N,), device="cuda", dtype=torch.float32)
        for eb_arg, eb_s in ((eb, 0), (None, -11)):
            for bias in (None, b_bf16, b_f32):
                ref = torch.ops.volta_bf16.epilogue_ldexp_f32(c, ea, eb_arg, bias, 0.75, eb_s)
                buf = c.clone()
                ver0 = buf._version
                mod.epilogue_ldexp_f32_out(buf, ea, eb_arg, bias, buf, 0.75, eb_s)
                assert buf._version == ver0 + 1
                assert torch.equal(buf, ref), f"In-place mismatch M={M}, N={N}"

    # 2. Non-contiguous out (padded out_sm aligned & unaligned, and non-unit out_sn == 2) without clobber
    c16 = torch.randn((16, 32), device="cuda", dtype=torch.float32)
    ea16 = torch.randint(-15, 15, (16,), device="cuda", dtype=torch.int16)
    eb32 = torch.randint(-15, 15, (32,), device="cuda", dtype=torch.int16)
    b32 = torch.randn((32,), device="cuda", dtype=torch.float32)
    ref16 = torch.ops.volta_bf16.epilogue_ldexp_f32(c16, ea16, eb32, b32, 0.625, 0)

    for full_cols in (36, 34):  # out_sm%4==0 (vec) and out_sm%4!=0 (general)
        full_out = torch.full((16, full_cols), -999.0, device="cuda", dtype=torch.float32)
        sub_out = full_out[:, :32]
        mod.epilogue_ldexp_f32_out(c16, ea16, eb32, b32, sub_out, 0.625, 0)
        assert torch.equal(sub_out, ref16)
        assert (full_out[:, 32:] == -999.0).all()

    strided_full = torch.full((16, 64), 777.0, device="cuda", dtype=torch.float32)
    strided_out = strided_full[:, ::2]  # out_sn == 2
    mod.epilogue_ldexp_f32_out(c16, ea16, eb32, b32, strided_out, 0.625, 0)
    assert torch.equal(strided_out, ref16)
    assert (strided_full[:, 1::2] == 777.0).all()

    # 3. Invalid in-place c == out stride preconditions must be rejected
    bad_sm_full = torch.randn((4, 20), device="cuda", dtype=torch.float32)
    bad_sm = bad_sm_full[:, :16]
    ea4 = torch.zeros((4,), device="cuda", dtype=torch.int16)
    with pytest.raises(RuntimeError):
        mod.epilogue_ldexp_f32_out(bad_sm, ea4, None, None, bad_sm, 1.0, 0)

    bad_sn_full = torch.randn((4, 32), device="cuda", dtype=torch.float32)
    bad_sn = bad_sn_full[:, ::2]
    with pytest.raises(RuntimeError):
        mod.epilogue_ldexp_f32_out(bad_sn, ea4, None, None, bad_sn, 1.0, 0)

    # 4. Out-of-range eb_scalar rejected on both epilogues
    with pytest.raises(RuntimeError, match="eb_scalar"):
        torch.ops.volta_bf16.epilogue_ldexp(c16, ea16, None, None, 1.0, 0.0, 40000)
    with pytest.raises(RuntimeError, match="eb_scalar"):
        torch.ops.volta_bf16.epilogue_ldexp_f32(c16, ea16, None, None, 1.0, -40000)

    # 5. Extreme alpha splitting on BOTH epilogue_ldexp (BF16) and epilogue_ldexp_f32 (FP32)
    #    - alpha=1e20, e=-100 with c=1e20 (naive c*alpha=1e40 overflows FP32!)
    #    - alpha=2^-140, e=+140 with c=1.5 and c=2^-20 (naive ldexp(c,+140) overflows; naive c*alpha underflows!)
    extreme_cases = [
        (1e20, 1e20, -100),
        (-1.5e20, 1e20, -100),
        (1.5, 2.0**-140, 140),
        (2.0**-20, 2.0**-140, 140),
        (-1.25, -(2.0**-140), 140),
    ]
    for M, N in ((16, 64), (7, 19)):  # both vec and general paths
        for c_val, alpha, total_e in extreme_cases:
            c_ext = torch.full((M, N), c_val, device="cuda", dtype=torch.float32)
            ea_half = total_e // 2
            eb_half = total_e - ea_half
            ea_ext = torch.full((M,), ea_half, device="cuda", dtype=torch.int16)
            eb_ext = torch.full((N,), eb_half, device="cuda", dtype=torch.int16)
            alpha_f32 = float(torch.tensor(alpha, dtype=torch.float32).item())
            ref_f32 = torch.ldexp(
                c_ext.double() * alpha_f32,
                torch.tensor(total_e, device="cuda", dtype=torch.int32),
            ).float()
            ref_bf16 = ref_f32.bfloat16()

            # Test both eb vector and eb_scalar on BOTH epilogues
            for eb_arg, eb_s in ((eb_ext, 0), (None, eb_half)):
                out_f32 = torch.ops.volta_bf16.epilogue_ldexp_f32(c_ext, ea_ext, eb_arg, None, alpha, eb_s)
                assert torch.isfinite(out_f32).all()
                assert torch.equal(out_f32, ref_f32), f"f32 mismatch M={M} N={N} c={c_val} alpha={alpha} e={total_e}"

                out_bf16 = torch.ops.volta_bf16.epilogue_ldexp(c_ext, ea_ext, eb_arg, None, alpha, 0.0, eb_s)
                assert torch.isfinite(out_bf16).all()
                assert torch.equal(out_bf16.view(torch.uint16), ref_bf16.view(torch.uint16)), (
                    f"bf16 mismatch M={M} N={N} c={c_val} alpha={alpha} e={total_e}"
                )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_quantize_rows_inplace_aligned_base_unaligned_stride0():
    volta_bf16._ext.ext()
    torch.manual_seed(120)

    # is_aligned16(buf) == True && K % 8 == 0 && stride0 % 8 != 0 must safely use scalar path
    full = torch.randn((16, 70), device="cuda", dtype=torch.bfloat16)
    full[:, 64:] = 33.5
    sub = full[:, :64]
    assert sub.data_ptr() % 16 == 0 and sub.shape == (16, 64) and sub.stride() == (70, 1)

    y_ref, e_ref = torch.ops.volta_bf16.quantize_rows(sub, 15)
    e_ip = torch.ops.volta_bf16.quantize_rows_inplace(sub, None, 15)
    assert torch.equal(e_ip, e_ref)
    assert torch.equal(sub.view(torch.uint16), y_ref.view(torch.uint16))
    assert (full[:, 64:] == 33.5).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_audit_and_convert_groups_gt_65535_and_128_multi_cta():
    volta_bf16._ext.ext()
    torch.manual_seed(130)

    # 1. G = 70000 (> 65535 CUDA gridDim.y limit) for both aligned vec & unaligned general paths
    for group_elems in (16, 13):
        x = torch.randn((70000, group_elems), device="cuda", dtype=torch.bfloat16)
        orig_bits = x.view(torch.uint16).clone()
        ew, loss_c, max_err, has_nf = torch.ops.volta_bf16.audit_groups_ro(x, 70000, 15)
        assert torch.equal(x.view(torch.uint16), orig_bits)
        ref_ew, ref_loss, ref_err, ref_nf = _ref_audit_groups(x, 70000, 15)
        assert torch.equal(ew.cpu(), ref_ew)
        assert int(loss_c.item()) == ref_loss == 0
        assert float(max_err.item()) == ref_err == 0.0
        assert int(has_nf.item()) == ref_nf == 0

        buf = x.clone()
        torch.ops.volta_bf16.convert_groups_inplace(buf, ew)
        shift = (-ew.cpu().to(torch.int32))[:, None]
        ref_fp16 = torch.ldexp(x.cpu().double(), shift).float().to(torch.float16)
        assert torch.equal(buf.cpu().view(torch.uint16), ref_fp16.view(torch.uint16))

    # 2. G = 128 with group_elems > 65536 (multi-CTA boundary num_groups <= 128)
    x128 = torch.randn((128, 65544), device="cuda", dtype=torch.bfloat16)
    x128[127, 65540] = 1e20
    x128[127, 65541] = 2.0
    ew128, loss128, err128, nf128 = torch.ops.volta_bf16.audit_groups_ro(x128, 128, 15)
    ref_ew128, ref_loss128, ref_err128, ref_nf128 = _ref_audit_groups(x128, 128, 15)
    assert torch.equal(ew128.cpu(), ref_ew128)
    assert int(loss128.item()) == ref_loss128
    assert float(err128.item()) == ref_err128
    assert int(nf128.item()) == ref_nf128 == 0

    buf128 = x128.clone()
    torch.ops.volta_bf16.convert_groups_inplace(buf128, ew128)
    shift128 = (-ew128.cpu().to(torch.int32))[:, None]
    ref_fp16_128 = torch.ldexp(x128.cpu().double(), shift128).float().to(torch.float16)
    assert torch.equal(buf128.cpu().view(torch.uint16), ref_fp16_128.view(torch.uint16))


def _ref_rmsnorm_bf16(x: torch.Tensor, weight: torch.Tensor, eps: float, unit_offset: bool) -> torch.Tensor:
    xf = x.float()
    var = (xf * xf).mean(dim=-1, keepdim=True)
    inv = 1.0 / torch.sqrt(var + eps)
    g = (1.0 + weight.float()) if unit_offset else weight.float()
    return (xf * inv * g).bfloat16()


def _ref_act_mul_f32(g: torch.Tensor, u: torch.Tensor, act_type: int) -> torch.Tensor:
    if act_type == 0:
        act = g / (1.0 + torch.exp(-g))
    else:
        act = torch.nn.functional.gelu(g, approximate="tanh")
    return act * u


def _ref_pack_f32_rows(v_f32: torch.Tensor, target_exp: int = 15) -> tuple[torch.Tensor, torch.Tensor]:
    finite = torch.isfinite(v_f32)
    fin_abs = torch.where(finite, v_f32.abs(), torch.zeros_like(v_f32))
    amax = fin_abs.amax(dim=-1)
    has_nz = amax > 0
    safe_amax = torch.where(has_nz, amax, torch.ones_like(amax))
    _, frexp_e = torch.frexp(safe_amax)
    e_inv = torch.where(has_nz, frexp_e.to(torch.int32) - target_exp, torch.zeros_like(frexp_e, dtype=torch.int32))
    y16 = torch.ldexp(v_f32.double(), (-e_inv)[:, None]).float().to(torch.float16)
    return y16, e_inv.to(torch.int16)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fused_rmsnorm_pack_bitwise_unit_offset_shapes_and_extremes():
    volta_bf16._ext.ext()
    torch.manual_seed(140)
    eps = 1e-6

    # 1. Exact-sum structured rows across H in {128, 2560, 4096, 8192, 131} + unit_offset False/True:
    #    bitwise identical to unfused rmsnorm(BF16) -> quantize_rows(BF16).
    for H in (128, 2560, 4096, 8192, 131):
        M = 12
        # Integer-quarter BF16 values have exact FP32 sum-of-squares independent of reduction order
        x = (torch.randint(-8, 9, (M, H), device="cuda", dtype=torch.int32).float() * 0.25).bfloat16()
        # Inject extreme / edge rows
        x[0, :] = 0.0                                  # all-zero row
        x[1, :] = 1e20                                 # extreme 1e20 (xf*xf overflows FP32 -> inv=0)
        x[2, :] = 1e-20                                # extreme 1e-20 (y_bf16 ~ 1e-17, sub-FP16 -> int16 exp)
        x[3, :] = 1.0                                  # normal uniform row
        x[4, 0] = float("nan")                         # NaN in input row
        w = torch.randn((H,), device="cuda", dtype=torch.bfloat16)

        for unit_offset in (False, True):
            y16, e_inv = volta_bf16.fused_rmsnorm_pack(x, w, eps=eps, unit_offset=unit_offset, target_exp=15)
            y_bf16_ref = _ref_rmsnorm_bf16(x, w, eps=eps, unit_offset=unit_offset)
            y16_ref, e_ref = volta_bf16.quantize_rows(y_bf16_ref, 15)

            assert y16.shape == (M, H) and y16.dtype == torch.float16
            assert e_inv.shape == (M,) and e_inv.dtype == torch.int16
            assert torch.equal(e_inv, e_ref), f"H={H}, unit_offset={unit_offset}: e_inv mismatch"
            assert torch.equal(y16.view(torch.uint16), y16_ref.view(torch.uint16)), (
                f"H={H}, unit_offset={unit_offset}: bitwise y16 mismatch"
            )
            # Row 2 (x=1e-20) must preserve non-zero finite values via negative int16 exponent
            assert int(e_inv[2].item()) < -50
            assert torch.isfinite(y16[2]).all() and (y16[2].abs().max() > 0)
            # Row 4 (NaN) must produce e_inv=0 and NaN output
            assert int(e_inv[4].item()) == 0 and torch.isnan(y16[4]).all()

    # 2. Extreme weight scaling (1e20 and 1e-20) & single NaN in weight (finite amax ignores NaN)
    for w_scale in (1e20, 1e-20):
        x = torch.ones((4, 256), device="cuda", dtype=torch.bfloat16)
        w = torch.full((256,), w_scale, device="cuda", dtype=torch.bfloat16)
        w[7] = float("nan")
        y16, e_inv = volta_bf16.fused_rmsnorm_pack(x, w, eps=eps, unit_offset=False, target_exp=15)
        y_bf16_ref = _ref_rmsnorm_bf16(x, w, eps=eps, unit_offset=False)
        y16_ref, e_ref = volta_bf16.quantize_rows(y_bf16_ref, 15)
        assert torch.equal(e_inv, e_ref)
        assert torch.isnan(y16[:, 7]).all()
        assert torch.isfinite(y16[:, 0]).all() and (y16[:, 0].abs() > 0).all()
        assert torch.equal(y16[:, 8:].view(torch.uint16), y16_ref[:, 8:].view(torch.uint16))

    # 3. Random Gaussian inputs across all paths + non-contiguous padded row stride
    for H in (128, 2560, 4096, 8192, 131):
        full = torch.randn((16, H + 16), device="cuda", dtype=torch.bfloat16)
        sub = full[:, 1 : 1 + H]  # unaligned base ptr + padded stride0
        w = torch.randn((H,), device="cuda", dtype=torch.bfloat16)
        for src in (full[:, :H].contiguous(), sub):
            y16, e_inv = volta_bf16.fused_rmsnorm_pack(src, w, eps=eps, unit_offset=True, target_exp=15)
            y_bf16_ref = _ref_rmsnorm_bf16(src, w, eps=eps, unit_offset=True)
            y16_ref, e_ref = volta_bf16.quantize_rows(y_bf16_ref, 15)
            # Reconstructed BF16 matches unfused within <= 1 BF16 ULP (FP32 variance sum-order tolerance)
            got_f = torch.ldexp(y16.double(), e_inv.to(torch.int32)[:, None]).float()
            ref_f = torch.ldexp(y16_ref.double(), e_ref.to(torch.int32)[:, None]).float()
            torch.testing.assert_close(got_f, ref_f, rtol=1e-2, atol=1e-5)

    # 4. Empty M=0 and H=0 edge cases + invalid target_exp
    w64 = torch.ones((64,), device="cuda", dtype=torch.bfloat16)
    y_m0, e_m0 = volta_bf16.fused_rmsnorm_pack(torch.empty((0, 64), device="cuda", dtype=torch.bfloat16), w64)
    assert y_m0.shape == (0, 64) and e_m0.shape == (0,)
    y_h0, e_h0 = volta_bf16.fused_rmsnorm_pack(
        torch.empty((4, 0), device="cuda", dtype=torch.bfloat16),
        torch.empty((0,), device="cuda", dtype=torch.bfloat16),
    )
    assert y_h0.shape == (4, 0) and (e_h0 == 0).all()
    with pytest.raises(RuntimeError, match="target_exp"):
        volta_bf16.fused_rmsnorm_pack(torch.ones((2, 64), device="cuda", dtype=torch.bfloat16), w64, target_exp=1001)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fused_add_rmsnorm_pack_inplace_residual_and_parity():
    volta_bf16._ext.ext()
    torch.manual_seed(150)
    eps = 1e-6

    for H in (128, 2560, 4096, 8192, 131):
        M = 10
        x = (torch.randint(-6, 7, (M, H), device="cuda", dtype=torch.int32).float() * 0.25).bfloat16()
        res0 = (torch.randint(-6, 7, (M, H), device="cuda", dtype=torch.int32).float() * 0.25).bfloat16()
        x[0, :] = 0.0
        res0[0, :] = 0.0
        x[1, :] = 1e-20
        res0[1, :] = 1e-20
        x[2, 3] = float("nan")
        w = torch.randn((H,), device="cuda", dtype=torch.bfloat16)

        for unit_offset in (False, True):
            res = res0.clone()
            ver0 = res._version
            y16, e_inv = volta_bf16.fused_add_rmsnorm_pack(
                x, res, w, eps=eps, unit_offset=unit_offset, target_exp=15
            )
            assert res._version == ver0 + 1

            # 1. In-place residual update must be bitwise identical to bf16(x + res0)
            #    (canonical NaN payload may differ: __floats2bfloat162_rn emits 0x7FFF vs PyTorch 0x7FC0)
            res_ref = (x.float() + res0.float()).bfloat16()
            assert torch.equal(torch.isnan(res), torch.isnan(res_ref)), (
                f"H={H}, unit_offset={unit_offset}: residual NaN mask mismatch"
            )
            fin_mask = ~torch.isnan(res_ref)
            assert torch.equal(res.view(torch.int16)[fin_mask], res_ref.view(torch.int16)[fin_mask]), (
                f"H={H}, unit_offset={unit_offset}: residual update mismatch"
            )

            # 2. Packed (y16, e_inv) must be bitwise identical to fused_rmsnorm_pack(res_ref)
            #    AND to unfused rmsnorm(res_ref) -> quantize_rows
            y16_from_norm, e_from_norm = volta_bf16.fused_rmsnorm_pack(
                res_ref, w, eps=eps, unit_offset=unit_offset, target_exp=15
            )
            assert torch.equal(e_inv, e_from_norm)
            assert torch.equal(torch.isnan(y16), torch.isnan(y16_from_norm))
            y_fin = ~torch.isnan(y16_from_norm)
            assert torch.equal(y16.view(torch.int16)[y_fin], y16_from_norm.view(torch.int16)[y_fin])

            y_bf16_ref = _ref_rmsnorm_bf16(res_ref, w, eps=eps, unit_offset=unit_offset)
            y16_ref, e_ref = volta_bf16.quantize_rows(y_bf16_ref, 15)
            assert torch.equal(e_inv, e_ref)
            assert torch.equal(torch.isnan(y16), torch.isnan(y16_ref))
            y_ref_fin = ~torch.isnan(y16_ref)
            assert torch.equal(y16.view(torch.int16)[y_ref_fin], y16_ref.view(torch.int16)[y_ref_fin])

    # Padded residual stride must NOT clobber padding columns
    full_res = torch.full((8, 144), 99.0, device="cuda", dtype=torch.bfloat16)
    sub_res = full_res[:, :128]
    x_sub = torch.randn((8, 128), device="cuda", dtype=torch.bfloat16)
    w_sub = torch.randn((128,), device="cuda", dtype=torch.bfloat16)
    sub_res_orig = sub_res.clone()
    y16_s, e_s = volta_bf16.fused_add_rmsnorm_pack(x_sub, sub_res, w_sub, eps=eps, unit_offset=False)
    assert (full_res[:, 128:] == 99.0).all()
    assert torch.equal(sub_res.view(torch.uint16), (x_sub.float() + sub_res_orig.float()).bfloat16().view(torch.uint16))
    y16_check, e_check = volta_bf16.fused_rmsnorm_pack(sub_res, w_sub, eps=eps, unit_offset=False)
    assert torch.equal(e_s, e_check) and torch.equal(y16_s.view(torch.uint16), y16_check.view(torch.uint16))

    # Reject requires_grad=True on in-place residual
    req_grad = torch.randn((4, 64), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    with pytest.raises(RuntimeError, match="requires_grad"):
        volta_bf16.fused_add_rmsnorm_pack(
            torch.randn((4, 64), device="cuda", dtype=torch.bfloat16),
            req_grad,
            torch.ones((64,), device="cuda", dtype=torch.bfloat16),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fused_act_mul_pack_silu_gelu_shapes_and_extremes():
    volta_bf16._ext.ext()
    torch.manual_seed(160)

    for D in (128, 2048, 4096, 9728, 10240, 131):
        M = 8
        gate_up = torch.randn((M, 2 * D), device="cuda", dtype=torch.bfloat16) * 2.0
        gate_up[0, :] = 0.0
        gate_up[1, :D] = 1e20
        gate_up[1, D:] = 1.0
        gate_up[2, :D] = 1e-20
        gate_up[2, D:] = 1.0
        gate_up[3, 5] = float("nan")

        for act_type in (0, 1):
            y16, e_inv = volta_bf16.fused_act_mul_pack(gate_up, act_type=act_type, target_exp=15)
            assert y16.shape == (M, D) and y16.dtype == torch.float16
            assert e_inv.shape == (M,) and e_inv.dtype == torch.int16

            g_f32 = gate_up[:, :D].float()
            u_f32 = gate_up[:, D:].float()
            act_bf16_ref = _ref_act_mul_f32(g_f32, u_f32, act_type).bfloat16()
            y16_ref, e_ref = volta_bf16.quantize_rows(act_bf16_ref, 15)

            assert torch.equal(e_inv, e_ref), f"D={D}, act_type={act_type}: e_inv mismatch"
            assert torch.equal(y16.view(torch.uint16), y16_ref.view(torch.uint16)), (
                f"D={D}, act_type={act_type}: bitwise y16 mismatch"
            )
            assert int(e_inv[1].item()) > 40 and torch.isfinite(y16[1]).all()
            assert int(e_inv[2].item()) < -50 and torch.isfinite(y16[2]).all() and (y16[2].abs().max() > 0)
            assert torch.isnan(y16[3, 5]) and torch.isfinite(y16[3, 0])

    # Validation checks
    with pytest.raises(RuntimeError):
        volta_bf16.fused_act_mul_pack(torch.ones((4, 15), device="cuda", dtype=torch.bfloat16), act_type=0)
    with pytest.raises(RuntimeError):
        volta_bf16.fused_act_mul_pack(torch.ones((4, 16), device="cuda", dtype=torch.bfloat16), act_type=2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_epilogue_act_mul_pack_f32_all_modes_extremes_and_graph():
    volta_bf16._ext.ext()
    torch.manual_seed(170)

    # 1. All D in {128, 2048, 4096, 9728, 10240, 131} x act_type in {0, 1} x eb_len in {0, 1, 2*D}
    for D in (128, 2048, 4096, 9728, 10240, 131):
        M = 6
        c = torch.randn((M, 2 * D), device="cuda", dtype=torch.float32)
        ea = torch.randint(-12, 12, (M,), device="cuda", dtype=torch.int16)
        eb_scalar = -7
        eb_dev1 = torch.tensor([eb_scalar], device="cuda", dtype=torch.int16)
        eb_per_col = torch.randint(-10, 10, (2 * D,), device="cuda", dtype=torch.int16)

        for act_type in (0, 1):
            # Mode A: eb_len == 0 (host eb_scalar) and Mode B: eb_len == 1 (device scalar *eb) must match bitwise!
            y_s, e_s = volta_bf16.epilogue_act_mul_pack_f32(c, ea, None, eb_scalar=eb_scalar, act_type=act_type)
            y_d1, e_d1 = volta_bf16.epilogue_act_mul_pack_f32(c, ea, eb_dev1, eb_scalar=0, act_type=act_type)
            assert y_s.shape == (M, D) and y_s.dtype == torch.float16
            assert e_s.shape == (M,) and e_s.dtype == torch.int16
            assert torch.equal(e_s, e_d1)
            assert torch.equal(y_s.view(torch.uint16), y_d1.view(torch.uint16))

            # Exact FP32 reference parity (bitwise on e_inv and y16)
            exp_s = ea.to(torch.int32)[:, None] + eb_scalar
            g_s = torch.ldexp(c[:, :D].double(), exp_s).float()
            u_s = torch.ldexp(c[:, D:].double(), exp_s).float()
            val_s = _ref_act_mul_f32(g_s, u_s, act_type)
            y_ref_s, e_ref_s = _ref_pack_f32_rows(val_s, target_exp=15)
            assert torch.equal(e_s, e_ref_s), f"D={D}, act={act_type}: scalar mode e_inv mismatch"
            assert torch.equal(y_s.view(torch.uint16), y_ref_s.view(torch.uint16)), (
                f"D={D}, act={act_type}: scalar mode y16 mismatch"
            )

            # Mode C: eb_len == 2*D (per-row weight exponent)
            y_c, e_c = volta_bf16.epilogue_act_mul_pack_f32(c, ea, eb_per_col, eb_scalar=0, act_type=act_type)
            exp_g = ea.to(torch.int32)[:, None] + eb_per_col[:D].to(torch.int32)[None, :]
            exp_u = ea.to(torch.int32)[:, None] + eb_per_col[D:].to(torch.int32)[None, :]
            g_c = torch.ldexp(c[:, :D].double(), exp_g).float()
            u_c = torch.ldexp(c[:, D:].double(), exp_u).float()
            val_c = _ref_act_mul_f32(g_c, u_c, act_type)
            y_ref_c, e_ref_c = _ref_pack_f32_rows(val_c, target_exp=15)
            assert torch.equal(e_c, e_ref_c), f"D={D}, act={act_type}: per-col e_inv mismatch"
            assert torch.equal(y_c.view(torch.uint16), y_ref_c.view(torch.uint16)), (
                f"D={D}, act={act_type}: per-col y16 mismatch"
            )

            # Cross-check against unfused BF16 pipeline: epilogue_ldexp -> act_mul -> quantize_rows
            # (unfused path incurs 2 extra BF16 truncations + wide row dynamic range; compare normalized per-row)
            unfused_gu = volta_bf16.epilogue_ldexp(c, ea, eb_per_col, None, 1.0, 0.0, 0)
            unfused_y16, unfused_e = volta_bf16.fused_act_mul_pack(unfused_gu, act_type=act_type)
            got_val = torch.ldexp(y_c.double(), e_c.to(torch.int32)[:, None]).float()
            unf_val = torch.ldexp(unfused_y16.double(), unfused_e.to(torch.int32)[:, None]).float()
            row_scale = got_val.abs().amax(dim=-1, keepdim=True).clamp(min=1.0)
            torch.testing.assert_close(got_val / row_scale, unf_val / row_scale, rtol=2e-2, atol=2e-2)
            cos = torch.nn.functional.cosine_similarity(got_val.flatten(), unf_val.flatten(), dim=0)
            assert float(cos.item()) > 0.9999

    # 2. Extreme 1e25 * 1e-25 cancellation (ZERO overflow / underflow!)
    M, K, D = 8, 64, 256
    a = torch.full((M, K), 1e25, device="cuda", dtype=torch.bfloat16)
    w = torch.full((2 * D, K), 1e-25, device="cuda", dtype=torch.bfloat16)
    a16, ea, la = volta_bf16.pack_rows_audit(a, 15)
    w16, ew, lw = volta_bf16.pack_tensor_audit(w, 15)
    assert int(la.item()) == 0 and int(lw.item()) == 0
    c_ext = a16.float() @ w16.float().t()

    for act_type in (0, 1):
        # Test both device scalar ew (eb_len=1) and host eb_scalar (eb_len=0)
        y_ext_d1, e_ext_d1 = volta_bf16.epilogue_act_mul_pack_f32(c_ext, ea, ew, eb_scalar=0, act_type=act_type)
        y_ext_s, e_ext_s = volta_bf16.epilogue_act_mul_pack_f32(
            c_ext, ea, None, eb_scalar=int(ew.item()), act_type=act_type
        )
        assert torch.isfinite(y_ext_d1).all()
        assert torch.equal(e_ext_d1, e_ext_s)
        assert torch.equal(y_ext_d1.view(torch.uint16), y_ext_s.view(torch.uint16))
        deq = torch.ldexp(y_ext_d1.double(), e_ext_d1.to(torch.int32)[:, None]).float()
        exact_gu = float(a[0, 0].double().item() * w[0, 0].double().item() * K)
        expected = float(_ref_act_mul_f32(torch.tensor(exact_gu), torch.tensor(exact_gu), act_type).item())
        torch.testing.assert_close(deq, torch.full_like(deq, expected), rtol=2e-3, atol=1e-4)

    # 3. Also verify epilogue_ldexp & epilogue_ldexp_f32 accept 1-element device scalar eb (vec & general)
    for N_sc in (128, 131):
        c_sc = torch.randn((16, N_sc), device="cuda", dtype=torch.float32)
        ea_sc = torch.randint(-20, 20, (16,), device="cuda", dtype=torch.int16)
        eb_1 = torch.tensor([-9], device="cuda", dtype=torch.int16)
        out_bf_d1 = volta_bf16.epilogue_ldexp(c_sc, ea_sc, eb_1, None, 1.0, 0.0, 0)
        out_bf_s = volta_bf16.epilogue_ldexp(c_sc, ea_sc, None, None, 1.0, 0.0, -9)
        assert torch.equal(out_bf_d1.view(torch.uint16), out_bf_s.view(torch.uint16))
        out_f32_d1 = volta_bf16.epilogue_ldexp_f32(c_sc, ea_sc, eb_1, None, 1.0, 0)
        out_f32_s = volta_bf16.epilogue_ldexp_f32(c_sc, ea_sc, None, None, 1.0, -9)
        assert torch.equal(out_f32_d1, out_f32_s)
    c_sc = torch.randn((16, 128), device="cuda", dtype=torch.float32)
    ea_sc = torch.randint(-20, 20, (16,), device="cuda", dtype=torch.int16)
    eb_1 = torch.tensor([-9], device="cuda", dtype=torch.int16)

    # 4. Zero host sync + CUDA Graph capture & replay (all 3 eb_len modes + fused_rmsnorm/add/act_mul)
    g_c = torch.randn((16, 2 * 2048), device="cuda", dtype=torch.float32)
    g_ea = torch.randint(-10, 10, (16,), device="cuda", dtype=torch.int16)
    g_eb1 = torch.tensor([-5], device="cuda", dtype=torch.int16)
    g_x = torch.randn((16, 2048), device="cuda", dtype=torch.bfloat16)
    g_res = torch.randn((16, 2048), device="cuda", dtype=torch.bfloat16)
    g_w = torch.randn((2048,), device="cuda", dtype=torch.bfloat16)

    # Warmup
    _ = volta_bf16.epilogue_act_mul_pack_f32(g_c, g_ea, g_eb1, 0, 0, 15)
    _ = volta_bf16.fused_rmsnorm_pack(g_x, g_w)
    torch.cuda.synchronize()

    torch.cuda.set_sync_debug_mode("error")
    try:
        _ = volta_bf16.epilogue_act_mul_pack_f32(g_c, g_ea, g_eb1, 0, 0, 15)
        _ = volta_bf16.fused_rmsnorm_pack(g_x, g_w)
        _ = volta_bf16.fused_add_rmsnorm_pack(g_x, g_res, g_w)
        _ = volta_bf16.fused_act_mul_pack(torch.randn((16, 4096), device="cuda", dtype=torch.bfloat16))
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            _ = volta_bf16.epilogue_act_mul_pack_f32(g_c, g_ea, g_eb1, 0, 1, 15)
    torch.cuda.current_stream().wait_stream(s)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gy, ge = volta_bf16.epilogue_act_mul_pack_f32(g_c, g_ea, g_eb1, 0, 1, 15)

    fresh_c = torch.randn_like(g_c) * 3.0
    fresh_ea = torch.randint(-8, 8, (16,), device="cuda", dtype=torch.int16)
    g_c.copy_(fresh_c)
    g_ea.copy_(fresh_ea)
    g_eb1.fill_(-11)
    graph.replay()
    torch.cuda.synchronize()

    ref_gy, ref_ge = volta_bf16.epilogue_act_mul_pack_f32(fresh_c, fresh_ea, g_eb1, 0, 1, 15)
    assert torch.equal(ge, ref_ge)
    assert torch.equal(gy.view(torch.uint16), ref_gy.view(torch.uint16))

    # 5. Validation checks
    with pytest.raises(RuntimeError, match="mutually exclusive"):
        volta_bf16.epilogue_act_mul_pack_f32(c_sc, ea_sc, eb_1, eb_scalar=3)
    with pytest.raises(RuntimeError):
        volta_bf16.epilogue_act_mul_pack_f32(torch.ones((4, 15), device="cuda", dtype=torch.float32), ea_sc[:4])
    with pytest.raises(RuntimeError):
        volta_bf16.epilogue_act_mul_pack_f32(c_sc, ea_sc, None, eb_scalar=0, act_type=5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_wide_1024t_quantize_rows_inplace_all_widths_stride_and_active_rows():
    volta_bf16._ext.ext()
    torch.manual_seed(180)

    # Covers 256t 1-pass boundary (4096), 1024t CACHE_VECS=2 (8192/9728/10240/16384),
    # 1024t CACHE_VECS=3 (18944/24576), and >24576 2-pass fallback (24584).
    widths = (4096, 8192, 9728, 10240, 16384, 18944, 24576, 24584)
    for K in widths:
        R = 12
        x = torch.randn((R, K), device="cuda", dtype=torch.bfloat16) * 2.5
        x[0, :] = 0.0
        x[1, :] = 1e35
        x[2, :] = 2.0**-133  # exercises |shift| > 126 cold path (shift = +147)
        x[3, 7] = float("nan")
        x[3, K - 1] = -4.25
        x[4, 0] = float("inf")
        x[4, 1] = 1.5

        y_ref, e_ref = torch.ops.volta_bf16.quantize_rows(x, 15)
        buf = x.clone()
        ver0 = buf._version
        e_ip = torch.ops.volta_bf16.quantize_rows_inplace(buf, None, 15)
        assert buf._version == ver0 + 1
        assert torch.equal(e_ip, e_ref), f"K={K}: e_inv mismatch"
        assert torch.equal(buf.view(torch.uint16), y_ref.view(torch.uint16)), f"K={K}: FP16 bits mismatch"

    # Padded stride0 > K (both 16B-aligned wide 1-pass and unaligned stride fallback) without clobbering padding
    for K, pad in ((8192, 16), (18944, 24), (24576, 8), (9728, 6)):
        full = torch.randn((8, K + pad), device="cuda", dtype=torch.bfloat16)
        full[:, K:] = -55.5
        sub = full[:, :K]
        assert sub.stride() == (K + pad, 1)
        y_ref, e_ref = torch.ops.volta_bf16.quantize_rows(sub, 15)
        e_ip = torch.ops.volta_bf16.quantize_rows_inplace(sub, None, 15)
        assert torch.equal(e_ip, e_ref), f"K={K}, pad={pad}: e_inv mismatch"
        assert torch.equal(sub.view(torch.uint16), y_ref.view(torch.uint16)), f"K={K}, pad={pad}: bits mismatch"
        assert (full[:, K:] == -55.5).all(), f"K={K}, pad={pad}: padding clobbered"

    # active_rows_ptr with poisoned non-canonical NaN tail rows across wide 1024t paths
    for K in (4096, 8192, 9728, 10240, 16384, 18944, 24576):
        max_rows = 16
        active = 7
        x = torch.randn((max_rows, K), device="cuda", dtype=torch.bfloat16)
        nan_bits = (0x7FC1 + (torch.arange(K, device="cuda", dtype=torch.int32) % 30)).to(torch.uint16)
        x[active:, :].view(torch.uint16).copy_(nan_bits.unsqueeze(0).expand(max_rows - active, K))
        tail_orig = x[active:, :].view(torch.uint16).clone()

        y_ref, e_ref = torch.ops.volta_bf16.quantize_rows(x[:active], 15)
        active_t = torch.tensor([active], device="cuda", dtype=torch.int32)
        buf = x.clone()
        e_ip = torch.ops.volta_bf16.quantize_rows_inplace(buf, active_t, 15)
        assert torch.equal(e_ip[:active], e_ref), f"K={K}: active e_inv mismatch"
        assert torch.equal(buf[:active].view(torch.uint16), y_ref.view(torch.uint16)), f"K={K}: active bits mismatch"
        assert torch.equal(buf[active:].view(torch.uint16), tail_orig), f"K={K}: poisoned tail clobbered"

    # CUDA Graph capture & replay with dynamic active_rows_ptr on wide CACHE_VECS=3 path (K=18944)
    max_rows, K = 16, 18944
    g_buf = torch.randn((max_rows, K), device="cuda", dtype=torch.bfloat16)
    g_active = torch.tensor([4], device="cuda", dtype=torch.int32)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            _ = torch.ops.volta_bf16.quantize_rows_inplace(g_buf, g_active, 15)
    torch.cuda.current_stream().wait_stream(s)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_e = torch.ops.volta_bf16.quantize_rows_inplace(g_buf, g_active, 15)

    for dyn_active in (0, 5, 13):
        fresh = torch.randn((max_rows, K), device="cuda", dtype=torch.bfloat16)
        fresh[dyn_active:, :] = float("nan")
        tail_bits = fresh[dyn_active:, :].view(torch.uint16).clone()
        g_buf.copy_(fresh)
        g_active.fill_(dyn_active)
        graph.replay()
        torch.cuda.synchronize()
        if dyn_active > 0:
            y_r, e_r = torch.ops.volta_bf16.quantize_rows(fresh[:dyn_active], 15)
            assert torch.equal(g_e[:dyn_active], e_r)
            assert torch.equal(g_buf[:dyn_active].view(torch.uint16), y_r.view(torch.uint16))
        assert torch.equal(g_buf[dyn_active:].view(torch.uint16), tail_bits)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_wide_1024t_fused_act_mul_pack_all_widths_and_strides():
    volta_bf16._ext.ext()
    torch.manual_seed(181)

    widths = (4096, 8192, 9728, 10240, 16384, 18944, 24576, 24584)
    for D in widths:
        M = 6
        gate_up = torch.randn((M, 2 * D), device="cuda", dtype=torch.bfloat16) * 2.0
        gate_up[0, :] = 0.0
        gate_up[1, :D] = 1e20
        gate_up[1, D:] = 1.0
        gate_up[2, :D] = 2.0**-133  # exercises cold shift > 126 path
        gate_up[2, D:] = 1.0
        gate_up[3, 13] = float("nan")
        gate_up[3, D - 1] = 3.0

        for act_type in (0, 1):
            y16, e_inv = volta_bf16.fused_act_mul_pack(gate_up, act_type=act_type, target_exp=15)
            assert y16.shape == (M, D) and y16.dtype == torch.float16
            assert e_inv.shape == (M,) and e_inv.dtype == torch.int16

            act_bf16_ref = _ref_act_mul_f32(gate_up[:, :D].float(), gate_up[:, D:].float(), act_type).bfloat16()
            y16_ref, e_ref = volta_bf16.quantize_rows(act_bf16_ref, 15)
            assert torch.equal(e_inv, e_ref), f"D={D}, act_type={act_type}: e_inv mismatch"
            assert torch.equal(y16.view(torch.uint16), y16_ref.view(torch.uint16)), (
                f"D={D}, act_type={act_type}: bitwise y16 mismatch"
            )

    # Non-contiguous padded row stride (sx0 > 2*D, aligned to 8) on wide 1024t paths
    for D in (9728, 18944):
        full = torch.randn((5, 2 * D + 16), device="cuda", dtype=torch.bfloat16)
        sub = full[:, : 2 * D]
        for act_type in (0, 1):
            y16, e_inv = volta_bf16.fused_act_mul_pack(sub, act_type=act_type, target_exp=15)
            act_bf16_ref = _ref_act_mul_f32(sub[:, :D].float(), sub[:, D:].float(), act_type).bfloat16()
            y16_ref, e_ref = volta_bf16.quantize_rows(act_bf16_ref, 15)
            assert torch.equal(e_inv, e_ref), f"strided D={D}, act={act_type}: e_inv mismatch"
            assert torch.equal(y16.view(torch.uint16), y16_ref.view(torch.uint16)), (
                f"strided D={D}, act={act_type}: y16 mismatch"
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_wide_1024t_epilogue_act_mul_pack_f32_all_widths_and_eb_modes():
    volta_bf16._ext.ext()
    torch.manual_seed(182)

    widths = (4096, 8192, 9728, 10240, 16384, 18944, 24576, 24584)
    for D in widths:
        M = 6
        c = torch.randn((M, 2 * D), device="cuda", dtype=torch.float32)
        ea = torch.randint(-12, 12, (M,), device="cuda", dtype=torch.int16)
        # Edge rows: all-zero, cold-path |row_base_exp| > 126 (+140 and -140), and single NaN
        c[0, :] = 0.0
        c[1, :] = 2.0**-140
        ea[1] = 140
        c[2, :] = 2.0**120
        ea[2] = -140
        c[3, 9] = float("nan")
        # Extreme tiny output row exercising cold output shift > 126 (nonzero FP32 subnormal -> FP16)
        c[4, :] = 2.0**-58
        ea[4] = -8

        eb_scalar = -7
        eb_dev1 = torch.tensor([eb_scalar], device="cuda", dtype=torch.int16)
        eb_per_col = torch.randint(-10, 10, (2 * D,), device="cuda", dtype=torch.int16)

        for act_type in (0, 1):
            # eb_len == 0 (host scalar) and eb_len == 1 (device scalar)
            y_s, e_s = volta_bf16.epilogue_act_mul_pack_f32(c, ea, None, eb_scalar=eb_scalar, act_type=act_type)
            y_d1, e_d1 = volta_bf16.epilogue_act_mul_pack_f32(c, ea, eb_dev1, eb_scalar=0, act_type=act_type)
            assert torch.equal(e_s, e_d1), f"D={D}, act={act_type}: scalar vs dev1 e_inv mismatch"
            assert torch.equal(y_s.view(torch.uint16), y_d1.view(torch.uint16)), (
                f"D={D}, act={act_type}: scalar vs dev1 y16 mismatch"
            )

            exp_s = ea.to(torch.int32)[:, None] + eb_scalar
            g_s = torch.ldexp(c[:, :D].double(), exp_s).float()
            u_s = torch.ldexp(c[:, D:].double(), exp_s).float()
            val_s = _ref_act_mul_f32(g_s, u_s, act_type)
            y_ref_s, e_ref_s = _ref_pack_f32_rows(val_s, target_exp=15)
            assert torch.equal(e_s, e_ref_s), f"D={D}, act={act_type}: scalar e_inv mismatch"
            assert torch.equal(y_s.view(torch.uint16), y_ref_s.view(torch.uint16)), (
                f"D={D}, act={act_type}: scalar y16 mismatch"
            )

            # eb_len == 2*D (per-column weight exponents)
            y_c, e_c = volta_bf16.epilogue_act_mul_pack_f32(c, ea, eb_per_col, eb_scalar=0, act_type=act_type)
            exp_g = ea.to(torch.int32)[:, None] + eb_per_col[:D].to(torch.int32)[None, :]
            exp_u = ea.to(torch.int32)[:, None] + eb_per_col[D:].to(torch.int32)[None, :]
            g_c = torch.ldexp(c[:, :D].double(), exp_g).float()
            u_c = torch.ldexp(c[:, D:].double(), exp_u).float()
            val_c = _ref_act_mul_f32(g_c, u_c, act_type)
            y_ref_c, e_ref_c = _ref_pack_f32_rows(val_c, target_exp=15)
            assert torch.equal(e_c, e_ref_c), f"D={D}, act={act_type}: per-col e_inv mismatch"
            assert torch.equal(y_c.view(torch.uint16), y_ref_c.view(torch.uint16)), (
                f"D={D}, act={act_type}: per-col y16 mismatch"
            )

    # CUDA Graph capture & replay on wide CACHE_VECS=3 path (D=18944)
    g_c = torch.randn((8, 2 * 18944), device="cuda", dtype=torch.float32)
    g_ea = torch.randint(-8, 8, (8,), device="cuda", dtype=torch.int16)
    g_eb1 = torch.tensor([-5], device="cuda", dtype=torch.int16)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            _ = volta_bf16.epilogue_act_mul_pack_f32(g_c, g_ea, g_eb1, 0, 1, 15)
    torch.cuda.current_stream().wait_stream(s)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gy, ge = volta_bf16.epilogue_act_mul_pack_f32(g_c, g_ea, g_eb1, 0, 1, 15)

    fresh_c = torch.randn_like(g_c) * 2.0
    fresh_ea = torch.randint(-6, 6, (8,), device="cuda", dtype=torch.int16)
    g_c.copy_(fresh_c)
    g_ea.copy_(fresh_ea)
    g_eb1.fill_(-9)
    graph.replay()
    torch.cuda.synchronize()

    ref_gy, ref_ge = volta_bf16.epilogue_act_mul_pack_f32(fresh_c, fresh_ea, g_eb1, 0, 1, 15)
    assert torch.equal(ge, ref_ge)
    assert torch.equal(gy.view(torch.uint16), ref_gy.view(torch.uint16))


def _ref_quantize_rows_bf16(x: torch.Tensor, target_exp: int = 15) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact CPU FP64 reference for quantize_rows."""
    xf = x.detach().cpu().float()
    finite = torch.isfinite(xf)
    fin_abs = torch.where(finite, xf.abs(), torch.zeros_like(xf))
    amax = fin_abs.amax(dim=-1)
    has_nz = amax > 0
    safe_amax = torch.where(has_nz, amax, torch.ones_like(amax))
    _, frexp_e = torch.frexp(safe_amax)
    e_inv = torch.where(
        has_nz, frexp_e.to(torch.int32) - target_exp, torch.zeros_like(frexp_e, dtype=torch.int32)
    )
    y16 = torch.ldexp(xf.double(), (-e_inv)[:, None]).float().to(torch.float16)
    return y16, e_inv.to(torch.int16)


def _assert_fp16_bitwise_eq(got: torch.Tensor, ref: torch.Tensor, label: str) -> None:
    got_cpu = got.detach().cpu()
    ref_cpu = ref.detach().cpu()
    assert torch.equal(torch.isnan(got_cpu), torch.isnan(ref_cpu)), f"{label}: NaN mask mismatch"
    not_nan = ~torch.isnan(ref_cpu)
    assert torch.equal(
        got_cpu.view(torch.uint16)[not_nan], ref_cpu.view(torch.uint16)[not_nan]
    ), f"{label}: FP16 bit mismatch"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_quantize_rows_1pass_fast_paths_and_edges():
    volta_bf16._ext.ext()
    torch.manual_seed(190)

    # 1. All 1-pass (<64,4> K<=2048 and <128,4> 2048<K<=4096) + 2-pass (>4096) aligned widths
    for K in (8, 64, 128, 768, 2048, 2056, 4096, 4104, 8192):
        for R in (1, 19):
            x = torch.randn((R, K), device="cuda", dtype=torch.bfloat16) * 2.5
            if R >= 8:
                x[0, :] = 0.0
                x[0, 0].view(torch.uint16).fill_(0x8000)  # -0.0 preservation
                x[1, :] = 1e35
                x[2, :] = 2.0**-133  # shift = +147 (> 127, exercises bf16_ldexp_3step slow path)
                x[3, :] = float(torch.finfo(torch.bfloat16).max)
                x[4, 0] = float("nan")
                x[4, K - 1] = -3.75
                x[5, :] = float("nan")
                x[6, :] = float("inf")
                x[6, 0] = float("-inf")
                x[7, 0] = float("inf")
                x[7, 1] = 2.5

            for target_exp in (15, 0):
                y16, e_inv = torch.ops.volta_bf16.quantize_rows(x, target_exp)
                y_ref, e_ref = _ref_quantize_rows_bf16(x, target_exp)
                assert torch.equal(e_inv.cpu(), e_ref), f"K={K} R={R} te={target_exp}: e_inv mismatch"
                _assert_fp16_bitwise_eq(y16, y_ref, f"quantize_rows K={K} R={R} te={target_exp}")

    # 2. Padded aligned stride (sx0 > K), unaligned base ptr, unaligned stride, odd K, strided sx1 != 1
    for K in (8, 64, 768, 2048, 4096):
        full = torch.randn((12, K + 16), device="cuda", dtype=torch.bfloat16)
        full[1, :] = 2.0**-133
        full[2, 3] = float("nan")
        # Aligned padded stride (hits 1-pass fast path with sx0 > K)
        sub_aligned = full[:, :K]
        assert sub_aligned.data_ptr() % 16 == 0 and sub_aligned.stride() == (K + 16, 1)
        y_a, e_a = torch.ops.volta_bf16.quantize_rows(sub_aligned, 15)
        y_a_ref, e_a_ref = _ref_quantize_rows_bf16(sub_aligned, 15)
        assert torch.equal(e_a.cpu(), e_a_ref)
        _assert_fp16_bitwise_eq(y_a, y_a_ref, f"aligned-padded K={K}")

        # Unaligned base ptr (hits general fallback)
        sub_unaligned = full[:, 1 : 1 + K]
        assert sub_unaligned.data_ptr() % 16 != 0
        y_u, e_u = torch.ops.volta_bf16.quantize_rows(sub_unaligned, 15)
        y_u_ref, e_u_ref = _ref_quantize_rows_bf16(sub_unaligned, 15)
        assert torch.equal(e_u.cpu(), e_u_ref)
        _assert_fp16_bitwise_eq(y_u, y_u_ref, f"unaligned-ptr K={K}")

    # Odd K & strided inner dim (sx1 != 1) & unaligned row stride (sx0 % 8 != 0)
    odd_x = torch.randn((11, 131), device="cuda", dtype=torch.bfloat16)
    odd_x[0, :] = 2.0**-133
    odd_x[1, 5] = float("nan")
    y_odd, e_odd = torch.ops.volta_bf16.quantize_rows(odd_x, 15)
    y_odd_ref, e_odd_ref = _ref_quantize_rows_bf16(odd_x, 15)
    assert torch.equal(e_odd.cpu(), e_odd_ref)
    _assert_fp16_bitwise_eq(y_odd, y_odd_ref, "odd K=131")

    trans_x = torch.randn((128, 17), device="cuda", dtype=torch.bfloat16).t()  # (17, 128), sx1=17
    trans_x[0, :] = 2.0**-133
    y_tr, e_tr = torch.ops.volta_bf16.quantize_rows(trans_x, 15)
    y_tr_ref, e_tr_ref = _ref_quantize_rows_bf16(trans_x, 15)
    assert torch.equal(e_tr.cpu(), e_tr_ref)
    _assert_fp16_bitwise_eq(y_tr, y_tr_ref, "strided sx1!=1")

    unalign_s0 = torch.randn((10, 70), device="cuda", dtype=torch.bfloat16)[:, :64]
    y_us0, e_us0 = torch.ops.volta_bf16.quantize_rows(unalign_s0, 15)
    y_us0_ref, e_us0_ref = _ref_quantize_rows_bf16(unalign_s0, 15)
    assert torch.equal(e_us0.cpu(), e_us0_ref)
    _assert_fp16_bitwise_eq(y_us0, y_us0_ref, "unaligned sx0=70")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_quantize_rows_inplace_subwarp_all_widths_active_rows_and_strides():
    volta_bf16._ext.ext()
    torch.manual_seed(191)

    # 1. Exhaustive subwarp matrix: all 4 tiers (<16,1>, <32,1>, <32,2>, <32,4>) x Volta ITS boundary active_rows
    max_rows = 160
    subwarp_widths = (8, 16, 24, 64, 128, 136, 256, 512, 768, 1024)
    active_counts = (0, 1, 7, 15, 31, 32, 33, 151)

    for K in subwarp_widths:
        base_x = torch.randn((max_rows, K), device="cuda", dtype=torch.bfloat16) * 3.0
        base_x[0, :] = 0.0
        base_x[0, 0].view(torch.uint16).fill_(0x8000)  # -0.0
        base_x[1, :] = 2.0**-133  # cold shift = +147 (> 127)
        base_x[2, :] = 1e35
        base_x[3, 0] = float("nan")
        base_x[3, K - 1] = -2.25
        base_x[4, 0] = float("inf")
        base_x[4, 1] = 1.5
        nan_bits = (0x7FC1 + (torch.arange(K, device="cuda", dtype=torch.int32) % 30)).to(torch.uint16)

        # Full active_rows=None check
        y_full_ref, e_full_ref = torch.ops.volta_bf16.quantize_rows(base_x, 15)
        buf_full = base_x.clone()
        e_full_ip = torch.ops.volta_bf16.quantize_rows_inplace(buf_full, None, 15)
        assert torch.equal(e_full_ip, e_full_ref), f"K={K} full: e_inv mismatch"
        _assert_fp16_bitwise_eq(buf_full.view(torch.float16), y_full_ref, f"subwarp full K={K}")

        # Dynamic active_rows_ptr with poisoned non-canonical NaN tail rows
        for active in active_counts:
            x = base_x.clone()
            x[active:, :].view(torch.uint16).copy_(nan_bits.unsqueeze(0).expand(max_rows - active, K))
            tail_orig = x[active:, :].view(torch.uint16).clone()

            active_t = torch.tensor([active], device="cuda", dtype=torch.int32)
            buf = x.clone()
            e_ip = torch.ops.volta_bf16.quantize_rows_inplace(buf, active_t, 15)

            if active > 0:
                assert torch.equal(e_ip[:active], e_full_ref[:active]), (
                    f"K={K}, active={active}: active e_inv mismatch"
                )
                _assert_fp16_bitwise_eq(
                    buf[:active].view(torch.float16),
                    y_full_ref[:active],
                    f"subwarp K={K} active={active}",
                )
            assert torch.equal(buf[active:].view(torch.uint16), tail_orig), (
                f"K={K}, active={active}: poisoned NaN tail clobbered!"
            )

    # 2. stride0 > K across all 4 subwarp tiers (both 16B-aligned padded subwarp & unaligned stride fallback)
    for K in (8, 64, 128, 256, 512, 1024):
        for pad in (8, 16, 6):
            full = torch.randn((37, K + pad), device="cuda", dtype=torch.bfloat16)
            full[0, :K] = 2.0**-133
            full[1, 0] = float("nan")
            full[1, K - 1] = 4.5
            full[:, K:] = -61.5  # padding sentinel
            sub = full[:, :K]
            assert sub.stride() == (K + pad, 1)

            active = 19
            nan_bits = (0x7FC1 + (torch.arange(K, device="cuda", dtype=torch.int32) % 30)).to(torch.uint16)
            sub[active:, :].view(torch.uint16).copy_(nan_bits.unsqueeze(0).expand(37 - active, K))
            tail_orig = sub[active:, :].view(torch.uint16).clone()

            y_ref, e_ref = torch.ops.volta_bf16.quantize_rows(sub[:active], 15)
            active_t = torch.tensor([active], device="cuda", dtype=torch.int32)
            e_ip = torch.ops.volta_bf16.quantize_rows_inplace(sub, active_t, 15)

            assert torch.equal(e_ip[:active], e_ref), f"stride0 K={K} pad={pad}: e_inv mismatch"
            _assert_fp16_bitwise_eq(
                sub[:active].view(torch.float16), y_ref, f"stride0 K={K} pad={pad}"
            )
            assert torch.equal(sub[active:].view(torch.uint16), tail_orig), (
                f"stride0 K={K} pad={pad}: inactive tail clobbered"
            )
            assert (full[:, K:] == -61.5).all(), f"stride0 K={K} pad={pad}: padding columns clobbered"

    # 3. CUDA Graph capture & replay on subwarp <16,1> (K=64) and <32,4> (K=768)
    for K in (64, 768):
        g_buf = torch.randn((max_rows, K), device="cuda", dtype=torch.bfloat16)
        g_active = torch.tensor([7], device="cuda", dtype=torch.int32)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                _ = torch.ops.volta_bf16.quantize_rows_inplace(g_buf, g_active, 15)
        torch.cuda.current_stream().wait_stream(s)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_e = torch.ops.volta_bf16.quantize_rows_inplace(g_buf, g_active, 15)

        for dyn_active in (0, 1, 15, 31, 32, 33, 151):
            fresh = torch.randn((max_rows, K), device="cuda", dtype=torch.bfloat16)
            fresh[dyn_active:, :] = float("nan")
            tail_bits = fresh[dyn_active:, :].view(torch.uint16).clone()
            g_buf.copy_(fresh)
            g_active.fill_(dyn_active)
            graph.replay()
            torch.cuda.synchronize()
            if dyn_active > 0:
                y_r, e_r = torch.ops.volta_bf16.quantize_rows(fresh[:dyn_active], 15)
                assert torch.equal(g_e[:dyn_active], e_r), f"graph K={K} active={dyn_active}: e_inv"
                _assert_fp16_bitwise_eq(
                    g_buf[:dyn_active].view(torch.float16), y_r, f"graph K={K} active={dyn_active}"
                )
            assert torch.equal(g_buf[dyn_active:].view(torch.uint16), tail_bits), (
                f"graph K={K} active={dyn_active}: tail clobbered"
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_epilogue_ldexp_3d_extreme_alpha_split_frexp():
    """Verify epilogue_ldexp_3d uses split_alpha_frexp so extreme alpha avoids FP32 overflow/underflow."""
    volta_bf16.disable()
    volta_bf16.reset_stats()
    B, M, K, N = 2, 64, 64, 64
    z = torch.zeros((B, M, N), device="cuda", dtype=torch.bfloat16)
    bias = torch.full((B, M, N), 2.5, device="cuda", dtype=torch.bfloat16)

    cases = [
        # (a_val, b_val, alpha, beta, desc)
        (1e15, 1e15, 1e-30, 0.0, "1e30 * 1e-30 exact"),
        (1e20, 1e20, 1e-30, 0.0, "1e40 * 1e-30 avoids FP32 overflow"),
        (1e20, 1e20, -1e-30, 1.0, "negative extreme small alpha + bias"),
        (1e-15, 1e-15, 1e30, 0.0, "1e-30 * 1e30 exact"),
        (1e-25, 1e-25, 1e30, 0.0, "1e-50 * 1e30 avoids FP32 underflow"),
        (1e-25, 1e-25, -1e30, 1.0, "negative extreme large alpha + bias"),
    ]
    with volta_bf16.enabled(force=True):
        for a_val, b_val, alpha, beta, desc in cases:
            a = torch.full((B, M, K), a_val, device="cuda", dtype=torch.bfloat16)
            b = torch.full((B, K, N), b_val, device="cuda", dtype=torch.bfloat16)
            inp = bias if beta != 0.0 else z
            out = torch.baddbmm(inp, a, b, beta=beta, alpha=alpha)
            assert torch.isfinite(out).all(), f"{desc}: got non-finite output"
            # Compute exact expected value in FP64
            a64 = float(a[0, 0, 0].double().item())
            b64 = float(b[0, 0, 0].double().item())
            expected_val = a64 * b64 * K * alpha + (beta * 2.5 if beta != 0.0 else 0.0)
            expected = torch.full((B, M, N), expected_val, device="cuda", dtype=torch.bfloat16)
            assert torch.allclose(out.double(), expected.double(), rtol=2e-2, atol=0.0), (
                f"{desc}: got {out[0, 0, 0].item()}, expected {expected[0, 0, 0].item()}"
            )
        assert volta_bf16.stats()["bmm_tc_calls"] >= len(cases)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_epilogue_ldexp_f32_out_rejects_noncontig_inplace_and_partial_overlap():
    """Verify epilogue_ldexp_f32_out rejects transposed/non-contiguous in-place aliases and partial overlaps."""
    mod = volta_bf16._ext.ext()
    ea16 = torch.zeros((16,), device="cuda", dtype=torch.int16)

    # 1. Transposed in-place alias (same data_ptr, c non-contiguous, out contiguous)
    buf = torch.arange(256, device="cuda", dtype=torch.float32).view(16, 16)
    with pytest.raises(RuntimeError, match="contiguous"):
        mod.epilogue_ldexp_f32_out(buf.t(), ea16, None, None, buf, 1.0, 0)

    # 2. Same data_ptr, c contiguous, out transposed non-contiguous
    with pytest.raises(RuntimeError, match="overlapping|contiguous"):
        mod.epilogue_ldexp_f32_out(buf, ea16, None, None, buf.t(), 1.0, 0)

    # 3. Same data_ptr, both transposed non-contiguous
    with pytest.raises(RuntimeError, match="contiguous"):
        mod.epilogue_ldexp_f32_out(buf.t(), ea16, None, None, buf.t(), 1.0, 0)

    # 4. Partial storage overlap: different data_ptr, both contiguous (row-shifted overlap)
    big = torch.arange(18 * 16, device="cuda", dtype=torch.float32).view(18, 16)
    with pytest.raises(RuntimeError, match="overlapping"):
        mod.epilogue_ldexp_f32_out(big[:16], ea16, None, None, big[1:17], 1.0, 0)

    # 5. Partial storage overlap: flat 1D offset by 2 elements
    big1d = torch.arange(16 * 16 + 4, device="cuda", dtype=torch.float32)
    with pytest.raises(RuntimeError, match="overlapping"):
        mod.epilogue_ldexp_f32_out(big1d[:256].view(16, 16), ea16, None, None, big1d[2:258].view(16, 16), 1.0, 0)

    # 6. Same data_ptr with M=1 but mismatched stride(0)
    row_base = torch.arange(32, device="cuda", dtype=torch.float32)
    c_row = row_base[:16].view(1, 16)
    out_row_bad_stride = torch.as_strided(row_base, (1, 16), (32, 1))
    ea1 = torch.zeros((1,), device="cuda", dtype=torch.int16)
    with pytest.raises(RuntimeError, match="strides"):
        mod.epilogue_ldexp_f32_out(c_row, ea1, None, None, out_row_bad_stride, 1.0, 0)

    # 7. Internal overlap in out (broadcast expand with stride 0)
    out_bcast = torch.empty((1, 16), device="cuda", dtype=torch.float32).expand(16, 16)
    with pytest.raises(RuntimeError, match="internal memory overlap"):
        mod.epilogue_ldexp_f32_out(buf, ea16, None, None, out_bcast, 1.0, 0)

    # 8. Positive control: disjoint slices of same storage succeed accurately
    ws = torch.randn((32, 16), device="cuda", dtype=torch.float32)
    c_disjoint = ws[:16]
    out_disjoint = ws[16:32]
    ea_nz = torch.randint(-4, 5, (16,), device="cuda", dtype=torch.int16)
    ref = torch.ops.volta_bf16.epilogue_ldexp_f32(c_disjoint, ea_nz, None, None, 0.5, 0)
    mod.epilogue_ldexp_f32_out(c_disjoint, ea_nz, None, None, out_disjoint, 0.5, 0)
    assert torch.equal(out_disjoint, ref)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_sdpa_check_sticky_input_validation_no_ima():
    """Verify public volta_bf16::sdpa_check_sticky rejects bad shapes/dtypes/devices via TORCH_CHECK."""
    volta_bf16._ext.ext()
    aq = torch.ones((2, 4), device="cuda", dtype=torch.float32)
    ak = torch.ones((2, 4), device="cuda", dtype=torch.float32)
    eq = torch.full((2, 4), 20, device="cuda", dtype=torch.int32)
    ek = torch.full((2, 4), 20, device="cuda", dtype=torch.int32)
    flag = torch.zeros((1,), device="cuda", dtype=torch.int32)

    # Length / shape mismatches (would previously cause CUDA OOB / IMA)
    with pytest.raises(RuntimeError, match="identical shapes"):
        torch.ops.volta_bf16.sdpa_check_sticky(
            torch.ones((1024,), device="cuda", dtype=torch.float32),
            torch.ones((1,), device="cuda", dtype=torch.float32),
            torch.full((1024,), 20, device="cuda", dtype=torch.int32),
            torch.full((1,), 20, device="cuda", dtype=torch.int32),
            flag,
            30,
        )
    with pytest.raises(RuntimeError, match="identical shapes"):
        torch.ops.volta_bf16.sdpa_check_sticky(aq, ak.view(8), eq, ek, flag, 30)
    with pytest.raises(RuntimeError, match="identical shapes"):
        torch.ops.volta_bf16.sdpa_check_sticky(aq, ak, eq[:, :2], ek, flag, 30)
    with pytest.raises(RuntimeError, match="identical shapes"):
        torch.ops.volta_bf16.sdpa_check_sticky(aq, ak, eq, ek[:, :2], flag, 30)

    # Invalid sticky_flag size / dtype / device
    with pytest.raises(RuntimeError, match="sticky_flag"):
        torch.ops.volta_bf16.sdpa_check_sticky(
            aq, ak, eq, ek, torch.empty((0,), device="cuda", dtype=torch.int32), 30
        )
    with pytest.raises(RuntimeError, match="sticky_flag"):
        torch.ops.volta_bf16.sdpa_check_sticky(
            aq, ak, eq, ek, torch.zeros((2,), device="cuda", dtype=torch.int32), 30
        )
    with pytest.raises(RuntimeError, match="sticky_flag"):
        torch.ops.volta_bf16.sdpa_check_sticky(
            aq, ak, eq, ek, torch.zeros((1,), device="cuda", dtype=torch.int64), 30
        )
    with pytest.raises(RuntimeError, match="sticky_flag"):
        torch.ops.volta_bf16.sdpa_check_sticky(
            aq, ak, eq, ek, torch.zeros((1,), device="cpu", dtype=torch.int32), 30
        )

    # Invalid input dtypes / CPU tensors / out-of-range limit
    with pytest.raises(RuntimeError):
        torch.ops.volta_bf16.sdpa_check_sticky(aq.bfloat16(), ak, eq, ek, flag, 30)
    with pytest.raises(RuntimeError):
        torch.ops.volta_bf16.sdpa_check_sticky(aq, ak, eq.float(), ek, flag, 30)
    with pytest.raises(RuntimeError):
        torch.ops.volta_bf16.sdpa_check_sticky(aq, ak, eq.bool(), ek, flag, 30)
    with pytest.raises(RuntimeError):
        torch.ops.volta_bf16.sdpa_check_sticky(aq.cpu(), ak, eq, ek, flag, 30)
    with pytest.raises(RuntimeError, match="limit"):
        torch.ops.volta_bf16.sdpa_check_sticky(aq, ak, eq, ek, flag, 1 << 40)

    # Valid calls work cleanly with zero sticky CUDA errors
    flag.zero_()
    torch.ops.volta_bf16.sdpa_check_sticky(aq, ak, eq, ek, flag, 40)
    assert int(flag.item()) == 0
    torch.ops.volta_bf16.sdpa_check_sticky(aq, ak, eq, ek, flag, 30)
    assert int(flag.item()) == 1
    torch.cuda.synchronize()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_epilogue_nan_canonical_0x7fc0_and_rtne_parity():
    """Verify epilogue 2D vec, 2D general scalar, and 3D all emit canonical 0x7FC0 for every NaN."""
    volta_bf16._ext.ext()
    nan_u32 = [0x7FC00000, 0xFFC00001, 0x7FC01234, 0x7F800001, 0xFFFFFFFF, 0x7FFFFFFF]
    non_nan_u32 = [
        0x00000000,  # +0.0
        0x80000000,  # -0.0
        0x3F808000,  # 1.0 + tie to even -> 0x3F80
        0x3F818000,  # tie to odd+1 -> 0x3F82
        0x7F7F7FFF,  # max finite BF16
        0x7F7F8000,  # overflow to +Inf
        0xFF7F8000,  # overflow to -Inf
        0x7F800000,  # +Inf
        0xFF800000,  # -Inf
        0x00008001,  # subnormal rounding up to 0x0001
    ]
    ea1 = torch.zeros((1,), device="cuda", dtype=torch.int16)

    # 1. 2D vectorized (Nc=16) and 2D general scalar (Nc=13) paths
    for nc in (16, 13):
        vals = (nan_u32 + non_nan_u32)[:nc]
        c = torch.tensor(vals, device="cuda", dtype=torch.uint32).view(torch.float32).view(1, nc).contiguous()
        out = torch.ops.volta_bf16.epilogue_ldexp(c, ea1, None, None, 1.0, 0.0, 0)
        got_u16 = out.view(torch.uint16)[0].cpu().tolist()
        for i in range(len(nan_u32)):
            assert got_u16[i] == 0x7FC0, f"Nc={nc} nan[{i}] (0x{vals[i]:08X}): got 0x{got_u16[i]:04X}, expected 0x7FC0"
        # Non-NaN entries must match exact CPU RTNE bitwise (including -0.0, ties-to-even, +-Inf)
        ref_u16 = c[0].cpu().to(torch.bfloat16).view(torch.uint16).tolist()
        for i in range(len(nan_u32), nc):
            assert got_u16[i] == ref_u16[i], (
                f"Nc={nc} non_nan[{i}] (0x{vals[i]:08X}): got 0x{got_u16[i]:04X}, expected 0x{ref_u16[i]:04X}"
            )

    # 2. 3D epilogue_ldexp_3d path via baddbmm with NaN bias & inf-inf
    with volta_bf16.enabled(force=True):
        B, M, K, N = 2, 64, 64, 64
        a = torch.ones((B, M, K), device="cuda", dtype=torch.bfloat16)
        b = torch.ones((B, K, N), device="cuda", dtype=torch.bfloat16)
        nan_bias = torch.full((B, M, N), 0xFFC5, device="cuda", dtype=torch.uint16).view(torch.bfloat16)
        out3d = torch.baddbmm(nan_bias, a, b, beta=1.0, alpha=1.0)
        out3d_u16 = out3d.view(torch.uint16)
        assert torch.equal(out3d_u16, torch.full_like(out3d_u16, 0x7FC0))


@pytest.mark.skipif(not torch.cuda.is_available() or sys.platform != "linux", reason="Linux CUDA ELF required")
def test_extension_exports_zero_core_symbols():
    """Verify volta_bf16._C hides all volta_bf16::core::* ELF dynamic symbols (0/20 collisions)."""
    nm_bin = shutil.which("nm")
    if nm_bin is None:
        pytest.skip("nm not available")
    mod = volta_bf16._ext.ext()
    so_path = pathlib.Path(mod.__file__)
    assert so_path.is_file()
    nm_out = subprocess.check_output([nm_bin, "-D", "--defined-only", "-C", str(so_path)], text=True)
    core_syms = [line for line in nm_out.splitlines() if "volta_bf16::core::" in line]
    assert len(core_syms) == 0, f"Expected 0 exported volta_bf16::core:: symbols, found {len(core_syms)}:\n" + "\n".join(core_syms[:20])
    assert any("PyInit_" in line for line in nm_out.splitlines()), "Python module init symbol must remain exported"


@pytest.mark.skipif(not torch.cuda.is_available() or sys.platform != "linux", reason="Linux CUDA toolchain required")
def test_sass_audit_rejects_use_fast_math_and_passes_normal_core(tmp_path):
    """Verify real nvcc --use_fast_math binary fails sass_audit.py while normal extension binary passes."""
    sa = _load_sass_audit()
    nvcc = shutil.which("nvcc")
    if nvcc is None and os.environ.get("CUDA_HOME"):
        cand = pathlib.Path(os.environ["CUDA_HOME"]) / "bin" / "nvcc"
        if cand.is_file():
            nvcc = str(cand)
    if nvcc is None:
        pytest.skip("nvcc not available")
    try:
        sa.find_cuobjdump()
    except FileNotFoundError:
        pytest.skip("cuobjdump not available")

    # 1. Normal built extension binary must pass with 0 spills and 0 disallowed FTZ ops
    so_path = pathlib.Path(volta_bf16._ext.ext().__file__)
    res_ok = sa.audit_binary(so_path)
    assert res_ok.ok, res_ok.format_report()
    assert res_ok.stl_count == 0 and res_ok.ldl_count == 0 and res_ok.ftz_count == 0

    # 2. Compiling epilogue.cu with --use_fast_math MUST be caught by sass_audit.py
    fm_obj = tmp_path / "epilogue_fast_math.o"
    cuda_major = volta_bf16._ext.detect_nvcc_major()
    arch = "sm_75" if (cuda_major is not None and cuda_major >= 13) else "sm_70"
    compute = "compute_75" if arch == "sm_75" else "compute_70"
    subprocess.run(
        [
            nvcc,
            "-c",
            str(REPO_ROOT / "volta_bf16" / "core" / "epilogue.cu"),
            f"-I{REPO_ROOT / 'volta_bf16' / 'core'}",
            "-std=c++20",
            "-O3",
            "--expt-relaxed-constexpr",
            "--use_fast_math",
            f"-gencode=arch={compute},code={arch}",
            "-o",
            str(fm_obj),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    res_fm = sa.audit_binary(fm_obj, require_archs=[arch])
    assert not res_fm.ok, f"Expected --use_fast_math binary to fail SASS FTZ audit:\n{res_fm.format_report()}"
    assert res_fm.ftz_count > 0
