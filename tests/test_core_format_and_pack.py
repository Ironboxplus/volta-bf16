"""Core format, lossless BF16->FP16 packing audit, embedding unpack, eb_scalar, SWAR PRMT, and SASS audit tests."""

from __future__ import annotations

import importlib.util
import pathlib
import struct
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
    assert (core_dir / "format.cuh").is_file()
    assert (core_dir / "kernels.cuh").is_file()
    assert (core_dir / "kernels.cu").is_file()
    assert not (REPO_ROOT / "volta_bf16" / "csrc").exists(), "Legacy volta_bf16/csrc/ must be removed"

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
    for path in (core_dir / "format.cuh", core_dir / "kernels.cuh", core_dir / "kernels.cu"):
        text = path.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in text, f"Forbidden token {token!r} found in {path}"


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
