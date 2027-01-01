"""CUDA extension loader: prefers prebuilt AOT volta_bf16._C, falls back to JIT build."""

from __future__ import annotations

import hashlib
import importlib
import os
import pathlib
import re
import subprocess
import sys
import warnings

_HERE = pathlib.Path(__file__).parent
_CORE = _HERE / "core"
_TORCH = _HERE / "torch"
_SM75 = _HERE / "sm75"

_ext_mod = None
_ext_failed: Exception | None = None
_warned_unavailable = False


def _ensure_cuda_home() -> None:
    if os.environ.get("CUDA_HOME"):
        return
    bindir = pathlib.Path(sys.executable).parent
    if (bindir / "nvcc").exists():
        os.environ["CUDA_HOME"] = str(bindir.parent)
        return
    try:
        import nvidia

        for root in nvidia.__path__:
            for d in sorted(pathlib.Path(root).glob("cu*")):
                if (d / "bin" / "nvcc").exists():
                    os.environ["CUDA_HOME"] = str(d)
                    return
    except ImportError:
        pass


def detect_nvcc_major() -> int | None:
    """Detect the major CUDA version of the active nvcc compiler (e.g. 12 or 13)."""
    _ensure_cuda_home()
    candidates = []
    cuda_home = os.environ.get("CUDA_HOME")
    if cuda_home:
        candidates.append(str(pathlib.Path(cuda_home) / "bin" / "nvcc"))
    candidates.append("nvcc")
    for nvcc in candidates:
        try:
            out = subprocess.check_output([nvcc, "--version"], text=True, stderr=subprocess.STDOUT)
            m = re.search(r"release\s+(\d+)\.(\d+)", out)
            if m:
                return int(m.group(1))
        except Exception:
            continue
    return None


def _detect_cxx_std() -> str:
    try:
        import torch

        m = re.match(r"(\d+)\.(\d+)", torch.__version__)
        if m and (int(m.group(1)), int(m.group(2))) >= (2, 10):
            return "-std=c++20"
    except Exception:
        pass
    return "-std=c++17"


def gencode_flags(cuda_major: int | None = None) -> list[str]:
    """Return nvcc -gencode flags: CUDA 12 builds sm_70 + sm_75; CUDA 13+ builds sm_75 only."""
    if cuda_major is None:
        cuda_major = detect_nvcc_major()
    if cuda_major is not None and cuda_major >= 13:
        return [
            "-gencode=arch=compute_75,code=sm_75",
            "-gencode=arch=compute_75,code=compute_75",
        ]
    return [
        "-gencode=arch=compute_70,code=sm_70",
        "-gencode=arch=compute_75,code=sm_75",
        "-gencode=arch=compute_75,code=compute_75",
    ]


def _nvidia_pip_dirs(subdir: str) -> list[str]:
    dirs: list[str] = []
    try:
        import nvidia

        for root in nvidia.__path__:
            for p in sorted(pathlib.Path(root).glob(f"*/{subdir}")):
                if p.is_dir():
                    dirs.append(str(p))
    except ImportError:
        pass
    return dirs


def _extra_ldflags() -> list[str]:
    flags: list[str] = []
    nv_libs = _nvidia_pip_dirs("lib")
    for d in nv_libs:
        flags.append(f"-L{d}")
    has_unversioned_cublas = any((pathlib.Path(d) / "libcublas.so").exists() for d in nv_libs)
    if has_unversioned_cublas:
        flags.append("-lcublas")
    else:
        linked = False
        for d in nv_libs:
            cands = sorted(pathlib.Path(d).glob("libcublas.so.*"))
            if cands:
                flags.extend([str(cands[-1]), f"-Wl,-rpath,{d}"])
                linked = True
                break
        if not linked:
            flags.append("-lcublas")
    home = os.environ.get("CUDA_HOME")
    if not home:
        return flags
    home_p = pathlib.Path(home)
    for sub in ("lib64", "lib", "targets/x86_64-linux/lib"):
        libdir = home_p / sub
        if libdir.is_dir():
            flags.append(f"-L{libdir}")
            if not (libdir / "libcudart.so").exists():
                rt = sorted(libdir.glob("libcudart.so.*"))
                if rt:
                    flags.append(f"-Wl,{rt[-1]}")
    return flags


def _source_hash(paths: list[pathlib.Path]) -> str:
    h = hashlib.sha256()
    for p in paths:
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:10]


def ext():
    """Return the compiled volta_bf16._C extension (AOT if installed, else JIT compiled)."""
    global _ext_mod, _ext_failed
    if _ext_mod is not None:
        return _ext_mod
    if _ext_failed is not None:
        raise _ext_failed

    # 1. Try prebuilt AOT extension first
    try:
        _ext_mod = importlib.import_module("volta_bf16._C")
        return _ext_mod
    except ImportError:
        pass

    # 2. Fall back to JIT build via torch.utils.cpp_extension
    try:
        _ensure_cuda_home()
        from torch.utils.cpp_extension import load

        sources = [
            _CORE / "pack.cu",
            _CORE / "act_pack.cu",
            _CORE / "epilogue.cu",
            _CORE / "train_kernels.cu",
            _TORCH / "volta_bf16_ops.cpp",
            _SM75 / "gemm_sm75.cu",
        ]
        headers = [
            _CORE / "format.cuh",
            _CORE / "kernels.cuh",
            _CORE / "train_kernels.cuh",
            _TORCH / "sm75_gemm.h",
        ]
        tag = _source_hash(sources + headers)
        cuda_major = detect_nvcc_major()
        cxx_std = _detect_cxx_std()
        nvcc_flags = [
            "-O3",
            cxx_std,
            "--expt-relaxed-constexpr",
            "-Xcompiler",
            "-fvisibility=hidden",
        ] + gencode_flags(cuda_major)

        _ext_mod = load(
            name=f"volta_bf16_c_{tag}",
            sources=[str(p) for p in sources],
            extra_include_paths=[str(_CORE), str(_TORCH)] + _nvidia_pip_dirs("include"),
            extra_cflags=["-O3", cxx_std, "-fvisibility=hidden"],
            extra_cuda_cflags=nvcc_flags,
            extra_ldflags=_extra_ldflags(),
            verbose=False,
        )
        return _ext_mod
    except Exception as exc:
        _ext_failed = exc
        raise


def available() -> bool:
    """Return True if the CUDA C++ extension is loaded or can be built."""
    global _warned_unavailable
    try:
        ext()
        return True
    except Exception as exc:
        if not _warned_unavailable:
            _warned_unavailable = True
            warnings.warn(f"volta_bf16 CUDA extension unavailable ({exc}); using fallback", stacklevel=2)
        return False


def is_loaded() -> bool:
    return _ext_mod is not None
