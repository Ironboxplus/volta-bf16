"""Build script for volta-bf16 C++/CUDA extension (sm_70 + sm_75 on CUDA 12; sm_75 on CUDA 13+)."""

from __future__ import annotations

import os
import pathlib
import re
import subprocess

from setuptools import setup


def _nvidia_pip_dirs(subdir: str) -> list[str]:
    """Discover include/lib dirs from pip-installed nvidia-* CUDA wheels (cublas/cusparse/cusolver)."""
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


def _env_true(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _detect_nvcc_major() -> int | None:
    for nvcc in (
        os.path.join(os.environ.get("CUDA_HOME", ""), "bin", "nvcc") if os.environ.get("CUDA_HOME") else "",
        "nvcc",
    ):
        if not nvcc:
            continue
        try:
            out = subprocess.check_output([nvcc, "--version"], text=True, stderr=subprocess.STDOUT)
            m = re.search(r"release\s+(\d+)\.(\d+)", out)
            if m:
                return int(m.group(1))
        except Exception:
            continue
    return None


def _detect_cxx_std() -> str:
    """PyTorch 2.10+ (including 2.14) requires C++20 for ATen headers; keep C++17 on older PyTorch."""
    try:
        import torch

        m = re.match(r"(\d+)\.(\d+)", torch.__version__)
        if m and (int(m.group(1)), int(m.group(2))) >= (2, 10):
            return "-std=c++20"
    except Exception:
        pass
    return "-std=c++17"


def get_extensions():
    if not _env_true("VOLTA_BF16_BUILD_EXT"):
        return [], {}

    from torch.utils.cpp_extension import BuildExtension, CUDAExtension

    cuda_major = _detect_nvcc_major()
    cxx_std = _detect_cxx_std()
    if cuda_major is not None and cuda_major >= 13:
        gencode = [
            "-gencode=arch=compute_75,code=sm_75",
            "-gencode=arch=compute_75,code=compute_75",
        ]
    else:
        gencode = [
            "-gencode=arch=compute_70,code=sm_70",
            "-gencode=arch=compute_75,code=sm_75",
            "-gencode=arch=compute_75,code=compute_75",
        ]

    nvcc_flags = [
        "-O3",
        cxx_std,
        "--expt-relaxed-constexpr",
        "-Xcompiler",
        "-fvisibility=hidden",
        "-Xptxas",
        "-v",
    ] + gencode
    root = pathlib.Path(__file__).resolve().parent
    include_dirs = [
        str(root / "volta_bf16" / "core"),
        str(root / "volta_bf16" / "torch"),
    ] + _nvidia_pip_dirs("include")
    library_dirs = _nvidia_pip_dirs("lib")
    extra_link_args = []
    cuda_home = os.environ.get("CUDA_HOME", "/usr/local/cuda")
    sys_cublas = any(
        (pathlib.Path(cuda_home) / sub / "libcublas.so").exists()
        for sub in ("lib64", "lib", "targets/x86_64-linux/lib")
    )
    has_unversioned_cublas = sys_cublas or any(
        (pathlib.Path(d) / "libcublas.so").exists() for d in library_dirs
    )
    libraries = ["cublas"]
    if not has_unversioned_cublas:
        for d in library_dirs:
            cands = sorted(pathlib.Path(d).glob("libcublas.so.*"))
            if cands:
                extra_link_args.extend([str(cands[-1]), f"-Wl,-rpath,{d}"])
                libraries = []
                break
    ext_modules = [
        CUDAExtension(
            name="volta_bf16._C",
            sources=[
                "volta_bf16/core/pack.cu",
                "volta_bf16/core/act_pack.cu",
                "volta_bf16/core/epilogue.cu",
                "volta_bf16/core/train_kernels.cu",
                "volta_bf16/torch/volta_bf16_ops.cpp",
                "volta_bf16/sm75/gemm_sm75.cu",
            ],
            include_dirs=include_dirs,
            library_dirs=library_dirs,
            libraries=libraries,
            extra_link_args=extra_link_args,
            extra_compile_args={
                "cxx": ["-O3", cxx_std, "-fvisibility=hidden"],
                "nvcc": nvcc_flags,
            },
        )
    ]
    return ext_modules, {"build_ext": BuildExtension}


ext_modules, cmdclass = get_extensions()
setup(ext_modules=ext_modules, cmdclass=cmdclass)
