"""PTXAS & cuobjdump SASS register-spill, FTZ, and static-SMEM auditor for sm_70 / sm_75 binaries.

Adapted from JohnnyHBomb/carbons-kernels@f4f3276 (`carbons_kernels/common/sass_audit.py`, MIT License).
Copyright (c) 2026 John Ho & Carbon's Kernels Contributors.

Enforces two independent gates:
  1. `ptxas -v` build log: every entry kernel has 0 spill stores, 0 spill loads, and static SMEM <= 48 KiB.
  2. `cuobjdump -sass` binary audit: zero `STL` / `LDL` register-spill opcodes and zero disallowed FP32
     `.FTZ` arithmetic opcodes (`FMUL.FTZ` / `FADD.FTZ` / `FFMA.FTZ` / `FMNMX.FTZ`, catching accidental
     `--use_fast_math` / `--ftz=true` builds) across required ELF arches.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_MAX_SMEM_BYTES = 48 * 1024

_PTXAS_ENTRY_RE = re.compile(
    r"ptxas info\s*:\s*Compiling entry function\s+'([^']+)'\s+for\s+'(sm_\d+[a-z]?)'"
)
_PTXAS_SPILL_RE = re.compile(
    r"(\d+)\s+bytes\s+stack\s+frame,\s*(\d+)\s+bytes\s+spill\s+stores,\s*(\d+)\s+bytes\s+spill\s+loads"
)
_PTXAS_USED_RE = re.compile(r"ptxas info\s*:\s*Used\s+(\d+)\s+registers\b")
_PTXAS_SMEM_ANY_RE = re.compile(r"(\d+)\s+bytes\s+smem\b")

_SASS_ARCH_RE = re.compile(r"(?:arch\s*=\s*|code\s+for\s+)(sm_\d+[a-z]?)")
_SASS_FUNC_RE = re.compile(r"^\s*Function\s*:\s*(\S+)")
# Matches actual SASS instruction lines (`/*00a0*/ [@!UP0|@PT|@UPT] OPCODE ...`), never comments or symbol names.
_SASS_INST_RE = re.compile(
    r"^\s*/\*[0-9a-fA-F]+\*/\s+(?:\{\s*)?(?:@!?U?P(?:\d+|T)\s+)?([A-Z][A-Z0-9_.]+)\b"
)


@dataclass
class PtxasKernelStats:
    name: str
    arch: str
    registers: int = 0
    smem_bytes: int = 0
    stack_frame_bytes: int = 0
    spill_stores: int = 0
    spill_loads: int = 0


@dataclass
class PtxasAuditResult:
    kernels: list[PtxasKernelStats] = field(default_factory=list)
    archs_seen: list[str] = field(default_factory=list)
    max_smem_bytes: int = 0
    total_spill_stores: int = 0
    total_spill_loads: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0

    def format_report(self) -> str:
        lines = [
            f"ptxas_kernels: {len(self.kernels)}",
            f"ptxas_archs_seen: {', '.join(self.archs_seen) if self.archs_seen else 'none'}",
            f"ptxas_total_spill_stores: {self.total_spill_stores}",
            f"ptxas_total_spill_loads: {self.total_spill_loads}",
            f"ptxas_max_smem_bytes: {self.max_smem_bytes}",
        ]
        if self.errors:
            lines.append("ptxas_errors:")
            for err in self.errors:
                lines.append(f"  - {err}")
        return "\n".join(lines) + "\n"


@dataclass
class SassAuditResult:
    binary_name: str
    archs_seen: list[str] = field(default_factory=list)
    functions_seen: int = 0
    stl_count: int = 0
    ldl_count: int = 0
    ftz_count: int = 0
    hmma_count: int = 0
    ldg_128_count: int = 0
    sts_128_count: int = 0
    spill_sites: list[str] = field(default_factory=list)
    ftz_sites: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0

    def format_report(self) -> str:
        lines = [
            f"binary: {self.binary_name}",
            f"archs_seen: {', '.join(self.archs_seen) if self.archs_seen else 'none'}",
            f"functions_seen: {self.functions_seen}",
            f"HMMA_count: {self.hmma_count}",
            f"LDG.E.128_count: {self.ldg_128_count}",
            f"STS.128_count: {self.sts_128_count}",
            f"STL_spill_stores: {self.stl_count}",
            f"LDL_spill_loads: {self.ldl_count}",
            f"FTZ_fp32_violations: {self.ftz_count}",
        ]
        if self.spill_sites:
            lines.append("spill_sites:")
            for site in self.spill_sites[:20]:
                lines.append(f"  - {site}")
        if self.ftz_sites:
            lines.append("ftz_sites:")
            for site in self.ftz_sites[:20]:
                lines.append(f"  - {site}")
        if self.errors:
            lines.append("sass_errors:")
            for err in self.errors:
                lines.append(f"  - {err}")
        return "\n".join(lines) + "\n"


def find_cuobjdump() -> str:
    found = shutil.which("cuobjdump")
    if found:
        return found
    candidates: list[str] = []
    cuda_home = os.environ.get("CUDA_HOME")
    if cuda_home:
        candidates.append(str(Path(cuda_home) / "bin" / "cuobjdump"))
    candidates.extend(
        [
            "/usr/local/cuda/bin/cuobjdump",
            "/usr/local/cuda-12.8/bin/cuobjdump",
            "/opt/cuda/bin/cuobjdump",
        ]
    )
    for candidate in candidates:
        if Path(candidate).is_file():
            return candidate
    raise FileNotFoundError("cuobjdump not found in PATH, CUDA_HOME, or standard CUDA bin directories")


def audit_ptxas_log_text(
    log_text: str,
    max_smem_bytes: int = DEFAULT_MAX_SMEM_BYTES,
    min_kernels: int = 1,
    require_archs: list[str] | None = None,
) -> PtxasAuditResult:
    result = PtxasAuditResult()
    current: PtxasKernelStats | None = None
    archs_ordered: list[str] = []
    archs_set: set[str] = set()

    for line in log_text.splitlines():
        m_entry = _PTXAS_ENTRY_RE.search(line)
        if m_entry:
            arch = m_entry.group(2)
            current = PtxasKernelStats(name=m_entry.group(1), arch=arch)
            result.kernels.append(current)
            if arch not in archs_set:
                archs_set.add(arch)
                archs_ordered.append(arch)
            continue

        m_spill = _PTXAS_SPILL_RE.search(line)
        if m_spill:
            stack_b = int(m_spill.group(1))
            stores = int(m_spill.group(2))
            loads = int(m_spill.group(3))
            result.total_spill_stores += stores
            result.total_spill_loads += loads
            if current is not None:
                current.stack_frame_bytes = max(current.stack_frame_bytes, stack_b)
                current.spill_stores += stores
                current.spill_loads += loads
            if stores > 0 or loads > 0:
                klabel = f"{current.name} ({current.arch})" if current else "<unknown>"
                result.errors.append(
                    f"Register spill in {klabel}: {stores} bytes spill stores, {loads} bytes spill loads"
                )
            continue

        m_used = _PTXAS_USED_RE.search(line)
        if m_used:
            regs = int(m_used.group(1))
            m_smem = _PTXAS_SMEM_ANY_RE.search(line)
            smem = int(m_smem.group(1)) if m_smem is not None else 0
            if current is not None:
                current.registers = max(current.registers, regs)
                current.smem_bytes = max(current.smem_bytes, smem)
            result.max_smem_bytes = max(result.max_smem_bytes, smem)
            if smem > max_smem_bytes:
                klabel = f"{current.name} ({current.arch})" if current else "<unknown>"
                result.errors.append(
                    f"Static SMEM exceeded in {klabel}: {smem} bytes > limit {max_smem_bytes} bytes"
                )
            continue

        m_smem_any = _PTXAS_SMEM_ANY_RE.search(line)
        if m_smem_any and "ptxas info" in line:
            smem = int(m_smem_any.group(1))
            if current is not None:
                current.smem_bytes = max(current.smem_bytes, smem)
            result.max_smem_bytes = max(result.max_smem_bytes, smem)
            if smem > max_smem_bytes:
                klabel = f"{current.name} ({current.arch})" if current else "<unknown>"
                result.errors.append(
                    f"Static SMEM exceeded in {klabel}: {smem} bytes > limit {max_smem_bytes} bytes"
                )

    result.archs_seen = archs_ordered
    if len(result.kernels) < min_kernels:
        result.errors.append(
            f"Expected at least {min_kernels} ptxas entry kernels, found {len(result.kernels)} "
            "(ensure -Xptxas -v output is captured)"
        )
    if require_archs:
        for req in require_archs:
            if req not in archs_set:
                result.errors.append(
                    f"Required ptxas architecture {req!r} not found in build log (seen: {archs_ordered})"
                )
    return result


def audit_ptxas_log(
    log_path: Path,
    max_smem_bytes: int = DEFAULT_MAX_SMEM_BYTES,
    min_kernels: int = 1,
    require_archs: list[str] | None = None,
) -> PtxasAuditResult:
    return audit_ptxas_log_text(
        log_path.read_text(encoding="utf-8", errors="replace"),
        max_smem_bytes=max_smem_bytes,
        min_kernels=min_kernels,
        require_archs=require_archs,
    )


def audit_sass_text(
    sass_text: str,
    require_archs: list[str] | None = None,
    binary_name: str = "<sass>",
) -> SassAuditResult:
    result = SassAuditResult(binary_name=binary_name)
    archs_ordered: list[str] = []
    archs_set: set[str] = set()
    cur_arch = "unknown"
    cur_func = "<unknown>"

    # Per-function FP32 .FTZ tracking. In strict IEEE-754 mode (--ftz=false), ptxas never emits
    # FFMA.FTZ or FMNMX.FTZ, and only emits internal FMUL.FTZ / FADD.FTZ inside IEEE sqrt.rn.f32
    # (paired with MUFU.RSQ) and div.rn.f32 (paired with MUFU.RCP) software expansions while leaving
    # user FMUL/FADD instructions non-FTZ. Under --use_fast_math or --ftz=true, 100% of user FMUL,
    # FADD, FFMA, and FMNMX instructions receive .FTZ.
    fmul_total = 0
    fadd_total = 0
    fmul_ftz_sites: list[str] = []
    fadd_ftz_sites: list[str] = []
    ffma_ftz_sites: list[str] = []
    fmnmx_ftz_sites: list[str] = []
    has_mufu_rcp = False
    has_mufu_rsq = False

    def _flush_func_ftz() -> None:
        nonlocal fmul_total, fadd_total, has_mufu_rcp, has_mufu_rsq
        if ffma_ftz_sites:
            result.ftz_count += len(ffma_ftz_sites)
            result.ftz_sites.extend(ffma_ftz_sites)
        if fmnmx_ftz_sites:
            result.ftz_count += len(fmnmx_ftz_sites)
            result.ftz_sites.extend(fmnmx_ftz_sites)
        if fmul_ftz_sites and ((not has_mufu_rsq) or (len(fmul_ftz_sites) == fmul_total)):
            result.ftz_count += len(fmul_ftz_sites)
            result.ftz_sites.extend(fmul_ftz_sites)
        if fadd_ftz_sites and ((not (has_mufu_rcp or has_mufu_rsq)) or (len(fadd_ftz_sites) == fadd_total)):
            result.ftz_count += len(fadd_ftz_sites)
            result.ftz_sites.extend(fadd_ftz_sites)
        fmul_total = 0
        fadd_total = 0
        fmul_ftz_sites.clear()
        fadd_ftz_sites.clear()
        ffma_ftz_sites.clear()
        fmnmx_ftz_sites.clear()
        has_mufu_rcp = False
        has_mufu_rsq = False

    for line in sass_text.splitlines():
        m_arch = _SASS_ARCH_RE.search(line)
        if m_arch:
            _flush_func_ftz()
            cur_arch = m_arch.group(1)
            if cur_arch not in archs_set:
                archs_set.add(cur_arch)
                archs_ordered.append(cur_arch)
            continue

        m_func = _SASS_FUNC_RE.match(line)
        if m_func:
            _flush_func_ftz()
            cur_func = m_func.group(1)
            result.functions_seen += 1
            continue

        m_inst = _SASS_INST_RE.match(line)
        if not m_inst:
            continue

        opcode = m_inst.group(1)
        parts = opcode.split(".")
        base_op = parts[0]
        has_ftz = "FTZ" in parts[1:]
        if base_op == "STL":
            result.stl_count += 1
            result.spill_sites.append(f"{cur_arch}:{cur_func}: {line.strip()}")
        elif base_op == "LDL":
            result.ldl_count += 1
            result.spill_sites.append(f"{cur_arch}:{cur_func}: {line.strip()}")
        elif base_op == "HMMA":
            result.hmma_count += 1
        elif opcode.startswith("LDG.E.128") or opcode == "LDG.128":
            result.ldg_128_count += 1
        elif opcode.startswith("STS.128"):
            result.sts_128_count += 1
        elif base_op == "FMUL":
            fmul_total += 1
            if has_ftz:
                fmul_ftz_sites.append(f"{cur_arch}:{cur_func}: {line.strip()}")
        elif base_op == "FADD":
            fadd_total += 1
            if has_ftz:
                fadd_ftz_sites.append(f"{cur_arch}:{cur_func}: {line.strip()}")
        elif base_op == "FFMA":
            if has_ftz:
                ffma_ftz_sites.append(f"{cur_arch}:{cur_func}: {line.strip()}")
        elif base_op == "FMNMX":
            if has_ftz:
                fmnmx_ftz_sites.append(f"{cur_arch}:{cur_func}: {line.strip()}")
        elif opcode == "MUFU.RCP":
            has_mufu_rcp = True
        elif opcode == "MUFU.RSQ":
            has_mufu_rsq = True

    _flush_func_ftz()

    result.archs_seen = archs_ordered
    if result.functions_seen == 0:
        result.errors.append(f"No SASS functions found in {binary_name}")
    if require_archs:
        for req in require_archs:
            if req not in archs_set:
                result.errors.append(
                    f"Required ELF architecture {req!r} not found in {binary_name} (seen: {archs_ordered})"
                )
    if result.stl_count > 0 or result.ldl_count > 0:
        result.errors.append(
            f"SASS register spill instructions detected in {binary_name}: "
            f"STL={result.stl_count}, LDL={result.ldl_count}"
        )
    if result.ftz_count > 0:
        result.errors.append(
            f"Disallowed FP32 .FTZ arithmetic instructions detected in {binary_name}: "
            f"FTZ_violations={result.ftz_count} (forbidden --use_fast_math / --ftz=true flushes BF16 subnormals)"
        )
    return result


def audit_binary(binary_path: Path, require_archs: list[str] | None = None) -> SassAuditResult:
    cuobjdump = find_cuobjdump()
    proc = subprocess.run(
        [cuobjdump, "-sass", str(binary_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(
            f"{cuobjdump} -sass {binary_path} failed (exit {proc.returncode}): {detail}"
        )
    return audit_sass_text(proc.stdout, require_archs=require_archs, binary_name=binary_path.name)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit CUDA ptxas -v logs and cuobjdump -sass binaries for 0/0 register spills and SMEM limits."
    )
    parser.add_argument("--ptxas-log", type=Path, default=None, help="Path to captured nvcc/ptxas -v build log.")
    parser.add_argument("--binary", type=Path, default=None, help="Path to compiled .o or .so CUDA binary.")
    parser.add_argument(
        "--require-arch",
        action="append",
        default=[],
        help="Required sm_XX ELF architecture to verify in --binary (repeatable).",
    )
    parser.add_argument(
        "--max-smem",
        type=int,
        default=DEFAULT_MAX_SMEM_BYTES,
        help=f"Maximum allowed static shared memory per kernel in bytes (default: {DEFAULT_MAX_SMEM_BYTES}).",
    )
    parser.add_argument(
        "--min-kernels",
        type=int,
        default=1,
        help="Minimum number of ptxas entry kernels expected in --ptxas-log (default: 1).",
    )
    args = parser.parse_args(argv)

    if args.ptxas_log is None and args.binary is None:
        parser.error("At least one of --ptxas-log or --binary must be provided.")

    failed = False
    if args.ptxas_log is not None:
        ptxas_res = audit_ptxas_log(
            args.ptxas_log,
            max_smem_bytes=args.max_smem,
            min_kernels=args.min_kernels,
            require_archs=args.require_arch,
        )
        print(ptxas_res.format_report(), end="")
        if not ptxas_res.ok:
            failed = True

    if args.binary is not None:
        sass_res = audit_binary(args.binary, require_archs=args.require_arch)
        print(sass_res.format_report(), end="")
        if not sass_res.ok:
            failed = True

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
