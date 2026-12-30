"""Zero-intrusion startup hook (VOLTA_BF16=1) and CLI runner (`volta-bf16-run`)."""

from __future__ import annotations

import os
import pathlib
import runpy
import site
import sys

from .config import _env_bool, reload_config

_PTH_NAME = "volta_bf16_autoload.pth"
_PTH_CONTENT = (
    "import os; "
    "os.environ.get('VOLTA_BF16', '').strip().lower() not in ('', '0', 'false', 'no', 'off') "
    "and __import__('volta_bf16.sitecustomize_hook', fromlist=['maybe_enable']).maybe_enable()\n"
)


def maybe_enable(*, force: bool | None = None) -> bool:
    """Enable volta_bf16 globally if VOLTA_BF16=1 and on a supported GPU (or VOLTA_BF16_FORCE=1)."""
    from . import enable, is_enabled, is_supported_gpu

    cfg = reload_config()
    if not cfg.auto_enable:
        return False
    if is_enabled():
        return True
    forced = _env_bool("VOLTA_BF16_FORCE", False) if force is None else force
    if forced or is_supported_gpu():
        enable(force=forced)
        return True
    return False


def install_pth(site_dir: str | pathlib.Path | None = None) -> pathlib.Path:
    """Install a .pth startup hook into site-packages so `VOLTA_BF16=1 python script.py` auto-enables."""
    if site_dir is None:
        dirs = site.getsitepackages()
        target_dir = pathlib.Path(dirs[0])
    else:
        target_dir = pathlib.Path(site_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    pth = target_dir / _PTH_NAME
    pth.write_text(_PTH_CONTENT, encoding="utf-8")
    return pth


def uninstall_pth(site_dir: str | pathlib.Path | None = None) -> bool:
    if site_dir is None:
        dirs = site.getsitepackages()
        target_dir = pathlib.Path(dirs[0])
    else:
        target_dir = pathlib.Path(site_dir)
    pth = target_dir / _PTH_NAME
    if pth.exists():
        pth.unlink()
        return True
    return False


def cli_run() -> None:
    """Entry point for `volta-bf16-run <script.py> [args...]` or `volta-bf16-run -m <module> [args...]`."""
    from . import enable

    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help"):
        print("Usage: volta-bf16-run [-m module | script.py] [args...]")
        sys.exit(0)

    os.environ.setdefault("VOLTA_BF16", "1")
    enable()

    if args[0] == "-m":
        if len(args) < 2:
            print("volta-bf16-run: -m requires a module name", file=sys.stderr)
            sys.exit(2)
        mod = args[1]
        sys.argv = [mod] + args[2:]
        runpy.run_module(mod, run_name="__main__", alter_sys=True)
    else:
        script = args[0]
        sys.argv = args
        runpy.run_path(script, run_name="__main__")
