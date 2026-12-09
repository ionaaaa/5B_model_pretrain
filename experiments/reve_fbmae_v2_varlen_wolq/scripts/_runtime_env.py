"""Runtime/cache guard for the user-owned variable-length REVE experiment.

All writable runtime state defaults to this experiment directory. Paths can be
relocated on TiONE with ``REVE_VARLEN_EXP_ROOT`` and
``REVE_VARLEN_ALLOWED_CFS_ROOT``; no chenx path is ever used as a write root.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_ROOT = Path(os.environ.get("REVE_VARLEN_EXP_ROOT", SCRIPT_DIR.parent)).resolve()
ALLOWED_CFS_ROOT = Path(os.environ.get("REVE_VARLEN_ALLOWED_CFS_ROOT", EXP_ROOT)).resolve()
RUNTIME_ROOT = Path(os.environ.get("REVE_VARLEN_RUNTIME_ROOT", EXP_ROOT / ".runtime")).resolve()


def _is_under_allowed_root(raw_val: str | None) -> bool:
    if not raw_val:
        return False
    try:
        path = Path(raw_val).resolve()
        return path == ALLOWED_CFS_ROOT or ALLOWED_CFS_ROOT in path.parents
    except Exception:
        return False


def enforce_cfs_path(path: Path | str, label: str = "path", must_under_exp: bool = False) -> Path:
    """Resolve a path and require it to stay under the configured writable root."""
    raw = Path(str(path))
    if ".." in raw.parts:
        raise ValueError(f"Refusing path traversal in {label}: {path}")
    resolved = raw.resolve()
    root = EXP_ROOT if must_under_exp else ALLOWED_CFS_ROOT
    if resolved != root and root not in resolved.parents:
        raise ValueError(f"{label} must remain inside {root}, got {resolved}")
    return resolved


def configure_runtime_env(runtime_root: Path = RUNTIME_ROOT) -> Path:
    runtime = enforce_cfs_path(runtime_root, label="runtime_root")
    tmp_dir = runtime / "tmp"
    cache_dir = runtime / "cache"
    hf_home = cache_dir / "huggingface"
    hf_modules = hf_home / "modules"
    for directory in (tmp_dir, cache_dir, hf_home, hf_modules):
        directory.mkdir(parents=True, exist_ok=True)

    updates = {
        "TMPDIR": tmp_dir,
        "TMP": tmp_dir,
        "TEMP": tmp_dir,
        "XDG_CACHE_HOME": cache_dir,
        "HF_HOME": hf_home,
        "HF_MODULES_CACHE": hf_modules,
        "TORCH_HOME": cache_dir / "torch",
        "TORCHINDUCTOR_CACHE_DIR": cache_dir / "torchinductor",
        "TRITON_CACHE_DIR": cache_dir / "triton",
        "CUDA_CACHE_PATH": cache_dir / "cuda",
        "NUMBA_CACHE_DIR": cache_dir / "numba",
        "PIP_CACHE_DIR": cache_dir / "pip",
        "MPLCONFIGDIR": cache_dir / "matplotlib",
    }
    for key, value in updates.items():
        if not _is_under_allowed_root(os.environ.get(key)):
            os.environ[key] = str(value)
    tempfile.tempdir = os.environ["TMPDIR"]

    for key, value in {
        "MNE_DONTWRITE_HOME": "true",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "WANDB_MODE": "disabled",
        "WANDB_DISABLED": "true",
    }.items():
        os.environ.setdefault(key, value)

    for key in list(os.environ):
        if "proxy" in key.lower() or key.startswith("TOS_"):
            os.environ.pop(key, None)
    os.environ["no_proxy"] = "sts.info,metadata.tencentyun.com,169.254.0.0/16"
    os.environ["NO_PROXY"] = os.environ["no_proxy"]
    return runtime


configure_runtime_env()
