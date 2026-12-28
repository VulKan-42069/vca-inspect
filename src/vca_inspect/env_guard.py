"""Strict Zero-C-Drive cache & temp directory guardrail.

Automatically pins Hugging Face, PyTorch, Triton, CUDA, Matplotlib, pip, uv,
and OS temporary directories to `<project_root>/.cache/` before heavy ML
libraries are imported.
"""

from __future__ import annotations

import os
from pathlib import Path


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def enforce_project_caches() -> Path:
    root = project_root()
    cache_root = root / ".cache"

    mapping = {
        "UV_CACHE_DIR": cache_root / "uv",
        "UV_PYTHON_INSTALL_DIR": cache_root / "uv-python",
        "UV_TOOL_DIR": cache_root / "uv-tools",
        "PIP_CACHE_DIR": cache_root / "pip",
        "HF_HOME": cache_root / "hf",
        "HF_HUB_CACHE": cache_root / "hf" / "hub",
        "HF_DATASETS_CACHE": cache_root / "hf" / "datasets",
        "XDG_CACHE_HOME": cache_root / "xdg",
        "TORCH_HOME": cache_root / "torch",
        "TRITON_CACHE_DIR": cache_root / "triton",
        "CUDA_CACHE_PATH": cache_root / "cuda",
        "MPLCONFIGDIR": cache_root / "matplotlib",
        "TEMP": cache_root / "tmp",
        "TMP": cache_root / "tmp",
    }

    for env_key, path in mapping.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[env_key] = str(path)

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    return cache_root
