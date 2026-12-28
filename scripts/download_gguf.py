"""Fast, stall-resilient GGUF + mmproj downloader strictly onto G:\\...\\.cache\\gguf."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from vca_inspect.env_guard import enforce_project_caches, project_root

enforce_project_caches()

PRESETS: dict[str, tuple[str, str, str]] = {
    "qwen3vl-4b-q4": (
        "Qwen/Qwen3-VL-4B-Instruct-GGUF",
        "Qwen3VL-4B-Instruct-Q4_K_M.gguf",
        "mmproj-Qwen3VL-4B-Instruct-F16.gguf",
    ),
    "qwen3vl-4b-q8": (
        "Qwen/Qwen3-VL-4B-Instruct-GGUF",
        "Qwen3VL-4B-Instruct-Q8_0.gguf",
        "mmproj-Qwen3VL-4B-Instruct-F16.gguf",
    ),
    "qwen3vl-8b-q4": (
        "Qwen/Qwen3-VL-8B-Instruct-GGUF",
        "Qwen3VL-8B-Instruct-Q4_K_M.gguf",
        "mmproj-Qwen3VL-8B-Instruct-F16.gguf",
    ),
    "internvl35-4b-q4": (
        "bartowski/OpenGVLab_InternVL3_5-4B-GGUF",
        "OpenGVLab_InternVL3_5-4B-Q4_K_M.gguf",
        "mmproj-OpenGVLab_InternVL3_5-4B-f16.gguf",
    ),
    "gemma4-e4b-q4": (
        "unsloth/gemma-4-E4B-it-GGUF",
        "gemma-4-E4B-it-Q4_K_M.gguf",
        "mmproj-F16.gguf",
    ),
}


def _curl_download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, 6):
        cmd = [
            "curl.exe",
            "--http1.1",
            "-L",
            "-C",
            "-",
            "--fail",
            "--connect-timeout",
            "15",
            "--speed-limit",
            "30000",
            "--speed-time",
            "15",
            "-o",
            str(dest),
            url,
        ]
        res = subprocess.run(cmd)
        if res.returncode == 0 and dest.exists() and dest.stat().st_size > 1_000_000:
            return
        print(f"  [retry {attempt}/5] curl stalled on {dest.name}, resuming...")
    raise RuntimeError(f"Failed to download {url}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=sorted(PRESETS.keys()), required=True)
    args = parser.parse_args()

    repo_id, model_file, mmproj_file = PRESETS[args.preset]
    out_dir = project_root() / ".cache" / "gguf"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Disambiguate generic mmproj-F16.gguf filenames by prefixing preset when needed
    local_mmproj = f"{args.preset}-{mmproj_file}" if mmproj_file == "mmproj-F16.gguf" else mmproj_file

    for remote_name, local_name in [(model_file, model_file), (mmproj_file, local_mmproj)]:
        dest = out_dir / local_name
        url = f"https://huggingface.co/{repo_id}/resolve/main/{remote_name}"
        print(f"[download_gguf] {remote_name} -> {dest}")
        _curl_download(url, dest)
        print(f"  OK ({dest.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
