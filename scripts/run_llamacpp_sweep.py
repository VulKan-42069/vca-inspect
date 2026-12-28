"""Self-contained llama.cpp GGUF sweep runner (auto-starts & stops llama-server.exe).

Records live GPU VRAM usage via nvidia-smi and invokes `LlamaCppVLMRunner` cleanly
across splits, degradations, prompt modes, and VCA-Inspect multi-view perturbations.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import requests
from PIL import Image
from tqdm import tqdm

from vca_inspect.datasets import load_manifest
from vca_inspect.degradations import VCA_VIEWS, apply_field_degradation, apply_vca_view
from vca_inspect.env_guard import enforce_project_caches, project_root
from vca_inspect.runners import LlamaCppVLMRunner

enforce_project_caches()


def _query_gpu_mem_mb() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        return float(out.splitlines()[0].strip())
    except Exception:
        return 0.0


def _load_completed(jsonl_path: Path) -> set[tuple[str, str, int, str, str]]:
    done: set[tuple[str, str, int, str, str]] = set()
    if not jsonl_path.exists():
        return done
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
                done.add((str(d["sample_id"]), str(d["degradation"]), int(d["severity"]), str(d["view_id"]), str(d["prompt_mode"])))
            except Exception:
                continue
    return done


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["rdd2022", "codebrim"], required=True)
    parser.add_argument("--splits", nargs="+", default=["cal", "test_id"])
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--mmproj-path", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--quantization", default="gguf_q4_k_m")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--ctx-size", type=int, default=4096)
    parser.add_argument("--prompt-modes", nargs="+", default=["direct"])
    parser.add_argument("--degradations", nargs="+", default=["clean:0"])
    parser.add_argument("--views", nargs="+", default=["orig"])
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    root = project_root()
    exe = root / ".tools" / "llama.cpp" / "llama-server.exe"
    if not exe.exists():
        raise FileNotFoundError(f"Missing {exe}. Run scripts/setup_llamacpp.ps1 first.")

    model_p = Path(args.model_path)
    if not model_p.is_absolute():
        model_p = root / model_p
    mmproj_p = Path(args.mmproj_path)
    if not mmproj_p.is_absolute():
        mmproj_p = root / mmproj_p

    out_path = Path(args.output)
    if not out_path.is_absolute():
        out_path = root / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    all_samples = load_manifest(root / "data" / "manifests" / f"{args.dataset}_manifest.csv")
    samples = []
    for sp in args.splits:
        sp_s = [s for s in all_samples if s.split == sp]
        if args.max_samples > 0:
            sp_s = sp_s[: args.max_samples]
        samples.extend(sp_s)

    views = list(VCA_VIEWS) if "all" in args.views else list(args.views)
    deg_pairs = [(d.split(":")[0], int(d.split(":")[1])) for d in args.degradations]
    completed = _load_completed(out_path)

    jobs = []
    for s in samples:
        for dname, sev in deg_pairs:
            for pmode in args.prompt_modes:
                m_views = views if pmode == "direct" else ["orig"]
                for vw in m_views:
                    if (s.sample_id, dname, sev, vw, pmode) not in completed:
                        jobs.append((s, dname, sev, vw, pmode))

    if not jobs:
        print(f"[llamacpp_sweep] All jobs already complete in {out_path}")
        return

    vram_before = _query_gpu_mem_mb()
    proc = subprocess.Popen(
        [
            str(exe),
            "--model",
            str(model_p),
            "--mmproj",
            str(mmproj_p),
            "--host",
            "127.0.0.1",
            "--port",
            str(args.port),
            "--ctx-size",
            str(args.ctx_size),
            "--n-gpu-layers",
            "99",
            "--flash-attn",
            "on",
            "--parallel",
            "1",
            "--reasoning",
            "off",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        base_url = f"http://127.0.0.1:{args.port}"
        ready = False
        for _ in range(90):
            try:
                if requests.get(f"{base_url}/health", timeout=2).status_code == 200:
                    ready = True
                    break
            except Exception:
                pass
            if proc.poll() is not None:
                raise RuntimeError("llama-server exited unexpectedly during startup.")
            time.sleep(0.5)
        if not ready:
            raise TimeoutError("llama-server failed to become ready within 45s.")

        server_vram_delta = max(0.0, _query_gpu_mem_mb() - vram_before)
        runner = LlamaCppVLMRunner(
            model_id=args.model_id,
            quantization=args.quantization,
            base_url=base_url,
        )

        # Warm-up 1 dummy vision call so cold CUDA kernel compilation never skews latency_ms
        if jobs:
            s0 = jobs[0][0]
            with Image.open(root / s0.image_path) as im0:
                _ = runner.infer(s0, im0.convert("RGB"), "clean", 0, "orig", "direct")

        cached_key = None
        cached_deg_img = None
        with out_path.open("a", encoding="utf-8") as fout:
            for s, dname, sev, vw, pmode in tqdm(jobs, desc=f"{args.model_id} ({args.quantization})", unit="eval"):
                img_key = (s.sample_id, dname, sev)
                if img_key != cached_key:
                    with Image.open(root / s.image_path) as im:
                        base_rgb = im.convert("RGB")
                    cached_deg_img = apply_field_degradation(base_rgb, s.sample_id, dname, sev)
                    cached_key = img_key
                rec = runner.infer(s, apply_vca_view(cached_deg_img, vw), dname, sev, vw, pmode)
                rec.peak_vram_mb = server_vram_delta
                fout.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
                fout.flush()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except Exception:
            proc.kill()

    print(f"[llamacpp_sweep] Finished! Output -> {out_path}")


if __name__ == "__main__":
    main()
