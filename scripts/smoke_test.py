"""End-to-end verification & RTX 5070 smoke test for VCA-Inspect.

Verifies:
  1. RDD2022 & CODEBRIM manifests + local image integrity.
  2. Tropical degradation generator + VCA-Inspect 5-view preview grid saved to results/figures/.
  3. Synthetic Monte Carlo verification of Split Conformal Selective Risk Control guarantees.
  4. Live RTX 5070 inference smoke test (optional --run-vlm) on Qwen3-VL-4B-Instruct (NF4).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from vca_inspect.conformal import calibrate_selective_threshold, compute_aurc_metrics, evaluate_threshold
from vca_inspect.datasets import load_manifest
from vca_inspect.degradations import VCA_VIEWS, apply_field_degradation, apply_vca_view
from vca_inspect.env_guard import enforce_project_caches, project_root
from vca_inspect.uncertainty import VCAInspectScorer, compute_multiview_uncertainty

enforce_project_caches()


def check_manifests() -> tuple[list, list]:
    root = project_root()
    rdd = load_manifest(root / "data" / "manifests" / "rdd2022_manifest.csv")
    cb = load_manifest(root / "data" / "manifests" / "codebrim_manifest.csv")
    assert len(rdd) > 500, f"Expected >500 RDD2022 samples, got {len(rdd)}"
    assert len(cb) > 1000, f"Expected >1000 CODEBRIM samples, got {len(cb)}"
    for s in rdd[:20] + cb[:20]:
        p = root / s.image_path
        assert p.exists(), f"Missing image: {p}"
        with Image.open(p) as im:
            im.verify()
    print(f"[PASS] Manifests verified: RDD2022={len(rdd)}, CODEBRIM={len(cb)}")
    return rdd, cb


def render_degradation_preview(rdd_sample, cb_sample) -> Path:
    root = project_root()
    out_path = root / "results" / "figures" / "degradation_and_views_preview.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    degs = [("clean", 0), ("low_light", 2), ("motion_blur", 2), ("rain_haze", 2), ("occlusion", 2)]
    fig, axes = plt.subplots(3, 5, figsize=(15, 8.5))

    with Image.open(root / rdd_sample.image_path) as im_rdd:
        rdd_rgb = im_rdd.convert("RGB")
    with Image.open(root / cb_sample.image_path) as im_cb:
        cb_rgb = im_cb.convert("RGB")

    for j, (dname, sev) in enumerate(degs):
        axes[0, j].imshow(apply_field_degradation(rdd_rgb, rdd_sample.sample_id, dname, sev))
        axes[0, j].set_title(f"RDD2022: {dname} (s={sev})", fontsize=9)
        axes[0, j].axis("off")

        axes[1, j].imshow(apply_field_degradation(cb_rgb, cb_sample.sample_id, dname, sev))
        axes[1, j].set_title(f"CODEBRIM: {dname} (s={sev})", fontsize=9)
        axes[1, j].axis("off")

    for j, vw in enumerate(VCA_VIEWS):
        axes[2, j].imshow(apply_vca_view(rdd_rgb, vw))
        axes[2, j].set_title(f"VCA View: {vw}", fontsize=9)
        axes[2, j].axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[PASS] Saved degradation & VCA-view preview -> {out_path}")
    return out_path


def verify_conformal_guarantee() -> None:
    """Monte Carlo verification that Clopper-Pearson split conformal risk control bounds risk <= alpha."""
    rng = np.random.default_rng(2026)
    alpha = 0.10
    delta = 0.10
    violations = 0
    trials = 200
    for _ in range(trials):
        # Latent difficulty score -> higher score = higher error probability
        s_all = rng.uniform(0, 1, size=800)
        p_err = 1.0 / (1.0 + np.exp(-8.0 * (s_all - 0.55)))
        e_all = (rng.uniform(0, 1, size=800) < p_err).astype(int)
        cal = calibrate_selective_threshold(s_all[:300], e_all[:300], alpha=alpha, delta=delta)
        res = evaluate_threshold(s_all[300:], e_all[300:], cal["tau"])
        if res["accepted_count"] > 0 and res["selective_risk"] > alpha:
            violations += 1
    viol_rate = violations / trials
    print(f"[PASS] Conformal RCPS Monte Carlo (alpha={alpha}, delta={delta}): empirical violation={viol_rate:.3f} (target <= {delta:.2f})")
    assert viol_rate <= delta + 0.05, f"Unexpectedly high violation rate: {viol_rate}"


def run_vlm_smoke(rdd_samples, cb_samples, model_id: str, quantization: str) -> None:
    from vca_inspect.runners import TransformersVLMRunner
    from vca_inspect.schemas import DATASET_TAXONOMIES

    root = project_root()
    print(f"[SMOKE] Loading {model_id} ({quantization}) on RTX 5070...")
    runner = TransformersVLMRunner(model_id=model_id, quantization=quantization)

    for ds_name, s_list in [("rdd2022", rdd_samples[:3]), ("codebrim", cb_samples[:3])]:
        letters = list(DATASET_TAXONOMIES[ds_name].keys())
        for s in s_list:
            with Image.open(root / s.image_path) as im:
                rgb = im.convert("RGB")
            views = []
            for vw in VCA_VIEWS:
                rec = runner.infer(s, apply_vca_view(rgb, vw), "clean", 0, vw, "direct")
                views.append(rec)
            verb_rec = runner.infer(s, rgb, "clean", 0, "orig", "verbalized_coupled")
            mv = compute_multiview_uncertainty(views, letters)
            print(
                f"  [{ds_name}] {s.sample_id} | gt={s.label_letter}({s.label_code}) "
                f"| direct={views[0].pred_letter} (p1={views[0].top1_prob:.3f}, margin={views[0].margin:.3f}, u_vis={mv['u_vis']:.3f}) "
                f"| verb={verb_rec.pred_letter} (conf={verb_rec.verbalized_conf}) "
                f"| {views[0].latency_ms:.0f} ms | VRAM={views[0].peak_vram_mb:.0f} MiB"
            )
    print("[PASS] Live RTX 5070 VLM smoke test succeeded!")


def run_gguf_smoke(rdd_samples, cb_samples) -> None:
    import subprocess
    import time
    import requests
    from vca_inspect.runners import LlamaCppVLMRunner
    from vca_inspect.schemas import DATASET_TAXONOMIES

    root = project_root()
    exe = root / ".tools" / "llama.cpp" / "llama-server.exe"
    model = root / ".cache" / "gguf" / "Qwen3VL-4B-Instruct-Q4_K_M.gguf"
    mmproj = root / ".cache" / "gguf" / "mmproj-Qwen3VL-4B-Instruct-F16.gguf"
    assert exe.exists() and model.exists() and mmproj.exists(), "Missing llama-server or Qwen3-VL-4B GGUF files"

    print("[SMOKE-GGUF] Starting llama-server (Qwen3-VL-4B Q4_K_M) on RTX 5070...")
    proc = subprocess.Popen(
        [
            str(exe), "--model", str(model), "--mmproj", str(mmproj),
            "--host", "127.0.0.1", "--port", "8092", "--ctx-size", "4096",
            "--n-gpu-layers", "99", "--flash-attn", "on", "--parallel", "1",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(90):
            try:
                if requests.get("http://127.0.0.1:8092/health", timeout=2).status_code == 200:
                    break
            except Exception:
                pass
            time.sleep(0.5)

        runner = LlamaCppVLMRunner(
            model_id="Qwen/Qwen3-VL-4B-Instruct-GGUF",
            quantization="gguf_q4_k_m",
            base_url="http://127.0.0.1:8092",
        )
        # Warm-up 1 call
        with Image.open(root / rdd_samples[0].image_path) as im0:
            _ = runner.infer(rdd_samples[0], im0.convert("RGB"), "clean", 0, "orig", "direct")

        for ds_name, s_list in [("rdd2022", rdd_samples[:3]), ("codebrim", cb_samples[:3])]:
            letters = list(DATASET_TAXONOMIES[ds_name].keys())
            for s in s_list:
                with Image.open(root / s.image_path) as im:
                    rgb = im.convert("RGB")
                views = [
                    runner.infer(s, apply_vca_view(rgb, vw), "clean", 0, vw, "direct")
                    for vw in VCA_VIEWS
                ]
                verb_rec = runner.infer(s, rgb, "clean", 0, "orig", "verbalized_coupled")
                mv = compute_multiview_uncertainty(views, letters)
                print(
                    f"  [GGUF/{ds_name}] {s.sample_id} | gt={s.label_letter}({s.label_code}) "
                    f"| direct={views[0].pred_letter} (p1={views[0].top1_prob:.3f}, margin={views[0].margin:.3f}, u_vis={mv['u_vis']:.3f}) "
                    f"| verb={verb_rec.pred_letter} (conf={verb_rec.verbalized_conf}) "
                    f"| {views[0].latency_ms:.0f} ms"
                )
        print("[PASS] Live RTX 5070 llama.cpp GGUF smoke test succeeded!")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-vlm", action="store_true", help="Also run PyTorch Transformers smoke test on GPU")
    parser.add_argument("--run-gguf", action="store_true", help="Also run llama.cpp GGUF smoke test on GPU")
    parser.add_argument("--model-id", default="Qwen/Qwen3-VL-4B-Instruct")
    parser.add_argument("--quantization", default="nf4")
    args = parser.parse_args()

    rdd, cb = check_manifests()
    # Pick damaged examples for visual preview
    rdd_ex = next(s for s in rdd if s.label_code == "D40")
    cb_ex = next(s for s in cb if s.label_code == "Spallation")
    render_degradation_preview(rdd_ex, cb_ex)
    verify_conformal_guarantee()

    if args.run_gguf:
        run_gguf_smoke(rdd, cb)

    if args.run_vlm:
        run_vlm_smoke(rdd, cb, args.model_id, args.quantization)


if __name__ == "__main__":
    main()
