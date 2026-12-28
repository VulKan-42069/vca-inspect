"""Resumable CLI experiment runner for VCA-Inspect (Transformers & llama.cpp).

Writes one JSON object per line to `results/raw/<run_name>.jsonl`, automatically
skipping `(sample_id, degradation, severity, view_id, prompt_mode)` keys already
completed so long sweeps can be paused/resumed cleanly.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
import random

from PIL import Image
from tqdm import tqdm

from vca_inspect.datasets import load_manifest
from vca_inspect.degradations import VCA_VIEWS, apply_field_degradation, apply_vca_view
from vca_inspect.env_guard import enforce_project_caches, project_root
from vca_inspect.runners import LlamaCppVLMRunner, TransformersVLMRunner

enforce_project_caches()


def load_completed_keys(jsonl_path: Path) -> set[tuple[str, str, int, str, str]]:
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
                done.add(
                    (
                        str(d["sample_id"]),
                        str(d["degradation"]),
                        int(d["severity"]),
                        str(d["view_id"]),
                        str(d["prompt_mode"]),
                    )
                )
            except Exception:
                continue
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VCA-Inspect VLM inference sweeps")
    parser.add_argument("--dataset", choices=["rdd2022", "codebrim"], required=True)
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["cal", "test_id"],
        help="Manifest splits to evaluate (e.g. cal test_id test_ood)",
    )
    parser.add_argument("--backend", choices=["transformers", "llamacpp"], default="transformers")
    parser.add_argument("--model-id", required=True, help="HF model ID or GGUF model label")
    parser.add_argument("--quantization", default="nf4", help="bf16 | nf4 | gguf_q4_k_m | gguf_q8_0")
    parser.add_argument("--base-url", default="http://127.0.0.1:8090", help="llama-server URL")
    parser.add_argument(
        "--prompt-modes",
        nargs="+",
        default=["direct"],
        choices=["direct", "verbalized_coupled", "verbalized_decoupled_conf"],
    )
    parser.add_argument(
        "--degradations",
        nargs="+",
        default=["clean:0"],
        help="List of `<name>:<severity>` pairs, e.g. clean:0 low_light:2 motion_blur:2 rain_haze:2 occlusion:2",
    )
    parser.add_argument(
        "--views",
        nargs="+",
        default=["orig"],
        help="Views to run (`orig`, `all`, or subset of VCA_VIEWS)",
    )
    parser.add_argument("--max-samples", type=int, default=0, help="Cap samples per split (0 = all)")
    parser.add_argument(
        "--stratified-caps",
        nargs="+",
        default=[],
        help="Optional deterministic class-stratified caps per split, e.g. cal=200 test_id=300",
    )
    parser.add_argument("--max-image-side", type=int, default=768)
    parser.add_argument("--output", required=True, help="Output JSONL path (relative or absolute)")
    args = parser.parse_args()

    root = project_root()
    manifest_path = root / "data" / "manifests" / f"{args.dataset}_manifest.csv"
    all_samples = load_manifest(manifest_path)

    caps_map: dict[str, int] = {}
    for spec in args.stratified_caps:
        sp_k, n_str = spec.split("=")
        caps_map[sp_k] = int(n_str)

    def _stratified_select(sp_samples: list, cap: int, seed: int = 42) -> list:
        if cap <= 0 or cap >= len(sp_samples):
            return sp_samples
        by_cls: dict[str, list] = defaultdict(list)
        for item in sp_samples:
            by_cls[item.label_letter].append(item)
        rng = random.Random(seed)
        selected: list = []
        classes = sorted(by_cls.keys())
        for c in classes:
            rng.shuffle(by_cls[c])
        # Proportional allocation with remainder fill
        total = len(sp_samples)
        alloc = {c: max(1, int(round(cap * len(by_cls[c]) / total))) for c in classes}
        while sum(alloc.values()) > cap:
            c_max = max(classes, key=lambda c: alloc[c])
            alloc[c_max] -= 1
        while sum(alloc.values()) < cap:
            c_min = min((c for c in classes if alloc[c] < len(by_cls[c])), key=lambda c: alloc[c] / len(by_cls[c]))
            alloc[c_min] += 1
        for c in classes:
            selected.extend(by_cls[c][: alloc[c]])
        # Preserve original manifest ordering for readability
        sel_ids = {s.sample_id for s in selected}
        return [s for s in sp_samples if s.sample_id in sel_ids]

    samples = []
    for sp in args.splits:
        sp_samples = [s for s in all_samples if s.split == sp]
        if sp in caps_map:
            sp_samples = _stratified_select(sp_samples, caps_map[sp], seed=42)
        elif args.max_samples > 0:
            sp_samples = sp_samples[: args.max_samples]
        samples.extend(sp_samples)

    views = list(VCA_VIEWS) if "all" in args.views else list(args.views)
    deg_pairs: list[tuple[str, int]] = []
    for spec in args.degradations:
        dname, sev_str = spec.split(":")
        deg_pairs.append((dname, int(sev_str)))

    out_path = Path(args.output)
    if not out_path.is_absolute():
        out_path = root / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    completed = load_completed_keys(out_path)

    # Build job list first to show exact remaining count
    jobs = []
    for s in samples:
        for dname, sev in deg_pairs:
            for pmode in args.prompt_modes:
                # Verbalized modes only need 'orig' view; multi-view applies to 'direct'
                mode_views = views if pmode == "direct" else ["orig"]
                for vw in mode_views:
                    key = (s.sample_id, dname, sev, vw, pmode)
                    if key not in completed:
                        jobs.append((s, dname, sev, vw, pmode))

    print(
        f"[run_benchmark] dataset={args.dataset} splits={args.splits} samples={len(samples)} "
        f"| completed={len(completed)} | remaining_jobs={len(jobs)}"
    )
    if not jobs:
        print("[run_benchmark] All jobs already completed!")
        return

    if args.backend == "transformers":
        runner = TransformersVLMRunner(
            model_id=args.model_id,
            quantization=args.quantization,
            max_image_side=args.max_image_side,
        )
    else:
        runner = LlamaCppVLMRunner(
            model_id=args.model_id,
            quantization=args.quantization,
            base_url=args.base_url,
            max_image_side=args.max_image_side,
        )

    # Group jobs by (sample_id, degradation, severity) to avoid reopening/re-degrading the same image repeatedly
    cached_key = None
    cached_deg_img = None

    with out_path.open("a", encoding="utf-8") as fout:
        for s, dname, sev, vw, pmode in tqdm(jobs, desc=f"{args.model_id} ({args.quantization})", unit="eval"):
            img_key = (s.sample_id, dname, sev)
            if img_key != cached_key:
                with Image.open(root / s.image_path) as base_im:
                    base_rgb = base_im.convert("RGB")
                cached_deg_img = apply_field_degradation(base_rgb, s.sample_id, dname, sev)
                cached_key = img_key

            view_img = apply_vca_view(cached_deg_img, vw)
            rec = runner.infer(
                sample=s,
                img=view_img,
                degradation=dname,
                severity=sev,
                view_id=vw,
                prompt_mode=pmode,
            )
            fout.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
            fout.flush()

    print(f"[run_benchmark] Finished! Results saved to {out_path}")


if __name__ == "__main__":
    main()
