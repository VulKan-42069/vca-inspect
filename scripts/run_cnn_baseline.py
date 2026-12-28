"""Train and evaluate the lightweight ConvNeXt-Tiny + Temperature Scaling baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from vca_inspect.baseline_cnn import train_and_evaluate_convnext
from vca_inspect.env_guard import enforce_project_caches, project_root

enforce_project_caches()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["rdd2022", "codebrim"], required=True)
    parser.add_argument(
        "--degradations",
        nargs="+",
        default=["clean:0", "low_light:2", "motion_blur:2", "rain_haze:2", "occlusion:2"],
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    deg_pairs = [(d.split(":")[0], int(d.split(":")[1])) for d in args.degradations]
    out_path = project_root() / "results" / "raw" / f"convnext_tiny_{args.dataset}.jsonl"
    stats = train_and_evaluate_convnext(
        dataset=args.dataset,
        out_jsonl=out_path,
        degradations=deg_pairs,
        epochs=args.epochs,
        seed=args.seed,
    )
    print(f"[convnext_tiny:{args.dataset}] Done -> {out_path}")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
