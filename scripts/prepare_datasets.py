"""Download & verify deterministic RDD2022 + CODEBRIM benchmarks onto G: drive."""

from __future__ import annotations

import argparse
from collections import Counter

from vca_inspect.datasets import build_codebrim_benchmark, build_rdd2022_benchmark, load_manifest
from vca_inspect.env_guard import enforce_project_caches

enforce_project_caches()


def summarize(name: str, manifest_path) -> None:
    samples = load_manifest(manifest_path)
    print(f"\n=== {name} SUMMARY ({len(samples)} images) ===")
    by_split = Counter(s.split for s in samples)
    print("  By split:", dict(by_split))
    by_region = Counter((s.split, s.region) for s in samples)
    print("  By split/region:", {f"{k[0]}/{k[1]}": v for k, v in sorted(by_region.items())})
    by_class = Counter((s.split, s.label_code) for s in samples)
    for sp in sorted(by_split):
        cls_str = ", ".join(
            f"{code}:{cnt}"
            for (s_name, code), cnt in sorted(by_class.items())
            if s_name == sp
        )
        print(f"  {sp}: {cls_str}")
    multi = sum(1 for s in samples if s.is_multi_defect)
    print(f"  Multi-defect images: {multi} ({100.0 * multi / max(1, len(samples)):.1f}%)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["all", "rdd2022", "codebrim"], default="all")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    if args.dataset in ("all", "rdd2022"):
        p = build_rdd2022_benchmark(seed=args.seed)
        summarize("RDD2022", p)

    if args.dataset in ("all", "codebrim"):
        p = build_codebrim_benchmark(seed=args.seed)
        summarize("CODEBRIM", p)


if __name__ == "__main__":
    main()
