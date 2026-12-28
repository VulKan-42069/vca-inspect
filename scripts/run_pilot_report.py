"""Generate a comprehensive Markdown comparison report across VCA-Inspect JSONL runs."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from vca_inspect.analysis import aggregate_multiview_table, evaluate_selective_suite, load_records
from vca_inspect.env_guard import enforce_project_caches, project_root

enforce_project_caches()


def _fmt(val: float, digits: int = 4, pct: bool = False) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "—"
    if pct:
        return f"{val * 100:.1f}%"
    return f"{val:.{digits}f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jsonl", nargs="+", required=True, help="One or more raw JSONL run files")
    parser.add_argument("--dataset", choices=["rdd2022", "codebrim"], required=True)
    parser.add_argument("--test-split", default="test_id")
    parser.add_argument("--test-deg", default="clean:0")
    parser.add_argument("--any-present", action="store_true", help="Use any-present-defect credit (CODEBRIM multi-defect)")
    args = parser.parse_args()

    root = project_root()
    dname, sev_s = args.test_deg.split(":")
    deg = (dname, int(sev_s))

    print(f"# VCA-Inspect Report — {args.dataset.upper()} ({args.test_split}, {args.test_deg})\n")
    print(
        "| Run | Acc | Verb Acc (Δ) | Macro-F1 | Sev-FNR | ECE | E-AURC (Verb) | E-AURC (MSP) | "
        "E-AURC (Margin) | E-AURC (Vis) | **E-AURC (VCA)** | AUROC (VCA) | Cov@10% (Risk) | p(VCA<Margin) | Lat (ms) |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    for jp in args.jsonl:
        p = Path(jp)
        if not p.is_absolute():
            p = root / p
        recs = load_records(p)
        df = aggregate_multiview_table(recs, dataset=args.dataset, strict_primary=not args.any_present)
        res = evaluate_selective_suite(df, test_split=args.test_split, test_deg=deg)
        sc = res["scorers"]
        op10 = sc["u_vca"]["operating_points"]["0.10"]
        w_p = res["wilcoxon_vca_vs"]["u_margin"]["p_value"]
        v_acc = res.get("verb_accuracy", float("nan"))
        v_shift = res.get("elicitation_acc_shift", float("nan"))
        verb_str = f"{v_acc*100:.1f}% ({v_shift*100:+.1f})" if not math.isnan(v_acc) else "—"
        e_verb = _fmt(sc["u_verbalized"]["e_aurc"]) if "u_verbalized" in sc else "—"

        print(
            f"| `{p.stem}` "
            f"| {_fmt(res['accuracy'], pct=True)} "
            f"| {verb_str} "
            f"| {_fmt(res['macro_f1'], pct=True)} "
            f"| {_fmt(res['severe_fnr'], pct=True)} "
            f"| {_fmt(res['calibration_msp']['ece'], digits=3)} "
            f"| {e_verb} "
            f"| {_fmt(sc['u_msp']['e_aurc'])} "
            f"| {_fmt(sc['u_margin']['e_aurc'])} "
            f"| {_fmt(sc['u_vis']['e_aurc'])} "
            f"| **{_fmt(sc['u_vca']['e_aurc'])}** "
            f"| {_fmt(sc['u_vca']['failure_auroc'], digits=3)} "
            f"| {op10['coverage']*100:.1f}% ({op10['selective_risk']*100:.1f}%) "
            f"| {w_p:.3g} "
            f"| {res['mean_latency_orig_ms']:.1f} / {res['mean_latency_vca_ms']:.1f} |"
        )


if __name__ == "__main__":
    main()
