"""Generate publication-grade IEEE figures & summary JSON from VCA-Inspect JSONL runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vca_inspect.analysis import aggregate_multiview_table, evaluate_selective_suite, load_records
from vca_inspect.conformal import risk_coverage_curve
from vca_inspect.env_guard import enforce_project_caches, project_root
from vca_inspect.uncertainty import VCAInspectScorer

enforce_project_caches()

SCORER_LABELS = {
    "u_verbalized": "Verbalized Conf.",
    "u_msp": "1 - MSP (Logit)",
    "u_margin": "1 - Margin (Logit)",
    "u_entropy": "Norm. Entropy",
    "u_vis": "VCA-Vis (Multi-View)",
    "u_vca": "VCA-Inspect (Hybrid)",
}


def plot_risk_coverage(
    df,
    cal_split: str,
    test_split: str,
    test_deg: tuple[str, int],
    title: str,
    out_path: Path,
) -> None:
    cal_df = df[(df["split"] == cal_split) & (df["degradation"] == "clean") & (df["severity"] == 0)].copy()
    tst_df = df[(df["split"] == test_split) & (df["degradation"] == test_deg[0]) & (df["severity"] == test_deg[1])].copy()

    vca = VCAInspectScorer().fit(
        cal_df["u_margin"].to_numpy(),
        cal_df["u_vis"].to_numpy(),
        cal_df["error"].to_numpy(),
    )
    tst_df["u_vca"] = vca.score(tst_df["u_margin"].to_numpy(), tst_df["u_vis"].to_numpy())
    errors = tst_df["error"].to_numpy()

    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})
    fig, ax = plt.subplots(figsize=(5.6, 3.8))

    for col in ("u_msp", "u_margin", "u_entropy", "u_vis", "u_vca"):
        if col not in tst_df.columns:
            continue
        covs, risks = risk_coverage_curve(tst_df[col].to_numpy(), errors)
        lw = 2.4 if col == "u_vca" else 1.4
        ls = "-" if col == "u_vca" else "--"
        ax.plot(covs, risks, label=SCORER_LABELS.get(col, col), linewidth=lw, linestyle=ls)

    ax.axhline(0.10, color="gray", linestyle=":", linewidth=1.1, label=r"Target Risk $\alpha=0.10$")
    ax.set_xlabel("Coverage (Fraction Auto-Accepted)")
    ax.set_ylabel("Selective Risk (Accepted Error Rate)")
    ax.set_title(title)
    ax.set_xlim(0.05, 1.0)
    ax.set_ylim(0.0, min(1.0, float(errors.mean()) * 1.25 + 0.05))
    ax.legend(frameon=True, fontsize=8, loc="upper left")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jsonl", required=True, help="Input raw JSONL file")
    parser.add_argument("--dataset", choices=["rdd2022", "codebrim"], required=True)
    parser.add_argument("--test-split", default="test_id")
    parser.add_argument("--test-deg", default="clean:0")
    parser.add_argument("--out-prefix", required=True)
    args = parser.parse_args()

    root = project_root()
    jsonl_path = Path(args.jsonl)
    if not jsonl_path.is_absolute():
        jsonl_path = root / jsonl_path

    dname, sev_s = args.test_deg.split(":")
    deg = (dname, int(sev_s))

    recs = load_records(jsonl_path)
    df = aggregate_multiview_table(recs, dataset=args.dataset)
    summary = evaluate_selective_suite(df, test_split=args.test_split, test_deg=deg)

    out_json = root / "results" / "tables" / f"{args.out_prefix}_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    out_fig = root / "results" / "figures" / f"{args.out_prefix}_rc.png"
    plot_risk_coverage(
        df=df,
        cal_split="cal",
        test_split=args.test_split,
        test_deg=deg,
        title=f"{args.dataset.upper()} ({args.test_split}, {args.test_deg})",
        out_path=out_fig,
    )
    print(f"[generate_figures] Wrote {out_json} and {out_fig}")


if __name__ == "__main__":
    main()
