"""Export verified LaTeX booktabs tables directly from results/tables/*_summary.json.

Guarantees zero manual transcription errors between Python evaluation outputs and paper/main.tex.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from vca_inspect.env_guard import enforce_project_caches, project_root

enforce_project_caches()

SCORER_DISPLAY = {
    "u_verbalized": "Verbalized Conf.",
    "u_msp": "$1 - \\text{MSP}$",
    "u_margin": "$1 - \\text{Margin}$",
    "u_entropy": "Norm. Entropy",
    "u_vis": "\\textsc{VCA-Vis}",
    "u_vca": "\\textbf{\\textsc{VCA-Inspect}}",
}


def format_ci(val: float, ci: list[float], pct: bool = False) -> str:
    mult = 100.0 if pct else 1.0
    half = 0.5 * (ci[1] - ci[0]) * mult
    if pct:
        return f"{val * mult:.1f}$\\pm${half:.1f}"
    return f"{val * mult:.4f}$\\pm${half:.4f}"


def export_selective_table(summary_json: Path, out_tex: Path, caption: str, label: str) -> None:
    d = json.loads(summary_json.read_text(encoding="utf-8"))
    scorers = d["scorers"]

    lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "Uncertainty Scorer & E-AURC $\\downarrow$ & AUROC $\\uparrow$ & Cov@10\\% $\\uparrow$ & Risk@10\\% $\\downarrow$ \\\\",
        "\\midrule",
    ]
    for key, disp in SCORER_DISPLAY.items():
        if key not in scorers:
            continue
        sc = scorers[key]
        op10 = sc["operating_points"]["0.10"]
        eaurc_s = format_ci(sc["e_aurc"], sc["e_aurc_ci95"], pct=False)
        auroc_s = format_ci(sc["failure_auroc"], sc["failure_auroc_ci95"], pct=False)
        cov_s = f"{op10['coverage'] * 100:.1f}\\%"
        risk_s = f"{op10['selective_risk'] * 100:.1f}\\%"
        lines.append(f"{disp} & {eaurc_s} & {auroc_s} & {cov_s} & {risk_s} \\\\")

    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[export_latex_tables] Wrote {out_tex}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary-json", required=True)
    parser.add_argument("--out-tex", required=True)
    parser.add_argument("--caption", default="Selective prediction performance comparison.")
    parser.add_argument("--label", default="tab:selective")
    args = parser.parse_args()

    root = project_root()
    sj = Path(args.summary_json)
    if not sj.is_absolute():
        sj = root / sj
    ot = Path(args.out_tex)
    if not ot.is_absolute():
        ot = root / ot
    export_selective_table(sj, ot, args.caption, args.label)


if __name__ == "__main__":
    main()
