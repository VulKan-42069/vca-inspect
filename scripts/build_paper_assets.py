"""Master IEEE Paper Asset Builder for VCA-Inspect.

Scans `results/raw/*.jsonl`, computes all RQ1–RQ4 metrics (strict multiclass,
CODEBRIM any-present, binary hazard triage, McNemar elicitation shift, Bonferroni-FWER
conformal operating points, multi-defect abstention diagnostics, and RTX 5070 telemetry),
saves `results/tables/master_results.json`, exports booktabs LaTeX tables into
`paper/tables/`, and renders 300-DPI + vector PDF IEEE figures into `paper/figures/`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from vca_inspect.analysis import load_records
from vca_inspect.conformal import risk_coverage_curve
from vca_inspect.datasets import load_manifest
from vca_inspect.degradations import apply_field_degradation
from vca_inspect.env_guard import enforce_project_caches, project_root
from vca_inspect.paper_metrics import build_rich_table, evaluate_task, split_tune_conf
from vca_inspect.uncertainty import VCAInspectScorer

enforce_project_caches()

MODEL_REGISTRY: list[tuple[str, str, str]] = [
    # (run_prefix, display_name, family_tag)
    ("convnext_tiny", "ConvNeXt-Tiny (Sup.)", "CNN"),
    ("qwen3vl4b_hf_bf16", "Qwen3-VL-4B (HF BF16)", "Qwen3-VL (HF)"),
    ("qwen3vl4b_hf_nf4", "Qwen3-VL-4B (HF NF4)", "Qwen3-VL (HF)"),
    ("qwen3vl4b_gguf_q8", "Qwen3-VL-4B (GGUF Q8)", "Qwen3-VL (GGUF)"),
    ("qwen3vl4b_gguf_q4", "Qwen3-VL-4B (GGUF Q4)", "Qwen3-VL (GGUF)"),
    ("qwen3vl8b_gguf_q4", "Qwen3-VL-8B (GGUF Q4)", "Qwen3-VL (GGUF)"),
    ("internvl35_4b_gguf_q4", "InternVL3.5-4B (GGUF Q4)", "InternVL3.5"),
    ("gemma4_e4b_gguf_q4", "Gemma-4-E4B (GGUF Q4)", "Gemma-4"),
]


def _safe_pct(x: float | None, digits: int = 1) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    return f"{x * 100:.{digits}f}\\%"


def _safe_f(x: float | None, digits: int = 3) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    return f"{x:.{digits}f}"


def compute_all_results(root: Path) -> dict[str, Any]:
    raw_dir = root / "results" / "raw"
    master: dict[str, Any] = {"models": {}}

    for prefix, display, family in MODEL_REGISTRY:
        entry: dict[str, Any] = {"display": display, "family": family, "datasets": {}}
        for ds in ("rdd2022", "codebrim"):
            jp = raw_dir / f"{prefix}_{ds}.jsonl"
            if not jp.exists() or jp.stat().st_size == 0:
                continue
            recs = load_records(jp)
            if not recs:
                continue
            df = build_rich_table(recs, dataset=ds, strict_primary=True)
            ds_out: dict[str, Any] = {}

            avail = set(zip(df["split"], df["degradation"], df["severity"]))
            if ("cal", "clean", 0) not in avail:
                continue

            conditions = [("test_id", "clean", 0)]
            if ds == "rdd2022" and ("test_ood", "clean", 0) in avail:
                conditions.append(("test_ood", "clean", 0))
            for dname in ("low_light", "motion_blur", "rain_haze", "occlusion"):
                if ("test_id", dname, 2) in avail:
                    conditions.append(("test_id", dname, 2))

            for sp, dname, sev in conditions:
                ckey = f"{sp}__{dname}_s{sev}"
                ds_out[ckey] = {
                    "multiclass": evaluate_task(df, "cal", sp, ("clean", 0), (dname, sev), task="multiclass"),
                    "binary": evaluate_task(df, "cal", sp, ("clean", 0), (dname, sev), task="binary"),
                }
                if ds == "codebrim":
                    ds_out[ckey]["any_defect"] = evaluate_task(
                        df, "cal", sp, ("clean", 0), (dname, sev), task="any_defect"
                    )
            entry["datasets"][ds] = ds_out
        if entry["datasets"]:
            master["models"][prefix] = entry

    out_path = root / "results" / "tables" / "master_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(master, indent=2), encoding="utf-8")
    print(f"[build_paper_assets] Computed {len(master['models'])} models -> {out_path}")
    return master


def render_fig1_degradations(root: Path) -> None:
    """Fig 1: Clean + 4 Tropical Field Degradations on RDD2022 (Pothole) & CODEBRIM (Spallation)."""
    rdd = load_manifest(root / "data" / "manifests" / "rdd2022_manifest.csv")
    cb = load_manifest(root / "data" / "manifests" / "codebrim_manifest.csv")
    rdd_ex = next(s for s in rdd if s.label_code == "D40" and s.split == "test_id")
    cb_ex = next(s for s in cb if s.label_code == "Spallation" and s.split == "test_id")

    degs = [
        ("clean", 0, "Clean (Orig.)"),
        ("low_light", 2, "Low-Light"),
        ("motion_blur", 2, "Motion Blur"),
        ("rain_haze", 2, "Rain / Haze"),
        ("occlusion", 2, "Occlusion"),
    ]

    plt.rcParams.update({"font.family": "serif", "font.size": 8})
    fig, axes = plt.subplots(2, 5, figsize=(7.1, 2.75))

    with Image.open(root / rdd_ex.image_path) as im1:
        r_rgb = im1.convert("RGB")
    with Image.open(root / cb_ex.image_path) as im2:
        c_rgb = im2.convert("RGB")

    for j, (dn, sev, label) in enumerate(degs):
        axes[0, j].imshow(apply_field_degradation(r_rgb, rdd_ex.sample_id, dn, sev))
        axes[0, j].set_title(label, fontsize=8.5, fontweight="bold", pad=3)
        axes[0, j].set_xticks([])
        axes[0, j].set_yticks([])
        if j == 0:
            axes[0, j].set_ylabel("RDD2022\n(D40 Pothole)", fontsize=8, fontweight="bold")

        axes[1, j].imshow(apply_field_degradation(c_rgb, cb_ex.sample_id, dn, sev))
        axes[1, j].set_xticks([])
        axes[1, j].set_yticks([])
        if j == 0:
            axes[1, j].set_ylabel("CODEBRIM\n(Spallation)", fontsize=8, fontweight="bold")

    plt.tight_layout(pad=0.35, w_pad=0.25, h_pad=0.25)
    fig_dir = root / "paper" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_dir / "fig1_degradations.pdf", bbox_inches="tight")
    plt.savefig(fig_dir / "fig1_degradations.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def render_fig2_risk_coverage(root: Path, primary_prefix: str = "qwen3vl4b_gguf_q4") -> None:
    """Fig 2: 1x3 Risk-Coverage curves (CODEBRIM 6-Class, CODEBRIM Binary, RDD2022 Binary)."""
    raw_dir = root / "results" / "raw"
    if not (raw_dir / f"{primary_prefix}_codebrim.jsonl").exists():
        primary_prefix = "convnext_tiny"

    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.38))

    panels = [
        ("codebrim", "test_id", "multiclass", "(a) CODEBRIM 6-Class"),
        ("codebrim", "test_id", "binary", "(b) CODEBRIM Binary Triage"),
        ("rdd2022", "test_id", "binary", "(c) RDD2022 Binary Triage"),
    ]
    colors = {
        "u_verbalized": "#7f7f7f",
        "u_msp": "#1f77b4",
        "u_bin_msp": "#1f77b4",
        "u_entropy": "#2ca02c",
        "u_bin_ent": "#2ca02c",
        "u_vis": "#d62728",
        "u_bin_vis": "#d62728",
        "u_vca": "#6a1b9a",
    }
    labels = {
        "u_verbalized": "Verbalized Conf.",
        "u_msp": "1 - MSP",
        "u_bin_msp": "1 - MSP",
        "u_entropy": "Norm. Entropy",
        "u_bin_ent": "Norm. Entropy",
        "u_vis": "VCA-Vis",
        "u_bin_vis": "VCA-Vis",
        "u_vca": "VCA-Inspect (Ours)",
    }

    legend_handles = {}
    for idx, (ax, (ds, sp, task, title)) in enumerate(zip(axes, panels)):
        jp = raw_dir / f"{primary_prefix}_{ds}.jsonl"
        if not jp.exists():
            continue
        df = build_rich_table(load_records(jp), dataset=ds)
        cal = df[(df["split"] == "cal") & (df["degradation"] == "clean")].copy()
        tst = df[(df["split"] == sp) & (df["degradation"] == "clean")].copy()
        if task == "binary":
            err_col, lcol, vcol, strat_col = "bin_error", "u_bin_ent", "u_bin_vis", "gt_defect"
            cols = ["u_bin_msp", "u_bin_ent", "u_bin_vis", "u_vca"]
        else:
            err_col, lcol, vcol, strat_col = "error", "u_entropy", "u_vis", "label_code"
            cols = ["u_msp", "u_entropy", "u_vis", "u_vca"]
        if tst["u_verbalized"].notna().mean() >= 0.95 and cal["u_verbalized"].notna().mean() >= 0.95:
            cal["u_verbalized"] = cal["u_verbalized"].fillna(1.0)
            tst["u_verbalized"] = tst["u_verbalized"].fillna(1.0)
            cols = ["u_verbalized"] + cols

        tune_df, _ = split_tune_conf(cal, strat_col=strat_col, tune_frac=1.0 / 3.0, seed=42)
        vca = VCAInspectScorer().fit(tune_df[lcol].to_numpy(), tune_df[vcol].to_numpy(), tune_df[err_col].to_numpy())
        tst["u_vca"] = vca.score(tst[lcol].to_numpy(), tst[vcol].to_numpy())
        errs = tst[err_col].to_numpy()

        for col in cols:
            covs, risks = risk_coverage_curve(tst[col].to_numpy(), errs)
            m = covs >= 0.05
            (line,) = ax.plot(
                covs[m],
                risks[m],
                label=labels[col],
                color=colors[col],
                linewidth=2.1 if col == "u_vca" else 1.2,
                linestyle="-" if col == "u_vca" else ("-." if col == "u_verbalized" else "--"),
                zorder=5 if col == "u_vca" else 3,
            )
            legend_handles[labels[col]] = line

        hline = ax.axhline(0.15, color="#333333", linestyle=":", linewidth=1.0, label=r"Budget $\alpha=0.15$")
        legend_handles[r"Budget $\alpha=0.15$"] = hline

        ax.set_title(title, fontsize=8.3, fontweight="bold")
        ax.set_xlabel("Coverage (Auto-Accepted)", fontsize=7.8)
        if idx == 0:
            ax.set_ylabel("Selective Risk (Error)", fontsize=7.8)
        ax.set_xlim(0.05, 1.0)
        ymax = 0.62 if task == "multiclass" else 0.36
        ax.set_ylim(0.0, ymax)

    ordered_labels = [
        "Verbalized Conf.",
        "1 - MSP",
        "Norm. Entropy",
        "VCA-Vis",
        "VCA-Inspect (Ours)",
        r"Budget $\alpha=0.15$",
    ]
    handles = [legend_handles[k] for k in ordered_labels if k in legend_handles]
    present_labels = [k for k in ordered_labels if k in legend_handles]
    fig.legend(
        handles,
        present_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.04),
        ncol=len(present_labels),
        fontsize=7.1,
        frameon=True,
        columnspacing=1.0,
        handlelength=1.8,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.90], pad=0.45, w_pad=0.6)
    fig_dir = root / "paper" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_dir / "fig2_risk_coverage.pdf", bbox_inches="tight")
    plt.savefig(fig_dir / "fig2_risk_coverage.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def render_fig3_degradation_stress(root: Path, master: dict[str, Any], primary_prefix: str = "qwen3vl4b_gguf_q4") -> None:
    """Fig 3: Binary Triage Accuracy vs Conformal Coverage & Risk across Tropical Degradations."""
    if primary_prefix not in master["models"] or "codebrim" not in master["models"][primary_prefix]["datasets"]:
        primary_prefix = "convnext_tiny"

    ds_data = master["models"][primary_prefix]["datasets"]["codebrim"]
    conds = [
        ("test_id__clean_s0", "Clean"),
        ("test_id__low_light_s2", "Low-\nLight"),
        ("test_id__motion_blur_s2", "Motion\nBlur"),
        ("test_id__rain_haze_s2", "Rain /\nHaze"),
        ("test_id__occlusion_s2", "Occl."),
    ]
    present = [(k, lbl) for k, lbl in conds if k in ds_data]
    if not present:
        return

    accs, covs, risks = [], [], []
    for k, _ in present:
        m = ds_data[k]["binary"]
        op15 = m["scorers"]["u_vca"]["operating_points"]["0.15"]
        accs.append(m["accuracy"] * 100.0)
        covs.append(op15["coverage"] * 100.0)
        risks.append(op15["selective_risk"] * 100.0)

    x = np.arange(len(present))
    w = 0.27
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.grid": True, "grid.alpha": 0.25})
    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    b1 = ax.bar(x - w, accs, width=w, label="Raw Acc (%)", color="#4c78a8", edgecolor="white", linewidth=0.5)
    b2 = ax.bar(x, covs, width=w, label="VCA Cov@15% (%)", color="#6a1b9a", edgecolor="white", linewidth=0.5)
    b3 = ax.bar(x + w, risks, width=w, label="Accepted Risk (%)", color="#e45756", edgecolor="white", linewidth=0.5)
    ax.axhline(15.0, color="#222222", linestyle="--", linewidth=1.1, label=r"Budget $\alpha=15\%$")

    for bar in b3:
        h = bar.get_height()
        y_txt = h + 2.2 if abs(h - 15.0) > 2.5 else h + 3.2
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            y_txt,
            f"{h:.1f}",
            ha="center",
            va="bottom",
            fontsize=6.3,
            color="#b2182b",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.85),
            zorder=6,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in present], fontsize=7.5)
    ax.set_ylabel("Percentage (%)", fontsize=8)
    ax.set_ylim(0, 108)
    ax.set_title("Tropical Stress (CODEBRIM Bin., Qwen3-VL-4B Q4)", fontsize=7.8, fontweight="bold")
    ax.legend(fontsize=6.3, loc="upper left", ncol=2, frameon=True, columnspacing=0.8)
    plt.tight_layout(pad=0.45)
    fig_dir = root / "paper" / "figures"
    plt.savefig(fig_dir / "fig3_tropical_stress.pdf", bbox_inches="tight")
    plt.savefig(fig_dir / "fig3_tropical_stress.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def render_fig4_pareto(root: Path, master: dict[str, Any]) -> None:
    """Fig 4: RTX 5070 Latency vs CODEBRIM Binary E-AURC Pareto Frontier across All Models & Backends."""
    short_labels = {
        "qwen3vl4b_hf_bf16": "Qwen3-4B (BF16)\n8.7 GB",
        "qwen3vl4b_hf_nf4": "Qwen3-4B (NF4)\n3.1 GB",
        "qwen3vl4b_gguf_q8": "Qwen3-4B (Q8)\n6.0 GB",
        "qwen3vl4b_gguf_q4": "Qwen3-4B (Q4)\n4.5 GB",
        "qwen3vl8b_gguf_q4": "Qwen3-8B (Q4)\n6.9 GB",
        "internvl35_4b_gguf_q4": "InternVL3.5-4B\n(Q4, 3.8 GB)",
        "gemma4_e4b_gguf_q4": "Gemma-4-E4B\n(Q4, 4.3 GB)",
    }
    # Exact (text_x_ms, text_y_eaurc, ha) anchor positions in data coords -> guaranteed zero overlap
    label_pos = {
        "qwen3vl4b_gguf_q8": (525, 0.0308, "left"),
        "gemma4_e4b_gguf_q4": (525, 0.0458, "left"),
        "qwen3vl4b_hf_bf16": (970, 0.0295, "center"),
        "qwen3vl8b_gguf_q4": (1110, 0.0472, "left"),
        "qwen3vl4b_hf_nf4": (1320, 0.0302, "left"),
        "qwen3vl4b_gguf_q4": (1360, 0.0422, "left"),
        "internvl35_4b_gguf_q4": (1710, 0.0342, "center"),
    }

    pts = []
    cnn_pt = None
    for prefix, entry in master["models"].items():
        if "codebrim" not in entry["datasets"] or "test_id__clean_s0" not in entry["datasets"]["codebrim"]:
            continue
        m = entry["datasets"]["codebrim"]["test_id__clean_s0"]["binary"]
        item = {
            "prefix": prefix,
            "name": short_labels.get(prefix, entry["display"]),
            "family": entry["family"],
            "lat": m["mean_latency_vca_ms"],
            "eaurc": m["scorers"]["u_vca"]["e_aurc"],
            "vram": max(500.0, m["peak_vram_mb"]),
            "acc": m["accuracy"] * 100.0,
        }
        if prefix == "convnext_tiny":
            cnn_pt = item
        else:
            pts.append(item)
    if not pts:
        return

    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.grid": True, "grid.alpha": 0.25})
    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    fam_colors = {
        "Qwen3-VL (GGUF)": "#6a1b9a",
        "Qwen3-VL (HF)": "#e377c2",
        "InternVL3.5": "#f58518",
        "Gemma-4": "#2ca02c",
    }

    # Zero-shot VLM Pareto frontier curve
    vlm_pts = sorted(pts, key=lambda z: z["lat"])
    pareto = []
    best_e = float("inf")
    for p in vlm_pts:
        if p["eaurc"] < best_e:
            pareto.append(p)
            best_e = p["eaurc"]
    if len(pareto) >= 2:
        ax.plot(
            [p["lat"] for p in pareto],
            [p["eaurc"] for p in pareto],
            color="#444444",
            linestyle="--",
            linewidth=1.1,
            label="VLM Pareto Front",
            zorder=2,
        )

    seen_fams = set()
    for p in pts:
        fam = p["family"]
        lbl = fam if fam not in seen_fams else None
        seen_fams.add(fam)
        ax.scatter(
            p["lat"],
            p["eaurc"],
            s=max(36.0, p["vram"] / 42.0),
            color=fam_colors.get(fam, "#333333"),
            alpha=0.88,
            edgecolors="black",
            linewidths=0.75,
            label=lbl,
            zorder=4,
        )
        tx, ty, ha = label_pos.get(p["prefix"], (p["lat"], p["eaurc"] + 0.004, "center"))
        ax.annotate(
            p["name"],
            xy=(p["lat"], p["eaurc"]),
            xytext=(tx, ty),
            ha=ha,
            va="center",
            fontsize=5.8,
            linespacing=0.95,
            arrowprops=dict(arrowstyle="-", color="#666666", lw=0.6, shrinkA=1, shrinkB=4),
            zorder=5,
        )

    if cnn_pt is not None:
        ax.text(
            0.02,
            0.03,
            f"Ref. Supervised ConvNeXt-Tiny: E-AURC={cnn_pt['eaurc']:.4f} ({cnn_pt['lat']:.0f} ms, 0.5 GB)",
            transform=ax.transAxes,
            fontsize=5.7,
            color="#1f4e79",
            bbox=dict(boxstyle="round,pad=0.2", fc="#eef5fc", ec="#4c78a8", lw=0.6),
            zorder=6,
        )

    ax.set_xlim(500, 1980)
    ax.set_ylim(0.023, 0.059)
    ax.set_xlabel("VCA-Inspect 5-View Latency (ms)", fontsize=7.8)
    ax.set_ylabel("CODEBRIM Binary E-AURC ($\\downarrow$)", fontsize=7.8)
    ax.set_title("RTX 5070 Efficiency–Reliability Frontier", fontsize=8.0, fontweight="bold")
    ax.legend(fontsize=5.6, loc="upper right", ncol=2, frameon=True, markerscale=0.58, handletextpad=0.3, columnspacing=0.6)
    plt.tight_layout(pad=0.45)
    fig_dir = root / "paper" / "figures"
    plt.savefig(fig_dir / "fig4_rtx5070_pareto.pdf", bbox_inches="tight")
    plt.savefig(fig_dir / "fig4_rtx5070_pareto.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def export_all_latex_tables(root: Path, master: dict[str, Any]) -> None:
    tdir = root / "paper" / "tables"
    tdir.mkdir(parents=True, exist_ok=True)

    # Table 1: Master Model Comparison on CODEBRIM & RDD2022 (Clean ID + OOD)
    rows_t1 = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Zero-Shot Compact Local VLMs vs.\\ Supervised Baseline on CODEBRIM (\\texttt{test\\_id}, $N{=}632$) and RDD2022 (\\texttt{test\\_id} $N{=}452$ / \\texttt{test\\_ood} $N{=}360$) on RTX~5070 (12\\,GB). Conformal Operating Points Use \\textsc{VCA-Inspect} at $\\alpha{=}0.15, \\delta{=}0.10$.}",
        "\\label{tab:main_results}",
        "\\setlength{\\tabcolsep}{3.0pt}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{l|cccc|cccc|cc}",
        "\\toprule",
        "\\multirow{2}{*}{Model / Backend} & \\multicolumn{4}{c|}{CODEBRIM (\\texttt{test\\_id}, Clean)} & \\multicolumn{4}{c|}{RDD2022 (Clean ID / Cross-Region OOD)} & \\multicolumn{2}{c}{RTX 5070} \\\\",
        " & 6-Cls & Bin Acc & Bin E-AURC$\\downarrow$ & Bin Cov@15\\% (Risk) & 5-Cls ID & Bin ID & Bin OOD & OOD AUROC$\\uparrow$ & Lat (ms) & VRAM \\\\",
        "\\midrule",
    ]
    for prefix, display, _ in MODEL_REGISTRY:
        if prefix not in master["models"]:
            continue
        ds = master["models"][prefix]["datasets"]
        cb_mc = ds.get("codebrim", {}).get("test_id__clean_s0", {}).get("multiclass")
        cb_bn = ds.get("codebrim", {}).get("test_id__clean_s0", {}).get("binary")
        rd_mc = ds.get("rdd2022", {}).get("test_id__clean_s0", {}).get("multiclass")
        rd_bn = ds.get("rdd2022", {}).get("test_id__clean_s0", {}).get("binary")
        rd_ood_bn = ds.get("rdd2022", {}).get("test_ood__clean_s0", {}).get("binary")

        cb_6 = _safe_pct(cb_mc["accuracy"]) if cb_mc else "--"
        cb_ba = _safe_pct(cb_bn["accuracy"]) if cb_bn else "--"
        cb_ea = _safe_f(cb_bn["scorers"]["u_vca"]["e_aurc"], 4) if cb_bn else "--"
        if cb_bn:
            op = cb_bn["scorers"]["u_vca"]["operating_points"]["0.15"]
            cb_cov = f"{op['coverage']*100:.1f}\\% ({op['selective_risk']*100:.1f}\\%)"
        else:
            cb_cov = "--"
        r_5 = _safe_pct(rd_mc["accuracy"]) if rd_mc else "--"
        r_bi = _safe_pct(rd_bn["accuracy"]) if rd_bn else "--"
        r_bo = _safe_pct(rd_ood_bn["accuracy"]) if rd_ood_bn else "--"
        r_au = _safe_f(rd_ood_bn["scorers"]["u_vca"]["failure_auroc"], 3) if rd_ood_bn else "--"
        ref = cb_mc or rd_mc
        lat = f"{ref['mean_latency_vca_ms']:.0f}" if ref else "--"
        vram = f"{ref['peak_vram_mb']/1024:.1f}\\,GB" if ref and ref["peak_vram_mb"] > 0 else "--"
        rows_t1.append(
            f"{display} & {cb_6} & {cb_ba} & {cb_ea} & {cb_cov} & {r_5} & {r_bi} & {r_bo} & {r_au} & {lat} & {vram} \\\\"
        )

    rows_t1.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table*}"])
    (tdir / "tab_main_results.tex").write_text("\n".join(rows_t1) + "\n", encoding="utf-8")

    # Table 2: RQ1 Elicitation-Format Accuracy Shift & Calibration (Direct vs Verbalized Coupled)
    rows_t2 = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{RQ1: Elicitation-Format Accuracy Shift (Direct vs.\\ Verbalized Coupled, Exact McNemar $p$) and Verbalized vs.\\ MSP ECE on Clean \\texttt{test\\_id}.}",
        "\\label{tab:rq1_elicitation}",
        "\\setlength{\\tabcolsep}{2.5pt}",
        "\\resizebox{\\columnwidth}{!}{%",
        "\\begin{tabular}{l|ccc|ccc}",
        "\\toprule",
        "\\multirow{2}{*}{Model (GGUF)} & \\multicolumn{3}{c|}{CODEBRIM 6-Cls} & \\multicolumn{3}{c}{RDD2022 5-Cls} \\\\",
        " & Dir. & Verb. ($\\Delta$) & ECE$_\\text{V}$ & Dir. & Verb. ($\\Delta$) & ECE$_\\text{V}$ \\\\",
        "\\midrule",
    ]
    for prefix, display, _ in MODEL_REGISTRY:
        if prefix not in master["models"] or prefix == "convnext_tiny":
            continue
        ds = master["models"][prefix]["datasets"]
        cb = ds.get("codebrim", {}).get("test_id__clean_s0", {}).get("multiclass")
        rd = ds.get("rdd2022", {}).get("test_id__clean_s0", {}).get("multiclass")
        if (not cb or "verb_accuracy" not in cb) and (not rd or "verb_accuracy" not in rd):
            continue
        short_name = display.replace(" (GGUF ", " (")

        def _fmt_rq1(m: dict[str, Any] | None) -> str:
            if not m or "verb_accuracy" not in m:
                return "-- & -- & --"
            d = m["accuracy"] * 100.0
            v = m["verb_accuracy"] * 100.0
            sh = v - d
            p = m["mcnemar_elicitation"]["p_value"]
            star = "$^{**}$" if p < 0.01 else ("$^{*}$" if p < 0.05 else "")
            ece_v = m["ece_verbalized"]["ece"]
            return f"{d:.1f}\\% & {v:.1f}\\% ({sh:+.1f}{star}) & {ece_v:.3f}"

        rows_t2.append(f"{short_name} & {_fmt_rq1(cb)} & {_fmt_rq1(rd)} \\\\")
    rows_t2.extend([
        "\\bottomrule",
        "\\multicolumn{7}{l}{\\footnotesize $^{*}p{<}0.05$, $^{**}p{<}0.01$ (two-sided exact McNemar test).}",
        "\\end{tabular}%",
        "}",
        "\\end{table}",
    ])
    (tdir / "tab_rq1_elicitation.tex").write_text("\n".join(rows_t2) + "\n", encoding="utf-8")

    # Table 3: RQ2 Uncertainty Scorer Comparison (E-AURC & AUROC across scorers on CODEBRIM + RDD2022)
    rows_t3 = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{RQ2: Uncertainty Scorer Ablation (Exact Tie-Broken E-AURC$\\downarrow$ / Failure AUROC$\\uparrow$) for Qwen3-VL-4B (GGUF Q4) on Clean \\texttt{test\\_id}.}",
        "\\label{tab:rq2_scorers}",
        "\\setlength{\\tabcolsep}{3.0pt}",
        "\\resizebox{\\columnwidth}{!}{%",
        "\\begin{tabular}{l|cc|cc}",
        "\\toprule",
        "\\multirow{2}{*}{Scorer} & \\multicolumn{2}{c|}{CODEBRIM (\\texttt{test\\_id})} & \\multicolumn{2}{c}{RDD2022 (\\texttt{test\\_id})} \\\\",
        " & 6-Cls & Binary & 5-Cls & Binary \\\\",
        "\\midrule",
    ]
    q4 = master["models"].get("qwen3vl4b_gguf_q4", {}).get("datasets", {})
    cb_mc = q4.get("codebrim", {}).get("test_id__clean_s0", {}).get("multiclass")
    cb_bn = q4.get("codebrim", {}).get("test_id__clean_s0", {}).get("binary")
    rd_mc = q4.get("rdd2022", {}).get("test_id__clean_s0", {}).get("multiclass")
    rd_bn = q4.get("rdd2022", {}).get("test_id__clean_s0", {}).get("binary")
    if cb_mc and cb_bn and rd_mc and rd_bn:
        scorer_map = [
            ("Verbalized Conf.", "u_verbalized", "u_verbalized"),
            ("$1 - \\mathrm{MSP}$", "u_msp", "u_bin_msp"),
            ("Norm. Entropy", "u_entropy", "u_bin_ent"),
            ("\\textsc{VCA-Vis}", "u_vis", "u_bin_vis"),
            ("\\textbf{\\textsc{VCA-Inspect}}", "u_vca", "u_vca"),
        ]
        # Find best E-AURC per column for bolding
        best_e = {}
        for cname, mobj, idx_k in [("cb_mc", cb_mc, 1), ("cb_bn", cb_bn, 2), ("rd_mc", rd_mc, 1), ("rd_bn", rd_bn, 2)]:
            vals = [mobj["scorers"][row[idx_k]]["e_aurc"] for row in scorer_map if row[idx_k] in mobj["scorers"]]
            best_e[cname] = min(vals) if vals else None

        for label_s, k_mc, k_bn in scorer_map:
            def _cell(mobj: dict[str, Any], k: str, cname: str) -> str:
                sc = mobj["scorers"].get(k)
                if not sc:
                    return "--"
                e_str = f"{sc['e_aurc']:.4f}"
                if best_e[cname] is not None and abs(sc["e_aurc"] - best_e[cname]) < 1e-9:
                    e_str = f"\\textbf{{{e_str}}}"
                return f"{e_str} / {sc['failure_auroc']:.3f}"

            rows_t3.append(
                f"{label_s} & {_cell(cb_mc, k_mc, 'cb_mc')} & {_cell(cb_bn, k_bn, 'cb_bn')} "
                f"& {_cell(rd_mc, k_mc, 'rd_mc')} & {_cell(rd_bn, k_bn, 'rd_bn')} \\\\"
            )
    rows_t3.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"])
    (tdir / "tab_rq2_scorers.tex").write_text("\n".join(rows_t3) + "\n", encoding="utf-8")

    # Table 4: RQ3 Tropical Field Degradation Stress Test (CODEBRIM Clean-Calibrated Conformal Gate)
    rows_t4 = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{RQ3: Tropical Degradation Stress Test on CODEBRIM (\\texttt{test\\_id}, Clean-Calibrated Conformal Gate at $\\alpha{=}0.15, \\delta{=}0.10$).}",
        "\\label{tab:rq3_tropical}",
        "\\setlength{\\tabcolsep}{2.8pt}",
        "\\resizebox{\\columnwidth}{!}{%",
        "\\begin{tabular}{l|ccc|ccc}",
        "\\toprule",
        "\\multirow{2}{*}{Condition} & \\multicolumn{3}{c|}{Qwen3-VL-4B (Bin.)} & \\multicolumn{3}{c}{Qwen3-VL-4B (6-Cls)} \\\\",
        " & Acc & Cov@15\\% & Risk & Acc & Cov@15\\% & Risk \\\\",
        "\\midrule",
    ]
    cb_all = q4.get("codebrim", {})
    for k, lbl in [
        ("test_id__clean_s0", "Clean"),
        ("test_id__low_light_s2", "Low-Light"),
        ("test_id__motion_blur_s2", "Motion Blur"),
        ("test_id__rain_haze_s2", "Rain / Haze"),
        ("test_id__occlusion_s2", "Occlusion"),
    ]:
        if k not in cb_all:
            continue
        mb = cb_all[k]["binary"]
        mm = cb_all[k]["multiclass"]
        opb = mb["scorers"]["u_vca"]["operating_points"]["0.15"]
        opm = mm["scorers"]["u_vca"]["operating_points"]["0.15"]
        rows_t4.append(
            f"{lbl} & {mb['accuracy']*100:.1f}\\% & {opb['coverage']*100:.1f}\\% & {opb['selective_risk']*100:.1f}\\% "
            f"& {mm['accuracy']*100:.1f}\\% & {opm['coverage']*100:.1f}\\% & {opm['selective_risk']*100:.1f}\\% \\\\"
        )
    rows_t4.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"])
    (tdir / "tab_rq3_tropical.tex").write_text("\n".join(rows_t4) + "\n", encoding="utf-8")

    # Table 5: RQ4 Paired Backend & Quantization Precision Ablation on CODEBRIM (Qwen3-VL Family)
    rows_t5 = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{RQ4: Backend, Quantization Precision, and Parameter Scale on CODEBRIM (\\texttt{test\\_id}, $N{=}632$, RTX~5070 12\\,GB).}",
        "\\label{tab:rq4_backends}",
        "\\setlength{\\tabcolsep}{2.5pt}",
        "\\resizebox{\\columnwidth}{!}{%",
        "\\begin{tabular}{l|cccc|cc}",
        "\\toprule",
        "Qwen3-VL Variant & 6-Cls & Bin Acc & E-AURC$\\downarrow$ & Cov@15\\% (Risk) & Lat & VRAM \\\\",
        "\\midrule",
    ]
    rq4_order = [
        ("qwen3vl4b_hf_bf16", "4B (HF BF16)"),
        ("qwen3vl4b_hf_nf4", "4B (HF NF4)"),
        ("qwen3vl4b_gguf_q8", "4B (GGUF Q8)"),
        ("qwen3vl4b_gguf_q4", "4B (GGUF Q4)"),
        ("qwen3vl8b_gguf_q4", "8B (GGUF Q4)"),
    ]
    for prefix, short_lbl in rq4_order:
        if prefix not in master["models"]:
            continue
        cb_clean = master["models"][prefix]["datasets"].get("codebrim", {}).get("test_id__clean_s0")
        if not cb_clean:
            continue
        mc = cb_clean["multiclass"]
        bn = cb_clean["binary"]
        op = bn["scorers"]["u_vca"]["operating_points"]["0.15"]
        vram_s = f"{mc['peak_vram_mb']/1024:.1f}\\,G" if mc["peak_vram_mb"] > 0 else "--"
        rows_t5.append(
            f"{short_lbl} & {mc['accuracy']*100:.1f}\\% & {bn['accuracy']*100:.1f}\\% "
            f"& {bn['scorers']['u_vca']['e_aurc']:.4f} & {op['coverage']*100:.1f}\\% ({op['selective_risk']*100:.1f}\\%) "
            f"& {mc['mean_latency_vca_ms']:.0f}\\,ms & {vram_s} \\\\"
        )
    rows_t5.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"])
    (tdir / "tab_rq4_backends.tex").write_text("\n".join(rows_t5) + "\n", encoding="utf-8")

    print(f"[build_paper_assets] Exported 5 LaTeX tables -> {tdir}")


def main() -> None:
    root = project_root()
    master = compute_all_results(root)
    render_fig1_degradations(root)
    render_fig2_risk_coverage(root)
    render_fig3_degradation_stress(root, master)
    render_fig4_pareto(root, master)
    export_all_latex_tables(root, master)
    print("[build_paper_assets] All figures and tables built cleanly!")


if __name__ == "__main__":
    main()
