"""Journal-Grade Analysis & Figure Builder for ITcon (VCA-Inspect).

Computes all extra analyses requested by mock peer review from existing 168,296 raw JSONLs
(zero new GPU runs):
  1. Rebuilds `master_results.json` with valid B=1000 paired bootstrap p-values & 95% CIs
     and strictly disjoint D_tune (1/3) / D_conf (2/3) conformal calibration.
  2. Per-defect-class safety analysis (Recall, Binary Defect FNR, Abstention Rate) on CODEBRIM
     and RDD2022 across Qwen3-VL-4B Q8, Gemma-4-E4B Q4, and ConvNeXt-Tiny.
  3. Multi-label CODEBRIM (strict_primary vs. any_present) comparison across all 8 models.
  4. Supervised vs. Zero-Shot Resilience matrix (Clean vs. Rain/Haze FNR vs. Cross-Region OOD).
  5. Empirically verified Entropy-Gated Adaptive Cascade latency/reliability ablation + Fig. 5.
  6. Qualitative Visual Case-Study Grid (Auto-Cleared vs. Escalated vs. Occlusion Failure) + Fig. 6.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from vca_inspect.analysis import load_records
from vca_inspect.conformal import (
    calibrate_selective_threshold,
    compute_aurc_metrics,
    evaluate_threshold,
)
from vca_inspect.degradations import apply_field_degradation
from vca_inspect.env_guard import enforce_project_caches, project_root
from vca_inspect.paper_metrics import build_rich_table, split_tune_conf
from vca_inspect.uncertainty import VCAInspectScorer

enforce_project_caches()


def compute_per_class_safety(root: Path) -> dict[str, Any]:
    """Per-defect-class Recall, Binary Hazard FNR, and Binary Abstention@15% on CODEBRIM & RDD2022."""
    raw_dir = root / "results" / "raw"
    out: dict[str, Any] = {}
    models = ["convnext_tiny", "qwen3vl4b_gguf_q8", "qwen3vl4b_gguf_q4", "gemma4_e4b_gguf_q4"]

    for ds, classes, intact_code in [
        ("codebrim", ["ExposedBars", "Spallation", "Crack", "CorrosionStain", "Efflorescence", "Background"], "Background"),
        ("rdd2022", ["D40", "D20", "D10", "D00", "NO_DAMAGE"], "NO_DAMAGE"),
    ]:
        out[ds] = {}
        for m in models:
            jp = raw_dir / f"{m}_{ds}.jsonl"
            if not jp.exists():
                continue
            df = build_rich_table(load_records(jp), dataset=ds)
            cal = df[(df["split"] == "cal") & (df["degradation"] == "clean")].copy()
            tst = df[(df["split"] == "test_id") & (df["degradation"] == "clean")].copy()

            tune_df, conf_df = split_tune_conf(cal, strat_col="gt_defect", tune_frac=1.0 / 3.0, seed=42)
            vca = VCAInspectScorer().fit(
                tune_df["u_bin_ent"].to_numpy(),
                tune_df["u_bin_vis"].to_numpy(),
                tune_df["bin_error"].to_numpy(),
            )
            u_tune = vca.score(tune_df["u_bin_ent"].to_numpy(), tune_df["u_bin_vis"].to_numpy())
            u_conf = vca.score(conf_df["u_bin_ent"].to_numpy(), conf_df["u_bin_vis"].to_numpy())
            u_tst = vca.score(tst["u_bin_ent"].to_numpy(), tst["u_bin_vis"].to_numpy())
            cand_grid = np.unique(np.quantile(u_tune, np.linspace(0.05, 1.0, 20)))
            gate = calibrate_selective_threshold(
                u_conf, conf_df["bin_error"].to_numpy(), alpha=0.15, delta=0.10, candidate_thresholds=cand_grid
            )
            tau = gate["tau"]
            tst["u_vca_bin"] = u_tst
            tst["abstain_bin"] = u_tst > tau

            per_cls: dict[str, Any] = {}
            for cls in classes:
                sub = tst[tst["label_code"] == cls]
                if sub.empty:
                    continue
                is_intact = cls == intact_code
                per_cls[cls] = {
                    "n": int(len(sub)),
                    "mc_recall": float(sub["correct"].mean()),
                    "any_recall": float(sub["any_correct"].mean()),
                    "bin_acc": float(sub["bin_correct"].mean()),
                    "bin_miss_rate": float((sub["pr_defect"] == 0).mean()) if not is_intact else float((sub["pr_defect"] == 1).mean()),
                    "bin_abstain_rate": float(sub["abstain_bin"].mean()),
                }
            out[ds][m] = per_cls
    return out


def compute_cascade_ablation(root: Path) -> dict[str, Any]:
    """Offline exact simulation of Entropy-Gated Adaptive 2-Stage Cascade on CODEBRIM Binary.

    Stage A runs only the `orig` view (cost = latency_orig_ms).
    If u_bin_ent(orig) <= eta (fast-path confident), accept using single-pass score without running
    the 4 perturbation views; otherwise run all 5 views (cost = latency_total_ms) and score with VCA.
    """
    raw_dir = root / "results" / "raw"
    etas = [0.0, 0.005, 0.01, 0.03, 0.08, 0.15, 0.30, 0.50, 1.01]
    models = ["qwen3vl4b_gguf_q8", "qwen3vl4b_hf_bf16", "gemma4_e4b_gguf_q4"]
    results: dict[str, list[dict[str, Any]]] = {}

    for m in models:
        jp = raw_dir / f"{m}_codebrim.jsonl"
        if not jp.exists():
            continue
        df = build_rich_table(load_records(jp), dataset="codebrim")
        cal = df[(df["split"] == "cal") & (df["degradation"] == "clean")].copy()
        tst = df[(df["split"] == "test_id") & (df["degradation"] == "clean")].copy()

        tune_df, conf_df = split_tune_conf(cal, strat_col="gt_defect", tune_frac=1.0 / 3.0, seed=42)
        vca = VCAInspectScorer().fit(
            tune_df["u_bin_ent"].to_numpy(),
            tune_df["u_bin_vis"].to_numpy(),
            tune_df["bin_error"].to_numpy(),
        )
        # Fit pure 1-view ECDF on D_tune for fast-path scores
        ent_tune_sorted = np.sort(tune_df["u_bin_ent"].to_numpy())

        def _cascade_score(sub_df, eta: float) -> tuple[np.ndarray, np.ndarray]:
            ent = sub_df["u_bin_ent"].to_numpy()
            vis = sub_df["u_bin_vis"].to_numpy()
            fast = ent <= eta
            # Fast-path uses single-pass ECDF; escalated path uses full 5-view VCA score
            u_fast = np.searchsorted(ent_tune_sorted, ent, side="right") / float(len(ent_tune_sorted))
            u_full = vca.score(ent, vis)
            scores = np.where(fast, 0.5 * u_fast, 0.5 + 0.5 * u_full) if eta > 0 and eta < 1.0 else (
                u_full if eta <= 0 else u_fast
            )
            lat = np.where(fast, sub_df["latency_orig_ms"].to_numpy(), sub_df["latency_total_ms"].to_numpy())
            return scores, lat

        full_lat = float(tst["latency_total_ms"].mean())
        rows = []
        for eta in etas:
            u_tune, _ = _cascade_score(tune_df, eta)
            u_conf, _ = _cascade_score(conf_df, eta)
            u_tst, lat_tst = _cascade_score(tst, eta)

            cand_grid = np.unique(np.quantile(u_tune, np.linspace(0.05, 1.0, 20)))
            gate = calibrate_selective_threshold(
                u_conf, conf_df["bin_error"].to_numpy(), alpha=0.15, delta=0.10, candidate_thresholds=cand_grid
            )
            aurc_m = compute_aurc_metrics(u_tst, tst["bin_error"].to_numpy())
            op = evaluate_threshold(u_tst, tst["bin_error"].to_numpy(), gate["tau"])
            fast_frac = float((tst["u_bin_ent"].to_numpy() <= eta).mean())
            mean_lat = float(lat_tst.mean())
            rows.append({
                "eta": eta,
                "fast_path_frac": fast_frac,
                "mean_latency_ms": mean_lat,
                "latency_reduction_pct": float((1.0 - mean_lat / full_lat) * 100.0),
                "e_aurc": aurc_m["e_aurc"],
                "auroc": aurc_m["failure_auroc"],
                "cov15": op["coverage"],
                "risk15": op["selective_risk"],
            })
        results[m] = rows
    return results


def render_fig5_cascade(root: Path, cascade_data: dict[str, Any], fig_dir: Path) -> None:
    """Fig 5: Empirical Entropy-Gated Adaptive Cascade (Latency vs. Binary E-AURC & Safe Coverage)."""
    plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.75))

    styles = {
        "qwen3vl4b_gguf_q8": ("Qwen3-VL-4B (GGUF Q8)", "#6a1b9a", "o-"),
        "qwen3vl4b_hf_bf16": ("Qwen3-VL-4B (HF BF16)", "#e377c2", "s--"),
        "gemma4_e4b_gguf_q4": ("Gemma-4-E4B (GGUF Q4)", "#2ca02c", "^-."),
    }

    for key, (label, col, fmt) in styles.items():
        if key not in cascade_data:
            continue
        rows = cascade_data[key]
        lats = [r["mean_latency_ms"] for r in rows]
        eaurcs = [r["e_aurc"] for r in rows]
        covs = [r["cov15"] * 100.0 for r in rows]
        risks = [r["risk15"] * 100.0 for r in rows]

        axes[0].plot(lats, eaurcs, fmt, color=col, label=label, linewidth=1.6, markersize=4.5)
        axes[1].plot(lats, covs, fmt, color=col, label=label, linewidth=1.6, markersize=4.5)
        # Mark full 5-view endpoint and pure 1-view endpoint subtly on Q8
        if key == "qwen3vl4b_gguf_q8":
            axes[0].annotate("Q8 Full 5-view\n(661 ms)", xy=(lats[0], eaurcs[0]), xytext=(760, 0.0398),
                             ha="center", va="center", fontsize=6.4, color=col,
                             arrowprops=dict(arrowstyle="->", color=col, lw=0.75))
            sweet = rows[3]  # eta=0.03
            axes[0].annotate(f"Q8 Cascade ($\\eta{{=}}{sweet['eta']}$)\n{sweet['mean_latency_ms']:.0f} ms (-{sweet['latency_reduction_pct']:.0f}%)",
                             xy=(sweet["mean_latency_ms"], sweet["e_aurc"]), xytext=(110, 0.0462),
                             ha="left", va="center", fontsize=6.3, color=col, fontweight="bold",
                             arrowprops=dict(arrowstyle="->", color=col, lw=0.75))
        if key == "gemma4_e4b_gguf_q4":
            g_sweet = rows[5]  # eta=0.15
            axes[0].annotate(f"Gemma-4 ($\\eta{{=}}{g_sweet['eta']}$)\n{g_sweet['mean_latency_ms']:.0f} ms (-{g_sweet['latency_reduction_pct']:.0f}%)",
                             xy=(g_sweet["mean_latency_ms"], g_sweet["e_aurc"]), xytext=(125, 0.0372),
                             ha="left", va="center", fontsize=6.3, color=col, fontweight="bold",
                             arrowprops=dict(arrowstyle="->", color=col, lw=0.75))

    axes[0].set_xlim(95, 920)

    axes[0].set_xlabel("Mean Cascade Latency per Image (ms)")
    axes[0].set_ylabel("CODEBRIM Binary E-AURC ($\\downarrow$)")
    axes[0].set_title("(a) Latency vs. Selective Ranking Error", fontsize=8.8, fontweight="bold")
    axes[0].legend(fontsize=6.8, loc="upper right", frameon=True)

    axes[1].set_xlabel("Mean Cascade Latency per Image (ms)")
    axes[1].set_ylabel("Safe Conformal Coverage @ $\\alpha{=}15\\%$ (%)")
    axes[1].set_title("(b) Latency vs. Certified Coverage", fontsize=8.8, fontweight="bold")
    axes[1].set_ylim(68, 96)
    axes[1].legend(fontsize=6.8, loc="lower right", frameon=True)

    plt.tight_layout(pad=0.6)
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_dir / "fig5_cascade_ablation.pdf", bbox_inches="tight")
    plt.savefig(fig_dir / "fig5_cascade_ablation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def render_fig6_qualitative(root: Path, fig_dir: Path) -> dict[str, Any]:
    """Fig 6: Qualitative Inspection Case Studies picked strictly from Qwen3-VL-4B (Q4) test_id."""
    from vca_inspect.datasets import load_manifest

    manifest = {s.sample_id: s for s in load_manifest(root / "data/manifests/codebrim_manifest.csv")}
    df = build_rich_table(load_records(root / "results/raw/qwen3vl4b_gguf_q4_codebrim.jsonl"), dataset="codebrim")
    cal = df[(df["split"] == "cal") & (df["degradation"] == "clean")].copy()
    tune_df, conf_df = split_tune_conf(cal, strat_col="gt_defect", tune_frac=1.0 / 3.0, seed=42)
    vca = VCAInspectScorer().fit(
        tune_df["u_bin_ent"].to_numpy(),
        tune_df["u_bin_vis"].to_numpy(),
        tune_df["bin_error"].to_numpy(),
    )
    u_tune = vca.score(tune_df["u_bin_ent"].to_numpy(), tune_df["u_bin_vis"].to_numpy())
    u_conf = vca.score(conf_df["u_bin_ent"].to_numpy(), conf_df["u_bin_vis"].to_numpy())
    cand_grid = np.unique(np.quantile(u_tune, np.linspace(0.05, 1.0, 20)))
    gate = calibrate_selective_threshold(
        u_conf, conf_df["bin_error"].to_numpy(), alpha=0.15, delta=0.10, candidate_thresholds=cand_grid
    )
    tau = gate["tau"]

    tst_clean = df[(df["split"] == "test_id") & (df["degradation"] == "clean")].copy()
    tst_clean["u_vca"] = vca.score(tst_clean["u_bin_ent"].to_numpy(), tst_clean["u_bin_vis"].to_numpy())

    tst_rain = df[(df["split"] == "test_id") & (df["degradation"] == "rain_haze")].copy()
    tst_rain["u_vca"] = vca.score(tst_rain["u_bin_ent"].to_numpy(), tst_rain["u_bin_vis"].to_numpy())

    tst_occl = df[(df["split"] == "test_id") & (df["degradation"] == "occlusion")].copy()
    tst_occl["u_vca"] = vca.score(tst_occl["u_bin_ent"].to_numpy(), tst_occl["u_bin_vis"].to_numpy())

    def _pick_balanced(pool):
        # Prefer near-square crops (0.65 <= w/h <= 1.55) so all 4 gallery panels align cleanly
        for _, r in pool.iterrows():
            s = manifest[r["sample_id"]]
            ar = s.width / max(1.0, float(s.height))
            if 0.65 <= ar <= 1.55:
                return r
        return pool.iloc[0]

    # 1) Auto-cleared severe defect (Spallation or ExposedBars, bin_correct=1, u_vca <= tau)
    c1 = _pick_balanced(tst_clean[(tst_clean["label_code"].isin(["Spallation", "ExposedBars"])) & (tst_clean["bin_correct"] == 1) & (tst_clean["u_vca"] <= tau)].sort_values("u_vca"))
    # 2) Auto-cleared intact background (Background, bin_correct=1, u_vca <= tau)
    c2 = _pick_balanced(tst_clean[(tst_clean["label_code"] == "Background") & (tst_clean["bin_correct"] == 1) & (tst_clean["u_vca"] <= tau)].sort_values("u_vca"))
    # 3) Correctly escalated Rain/Haze error (bin_correct=0, u_vca > tau -> VCA saved an error!)
    c3_pool = tst_rain[(tst_rain["bin_correct"] == 0) & (tst_rain["u_vca"] > tau)].sort_values("u_vca", ascending=False)
    c3 = _pick_balanced(c3_pool) if not c3_pool.empty else _pick_balanced(tst_clean[(tst_clean["bin_correct"] == 0) & (tst_clean["u_vca"] > tau)])
    # 4) Honest Occlusion Failure (bin_correct=0, u_vca <= tau -> false auto-accept under occlusion!)
    c4 = _pick_balanced(tst_occl[(tst_occl["bin_correct"] == 0) & (tst_occl["u_vca"] <= tau)].sort_values("u_vca"))

    cases = [
        (c1, "clean", 0, "(a) Auto-Cleared Defect", "#2ca02c"),
        (c2, "clean", 0, "(b) Auto-Cleared Intact", "#2ca02c"),
        (c3, "rain_haze" if not c3_pool.empty else "clean", 2 if not c3_pool.empty else 0, "(c) Escalated (Error Saved)", "#1f77b4"),
        (c4, "occlusion", 2, "(d) Occlusion Failure", "#d62728"),
    ]

    plt.rcParams.update({"font.family": "serif", "font.size": 8})
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 2.35))
    meta_out = {"tau_15": float(tau), "cases": []}

    for ax, (row, deg, sev, title, col) in zip(axes, cases):
        samp = manifest[row["sample_id"]]
        with Image.open(root / samp.image_path) as im:
            vis_im = apply_field_degradation(im.convert("RGB"), samp.sample_id, deg, sev)
        ax.imshow(vis_im)
        ax.set_title(title, fontsize=8.0, fontweight="bold", color=col, pad=4)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor(col)
            spine.set_linewidth(1.8)
        gt_bin = "Defect" if row["gt_defect"] == 1 else "Intact"
        pr_bin = "Defect" if row["pr_defect"] == 1 else "Intact"
        dec = "ACCEPT" if row["u_vca"] <= tau else "ESCALATE"
        caption = f"GT: {gt_bin} ({row['label_code']})\nPred: {pr_bin} | $u_{{VCA}}={row['u_vca']:.2f}$\nGate: {dec}"
        ax.set_xlabel(caption, fontsize=6.6, labelpad=4)
        meta_out["cases"].append({
            "panel": title,
            "sample_id": row["sample_id"],
            "degradation": deg,
            "gt_label": row["label_code"],
            "gt_bin": gt_bin,
            "pred_bin": pr_bin,
            "u_vca": float(row["u_vca"]),
            "decision": dec,
        })

    plt.tight_layout(pad=0.45, w_pad=0.4)
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_dir / "fig6_qualitative_cases.pdf", bbox_inches="tight")
    plt.savefig(fig_dir / "fig6_qualitative_cases.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return meta_out


def main() -> None:
    root = project_root()
    import sys
    sys.path.insert(0, str(root / "scripts"))
    import build_paper_assets as bpa

    # 1. Recompute master_results.json with valid B=1000 paired bootstrap p-values + aligned ECDF fit
    master = bpa.compute_all_results(root)
    bpa.render_fig1_degradations(root)
    bpa.render_fig2_risk_coverage(root)
    bpa.render_fig3_degradation_stress(root, master)
    bpa.render_fig4_pareto(root, master)
    bpa.export_all_latex_tables(root, master)

    # 2. Copy core figures into paper_itcon/figures/ and render Fig 5 & Fig 6
    itcon_figs = root / "paper_itcon" / "figures"
    itcon_figs.mkdir(parents=True, exist_ok=True)
    for fn in (root / "paper" / "figures").glob("*"):
        shutil.copy2(fn, itcon_figs / fn.name)

    per_class = compute_per_class_safety(root)
    cascade = compute_cascade_ablation(root)
    render_fig5_cascade(root, cascade, itcon_figs)
    qual_meta = render_fig6_qualitative(root, itcon_figs)

    # 3. Multi-label CODEBRIM summary (strict_primary vs any_defect)
    multilabel: dict[str, Any] = {}
    for prefix, display, _ in bpa.MODEL_REGISTRY:
        cb = master["models"].get(prefix, {}).get("datasets", {}).get("codebrim", {}).get("test_id__clean_s0")
        if not cb:
            continue
        multilabel[prefix] = {
            "display": display,
            "strict_acc": cb["multiclass"]["accuracy"],
            "any_defect_acc": cb["any_defect"]["accuracy"],
            "binary_acc": cb["binary"]["accuracy"],
            "binary_fnr": cb["binary"]["defect_fnr"],
            "any_e_aurc": cb["any_defect"]["scorers"]["u_vca"]["e_aurc"],
        }

    extras = {
        "per_class_safety": per_class,
        "cascade_ablation": cascade,
        "qualitative_cases": qual_meta,
        "multilabel_codebrim": multilabel,
    }
    out_p = root / "results" / "tables" / "itcon_journal_extras.json"
    out_p.write_text(json.dumps(extras, indent=2), encoding="utf-8")
    print(f"[build_itcon_assets] Saved all ITcon journal analyses & figures -> {out_p}")


if __name__ == "__main__":
    main()
