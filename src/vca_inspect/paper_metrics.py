"""Publication-grade metrics, binary hazard triage, McNemar tests, and multi-defect analysis."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedShuffleSplit

from .conformal import (
    bootstrap_selective_summary,
    calibrate_selective_threshold,
    compute_aurc_metrics,
    compute_ece,
    evaluate_threshold,
    paired_wilcoxon_eaurc,
)
from .schemas import DATASET_TAXONOMIES, InferenceRecord
from .uncertainty import VCAInspectScorer, compute_multiview_uncertainty


def mcnemar_exact_p(a_correct: np.ndarray, b_correct: np.ndarray) -> dict[str, float]:
    """Exact two-sided McNemar test comparing paired binary correctness of two prompt modes."""
    a = np.asarray(a_correct, dtype=int)
    b = np.asarray(b_correct, dtype=int)
    n01 = int(((a == 0) & (b == 1)).sum())
    n10 = int(((a == 1) & (b == 0)).sum())
    n_disc = n01 + n10
    if n_disc == 0:
        pval = 1.0
    else:
        pval = float(stats.binomtest(min(n01, n10), n_disc, 0.5, alternative="two-sided").pvalue)
    return {
        "n_both_correct": int(((a == 1) & (b == 1)).sum()),
        "n_both_wrong": int(((a == 0) & (b == 0)).sum()),
        "n_direct_only": n10,
        "n_verb_only": n01,
        "flip_rate": float((a != b).mean()) if len(a) else 0.0,
        "p_value": pval,
    }


def build_rich_table(
    records: list[InferenceRecord],
    dataset: str,
    strict_primary: bool = True,
) -> pd.DataFrame:
    """Aggregate multi-view records with fine-grained, binary-triage, and RQ1 verbalized fields."""
    from collections import defaultdict

    tax = DATASET_TAXONOMIES[dataset]
    letters = list(tax.keys())
    intact_letter = "E" if dataset == "rdd2022" else "F"
    intact_code = tax[intact_letter]["code"]

    groups: dict[tuple[str, str, int], list[InferenceRecord]] = defaultdict(list)
    verb_map: dict[tuple[str, str, int], InferenceRecord] = {}

    for r in records:
        if r.dataset != dataset:
            continue
        key = (r.sample_id, r.degradation, r.severity)
        if r.prompt_mode == "direct":
            groups[key].append(r)
        elif r.prompt_mode == "verbalized_coupled" and r.view_id == "orig":
            verb_map[key] = r

    rows: list[dict[str, Any]] = []
    for (sid, deg, sev), views in groups.items():
        orig = next((v for v in views if v.view_id == "orig"), views[0])
        u = compute_multiview_uncertainty(views, letters)

        vrec = verb_map.get((sid, deg, sev))
        verb_pred_code = vrec.pred_code if vrec else None
        verb_correct = (
            int((verb_pred_code == orig.label_code) if strict_primary else (verb_pred_code in orig.all_label_codes))
            if vrec is not None
            else np.nan
        )
        if vrec is not None and vrec.verbalized_conf is not None:
            u["u_verbalized"] = float(1.0 - np.clip(vrec.verbalized_conf, 0.0, 1.0))

        pred_code = orig.pred_code
        correct = int((pred_code == orig.label_code) if strict_primary else (pred_code in orig.all_label_codes))
        any_correct = int(pred_code in orig.all_label_codes)

        # Binary Defect Screening (Any Defect vs. Intact Surface) derived from exact option_probs
        gt_defect = int(orig.label_code != intact_code)
        p_intact_views = [float(v.option_probs.get(intact_letter, 0.5)) for v in views]
        p_defect_orig = float(1.0 - p_intact_views[0])
        # Find orig index properly
        p_intact_orig = float(orig.option_probs.get(intact_letter, 0.5))
        p_defect_orig = float(np.clip(1.0 - p_intact_orig, 1e-6, 1.0 - 1e-6))
        pr_defect = int(p_defect_orig >= 0.5)
        bin_correct = int(pr_defect == gt_defect)
        bin_conf = max(p_defect_orig, 1.0 - p_defect_orig)
        u_bin_msp = float(1.0 - bin_conf)
        u_bin_ent = float(
            -(p_defect_orig * math.log(p_defect_orig) + (1.0 - p_defect_orig) * math.log(1.0 - p_defect_orig))
            / math.log(2.0)
        )
        # Binary visual instability across views: std + flip rate of binary defect prob
        p_def_views = [float(np.clip(1.0 - float(v.option_probs.get(intact_letter, 0.5)), 0.0, 1.0)) for v in views]
        other_p_def = [
            float(np.clip(1.0 - float(v.option_probs.get(intact_letter, 0.5)), 0.0, 1.0))
            for v in views
            if v.view_id != orig.view_id
        ] or p_def_views
        bin_disagree = float(np.mean([0.0 if (int(pv >= 0.5) == pr_defect) else 1.0 for pv in other_p_def]))
        bin_std = float(np.std(p_def_views))
        u_bin_vis = 0.5 * bin_disagree + 0.5 * min(1.0, 2.0 * bin_std)

        defect_codes = [c for c in orig.all_label_codes if c != intact_code]
        is_multi = len(defect_codes) > 1

        rows.append(
            {
                "sample_id": sid,
                "dataset": dataset,
                "region": orig.region,
                "split": orig.split,
                "degradation": deg,
                "severity": sev,
                "model_id": orig.model_id,
                "backend": orig.backend,
                "quantization": orig.quantization,
                "label_code": orig.label_code,
                "pred_code": pred_code or "INVALID",
                "verb_pred_code": verb_pred_code or "MISSING",
                "is_severe": bool(tax[orig.label_letter]["severe"]),
                "is_multi_defect": is_multi,
                "correct": correct,
                "error": 1 - correct,
                "any_correct": any_correct,
                "any_error": 1 - any_correct,
                "verb_correct": verb_correct,
                "gt_defect": gt_defect,
                "pr_defect": pr_defect,
                "bin_correct": bin_correct,
                "bin_error": 1 - bin_correct,
                "u_bin_msp": u_bin_msp,
                "u_bin_ent": u_bin_ent,
                "u_bin_vis": u_bin_vis,
                "latency_orig_ms": orig.latency_ms,
                "latency_total_ms": float(sum(v.latency_ms for v in views)),
                "peak_vram_mb": float(max(v.peak_vram_mb for v in views)),
                "n_views": len(views),
                **u,
            }
        )
    return pd.DataFrame(rows)


def split_tune_conf(
    cal_df: pd.DataFrame,
    strat_col: str,
    tune_frac: float = 1.0 / 3.0,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministically partition calibration split into strictly disjoint D_tune and D_conf.

    D_tune fits rank-CDF transforms, scalar fusion weight w*, and candidate threshold grids;
    D_conf remains 100% untouched until exact Clopper-Pearson conformal risk certification,
    eliminating post-selection bias and preserving finite-sample FWER guarantees.
    """
    df_reset = cal_df.reset_index(drop=True)
    y = df_reset[strat_col].to_numpy()
    sss = StratifiedShuffleSplit(n_splits=1, test_size=1.0 - tune_frac, random_state=seed)
    tune_idx, conf_idx = next(sss.split(np.zeros(len(df_reset)), y))
    return df_reset.iloc[tune_idx].copy(), df_reset.iloc[conf_idx].copy()


def evaluate_task(
    df: pd.DataFrame,
    cal_split: str = "cal",
    test_split: str = "test_id",
    cal_deg: tuple[str, int] = ("clean", 0),
    test_deg: tuple[str, int] = ("clean", 0),
    task: str = "multiclass",  # "multiclass", "any_defect", "binary"
    alphas: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20),
    delta: float | None = 0.10,
    tune_frac: float = 1.0 / 3.0,
    fwer_grid: int = 20,
) -> dict[str, Any]:
    """Comprehensive evaluation with strictly disjoint D_tune (fitting) and D_conf (conformal)."""
    cal_df = df[(df["split"] == cal_split) & (df["degradation"] == cal_deg[0]) & (df["severity"] == cal_deg[1])].copy()
    tst_df = df[(df["split"] == test_split) & (df["degradation"] == test_deg[0]) & (df["severity"] == test_deg[1])].copy()
    if cal_df.empty or tst_df.empty:
        raise ValueError(f"Empty slice: cal={len(cal_df)}, test={len(tst_df)}")

    if task == "binary":
        err_col, corr_col, strat_col = "bin_error", "bin_correct", "gt_defect"
        logit_col, vis_col = "u_bin_ent", "u_bin_vis"
        base_cols = ["u_bin_msp", "u_bin_ent", "u_bin_vis", "u_vca"]
    elif task == "any_defect":
        err_col, corr_col, strat_col = "any_error", "any_correct", "label_code"
        logit_col, vis_col = "u_entropy", "u_vis"
        base_cols = ["u_msp", "u_margin", "u_entropy", "u_vis", "u_ens_entropy", "u_vca"]
    else:
        err_col, corr_col, strat_col = "error", "correct", "label_code"
        logit_col, vis_col = "u_entropy", "u_vis"
        base_cols = ["u_msp", "u_margin", "u_entropy", "u_vis", "u_ens_entropy", "u_vca"]

    # Strictly disjoint three-way split: D_tune (fit CDFs, w*, threshold grid) vs D_conf (certify)
    tune_df, conf_df = split_tune_conf(cal_df, strat_col=strat_col, tune_frac=tune_frac, seed=42)

    vca = VCAInspectScorer().fit(
        cal_u_logit=tune_df[logit_col].to_numpy(),
        cal_u_vis=tune_df[vis_col].to_numpy(),
        cal_errors=tune_df[err_col].to_numpy(),
    )
    tune_df["u_vca"] = vca.score(tune_df[logit_col].to_numpy(), tune_df[vis_col].to_numpy())
    conf_df["u_vca"] = vca.score(conf_df[logit_col].to_numpy(), conf_df[vis_col].to_numpy())
    tst_df["u_vca"] = vca.score(tst_df[logit_col].to_numpy(), tst_df[vis_col].to_numpy())

    scorer_cols = list(base_cols)
    if tst_df["u_verbalized"].notna().mean() >= 0.95 and cal_df["u_verbalized"].notna().mean() >= 0.95:
        tune_df["u_verbalized"] = tune_df["u_verbalized"].fillna(1.0)
        conf_df["u_verbalized"] = conf_df["u_verbalized"].fillna(1.0)
        tst_df["u_verbalized"] = tst_df["u_verbalized"].fillna(1.0)
        scorer_cols.insert(0, "u_verbalized")

    out: dict[str, Any] = {
        "task": task,
        "n_cal": int(len(cal_df)),
        "n_tune": int(len(tune_df)),
        "n_conf": int(len(conf_df)),
        "n_test": int(len(tst_df)),
        "vca_weight_logit": vca.weight_logit,
        "accuracy": float(tst_df[corr_col].mean()),
        "mean_latency_orig_ms": float(tst_df["latency_orig_ms"].mean()),
        "mean_latency_vca_ms": float(tst_df["latency_total_ms"].mean()),
        "peak_vram_mb": float(tst_df["peak_vram_mb"].max()),
        "scorers": {},
        "wilcoxon_vca_vs": {},
    }

    if task != "binary":
        out["macro_f1"] = float(f1_score(tst_df["label_code"], tst_df["pred_code"], average="macro", zero_division=0))
        out["balanced_accuracy"] = float(balanced_accuracy_score(tst_df["label_code"], tst_df["pred_code"]))
        sev = tst_df["is_severe"].to_numpy(dtype=bool)
        out["severe_fnr"] = (
            float(tst_df.loc[sev, "pred_code"].isin(["NO_DAMAGE", "Background"]).mean()) if sev.any() else float("nan")
        )
        out["ece_msp"] = compute_ece(1.0 - tst_df["u_msp"].to_numpy(), tst_df[corr_col].to_numpy())
        if tst_df["verb_correct"].notna().all():
            out["verb_accuracy"] = float(tst_df["verb_correct"].mean())
            out["elicitation_shift"] = out["verb_accuracy"] - out["accuracy"]
            out["mcnemar_elicitation"] = mcnemar_exact_p(
                tst_df[corr_col].to_numpy(), tst_df["verb_correct"].to_numpy()
            )
            out["ece_verbalized"] = compute_ece(
                1.0 - tst_df["u_verbalized"].to_numpy(), tst_df["verb_correct"].to_numpy()
            )
    else:
        out["ece_msp"] = compute_ece(1.0 - tst_df["u_bin_msp"].to_numpy(), tst_df["bin_correct"].to_numpy())
        pos = tst_df["gt_defect"].to_numpy() == 1
        out["defect_fnr"] = float((tst_df.loc[pos, "pr_defect"] == 0).mean()) if pos.any() else float("nan")

    qs = np.linspace(0.05, 1.0, fwer_grid)
    for col in scorer_cols:
        # Candidate threshold grid fixed strictly from D_tune (100% independent of D_conf)
        cand_grid = np.unique(np.quantile(tune_df[col].to_numpy(dtype=np.float64), qs))
        out["scorers"][col] = bootstrap_selective_summary(
            cal_scores=conf_df[col].to_numpy(),
            cal_errors=conf_df[err_col].to_numpy(),
            test_scores=tst_df[col].to_numpy(),
            test_errors=tst_df[err_col].to_numpy(),
            alphas=alphas,
            delta=delta,
            candidate_thresholds=cand_grid,
        )

    for bcol in [c for c in scorer_cols if c != "u_vca"]:
        out["wilcoxon_vca_vs"][bcol] = paired_wilcoxon_eaurc(
            scores_a=tst_df["u_vca"].to_numpy(),
            scores_b=tst_df[bcol].to_numpy(),
            errors=tst_df[err_col].to_numpy(),
        )

    # Multi-defect abstention rate diagnostic (for CODEBRIM / overlapping RDD2022 defects)
    if tst_df["is_multi_defect"].any() and (~tst_df["is_multi_defect"]).any():
        cand_vca = np.unique(np.quantile(tune_df["u_vca"].to_numpy(dtype=np.float64), qs))
        cal_t15 = calibrate_selective_threshold(
            conf_df["u_vca"].to_numpy(),
            conf_df[err_col].to_numpy(),
            alpha=0.15,
            delta=delta,
            candidate_thresholds=cand_vca,
        )
        if np.isfinite(cal_t15["tau"]):
            abstained = tst_df["u_vca"].to_numpy() > cal_t15["tau"]
            m_mask = tst_df["is_multi_defect"].to_numpy(dtype=bool)
            out["multi_defect_abstention"] = {
                "single_defect_abstain_rate": float(abstained[~m_mask].mean()),
                "multi_defect_abstain_rate": float(abstained[m_mask].mean()),
                "single_defect_u_vca_mean": float(tst_df.loc[~m_mask, "u_vca"].mean()),
                "multi_defect_u_vca_mean": float(tst_df.loc[m_mask, "u_vca"].mean()),
            }

    return out
