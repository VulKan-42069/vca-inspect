"""Statistical analysis & evaluation aggregator for VCA-Inspect JSONL runs."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score

from .conformal import (
    bootstrap_selective_summary,
    compute_ece,
    paired_wilcoxon_eaurc,
)
from .schemas import DATASET_TAXONOMIES, InferenceRecord
from .uncertainty import VCAInspectScorer, compute_multiview_uncertainty


def load_records(jsonl_path: Path) -> list[InferenceRecord]:
    recs: list[InferenceRecord] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            recs.append(InferenceRecord(**d))
    return recs


def aggregate_multiview_table(
    records: list[InferenceRecord],
    dataset: str,
    prompt_mode: str = "direct",
    strict_primary: bool = True,
) -> pd.DataFrame:
    """Group multi-view records into one feature row per (sample_id, degradation, severity).

    Also joins `verbalized_coupled` records (when present in the same JSONL) onto each row
    so RQ1 elicitation accuracy shift and verbalized-confidence uncertainty can be analyzed
    side-by-side with exact logit and VCA-Inspect scores.
    """
    tax = DATASET_TAXONOMIES[dataset]
    letters = list(tax.keys())
    groups: dict[tuple[str, str, int], list[InferenceRecord]] = defaultdict(list)
    verb_map: dict[tuple[str, str, int], InferenceRecord] = {}

    for r in records:
        if r.dataset != dataset:
            continue
        key = (r.sample_id, r.degradation, r.severity)
        if r.prompt_mode == prompt_mode:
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
        if strict_primary:
            correct = int(pred_code == orig.label_code)
        else:
            # Any-present-defect credit for multi-defect bridge crops
            correct = int(pred_code in orig.all_label_codes)

        ens_letter = letters[int(u["ens_pred_idx"])]
        ens_code = tax[ens_letter]["code"]
        ens_correct = int(
            (ens_code == orig.label_code) if strict_primary else (ens_code in orig.all_label_codes)
        )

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
                "ens_code": ens_code,
                "is_severe": bool(tax[orig.label_letter]["severe"]),
                "correct": correct,
                "error": 1 - correct,
                "verb_correct": verb_correct,
                "ens_correct": ens_correct,
                "ens_error": 1 - ens_correct,
                "latency_orig_ms": orig.latency_ms,
                "latency_total_ms": float(sum(v.latency_ms for v in views)),
                "peak_vram_mb": float(max(v.peak_vram_mb for v in views)),
                "n_views": len(views),
                **u,
            }
        )
    return pd.DataFrame(rows)


def evaluate_selective_suite(
    df: pd.DataFrame,
    cal_split: str = "cal",
    test_split: str = "test_id",
    cal_deg: tuple[str, int] = ("clean", 0),
    test_deg: tuple[str, int] = ("clean", 0),
    alphas: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20),
    delta: float | None = 0.10,
) -> dict[str, Any]:
    """Fit VCA-Inspect strictly on (cal_split, cal_deg) and evaluate all scorers on (test_split, test_deg)."""
    cal_df = df[(df["split"] == cal_split) & (df["degradation"] == cal_deg[0]) & (df["severity"] == cal_deg[1])].copy()
    tst_df = df[(df["split"] == test_split) & (df["degradation"] == test_deg[0]) & (df["severity"] == test_deg[1])].copy()

    if cal_df.empty or tst_df.empty:
        raise ValueError(f"Empty split: cal={len(cal_df)}, test={len(tst_df)}")

    # Fit VCA-Inspect hybrid scorer strictly on calibration set
    vca = VCAInspectScorer().fit(
        cal_u_logit=cal_df["u_margin"].to_numpy(),
        cal_u_vis=cal_df["u_vis"].to_numpy(),
        cal_errors=cal_df["error"].to_numpy(),
    )
    cal_df["u_vca"] = vca.score(cal_df["u_margin"].to_numpy(), cal_df["u_vis"].to_numpy())
    tst_df["u_vca"] = vca.score(tst_df["u_margin"].to_numpy(), tst_df["u_vis"].to_numpy())

    # Classification summary on test split
    y_true = tst_df["label_code"].tolist()
    y_pred = tst_df["pred_code"].tolist()
    severe_mask = tst_df["is_severe"].to_numpy(dtype=bool)
    severe_fnr = (
        float((tst_df.loc[severe_mask, "pred_code"].isin(["NO_DAMAGE", "Background"])).mean())
        if severe_mask.any()
        else float("nan")
    )

    verb_acc = (
        float(tst_df["verb_correct"].dropna().mean())
        if "verb_correct" in tst_df.columns and tst_df["verb_correct"].notna().any()
        else float("nan")
    )
    direct_acc = float(tst_df["correct"].mean())

    out: dict[str, Any] = {
        "n_cal": int(len(cal_df)),
        "n_test": int(len(tst_df)),
        "vca_weight_logit": vca.weight_logit,
        "accuracy": direct_acc,
        "verb_accuracy": verb_acc,
        "elicitation_acc_shift": (verb_acc - direct_acc) if not np.isnan(verb_acc) else float("nan"),
        "ens_accuracy": float(tst_df["ens_correct"].mean()),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "severe_fnr": severe_fnr,
        "calibration_msp": compute_ece(1.0 - tst_df["u_msp"].to_numpy(), tst_df["correct"].to_numpy()),
        "mean_latency_orig_ms": float(tst_df["latency_orig_ms"].mean()),
        "mean_latency_vca_ms": float(tst_df["latency_total_ms"].mean()),
        "peak_vram_mb": float(tst_df["peak_vram_mb"].max()),
        "scorers": {},
        "wilcoxon_vca_vs": {},
    }

    scorer_cols = ["u_msp", "u_margin", "u_entropy", "u_vis", "u_ens_margin", "u_vca"]
    if tst_df["u_verbalized"].notna().all() and cal_df["u_verbalized"].notna().all():
        scorer_cols.insert(0, "u_verbalized")

    for col in scorer_cols:
        out["scorers"][col] = bootstrap_selective_summary(
            cal_scores=cal_df[col].to_numpy(),
            cal_errors=cal_df["error"].to_numpy(),
            test_scores=tst_df[col].to_numpy(),
            test_errors=tst_df["error"].to_numpy(),
            alphas=alphas,
            delta=delta,
        )

    for baseline in ("u_msp", "u_margin", "u_entropy", "u_vis"):
        out["wilcoxon_vca_vs"][baseline] = paired_wilcoxon_eaurc(
            scores_a=tst_df["u_vca"].to_numpy(),
            scores_b=tst_df[baseline].to_numpy(),
            errors=tst_df["error"].to_numpy(),
        )

    return out
