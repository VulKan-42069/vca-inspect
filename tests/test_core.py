"""Unit tests for VCA-Inspect core math, parsing, degradations, and conformal calibration."""

from __future__ import annotations

import numpy as np
from PIL import Image

from vca_inspect.conformal import (
    calibrate_selective_threshold,
    clopper_pearson_upper,
    compute_aurc_metrics,
    compute_ece,
    evaluate_threshold,
)
from vca_inspect.degradations import VCA_VIEWS, apply_field_degradation, apply_vca_view
from vca_inspect.runners import parse_prediction_and_conf
from vca_inspect.schemas import InferenceRecord
from vca_inspect.uncertainty import VCAInspectScorer, compute_multiview_uncertainty


def test_degradations_deterministic() -> None:
    arr = np.full((128, 128, 3), 140, dtype=np.uint8)
    img = Image.fromarray(arr)
    for deg in ("clean", "low_light", "motion_blur", "rain_haze", "occlusion"):
        a = apply_field_degradation(img, "sample_1", deg, severity=2 if deg != "clean" else 0)
        b = apply_field_degradation(img, "sample_1", deg, severity=2 if deg != "clean" else 0)
        assert np.array_equal(np.asarray(a), np.asarray(b)), f"Non-deterministic {deg}"
    for vw in VCA_VIEWS:
        v = apply_vca_view(img, vw)
        assert v.size == (128, 128), f"Unexpected size for {vw}: {v.size}"


def test_parse_prediction_and_conf() -> None:
    p, c = parse_prediction_and_conf("C", ["A", "B", "C", "D", "E"], "direct")
    assert p == "C" and c is None
    p, c = parse_prediction_and_conf("Answer: D | Confidence: 87", ["A", "B", "C", "D", "E"], "verbalized_coupled")
    assert p == "D" and abs((c or 0.0) - 0.87) < 1e-6
    p, c = parse_prediction_and_conf("72", ["A", "B", "C", "D", "E"], "verbalized_decoupled_conf")
    assert p is None and abs((c or 0.0) - 0.72) < 1e-6


def test_conformal_and_aurc() -> None:
    # Oracle ordering must have E-AURC == 0 and AUROC == 1.0
    scores = np.array([0.1, 0.2, 0.3, 0.8, 0.9, 1.0])
    errors = np.array([0, 0, 0, 1, 1, 1])
    m = compute_aurc_metrics(scores, errors)
    assert abs(m["failure_auroc"] - 1.0) < 1e-9
    assert m["e_aurc"] < 0.06  # small finite-sample discretization gap

    # Clopper-Pearson sanity
    ub = clopper_pearson_upper(0, 100, delta=0.10)
    assert 0.02 < ub < 0.03

    # Verify disjoint D_tune / D_conf population-level FWER selective guarantee over 100 trials:
    # Fit scorer + candidate grid strictly on D_tune, certify Clopper-Pearson strictly on D_conf
    rng = np.random.default_rng(7)
    violations = 0
    coverages = []
    qs = np.linspace(0.05, 1.0, 20)
    for _ in range(100):
        s_tune = rng.uniform(0, 1, 150)
        cand_grid = np.unique(np.quantile(s_tune, qs))
        s_conf = rng.uniform(0, 1, 300)
        e_conf = (s_conf > 0.7).astype(int)
        cal = calibrate_selective_threshold(
            s_conf, e_conf, alpha=0.05, delta=0.10, candidate_thresholds=cand_grid
        )
        tau = cal["tau"]
        if np.isfinite(tau) and tau > 0.0:
            # Exact population selective risk P(s > 0.7 | s <= tau)
            pop_risk = max(0.0, tau - 0.7) / tau
            if pop_risk > 0.05:
                violations += 1
            coverages.append(min(1.0, tau))
    assert violations / 100.0 <= 0.10, f"FWER violated: {violations}/100"
    assert float(np.mean(coverages)) > 0.60, f"Too conservative: {np.mean(coverages)}"

    ece = compute_ece(np.array([0.9, 0.9, 0.1, 0.1]), np.array([1, 1, 0, 0]))
    assert abs(ece["ece"] - 0.1) < 1e-6


def test_multiview_and_vca_scorer() -> None:
    letters = ["A", "B", "C", "D", "E"]
    views = []
    for vw, probs in [
        ("orig", {"A": 0.7, "B": 0.1, "C": 0.1, "D": 0.05, "E": 0.05}),
        ("crop90", {"A": 0.65, "B": 0.15, "C": 0.1, "D": 0.05, "E": 0.05}),
        ("gamma_up", {"A": 0.2, "B": 0.6, "C": 0.1, "D": 0.05, "E": 0.05}),
    ]:
        views.append(
            InferenceRecord(
                sample_id="s1",
                dataset="rdd2022",
                region="Japan",
                split="cal",
                degradation="clean",
                severity=0,
                view_id=vw,
                model_id="m",
                backend="transformers",
                quantization="nf4",
                prompt_mode="direct",
                label_letter="A",
                label_code="D00",
                all_label_codes=["D00"],
                pred_letter=max(probs, key=probs.get),
                pred_code="D00",
                raw_text="A",
                verbalized_conf=None,
                option_probs=probs,
            )
        )
    u = compute_multiview_uncertainty(views, letters)
    assert abs(u["u_disagree"] - 0.5) < 1e-9
    assert u["u_vis"] > 0.1

    scorer = VCAInspectScorer().fit(
        cal_u_logit=np.linspace(0, 1, 50),
        cal_u_vis=np.linspace(0, 1, 50),
        cal_errors=(np.linspace(0, 1, 50) > 0.6).astype(int),
    )
    out = scorer.score(np.array([0.1, 0.9]), np.array([0.1, 0.9]))
    assert out[1] > out[0]


if __name__ == "__main__":
    test_degradations_deterministic()
    test_parse_prediction_and_conf()
    test_conformal_and_aurc()
    test_multiview_and_vca_scorer()
    print("[PASS] All unit tests passed!")
