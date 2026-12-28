"""Training-free uncertainty & nonconformity estimators for VCA-Inspect.

Higher uncertainty score s(x) ALWAYS means MORE uncertain (higher priority to abstain).
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import rankdata

from .schemas import InferenceRecord


def _prob_vector(probs: dict[str, float], letters: Sequence[str]) -> np.ndarray:
    vec = np.array([max(float(probs.get(k, 0.0)), 1e-12) for k in letters], dtype=np.float64)
    total = vec.sum()
    if total <= 0:
        return np.full(len(letters), 1.0 / len(letters), dtype=np.float64)
    return vec / total


def compute_single_view_scores(rec: InferenceRecord, letters: Sequence[str]) -> dict[str, float]:
    """Extract scalar uncertainty scores (higher = more uncertain) from a single view record."""
    p = _prob_vector(rec.option_probs, letters)
    sorted_p = np.sort(p)[::-1]
    top1 = float(sorted_p[0])
    top2 = float(sorted_p[1]) if len(sorted_p) > 1 else 0.0
    margin = top1 - top2
    norm_ent = float(-np.sum(p * np.log(p)) / math.log(max(len(letters), 2)))

    verb_u = (
        float(1.0 - np.clip(rec.verbalized_conf, 0.0, 1.0))
        if rec.verbalized_conf is not None
        else float("nan")
    )

    return {
        "u_msp": float(1.0 - top1),
        "u_margin": float(1.0 - margin),
        "u_entropy": norm_ent,
        "u_verbalized": verb_u,
    }


def compute_multiview_uncertainty(
    views: Sequence[InferenceRecord],
    letters: Sequence[str],
) -> dict[str, float]:
    """Compute visual-perturbation instability (VCA-Vis) and multi-view mean probabilities.

    Combines:
      1. Discrete prediction disagreement vs. original view (`u_disagree`)
      2. Mean Jensen-Shannon divergence between perturbed view distributions and original (`u_jsd`)
      3. Mean entropy of the ensemble-averaged probability distribution (`u_ens_entropy`)
      4. Ensemble probability margin (`u_ens_margin`)
    """
    if not views:
        raise ValueError("views must be non-empty")

    orig = next((v for v in views if v.view_id == "orig"), views[0])
    orig_p = _prob_vector(orig.option_probs, letters)
    orig_pred = orig.pred_letter or letters[int(np.argmax(orig_p))]

    all_p = np.stack([_prob_vector(v.option_probs, letters) for v in views], axis=0)
    mean_p = np.mean(all_p, axis=0)
    mean_p = mean_p / mean_p.sum()

    # Disagreement across non-orig views (or all views if only 1)
    other_views = [v for v in views if v.view_id != orig.view_id] or list(views)
    disagreements = []
    jsds = []
    for v in other_views:
        vp = _prob_vector(v.option_probs, letters)
        vpred = v.pred_letter or letters[int(np.argmax(vp))]
        disagreements.append(0.0 if vpred == orig_pred else 1.0)
        # jensenshannon returns sqrt(JSD) in [0, sqrt(ln 2)] with base=2 -> [0, 1]
        jsd_val = float(jensenshannon(orig_p, vp, base=2.0))
        jsds.append(0.0 if np.isnan(jsd_val) else jsd_val)

    u_disagree = float(np.mean(disagreements))
    u_jsd = float(np.mean(jsds))
    # Composite visual instability score in [0, 1]
    u_vis = 0.5 * u_disagree + 0.5 * u_jsd

    # Ensemble-averaged predictive uncertainty
    sorted_mp = np.sort(mean_p)[::-1]
    ens_margin = float(sorted_mp[0] - (sorted_mp[1] if len(sorted_mp) > 1 else 0.0))
    ens_ent = float(-np.sum(mean_p * np.log(np.clip(mean_p, 1e-12, 1.0))) / math.log(max(len(letters), 2)))

    single = compute_single_view_scores(orig, letters)
    return {
        **single,
        "u_disagree": u_disagree,
        "u_jsd": u_jsd,
        "u_vis": u_vis,
        "u_ens_msp": float(1.0 - sorted_mp[0]),
        "u_ens_margin": float(1.0 - ens_margin),
        "u_ens_entropy": ens_ent,
        "ens_pred_idx": float(int(np.argmax(mean_p))),
        "orig_pred_idx": float(letters.index(orig_pred)) if orig_pred in letters else -1.0,
    }


class VCAInspectScorer:
    """Calibration-fitted hybrid uncertainty scorer fusing logit margin + visual consistency.

    Fits monotone percentile/rank normalization parameters strictly on the calibration
    set so `u_logit` and `u_vis` live on comparable [0, 1] scales without test leakage.
    """

    def __init__(self, weight_logit: float = 0.5) -> None:
        self.weight_logit = float(weight_logit)
        self._cal_logit_sorted: np.ndarray | None = None
        self._cal_vis_sorted: np.ndarray | None = None

    def fit(
        self,
        cal_u_logit: np.ndarray,
        cal_u_vis: np.ndarray,
        cal_errors: np.ndarray | None = None,
        grid: Sequence[float] = (0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0),
    ) -> "VCAInspectScorer":
        """Fit empirical CDF anchors and optionally select fusion weight `w` on calibration set."""
        cal_u_logit = np.asarray(cal_u_logit, dtype=np.float64)
        cal_u_vis = np.asarray(cal_u_vis, dtype=np.float64)
        self._cal_logit_sorted = np.sort(cal_u_logit)
        self._cal_vis_sorted = np.sort(cal_u_vis)

        if cal_errors is not None:
            # Select weight maximizing calibration failure-detection AUROC using identical right-continuous ECDF
            from sklearn.metrics import roc_auc_score

            cal_errors = np.asarray(cal_errors, dtype=np.int32)
            if 0 < cal_errors.sum() < len(cal_errors):
                r_logit = self._ecdf(cal_u_logit, self._cal_logit_sorted)
                r_vis = self._ecdf(cal_u_vis, self._cal_vis_sorted)
                best_w = self.weight_logit
                best_auc = -1.0
                for w in grid:
                    s = w * r_logit + (1.0 - w) * r_vis
                    auc = float(roc_auc_score(cal_errors, s))
                    if auc > best_auc:
                        best_auc = auc
                        best_w = float(w)
                self.weight_logit = best_w
        return self

    def _ecdf(self, x: np.ndarray, ref_sorted: np.ndarray) -> np.ndarray:
        return np.searchsorted(ref_sorted, x, side="right") / float(len(ref_sorted))

    def score(self, u_logit: np.ndarray, u_vis: np.ndarray) -> np.ndarray:
        if self._cal_logit_sorted is None or self._cal_vis_sorted is None:
            raise RuntimeError("VCAInspectScorer must be fit() on calibration data before score().")
        u_logit = np.asarray(u_logit, dtype=np.float64)
        u_vis = np.asarray(u_vis, dtype=np.float64)
        r_logit = self._ecdf(u_logit, self._cal_logit_sorted)
        r_vis = self._ecdf(u_vis, self._cal_vis_sorted)
        return self.weight_logit * r_logit + (1.0 - self.weight_logit) * r_vis
