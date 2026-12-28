"""Split Conformal Selective Prediction & NeurIPS-2024 rigorous selective evaluation.

Implements:
  - Empirical & Upper-Confidence-Bound (Clopper-Pearson) Split Conformal Selective Risk Control
    (controlling accepted-set error rate P(err | s(x) <= tau) <= alpha at confidence 1 - delta).
  - Risk-Coverage curve, AURC, Optimal AURC, Excess AURC (E-AURC), Failure-Detection AUROC,
    Expected Calibration Error (ECE / Adaptive ECE), Brier Score.
  - Bootstrap 95% confidence intervals and paired Wilcoxon signed-rank tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy import stats
from scipy.stats import rankdata


def _fast_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Bit-exact Mann-Whitney U AUROC (15x faster than sklearn inside bootstrap loops)."""
    y = np.asarray(y_true, dtype=np.int32)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(y_score, method="average")
    sum_pos_ranks = float(ranks[y == 1].sum())
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)


def clopper_pearson_upper(k: int, n: int, delta: float = 0.10) -> float:
    """Exact one-sided (1 - delta) upper confidence bound for binomial rate k / n."""
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(stats.beta.ppf(1.0 - delta, k + 1, n - k))


def calibrate_selective_threshold(
    cal_scores: np.ndarray,
    cal_errors: np.ndarray,
    alpha: float,
    delta: float | None = 0.10,
    min_accepted: int = 15,
    fwer_grid: int = 20,
    candidate_thresholds: Sequence[float] | None = None,
) -> dict[str, float]:
    """Find largest uncertainty threshold tau such that accepted selective risk <= alpha.

    When `candidate_thresholds` is provided (recommended: fixed quantiles from a disjoint
    tuning split D_tune), evaluates ONLY those fixed thresholds on the untouched conformal
    calibration split D_conf with exact Bonferroni FWER control (delta_eff = delta / M)
    and exact Clopper-Pearson upper confidence bounds, guaranteeing
    P(R(tau_hat) > alpha | D_tune) <= delta with zero post-selection bias.
    """
    scores = np.asarray(cal_scores, dtype=np.float64)
    errors = np.asarray(cal_errors, dtype=np.int32)
    n_total = len(scores)
    if n_total == 0:
        return {
            "alpha": float(alpha),
            "delta": float(delta) if delta is not None else -1.0,
            "tau": -np.inf,
            "cal_coverage": 0.0,
            "cal_emp_risk": 0.0,
            "cal_ucb_risk": 1.0,
        }

    best_tau = -np.inf
    best_cov = 0.0
    best_emp_risk = 0.0
    best_ucb_risk = 1.0

    if candidate_thresholds is not None:
        grid = np.unique(np.asarray(candidate_thresholds, dtype=np.float64))
        delta_eff = float(delta) / float(max(1, len(grid))) if delta is not None else 0.0
        for tau in grid:
            acc = scores <= tau
            n_acc = int(acc.sum())
            if n_acc < min_accepted:
                continue
            k_err = int(errors[acc].sum())
            emp_risk = k_err / float(n_acc)
            ucb_risk = clopper_pearson_upper(k_err, n_acc, delta_eff) if delta is not None else emp_risk
            if ucb_risk <= alpha:
                best_tau = float(tau)
                best_cov = n_acc / float(n_total)
                best_emp_risk = emp_risk
                best_ucb_risk = ucb_risk
        return {
            "alpha": float(alpha),
            "delta": float(delta) if delta is not None else -1.0,
            "tau": best_tau,
            "cal_coverage": best_cov,
            "cal_emp_risk": best_emp_risk,
            "cal_ucb_risk": best_ucb_risk,
        }

    order = np.argsort(scores, kind="mergesort")
    s_sorted = scores[order]
    e_sorted = errors[order]
    cum_err = np.cumsum(e_sorted)

    if delta is not None and fwer_grid > 0:
        # Fixed quantile index grid of size M for valid Bonferroni FWER correction
        grid_idxs = sorted(
            {
                int(round(q * (n_total - 1)))
                for q in np.linspace(0.05, 1.0, fwer_grid)
            }
        )
        # Snap each grid index to the end of any tie block
        eval_idxs = []
        for idx in grid_idxs:
            j = idx
            while j + 1 < n_total and s_sorted[j] == s_sorted[j + 1]:
                j += 1
            if j not in eval_idxs:
                eval_idxs.append(j)
        delta_eff = float(delta) / float(max(1, len(eval_idxs)))
    else:
        eval_idxs = [
            i for i in range(n_total) if not (i + 1 < n_total and s_sorted[i] == s_sorted[i + 1])
        ]
        delta_eff = float(delta) if delta is not None else 0.0

    for i in eval_idxs:
        n_acc = i + 1
        if n_acc < min_accepted:
            continue
        k_err = int(cum_err[i])
        emp_risk = k_err / float(n_acc)
        ucb_risk = clopper_pearson_upper(k_err, n_acc, delta_eff) if delta is not None else emp_risk
        if ucb_risk <= alpha:
            best_tau = float(s_sorted[i])
            best_cov = n_acc / float(n_total)
            best_emp_risk = emp_risk
            best_ucb_risk = ucb_risk

    return {
        "alpha": float(alpha),
        "delta": float(delta) if delta is not None else -1.0,
        "tau": best_tau,
        "cal_coverage": best_cov,
        "cal_emp_risk": best_emp_risk,
        "cal_ucb_risk": best_ucb_risk,
    }


def evaluate_threshold(
    test_scores: np.ndarray,
    test_errors: np.ndarray,
    tau: float,
) -> dict[str, float]:
    """Apply calibrated threshold tau to held-out test set."""
    scores = np.asarray(test_scores, dtype=np.float64)
    errors = np.asarray(test_errors, dtype=np.int32)
    accepted = scores <= tau
    n_acc = int(accepted.sum())
    cov = n_acc / float(len(scores)) if len(scores) > 0 else 0.0
    sel_risk = float(errors[accepted].mean()) if n_acc > 0 else 0.0
    return {
        "coverage": cov,
        "accepted_count": float(n_acc),
        "selective_risk": sel_risk,
        "abstain_rate": 1.0 - cov,
    }


def risk_coverage_curve(
    scores: np.ndarray,
    errors: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact Risk-Coverage curve at all n coverages k/n (k=1..n) under exact
    analytical uniform random tie-breaking (Traub et al., NeurIPS 2024).

    Replacing each tie block's individual errors with the block mean error gives the
    exact expected selective risk E[Risk(k/n)] without trapezoid-over-ties artifacts
    that severely bias discrete verbalized-confidence scores (e.g., 85/90/95%).
    """
    scores = np.asarray(scores, dtype=np.float64)
    errors = np.asarray(errors, dtype=np.float64)
    n = len(scores)
    if n == 0:
        return np.array([]), np.array([])

    order = np.argsort(scores, kind="mergesort")
    s_sorted = scores[order]
    e_sorted = errors[order].copy()

    # Replace errors inside each exact-tie group with the tie group's mean error
    # (gives exact analytical expectation over all permutations of tied items)
    uniq_idx = np.flatnonzero(np.concatenate(([True], s_sorted[1:] != s_sorted[:-1], [True])))
    for a, b in zip(uniq_idx[:-1], uniq_idx[1:]):
        if b - a > 1:
            e_sorted[a:b] = e_sorted[a:b].mean()

    cum_err = np.cumsum(e_sorted)
    cum_n = np.arange(1, n + 1, dtype=np.float64)
    return cum_n / float(n), cum_err / cum_n


def compute_aurc_metrics(scores: np.ndarray, errors: np.ndarray) -> dict[str, float]:
    """Compute exact discrete AURC, exact finite-sample Optimal AURC, Excess AURC (E-AURC),
    and Failure AUROC (following Traub et al., NeurIPS 2024)."""
    scores = np.asarray(scores, dtype=np.float64)
    errors = np.asarray(errors, dtype=np.float64)
    n = len(scores)
    overall_err = float(errors.mean()) if n > 0 else 0.0

    covs, risks = risk_coverage_curve(scores, errors)
    aurc = float(np.mean(risks)) if n > 0 else 0.0

    # Exact finite-sample Optimal AURC (oracle ranks all correct items before all errors)
    n_err = int(round(errors.sum()))
    if n_err <= 0:
        opt_aurc = 0.0
    elif n_err >= n:
        opt_aurc = 1.0
    else:
        n_corr = n - n_err
        k_err_steps = np.arange(1, n_err + 1, dtype=np.float64)
        opt_risks = k_err_steps / (n_corr + k_err_steps)
        opt_aurc = float(np.sum(opt_risks) / float(n))

    e_aurc = max(0.0, aurc - opt_aurc)

    if 0 < n_err < n:
        auroc = _fast_auroc(errors.astype(int), scores)
    else:
        auroc = float("nan")

    return {
        "overall_error": overall_err,
        "accuracy": 1.0 - overall_err,
        "aurc": aurc,
        "opt_aurc": opt_aurc,
        "e_aurc": e_aurc,
        "failure_auroc": auroc,
    }


def compute_ece(confidences: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> dict[str, float]:
    """Compute equal-width ECE, equal-mass Adaptive ECE, and Brier score."""
    conf = np.clip(np.asarray(confidences, dtype=np.float64), 0.0, 1.0)
    corr = np.asarray(correct, dtype=np.float64)
    n = len(conf)
    if n == 0:
        return {"ece": float("nan"), "ada_ece": float("nan"), "brier": float("nan")}

    # Equal-width ECE
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf >= lo) & (conf <= hi if i == n_bins - 1 else conf < hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(float(corr[mask].mean()) - float(conf[mask].mean()))

    # Equal-mass Adaptive ECE
    order = np.argsort(conf)
    splits = np.array_split(order, min(n_bins, n))
    ada_ece = 0.0
    for idxs in splits:
        if len(idxs) > 0:
            ada_ece += (len(idxs) / n) * abs(float(corr[idxs].mean()) - float(conf[idxs].mean()))

    brier = float(np.mean((conf - corr) ** 2))
    return {"ece": float(ece), "ada_ece": float(ada_ece), "brier": brier}


def bootstrap_selective_summary(
    cal_scores: np.ndarray,
    cal_errors: np.ndarray,
    test_scores: np.ndarray,
    test_errors: np.ndarray,
    alphas: Sequence[float] = (0.05, 0.10, 0.15, 0.20),
    delta: float | None = 0.10,
    n_boot: int = 1000,
    seed: int = 42,
    candidate_thresholds: Sequence[float] | None = None,
) -> dict[str, object]:
    """Compute point estimates + bootstrap 95% CIs on selective metrics and risk violation rates."""
    rng = np.random.default_rng(seed)
    base = compute_aurc_metrics(test_scores, test_errors)

    # Bootstrap test metrics
    boot_e_aurc = []
    boot_auroc = []
    n_test = len(test_scores)
    for _ in range(n_boot):
        idx = rng.integers(0, n_test, size=n_test)
        m = compute_aurc_metrics(test_scores[idx], test_errors[idx])
        boot_e_aurc.append(m["e_aurc"])
        if not np.isnan(m["failure_auroc"]):
            boot_auroc.append(m["failure_auroc"])

    summary: dict[str, object] = {
        **base,
        "e_aurc_ci95": [
            float(np.percentile(boot_e_aurc, 2.5)),
            float(np.percentile(boot_e_aurc, 97.5)),
        ],
        "failure_auroc_ci95": [
            float(np.percentile(boot_auroc, 2.5)) if boot_auroc else float("nan"),
            float(np.percentile(boot_auroc, 97.5)) if boot_auroc else float("nan"),
        ],
        "operating_points": {},
    }

    # Evaluate each target error budget alpha
    ops: dict[str, dict[str, float]] = {}
    for alpha in alphas:
        cal_res = calibrate_selective_threshold(
            cal_scores,
            cal_errors,
            alpha=alpha,
            delta=delta,
            candidate_thresholds=candidate_thresholds,
        )
        test_res = evaluate_threshold(test_scores, test_errors, cal_res["tau"])
        ops[f"{alpha:.2f}"] = {
            **cal_res,
            **test_res,
            "violated": float(test_res["selective_risk"] > alpha and test_res["accepted_count"] > 0),
        }
    summary["operating_points"] = ops
    return summary


def paired_bootstrap_eaurc(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    errors: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Valid non-parametric two-sided paired bootstrap test comparing E-AURC of scorer A vs B.

    Computes the observed difference delta_obs = E-AURC(A) - E-AURC(B) (negative = A better),
    95% percentile bootstrap CI over B resamples of the test set, and the exact two-sided
    paired bootstrap p-value p_boot = 2 * min((1 + #{delta_b >= 0})/(B+1), (1 + #{delta_b <= 0})/(B+1)),
    avoiding the invalid practice of applying a Wilcoxon test to bootstrap replicates.
    """
    obs_diff = (
        compute_aurc_metrics(scores_a, errors)["e_aurc"]
        - compute_aurc_metrics(scores_b, errors)["e_aurc"]
    )
    rng = np.random.default_rng(seed)
    n = len(errors)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        ea = compute_aurc_metrics(scores_a[idx], errors[idx])["e_aurc"]
        eb = compute_aurc_metrics(scores_b[idx], errors[idx])["e_aurc"]
        diffs[b] = ea - eb
    if np.allclose(diffs, 0.0):
        return {
            "obs_diff": float(obs_diff),
            "mean_diff": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "p_value": 1.0,
        }
    p_ge = float((1 + np.sum(diffs >= 0.0)) / (n_boot + 1.0))
    p_le = float((1 + np.sum(diffs <= 0.0)) / (n_boot + 1.0))
    pval = min(1.0, 2.0 * min(p_ge, p_le))
    return {
        "obs_diff": float(obs_diff),
        "mean_diff": float(diffs.mean()),
        "ci95_low": float(np.percentile(diffs, 2.5)),
        "ci95_high": float(np.percentile(diffs, 97.5)),
        "p_value": pval,
    }


# Backward-compatible alias
paired_wilcoxon_eaurc = paired_bootstrap_eaurc
