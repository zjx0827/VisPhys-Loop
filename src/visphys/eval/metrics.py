"""Evaluation metrics, calibration, paired bootstrap CIs, and McNemar tests."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

from visphys.types import DIAGNOSTIC_CLASSES


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == y_true).astype(np.float32)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (conf >= bins[i]) & (conf < bins[i + 1] if i < n_bins - 1 else conf <= bins[i + 1])
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(acc[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def compute_brier(probs: np.ndarray, y_true: np.ndarray) -> float:
    n_c = probs.shape[1]
    onehot = np.eye(n_c, dtype=np.float32)[y_true]
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def risk_coverage_auc(probs: np.ndarray, y_true: np.ndarray, suff_probs: np.ndarray | None = None) -> float:
    """Area under risk-coverage curve (lower is better; evaluates selective prediction)."""
    score = probs.max(axis=1) if suff_probs is None else (0.5 * probs.max(axis=1) + 0.5 * suff_probs)
    pred = probs.argmax(axis=1)
    err = (pred != y_true).astype(np.float32)
    order = np.argsort(-score)
    sorted_err = err[order]
    risks = np.cumsum(sorted_err) / np.arange(1, len(sorted_err) + 1)
    return float(np.mean(risks))


def evaluate_vpost_predictions(
    probs: np.ndarray,
    y_true: np.ndarray,
    pair_ids: list[str] | None = None,
    suff_probs: np.ndarray | None = None,
) -> dict[str, Any]:
    y_pred = probs.argmax(axis=1)
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    acc = float(np.mean(y_pred == y_true))

    # Benign vs Jam balanced accuracy
    b_idx = DIAGNOSTIC_CLASSES.index("BENIGN_CONTACT_PROGRESS")
    j_idx = DIAGNOSTIC_CLASSES.index("GEOMETRIC_JAM")
    bj_mask = (y_true == b_idx) | (y_true == j_idx)
    if np.any(bj_mask):
        bj_bal_acc = float(balanced_accuracy_score(y_true[bj_mask], y_pred[bj_mask]))
        # False intervention: BENIGN predicted as failure (not VALID/BENIGN)
        benign_mask = y_true == b_idx
        false_interv = float(np.mean(~np.isin(y_pred[benign_mask], [0, b_idx]))) if np.any(benign_mask) else 0.0
        jam_mask = y_true == j_idx
        missed_jam = float(np.mean(np.isin(y_pred[jam_mask], [0, b_idx]))) if np.any(jam_mask) else 0.0
    else:
        bj_bal_acc, false_interv, missed_jam = 0.0, 0.0, 0.0

    # Matched-pair accuracy (both variants of pair_id predicted accurately)
    pair_acc = None
    if pair_ids is not None:
        by_pair: dict[str, list[bool]] = {}
        for pid, yt, yp in zip(pair_ids, y_true, y_pred):
            if pid:
                by_pair.setdefault(pid, []).append(bool(yt == yp))
        multi = [all(v) for v in by_pair.values() if len(v) >= 2]
        if multi:
            pair_acc = float(np.mean(multi))

    return {
        "macro_f1": round(macro_f1, 4),
        "accuracy": round(acc, 4),
        "matched_pair_acc": round(pair_acc, 4) if pair_acc is not None else None,
        "benign_vs_jam_bal_acc": round(bj_bal_acc, 4),
        "false_intervention_rate": round(false_interv, 4),
        "missed_jam_rate": round(missed_jam, 4),
        "ece": round(compute_ece(probs, y_true), 4),
        "brier": round(compute_brier(probs, y_true), 4),
        "risk_coverage_aurc": round(risk_coverage_auc(probs, y_true, suff_probs), 4),
    }


def paired_bootstrap_ci(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Scene-grouped paired bootstrap 95% CI for difference (scores_a - scores_b)."""
    rng = np.random.default_rng(seed)
    n = len(scores_a)
    diffs = np.empty(n_boot, dtype=np.float64)
    diff_vec = scores_a.astype(np.float64) - scores_b.astype(np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[i] = diff_vec[idx].mean()
    return {
        "mean_diff": round(float(diff_vec.mean()), 4),
        "ci_low": round(float(np.percentile(diffs, 2.5)), 4),
        "ci_high": round(float(np.percentile(diffs, 97.5)), 4),
    }


def mcnemar_pvalue(correct_a: np.ndarray, correct_b: np.ndarray) -> float:
    """Exact two-sided McNemar test on paired binary outcomes."""
    n10 = int(np.sum((correct_a == 1) & (correct_b == 0)))
    n01 = int(np.sum((correct_a == 0) & (correct_b == 1)))
    if n10 + n01 == 0:
        return 1.0
    return float(binomtest(min(n10, n01), n10 + n01, 0.5).pvalue)
