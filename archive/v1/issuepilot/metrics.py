"""Evaluation metrics: classification, ordinal, calibration, and selective prediction.

All functions take plain numpy arrays so they apply equally to transformer outputs and to
scikit-learn baselines.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)


def present_labels(y: np.ndarray, pred: np.ndarray) -> List[int]:
    """Classes that occur in the truth or the predictions of this split.

    Macro-F1 over *all* classes would give F1=0 to a class absent from both (e.g. no 'critical'
    issue in an unseen repository), capping the score and making splits incomparable. A class
    that is predicted but absent still counts (its false positives are real errors)."""
    return sorted(set(np.asarray(y).tolist()) | set(np.asarray(pred).tolist()))


def macro_f1(y, pred) -> float:
    return float(f1_score(y, pred, labels=present_labels(y, pred), average="macro", zero_division=0))


def classification_metrics(y: np.ndarray, pred: np.ndarray, classes: Sequence[str]) -> dict:
    labels = list(range(len(classes)))
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=labels, average=None, zero_division=0)
    present = present_labels(y, pred)
    return {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=present, average="macro", zero_division=0)),
        "macro_f1_all_classes": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
        "classes_present": [classes[i] for i in present],
        "weighted_f1": float(f1_score(y, pred, labels=labels, average="weighted", zero_division=0)),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                      for i, c in enumerate(classes)},
        "confusion_matrix": confusion_matrix(y, pred, labels=labels).tolist(),
    }


def bootstrap_ci(y: np.ndarray, pred: np.ndarray, metric: str = "macro_f1", n_boot: int = 1000,
                 seed: int = 0, num_classes: Optional[int] = None, alpha: float = 0.05) -> List[float]:
    """Percentile bootstrap CI over examples. Small test sets give wide intervals — report them.

    Note: examples from the same repository are correlated, so per-example resampling
    understates uncertainty for cross-repository claims (see `repo_bootstrap_ci`).
    """
    if len(y) == 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    labels = present_labels(y, pred)  # fixed to the full sample's classes
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if metric == "accuracy":
            vals.append(accuracy_score(y[i], pred[i]))
        else:
            vals.append(f1_score(y[i], pred[i], labels=labels, average="macro", zero_division=0))
    return [float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))]


def repo_bootstrap_ci(y, pred, groups, n_boot: int = 1000, seed: int = 0, num_classes: Optional[int] = None,
                      alpha: float = 0.05) -> List[float]:
    """Cluster bootstrap: resample *repositories*, the unit we want to generalise over."""
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    if len(uniq) < 2:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    by_g = {g: np.where(groups == g)[0] for g in uniq}
    labels = present_labels(y, pred)
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([by_g[g] for g in rng.choice(uniq, len(uniq))])
        vals.append(f1_score(y[idx], pred[idx], labels=labels, average="macro", zero_division=0))
    return [float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))]


# ------------------------------------------------------------------------------- ordinal
def ordinal_metrics(y: np.ndarray, pred: np.ndarray, classes: Sequence[str],
                    high_levels: Sequence[str] = ("high", "critical")) -> dict:
    """Metrics that respect the order low < medium < high < critical.

    * MAE in levels: predicting 'low' for 'critical' costs 3, 'high' costs 1.
    * Quadratic weighted kappa: agreement beyond chance with quadratic distance penalty.
    * High-priority miss rate: of the issues that really are high/critical, the fraction the
      model places below 'high'. This is the operationally dangerous error.
    * Under-prioritisation rate: fraction of all issues predicted at a lower level than true.
    """
    high_ids = [classes.index(h) for h in high_levels if h in classes]
    is_high = np.isin(y, high_ids)
    pred_high = np.isin(pred, high_ids)
    out = {
        "mae_levels": float(np.mean(np.abs(y - pred))) if len(y) else float("nan"),
        "off_by_2plus_rate": float(np.mean(np.abs(y - pred) >= 2)) if len(y) else float("nan"),
        "quadratic_kappa": (float(cohen_kappa_score(y, pred, labels=list(range(len(classes))), weights="quadratic"))
                            if len(np.unique(y)) > 1 else float("nan")),
        "under_prioritization_rate": float(np.mean(pred < y)) if len(y) else float("nan"),
        "high_priority_support": int(is_high.sum()),
        "high_priority_miss_rate": float(np.mean(~pred_high[is_high])) if is_high.any() else float("nan"),
        "high_priority_precision": float(np.mean(is_high[pred_high])) if pred_high.any() else float("nan"),
    }
    return out


# ------------------------------------------------------------------------------- calibration
def expected_calibration_error(probs: np.ndarray, y: np.ndarray, n_bins: int = 15,
                               pred: Optional[np.ndarray] = None) -> dict:
    """Top-label ECE: |accuracy - confidence| averaged over equal-width confidence bins,
    weighted by bin size. Also returns the per-bin data for a reliability diagram.
    `pred` overrides argmax (CORAL heads predict by counting exceeded thresholds)."""
    pred = probs.argmax(1) if pred is None else pred
    conf = probs[np.arange(len(pred)), pred]
    correct = (pred == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    bins = []
    ece = mce = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            gap = abs(correct[m].mean() - conf[m].mean())
            ece += m.mean() * gap
            mce = max(mce, gap)
            bins.append({"lo": float(lo), "hi": float(hi), "count": int(m.sum()),
                         "accuracy": float(correct[m].mean()), "confidence": float(conf[m].mean())})
    nll = float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1)))) if len(y) else float("nan")
    onehot = np.eye(probs.shape[1])[y]
    brier = float(np.mean(np.sum((probs - onehot) ** 2, 1))) if len(y) else float("nan")
    return {"ece": float(ece), "mce": float(mce), "nll": nll, "brier": brier, "bins": bins}


# ------------------------------------------------------------------------------- selective prediction
def selective_prediction(probs: np.ndarray, y: np.ndarray, pred: Optional[np.ndarray] = None,
                         thresholds: Sequence[float] = (0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95),
                         target_coverages: Sequence[float] = (0.5, 0.7, 0.8, 0.9, 1.0)) -> dict:
    """Coverage vs accuracy when the model abstains below a confidence threshold.

    The risk-coverage curve sorts examples by confidence; AURC (area under it) summarises how
    well confidence ranks correct above incorrect predictions (lower is better).
    """
    if len(y) == 0:
        return {}
    pred = probs.argmax(1) if pred is None else pred
    conf = probs[np.arange(len(pred)), pred]
    correct = (pred == y).astype(float)
    order = np.argsort(-conf, kind="stable")
    cum_acc = np.cumsum(correct[order]) / np.arange(1, len(y) + 1)
    coverage = np.arange(1, len(y) + 1) / len(y)
    aurc = float(np.mean(1 - cum_acc))
    by_threshold = []
    for t in thresholds:
        m = conf >= t
        by_threshold.append({"threshold": float(t), "coverage": float(m.mean()),
                             "accuracy": float(correct[m].mean()) if m.any() else float("nan")})
    at_cov = {}
    for c in target_coverages:
        k = max(1, int(round(c * len(y))))
        at_cov[f"acc@cov{int(c * 100)}"] = float(cum_acc[k - 1])
    # Downsample the curve for storage/plotting.
    step = max(1, len(y) // 200)
    return {"aurc": aurc, "by_threshold": by_threshold, **at_cov,
            "curve": {"coverage": coverage[::step].tolist(), "accuracy": cum_acc[::step].tolist()}}


def threshold_for_accuracy(probs: np.ndarray, y: np.ndarray, target_acc: float,
                           pred: Optional[np.ndarray] = None, min_retained: int = 20) -> Optional[float]:
    """Smallest confidence threshold whose retained set reaches `target_acc` on *validation* data.
    Used to pick an abstention threshold for deployment without touching the test set."""
    pred = probs.argmax(1) if pred is None else pred
    conf = probs[np.arange(len(pred)), pred]
    correct = pred == y
    for t in np.unique(np.round(conf, 3)):
        m = conf >= t
        if m.sum() >= min_retained and correct[m].mean() >= target_acc:
            return float(t)
    return None


def evaluate_task(probs: np.ndarray, y: np.ndarray, classes: Sequence[str], pred: Optional[np.ndarray] = None,
                  ordinal: bool = False, groups: Optional[Sequence[str]] = None, n_boot: int = 1000) -> dict:
    pred = probs.argmax(1) if pred is None else pred
    out = classification_metrics(y, pred, classes)
    out["macro_f1_ci95"] = bootstrap_ci(y, pred, "macro_f1", n_boot=n_boot, num_classes=len(classes))
    if groups is not None and len(set(groups)) > 1:
        out["macro_f1_ci95_repo_cluster"] = repo_bootstrap_ci(y, pred, groups, n_boot=n_boot, num_classes=len(classes))
        g_arr = np.asarray(groups)
        out["per_repo_macro_f1"] = {g: macro_f1(y[g_arr == g], pred[g_arr == g]) for g in sorted(set(groups))}
    out["calibration"] = expected_calibration_error(probs, y, pred=pred)
    out["selective"] = selective_prediction(probs, y, pred)
    if ordinal:
        out["ordinal"] = ordinal_metrics(y, pred, list(classes))
    return out
