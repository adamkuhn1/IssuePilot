"""Metrics, confidence calibration and abstention thresholds (NumPy/SciPy only).

Used identically for TF-IDF baselines and transformers: everything starts from a matrix of
logits (for logistic regression, log-probabilities) and integer labels.

Protocol (enforced by `evaluate_predictions`):
* the temperature and the abstention thresholds are fitted on the *repository-disjoint*
  validation split (`val_repo`) only, then applied unchanged to every other split;
* macro-F1 averages over the classes present in a split, so a split without any 'critical'
  issue is not capped at 0.75.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from .repos import PRIORITY_CLASSES


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def macro_f1(y: np.ndarray, pred: np.ndarray) -> float:
    present = sorted(set(y.tolist()) | set(pred.tolist()))
    return float(f1_score(y, pred, labels=present, average="macro", zero_division=0))


def classification_metrics(y: np.ndarray, pred: np.ndarray, classes: Sequence[str]) -> dict:
    labels = list(range(len(classes)))
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=labels, average=None, zero_division=0)
    return {
        "n": int(len(y)), "accuracy": float(np.mean(y == pred)), "macro_f1": macro_f1(y, pred),
        "weighted_f1": float(f1_score(y, pred, labels=labels, average="weighted", zero_division=0)),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                      for i, c in enumerate(classes)},
        "confusion": confusion_matrix(y, pred, labels=labels).tolist(),
    }


def bootstrap_ci(y: np.ndarray, pred: np.ndarray, groups: Optional[np.ndarray] = None,
                 n_boot: int = 1000, seed: int = 0) -> list:
    """95% CI of macro-F1. With `groups` (repository per issue) whole repositories are
    resampled, which is the honest CI for "how would this do on a new repository"."""
    rng = np.random.default_rng(seed)
    if groups is None:
        idx_sets = [rng.integers(0, len(y), len(y)) for _ in range(n_boot)]
    else:
        members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
        idx_sets = [np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
                    for _ in range(n_boot)]
    vals = [macro_f1(y[i], pred[i]) for i in idx_sets]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


# ----------------------------------------------------------------------------- calibration
def expected_calibration_error(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> dict:
    """Average |accuracy - confidence| over confidence bins, weighted by bin size."""
    pred, conf = probs.argmax(1), probs.max(1)
    correct = (pred == y).astype(float)
    ece, bins = 0.0, []
    for lo, hi in zip(np.linspace(0, 1, n_bins + 1)[:-1], np.linspace(0, 1, n_bins + 1)[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
            bins.append({"confidence": float(conf[m].mean()), "accuracy": float(correct[m].mean()), "count": int(m.sum())})
    return {"ece": float(ece), "bins": bins}


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Temperature scaling (Guo et al., 2017): one scalar T that minimises validation
    negative log-likelihood. Dividing logits by T > 1 softens over-confident probabilities
    without changing any prediction (argmax is unchanged)."""
    if len(y) < 10:
        return 1.0

    def nll(log_t: float) -> float:
        p = softmax(logits, np.exp(log_t))
        return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0))))

    return float(np.exp(minimize_scalar(nll, bounds=(np.log(0.05), np.log(20.0)), method="bounded").x))


# ----------------------------------------------------------------------------- abstention
def choose_thresholds(probs: np.ndarray, y: np.ndarray, target_precision: float = 0.95,
                      min_accepted: int = 30) -> Dict[int, float]:
    """Per-class confidence thresholds: for each predicted class, the lowest threshold whose
    accepted predictions reach `target_precision` on this (validation) data. A class that
    never reaches the target gets threshold > 1, i.e. it is never applied automatically."""
    pred, conf = probs.argmax(1), probs.max(1)
    thresholds = {}
    for c in range(probs.shape[1]):
        order = np.argsort(-conf[pred == c])
        conf_c, correct_c = conf[pred == c][order], (y[pred == c] == c)[order]
        precision = np.cumsum(correct_c) / np.arange(1, len(correct_c) + 1)
        ok = np.flatnonzero((precision >= target_precision) & (np.arange(1, len(conf_c) + 1) >= min_accepted))
        thresholds[c] = float(conf_c[ok.max()]) if len(ok) else 1.01
    return thresholds


def selective_metrics(probs: np.ndarray, y: np.ndarray, thresholds: Dict[int, float],
                      classes: Sequence[str]) -> dict:
    """What happens if we only act on predictions above their class threshold."""
    pred, conf = probs.argmax(1), probs.max(1)
    accept = conf >= np.array([thresholds[int(c)] for c in pred])
    per_class = {}
    for i, c in enumerate(classes):
        m = accept & (pred == i)
        per_class[c] = {"accepted": int(m.sum()), "precision": float(np.mean(y[m] == i)) if m.any() else None}
    return {"coverage": float(accept.mean()), "n_accepted": int(accept.sum()),
            "accuracy_accepted": float(np.mean(pred[accept] == y[accept])) if accept.any() else None,
            "per_class": per_class}


def coverage_curve(probs: np.ndarray, y: np.ndarray, points=(1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.3)) -> list:
    """Accuracy of the most confident X% of predictions, for X in `points`."""
    order = np.argsort(-probs.max(1))
    correct = (probs.argmax(1) == y)[order]
    return [{"coverage": c, "accuracy": float(correct[:max(1, int(round(c * len(y))))].mean())} for c in points]


# ----------------------------------------------------------------------------- priority
def priority_metrics(y: np.ndarray, pred: np.ndarray, probs: np.ndarray, classes: Sequence[str]) -> dict:
    """Extra metrics for priority. For the 4-level scale (low<medium<high<critical) the ordinal
    error matters (low-for-critical is worse than high-for-critical). Every model is also
    scored on the simpler question "is this elevated (high/critical) or normal?"."""
    out = {}
    if list(classes) == PRIORITY_CLASSES:
        out["mae_levels"] = float(np.mean(np.abs(y - pred)))
        out["off_by_2plus"] = float(np.mean(np.abs(y - pred) >= 2))
        out["under_prioritised"] = float(np.mean(pred < y))
        is_elev, p_elev = y >= 2, probs[:, 2:].sum(1)
    else:  # dedicated 2-level model: classes ["normal", "elevated"]
        is_elev, p_elev = y == 1, probs[:, 1]
    pred_elev = p_elev >= 0.5
    tp = int((is_elev & pred_elev).sum())
    out["elevated"] = {
        "support": int(is_elev.sum()),
        "recall": tp / max(1, int(is_elev.sum())),           # high/critical issues we flag
        "precision": tp / max(1, int(pred_elev.sum())),      # flags that are right
        "macro_f1_2level": macro_f1(is_elev.astype(int), pred_elev.astype(int)),
    }
    return out


# ----------------------------------------------------------------------------- one run
def evaluate_predictions(logits: Dict[str, np.ndarray], labels: Dict[str, np.ndarray], repos: Dict[str, np.ndarray],
                         classes: Sequence[str], task: str, calibration_split: str = "val_repo",
                         targets=(0.90, 0.95)) -> dict:
    """Full evaluation of one task of one run. Fits T and thresholds on `calibration_split`."""
    T = fit_temperature(logits[calibration_split], labels[calibration_split])
    val_probs = softmax(logits[calibration_split], T)
    thresholds = {f"precision_{int(t * 100)}": choose_thresholds(val_probs, labels[calibration_split], t)
                  for t in targets}
    out = {"classes": list(classes), "temperature": T,
           "thresholds": {k: {classes[c]: v for c, v in th.items()} for k, th in thresholds.items()}, "splits": {}}
    for split, lg in logits.items():
        y, raw, cal = labels[split], softmax(lg), softmax(lg, T)
        pred = lg.argmax(1)
        r = classification_metrics(y, pred, classes)
        r["macro_f1_ci"] = bootstrap_ci(y, pred)
        r["macro_f1_ci_by_repo"] = bootstrap_ci(y, pred, repos[split]) if len(set(repos[split])) > 2 else None
        r["per_repo_macro_f1"] = {g: macro_f1(y[repos[split] == g], pred[repos[split] == g])
                                  for g in sorted(set(repos[split]))}
        r["ece_raw"] = expected_calibration_error(raw, y)["ece"]
        r["calibration"] = expected_calibration_error(cal, y)
        r["coverage_curve"] = coverage_curve(cal, y)
        r["selective"] = {k: selective_metrics(cal, y, th, classes) for k, th in thresholds.items()}
        if task == "priority":
            r["priority"] = priority_metrics(y, pred, cal, classes)
        out["splits"][split] = r
    return out


# ----------------------------------------------------------------------------- comparison tables
def results_table(runs_dir, task: str = "type", names: Optional[Sequence[str]] = None):
    """One row per completed V2 run: development metrics for `task` (test_final never appears)."""
    import json
    from pathlib import Path

    import pandas as pd

    rows = []
    for d in sorted(Path(runs_dir).iterdir()):
        if names is not None and d.name not in names:
            continue
        if not (d / "metrics.json").exists() or (d / "status").read_text() != "completed":
            continue
        m = json.loads((d / "metrics.json").read_text())
        if task not in m["tasks"]:
            continue
        sp = m["tasks"][task]["splits"]
        row = {"run": d.name, **{f"{s}_f1": sp[s]["macro_f1"] for s in sp}}
        for s in ("val_repo", "dev_unseen"):
            if s in sp:
                sel = sp[s]["selective"].get("precision_95", {})
                row[f"{s}_ece"] = sp[s]["calibration"]["ece"]
                row[f"{s}_cov@p95"], row[f"{s}_acc@p95"] = sel.get("coverage"), sel.get("accuracy_accepted")
                if task == "priority":
                    row[f"{s}_elevated_recall"] = sp[s]["priority"]["elevated"]["recall"]
        res = m.get("resources", {})
        row["train_min"], row["trainable_M"] = res.get("train_minutes"), (res.get("trainable") or 0) / 1e6
        rows.append(row)
    return pd.DataFrame(rows).set_index("run") if rows else pd.DataFrame()


def v1_results_table(v1_runs_dir, task: str = "type"):
    """Completed v1 runs, read-only, with v1 split names mapped to V2 names. v1 trained on the
    V2 validation/final-test repositories, so only dev_unseen is comparable with V2 runs."""
    import json
    from pathlib import Path

    import pandas as pd

    rename = {"val": "val_iid", "test_unseen_repo": "dev_unseen"}
    rows = []
    for d in sorted(Path(v1_runs_dir).glob("*__*")):
        if not (d / "metrics.json").exists():
            continue
        m = json.loads((d / "metrics.json").read_text())
        if task not in m.get("tasks", {}):
            continue
        rows.append({"run": d.name, **{f"{rename.get(s, s)}_f1": r["macro_f1"] for s, r in m["tasks"][task].items()
                                        if isinstance(r, dict) and "macro_f1" in r}})
    return pd.DataFrame(rows).set_index("run") if rows else pd.DataFrame()
