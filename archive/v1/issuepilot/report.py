"""Result visualisation and error analysis for completed runs."""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd

from .calibration import apply_temperature
from .tracking import Registry, read_json


def load_predictions(runs_dir: Path, run_id: str) -> dict:
    p = Path(runs_dir) / run_id / "predictions.npz"
    return dict(np.load(p, allow_pickle=False))


def comparison_table(runs_dir: Path, task: str, split: str = "test_iid", sort_by: str = "macro_f1") -> pd.DataFrame:
    t = Registry(runs_dir).results_table()
    if t.empty:
        return t
    t = t[(t["task"] == task) & (t["split"] == split)]
    cols = ["name", "model", "strategy", "tasks", "head", "n", "accuracy", "macro_f1", "macro_f1_ci_lo", "macro_f1_ci_hi",
            "weighted_f1", "ece_raw", "ece_calibrated", "aurc", "mae_levels", "high_miss_rate", "qwk", "train_minutes",
            "trainable_params", "peak_gpu_gb", "ms_per_example"]
    return t[[c for c in cols if c in t]].sort_values(sort_by, ascending=False).reset_index(drop=True)


def generalisation_table(runs_dir: Path, task: str) -> pd.DataFrame:
    """Macro-F1 per run across in-distribution, temporal, and unseen-repository test sets."""
    t = Registry(runs_dir).results_table()
    if t.empty:
        return t
    t = t[t["task"] == task]
    return t.pivot_table(index="name", columns="split", values="macro_f1").reindex(
        columns=[c for c in ["val", "test_iid", "test_temporal", "test_unseen_repo"] if c in set(t["split"])])


def plot_confusion(metrics: dict, task: str, split: str, ax=None, normalize: bool = True):
    import matplotlib.pyplot as plt

    r = metrics["tasks"][task][split]
    cm = np.array(r["confusion_matrix"], dtype=float)
    classes = metrics["classes"][task]
    if normalize:
        cm = cm / np.clip(cm.sum(1, keepdims=True), 1, None)
    ax = ax or plt.subplots(figsize=(4.5, 4))[1]
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cm[i, j]:.2f}" if normalize else int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > 0.5 * cm.max() else "black", fontsize=9)
    ax.set_xticks(range(len(classes)), classes, rotation=30)
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"{task} / {split}")
    return ax


def plot_reliability(metrics: dict, task: str, split: str, ax=None):
    """Reliability diagram before and after temperature scaling."""
    import matplotlib.pyplot as plt

    r = metrics["tasks"][task][split]
    ax = ax or plt.subplots(figsize=(4.5, 4))[1]
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
    for key, label, c in (("calibration", "raw", "#d62728"), ("calibrated", f"T={r.get('temperature', 1):.2f}", "#2ca02c")):
        bins = (r.get(key) or {}).get("bins", [])
        if bins:
            ax.plot([b["confidence"] for b in bins], [b["accuracy"] for b in bins], "o-", color=c,
                    label=f"{label} (ECE={r[key]['ece']:.3f})")
    ax.set_xlabel("confidence")
    ax.set_ylabel("accuracy")
    ax.set_title(f"Reliability: {task} / {split}")
    ax.legend(fontsize=8)
    return ax


def plot_coverage(metrics_by_name: dict, task: str, split: str, ax=None, calibrated: bool = True):
    """Selective prediction: accuracy on the retained issues as the model abstains more."""
    import matplotlib.pyplot as plt

    ax = ax or plt.subplots(figsize=(5.5, 4))[1]
    key = "calibrated_selective" if calibrated else "selective"
    for name, m in metrics_by_name.items():
        r = ((m.get("tasks") or {}).get(task) or {}).get(split) or {}
        sel = r.get(key) or r.get("selective")
        if sel and "curve" in sel:
            ax.plot(sel["curve"]["coverage"], sel["curve"]["accuracy"], label=f"{name} (AURC={sel['aurc']:.3f})")
    ax.set_xlabel("coverage (fraction of issues auto-triaged)")
    ax.set_ylabel("accuracy on covered issues")
    ax.set_title(f"Coverage vs accuracy: {task} / {split}")
    ax.legend(fontsize=7)
    return ax


def plot_learning_curves(metrics: dict, ax=None):
    import matplotlib.pyplot as plt

    ep = (metrics.get("history") or {}).get("epochs", [])
    ax = ax or plt.subplots(figsize=(5.5, 3.5))[1]
    if not ep:
        return ax
    x = [e["epoch"] for e in ep]
    ax.plot(x, [e["train_loss"] for e in ep], "o-", label="train loss (weighted)")
    if "val_loss" in ep[0]:
        ax.plot(x, [e["val_loss"] for e in ep], "o-", label="val loss (unweighted)")
    ax2 = ax.twinx()
    for k in [k for k in ep[0] if k.endswith("macro_f1") and k.startswith("val_")]:
        ax2.plot(x, [e[k] for e in ep], "s--", alpha=0.6, label=k)
    ax.set_xlabel("epoch")
    ax.legend(loc="upper left", fontsize=7)
    ax2.legend(loc="upper right", fontsize=7)
    return ax


def misclassified(df: pd.DataFrame, runs_dir: Path, run_id: str, task: str, split: str, n: int = 10,
                  most_confident: bool = True, seed: int = 0) -> pd.DataFrame:
    """Error analysis table: the model's most confident mistakes are the most informative
    (label noise, ambiguous issues, or genuine blind spots)."""
    preds = load_predictions(runs_dir, run_id)
    m = read_json(Path(runs_dir) / run_id / "metrics.json")
    key = f"{split}__{task}"
    if f"{key}__logits" not in preds:
        return pd.DataFrame()
    lg, y, idx = preds[f"{key}__logits"], preds[f"{key}__labels"], preds[f"{key}__index"]
    head = m["head_types"][task]
    p = apply_temperature(lg, m["temperatures"][task], head)
    if head == "coral":
        pred = (1 / (1 + np.exp(-lg)) > 0.5).sum(1)
    else:
        pred = p.argmax(1)
    conf = p[np.arange(len(pred)), pred]
    classes = m["classes"][task]
    wrong = np.where(pred != y)[0]
    if most_confident:
        wrong = wrong[np.argsort(-conf[wrong])][:n]
    else:
        wrong = np.random.default_rng(seed).choice(wrong, min(n, len(wrong)), replace=False)
    rows = []
    for w in wrong:
        r = df.iloc[int(idx[w])]
        rows.append({"repo": r["repo"], "url": r["html_url"], "true": classes[y[w]], "pred": classes[pred[w]],
                     "confidence": round(float(conf[w]), 3), "title": r["title"][:120],
                     "body_start": (r["body_clean"] or "")[:300].replace("\n", " "),
                     "raw_labels": ", ".join(r["post_labels"]) if r["post_labels"] is not None else ""})
    return pd.DataFrame(rows)
