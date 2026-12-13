"""Classical baselines: majority class and TF-IDF + logistic regression.

TF-IDF turns each issue into a sparse vector: one dimension per word/word-pair (and per
3-5 character piece, which copes with identifiers like `NullPointerException`), weighted by
how often it occurs in this issue and how rare it is overall. Logistic regression then
learns one weight per dimension and class. It is fast, strong on text, and its weights are
directly inspectable (audit.top_ngrams), which makes it the right first baseline.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .evaluate import classification_metrics, evaluate_predictions, macro_f1
from .train import EVAL_SPLITS, TrainConfig, select_rows, task_labels


def issue_text(df: pd.DataFrame) -> pd.Series:
    # Title repeated so it outweighs a long body (cheap analogue of the reserved title budget).
    return (df["title_clean"] + " . " + df["title_clean"] + " . " + df["body_clean"]).fillna("")


class TfidfFeatures:
    def __init__(self):
        self.word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True,
                                    max_features=200_000, strip_accents="unicode")
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True,
                                    max_features=200_000)

    def fit_transform(self, texts):
        return hstack([self.word.fit_transform(texts), self.char.fit_transform(texts)]).tocsr()

    def transform(self, texts):
        return hstack([self.word.transform(texts), self.char.transform(texts)]).tocsr()


def run_tfidf_baseline(df: pd.DataFrame, task: str, runs_dir, data_version: str, priority_scheme: str = "4level",
                       C_grid=(0.1, 0.3, 1.0, 3.0), sample_weight_by_repo: bool = False, name: str = None,
                       final: bool = False) -> dict:
    """Fit on train, choose C on val_repo, evaluate on all development splits.
    `final=True` additionally scores test_final (use once, at the very end)."""
    cfg = TrainConfig(name=name or f"tfidf_lr_{task}" + ("" if task == "type" else f"_{priority_scheme}"),
                      tasks=(task,), priority_scheme=priority_scheme)
    run_dir = Path(runs_dir) / cfg.name
    if (run_dir / "status").exists() and (run_dir / "status").read_text() == "completed" and not final:
        print(f"✓ {cfg.name} already completed")
        return json.loads((run_dir / "metrics.json").read_text())
    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    splits = ["train"] + EVAL_SPLITS + (["test_final"] if final else [])
    rows = {s: select_rows(df, s, cfg) for s in splits}
    rows = {s: r[task_labels(r, task, cfg) >= 0] for s, r in rows.items()}
    ys = {s: task_labels(r, task, cfg) for s, r in rows.items()}
    feats = TfidfFeatures()
    X = {"train": feats.fit_transform(issue_text(rows["train"]))}  # vocabulary from training data only
    X.update({s: feats.transform(issue_text(rows[s])) for s in splits[1:]})
    weight = None
    if sample_weight_by_repo:  # every repository contributes equally, however many issues it has
        repo = rows["train"]["repo"]
        weight = (len(repo) / repo.nunique() / repo.map(repo.value_counts())).to_numpy()  # mean weight = 1
    best = (-1.0, None, None)
    for C in C_grid:
        clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(X["train"], ys["train"],
                                                                                   sample_weight=weight)
        score = macro_f1(ys["val_repo"], clf.predict(X["val_repo"]))
        print(f"  {cfg.name} C={C}: val_repo macro-F1={score:.4f}")
        best = max(best, (score, C, clf), key=lambda b: b[0])
    clf, n_cls = best[2], len(cfg.classes(task))

    def log_proba(Xs):  # log-probabilities act as logits: softmax(log p) = p
        p = np.full((Xs.shape[0], n_cls), 1e-9)
        p[:, clf.classes_] = clf.predict_proba(Xs)
        return np.log(p)

    lg = {s: log_proba(X[s]) for s in EVAL_SPLITS}
    metrics = {"name": cfg.name, "C": best[1], "resources": {"train_minutes": (time.time() - t0) / 60},
               "tasks": {task: evaluate_predictions(lg, {s: ys[s] for s in EVAL_SPLITS},
                                                    {s: rows[s]["repo"].to_numpy() for s in EVAL_SPLITS},
                                                    cfg.classes(task), task)}}
    np.savez_compressed(run_dir / "predictions.npz",
                        **{f"{s}__{task}__logits": lg[s] for s in EVAL_SPLITS},
                        **{f"{s}__{task}__labels": ys[s] for s in EVAL_SPLITS},
                        **{f"{s}__{task}__uids": rows[s]["issue_uid"].to_numpy(dtype=str) for s in EVAL_SPLITS})
    (run_dir / "config.json").write_text(json.dumps({"config": {"model": "tfidf_lr", "task": task,
                                                                "priority_scheme": priority_scheme, "C": best[1],
                                                                "sample_weight_by_repo": sample_weight_by_repo},
                                                     "data_version": data_version}, indent=1))
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float))
    (run_dir / "status").write_text("completed")
    if final:
        fin = classification_metrics(ys["test_final"], clf.predict(X["test_final"]), cfg.classes(task))
        (run_dir / "final_test_metrics.json").write_text(json.dumps({task: fin}, indent=1))
        metrics["final"] = fin
    s = metrics["tasks"][task]["splits"]
    print(f"  {cfg.name}: " + "  ".join(f"{k}: F1={v['macro_f1']:.3f}" for k, v in s.items()))
    return metrics


def majority_baseline(df: pd.DataFrame, task: str, priority_scheme: str = "4level") -> Dict[str, float]:
    """Macro-F1 of always predicting the most frequent training class."""
    cfg = TrainConfig(name="majority", tasks=(task,), priority_scheme=priority_scheme)
    y_train = task_labels(select_rows(df, "train", cfg), task, cfg)
    majority = np.bincount(y_train[y_train >= 0]).argmax()
    out = {}
    for s in EVAL_SPLITS:
        y = task_labels(select_rows(df, s, cfg), task, cfg)
        y = y[y >= 0]
        out[s] = macro_f1(y, np.full_like(y, majority)) if len(y) else float("nan")
    return out
