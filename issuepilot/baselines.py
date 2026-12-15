"""Classical baselines: majority class and TF-IDF + logistic regression.

Features: word 1-2-grams plus character 3-5-grams (which cope with identifiers such as
`NullPointerException`), TF-IDF weighted. The regularisation strength C is chosen on val_repo.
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
from .repos import TYPE_CLASSES
from .train import EVAL_SPLITS, TrainConfig, select_rows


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


def run_tfidf_baseline(df: pd.DataFrame, runs_dir, data_version: str, C_grid=(0.1, 0.3, 1.0, 3.0),
                       sample_weight_by_repo: bool = False, name: str = "tfidf_lr_type", final: bool = False) -> dict:
    """Fit on train, choose C on val_repo, evaluate on all development splits.
    `final=True` additionally scores test_final (use once, at the very end)."""
    cfg = TrainConfig(name=name)
    run_dir = Path(runs_dir) / cfg.name
    if (run_dir / "status").exists() and (run_dir / "status").read_text() == "completed" and not final:
        print(f"✓ {cfg.name} already completed")
        return json.loads((run_dir / "metrics.json").read_text())
    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    splits = ["train"] + EVAL_SPLITS + (["test_final"] if final else [])
    rows = {s: select_rows(df, s, cfg) for s in splits}
    ys = {s: r["type_id"].to_numpy() for s, r in rows.items()}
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
    clf, n_cls = best[2], len(TYPE_CLASSES)

    def log_proba(Xs):  # log-probabilities act as logits: softmax(log p) = p
        p = np.full((Xs.shape[0], n_cls), 1e-9)
        p[:, clf.classes_] = clf.predict_proba(Xs)
        return np.log(p)

    lg = {s: log_proba(X[s]) for s in EVAL_SPLITS}
    metrics = {"name": cfg.name, "C": best[1], "resources": {"train_minutes": (time.time() - t0) / 60},
               "tasks": {"type": evaluate_predictions(lg, {s: ys[s] for s in EVAL_SPLITS},
                                                      {s: rows[s]["repo"].to_numpy() for s in EVAL_SPLITS},
                                                      TYPE_CLASSES)}}
    np.savez_compressed(run_dir / "predictions.npz",
                        **{f"{s}__type__logits": lg[s] for s in EVAL_SPLITS},
                        **{f"{s}__type__labels": ys[s] for s in EVAL_SPLITS},
                        **{f"{s}__type__uids": rows[s]["issue_uid"].to_numpy(dtype=str) for s in EVAL_SPLITS})
    (run_dir / "config.json").write_text(json.dumps({"config": {"model": "tfidf_lr", "task": "type", "C": best[1],
                                                                "sample_weight_by_repo": sample_weight_by_repo},
                                                     "data_version": data_version}, indent=1))
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float))
    (run_dir / "status").write_text("completed")
    if final:
        fin = classification_metrics(ys["test_final"], clf.predict(X["test_final"]), TYPE_CLASSES)
        (run_dir / "final_test_metrics.json").write_text(json.dumps({"type": fin}, indent=1))
        metrics["final"] = fin
    s = metrics["tasks"]["type"]["splits"]
    print(f"  {cfg.name}: " + "  ".join(f"{k}: F1={v['macro_f1']:.3f}" for k, v in s.items()))
    return metrics


def majority_baseline(df: pd.DataFrame) -> Dict[str, float]:
    """Macro-F1 of always predicting the most frequent training class."""
    cfg = TrainConfig(name="majority")
    majority = np.bincount(select_rows(df, "train", cfg)["type_id"]).argmax()
    out = {}
    for s in EVAL_SPLITS:
        y = select_rows(df, s, cfg)["type_id"].to_numpy()
        out[s] = macro_f1(y, np.full_like(y, majority)) if len(y) else float("nan")
    return out
