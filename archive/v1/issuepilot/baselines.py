"""Classical baselines: majority class, TF-IDF + logistic regression, TF-IDF + linear SVM.

They answer the question every transformer result must be compared against: *is the extra
compute worth it?* They use exactly the same splits, label masks, and metrics as the
transformer runs and are stored in the same registry format, so they appear in the same
results table.

Hyper-parameters (regularisation strength C) are selected on the validation split only.
"""
from __future__ import annotations

import time
from typing import Dict, Sequence

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.svm import LinearSVC

from . import taxonomy
from .calibration import apply_temperature, fit_temperature
from .dataset import EVAL_SPLITS, priority_view
from .metrics import evaluate_task, expected_calibration_error
from .tracking import Registry, write_json


def _texts(df: pd.DataFrame) -> pd.Series:
    # Title repeated so it carries more weight than a long body — a cheap analogue of the
    # reserved title budget in the transformer input.
    return (df["title_clean"] + " . " + df["title_clean"] + " . " + df["body_clean"]).fillna("")


def _labels(df: pd.DataFrame, task: str, scheme: str) -> np.ndarray:
    return df["type_id"].to_numpy() if task == "type" else priority_view(df, scheme).to_numpy()


def _vectorizers():
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True, max_features=200_000,
                           strip_accents="unicode", lowercase=True)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=200_000)
    return word, char


def run_baselines(df: pd.DataFrame, data_version: str, runs_dir, tasks: Sequence[str] = ("type", "priority"),
                  priority_scheme: str = "4level", models: Sequence[str] = ("majority", "tfidf_lr", "tfidf_svm"),
                  C_grid: Sequence[float] = (0.1, 0.3, 1.0, 3.0, 10.0), max_train: int = None, force: bool = False,
                  verbose: bool = True) -> Dict[str, dict]:
    reg = Registry(runs_dir)
    results = {}
    for task in tasks:
        classes = list(taxonomy.TYPE_CLASSES) if task == "type" else taxonomy.priority_classes(priority_scheme)
        y_all = _labels(df, task, priority_scheme)
        lab = y_all >= 0
        tr = df.index[(df["split"] == "train") & lab]
        if max_train and len(tr) > max_train:
            tr = pd.Index(np.random.default_rng(0).choice(tr, max_train, replace=False))
        if len(tr) == 0:
            continue
        # Vectorisers are fit on training text only (no vocabulary/IDF leakage from test).
        word, char = _vectorizers()
        t0 = time.perf_counter()
        Xtr = hstack([word.fit_transform(_texts(df.loc[tr])), char.fit_transform(_texts(df.loc[tr]))]).tocsr()
        vec_seconds = time.perf_counter() - t0
        ytr = y_all[tr]
        splits = {s: df.index[(df["split"] == s) & lab] for s in EVAL_SPLITS}
        Xs = {s: hstack([word.transform(_texts(df.loc[ix])), char.transform(_texts(df.loc[ix]))]).tocsr()
              for s, ix in splits.items() if len(ix)}

        for model_name in models:
            name = f"baseline_{model_name}_{task}" + (f"_{priority_scheme}" if task == "priority" else "")
            run_id = f"{name}__{data_version}"
            if reg.status(run_id) == "completed" and not force:
                if verbose:
                    print(f"✓ {run_id} already completed")
                results[run_id] = reg.metrics(run_id)
                continue
            t0 = time.perf_counter()
            chosen_C, clf = None, None
            if model_name == "majority":
                maj = int(np.bincount(ytr, minlength=len(classes)).argmax())
                prior = np.bincount(ytr, minlength=len(classes)) / len(ytr)

                def scores(X, n=None):
                    return np.tile(np.log(prior + 1e-12), (X.shape[0], 1))
            else:
                best = (-1.0, None, None)
                for C in C_grid:
                    if model_name == "tfidf_lr":
                        m = LogisticRegression(C=C, max_iter=3000, class_weight="balanced")
                    else:
                        m = LinearSVC(C=C * 0.1, class_weight="balanced")
                    m.fit(Xtr, ytr)
                    if "val" in Xs:
                        f1 = f1_score(y_all[splits["val"]], m.predict(Xs["val"]), average="macro",
                                      labels=list(range(len(classes))), zero_division=0)
                    else:
                        f1 = 0
                    if f1 > best[0]:
                        best = (f1, C, m)
                _, chosen_C, clf = best[0], best[1], best[2]

                def scores(X, clf=clf):
                    if hasattr(clf, "predict_log_proba"):
                        return clf.predict_log_proba(X)
                    return clf.decision_function(X)  # SVM margins, treated as logits for calibration
            train_seconds = time.perf_counter() - t0 + vec_seconds

            # Align score columns with class ids (sklearn orders by classes present in training).
            def full_scores(X):
                s = scores(X)
                if model_name == "majority":
                    return s
                out = np.full((X.shape[0], len(classes)), -1e4)
                out[:, clf.classes_] = s
                return out

            temp = 1.0
            if "val" in Xs:
                temp = fit_temperature(full_scores(Xs["val"]), y_all[splits["val"]])
            task_res = {}
            t_inf = time.perf_counter()
            n_inf = 0
            for s, X in Xs.items():
                lg = full_scores(X)
                n_inf += X.shape[0]
                y = y_all[splits[s]]
                raw = apply_temperature(lg, 1.0)
                pred = lg.argmax(1)
                r = evaluate_task(raw, y, classes, pred=pred, ordinal=(task == "priority"),
                                  groups=df.loc[splits[s], "repo"].to_numpy())
                r["calibrated"] = expected_calibration_error(apply_temperature(lg, temp), y, pred=pred)
                r["temperature"] = temp
                task_res[s] = r
            inf_seconds = time.perf_counter() - t_inf
            metrics = {"run_id": run_id, "tasks": {task: task_res}, "temperatures": {task: temp},
                       "selected_C": chosen_C, "classes": {task: classes},
                       "resources": {"train_seconds": train_seconds, "total_params": int(Xtr.shape[1] * len(classes)),
                                     "trainable_params": int(Xtr.shape[1] * len(classes)), "peak_gpu_memory_gb": None,
                                     "eval_ms_per_example": 1000 * inf_seconds / max(1, n_inf), "device": "cpu"}}
            if model_name == "majority":
                metrics["resources"].update({"total_params": 0, "trainable_params": 0})
            write_json(reg.run_dir(run_id) / "config.json", {"run_id": run_id, "train_config": {
                "name": name, "model_name": model_name, "strategy": "classical", "tasks": [task],
                "priority_scheme": priority_scheme, "C_grid": list(C_grid)}, "data_version": data_version})
            write_json(reg.run_dir(run_id) / "metrics.json", metrics)
            reg.set_status(run_id, "completed")
            results[run_id] = metrics
            if verbose:
                line = " ".join(f"{s}: F1={r['macro_f1']:.3f}" for s, r in task_res.items())
                print(f"{name:40s} C={chosen_C} {line}")
    return results


def top_features(df: pd.DataFrame, task: str = "type", n: int = 15, priority_scheme: str = "4level") -> pd.DataFrame:
    """Most predictive word n-grams per class from a TF-IDF + LR model (interpretability /
    shortcut check: template words appearing here indicate leakage the cleaner missed)."""
    classes = list(taxonomy.TYPE_CLASSES) if task == "type" else taxonomy.priority_classes(priority_scheme)
    y = _labels(df, task, priority_scheme)
    tr = df.index[(df["split"] == "train") & (y >= 0)]
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.9, sublinear_tf=True, max_features=100_000)
    X = vec.fit_transform(_texts(df.loc[tr]))
    m = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced").fit(X, y[tr])
    vocab = np.array(vec.get_feature_names_out())
    rows = {}
    for ci, c in enumerate(m.classes_):
        coef = m.coef_[ci] if m.coef_.shape[0] > 1 else (m.coef_[0] if ci == 1 else -m.coef_[0])
        rows[classes[c]] = vocab[np.argsort(-coef)[:n]]
    return pd.DataFrame(rows)
