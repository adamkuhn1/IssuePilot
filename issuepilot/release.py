"""Release-time analysis of a finished run. Nothing here trains a model.

1. threshold_review   which per-class confidence thresholds to ship, chosen on development data
                      (val_repo + dev_unseen), never on the real-world or final-test issues
2. length_review      does accuracy fall for long (truncated) or near-empty issues? (dev_unseen)
3. realworld_*        the shipped bundle on issues from repositories never used in V1 or V2,
                      labelled by their own maintainers (scripts/collect_realworld.py)
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from .evaluate import bootstrap_ci, choose_thresholds, classification_metrics, macro_f1, softmax
from .repos import TYPE_CLASSES

DEV_SPLITS = ("val_repo", "dev_unseen")
TARGETS = (0.90, 0.95)
MODES = {"balanced": "precision_90", "strict": "precision_95"}


def _dev_predictions(run_dir, df: pd.DataFrame, task: str = "type") -> Dict[str, dict]:
    z = np.load(Path(run_dir) / "predictions.npz")
    repo_of = df.set_index("issue_uid")["repo"]
    return {s: {"logits": z[f"{s}__{task}__logits"], "y": z[f"{s}__{task}__labels"],
                "repo": repo_of.loc[z[f"{s}__{task}__uids"]].to_numpy(), "uids": z[f"{s}__{task}__uids"]}
            for s in DEV_SPLITS}


def _selective(probs, y, thresholds: Dict[str, float]) -> dict:
    pred, conf = probs.argmax(1), probs.max(1)
    accept = conf >= np.array([thresholds[TYPE_CLASSES[c]] for c in pred])
    out = {"coverage": float(accept.mean()), "precision": float(np.mean(pred[accept] == y[accept])) if accept.any() else None}
    for c, name in enumerate(TYPE_CLASSES):
        m = accept & (pred == c)
        out[f"{name}_n"] = int(m.sum())
        out[f"{name}_precision"] = float(np.mean(y[m] == c)) if m.any() else None
    return out


def threshold_review(run_dir, df: pd.DataFrame, min_accepted: int = 30):
    """Thresholds fitted on val_repo only (what V2 shipped) versus on val_repo + dev_unseen pooled
    (7 repositories). Rows show what each set achieves on each development split, plus the
    cross-check of fitting on one split and applying to the other. Temperature is unchanged.
    Returns (table, {"val_repo": thresholds, "pooled": thresholds}); thresholds as {key: {class: t}}."""
    metrics = json.loads((Path(run_dir) / "metrics.json").read_text())["tasks"]["type"]
    T = metrics["temperature"]
    dev = _dev_predictions(run_dir, df)
    probs = {s: softmax(d["logits"], T) for s, d in dev.items()}
    pooled_p = np.concatenate([probs[s] for s in DEV_SPLITS])
    pooled_y = np.concatenate([dev[s]["y"] for s in DEV_SPLITS])

    def fit(p, y):
        return {f"precision_{int(t * 100)}": {TYPE_CLASSES[c]: v for c, v in choose_thresholds(p, y, t, min_accepted).items()}
                for t in TARGETS}

    sets = {"val_repo": metrics["thresholds"], "dev_unseen": fit(probs["dev_unseen"], dev["dev_unseen"]["y"]),
            "pooled": fit(pooled_p, pooled_y)}
    rows = []
    for name, th in sets.items():
        for key, t in th.items():
            for split in DEV_SPLITS:
                rows.append({"fitted_on": name, "target": key, "applied_to": split,
                             "same_data": name in (split, "pooled"), **_selective(probs[split], dev[split]["y"], t)})
    table = pd.DataFrame(rows)
    return table, {"val_repo": sets["val_repo"], "pooled": sets["pooled"]}


def per_repo_precision(run_dir, df: pd.DataFrame, thresholds: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    """Coverage and precision of each threshold set per development repository."""
    T = json.loads((Path(run_dir) / "metrics.json").read_text())["tasks"]["type"]["temperature"]
    rows = []
    for s, d in _dev_predictions(run_dir, df).items():
        p = softmax(d["logits"], T)
        for repo in sorted(set(d["repo"])):
            m = d["repo"] == repo
            for key, t in thresholds.items():
                rows.append({"split": s, "repo": repo, "target": key, **_selective(p[m], d["y"][m], t)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- input length
LENGTH_BINS = [0, 32, 64, 128, 255, 10**9]
LENGTH_LABELS = ["≤32", "33–64", "65–128", "129–255", "256 (truncated)"]


def token_length_bucket(n) -> pd.Series:
    return pd.cut(pd.Series(n), LENGTH_BINS, labels=LENGTH_LABELS, include_lowest=True)


def length_review(run_dir, df: pd.DataFrame, encoder) -> pd.DataFrame:
    """Accuracy and macro-F1 on dev_unseen by model-input length. `encoder(title, body, repo) -> ids`
    (e.g. IssuePilot(bundle, session=False).encode). A long issue is cut to 256 tokens (head 70% +
    tail 30% of the body); if the 256 bucket is clearly worse, truncation costs accuracy."""
    d = _dev_predictions(run_dir, df)["dev_unseen"]
    rows = df.set_index("issue_uid").loc[d["uids"]]
    n = [len(encoder(t, b, r)) for t, b, r in zip(rows["title"], rows["body"].fillna(""), rows["repo"])]
    pred = d["logits"].argmax(1)
    frame = pd.DataFrame({"length": token_length_bucket(n).to_numpy(), "correct": pred == d["y"], "y": d["y"], "pred": pred})
    out = frame.groupby("length", observed=True).agg(n=("correct", "size"), accuracy=("correct", "mean"))
    out["macro_f1"] = [macro_f1(g.y.to_numpy(), g.pred.to_numpy()) for _, g in frame.groupby("length", observed=True)]
    return out


# ----------------------------------------------------------------------------- real-world evaluation
_TRACE = re.compile(r"Traceback \(most recent call last\)|panicked at|Exception in thread|^\s+at [\w.$]+\(.*\)|"
                    r"\bError: .+\n\s+at |stack ?trace|SIGSEGV|Segmentation fault", re.MULTILINE | re.IGNORECASE)


def load_realworld(path) -> pd.DataFrame:
    return pd.read_json(path, lines=True, dtype={"body": str, "title": str})


def realworld_predictions(pilot, issues: pd.DataFrame) -> pd.DataFrame:
    """Run the shipped predictor (an IssuePilot over the release bundle) on every issue. The
    repository is passed exactly as the Action passes it; none of these repositories has
    boilerplate lines in the bundle, so this is the deployment condition."""
    out = []
    for r in issues.itertuples(index=False):
        body = r.body if isinstance(r.body, str) else ""
        p = pilot.predict(r.title, body, r.repo)["type"]
        ids = pilot.encode(r.title, body, r.repo)
        out.append({"uid": r.uid, "prediction": p["prediction"], "confidence": p["confidence"],
                    "meets_precision_90": p["meets"]["precision_90"], "meets_precision_95": p["meets"]["precision_95"],
                    **{f"p_{c}": v for c, v in p["probabilities"].items()}, "tokens": len(ids)})
    pred = pd.DataFrame(out)
    frame = issues.merge(pred, on="uid")
    body = frame["body"].fillna("")
    frame["length"] = token_length_bucket(frame["tokens"]).to_numpy()
    frame["has_code_block"] = body.str.contains("```", regex=False)
    frame["has_stack_trace"] = body.str.contains(_TRACE)
    frame["short_or_empty_body"] = body.str.strip().str.len() < 80
    return frame


def _scores(f: pd.DataFrame) -> dict:
    y = f["label"].map(TYPE_CLASSES.index).to_numpy()
    p = f["prediction"].map(TYPE_CLASSES.index).to_numpy()
    out = {"n": len(f), "accuracy": float(np.mean(y == p)) if len(f) else None,
           "macro_f1": macro_f1(y, p) if len(f) else None}
    for mode, key in MODES.items():
        acc = f[f"meets_{key}"].to_numpy()
        out[f"{mode}_coverage"] = float(acc.mean()) if len(f) else None
        out[f"{mode}_precision"] = float(np.mean(y[acc] == p[acc])) if acc.any() else None
        out[f"{mode}_n_labelled"] = int(acc.sum())
    return out


def realworld_report(frame: pd.DataFrame) -> Dict[str, object]:
    """Every table of the real-world evaluation. Scored issues only (ambiguous ones are listed
    separately); `maintainer` = the subset whose label a maintainer applied by hand, i.e. the
    issues the Action would actually see without a category label."""
    scored = frame[~frame["ambiguous"]]
    subsets = {"random sample": scored[scored["in_random_sample"]],
               "maintainer-labelled": scored[scored["in_maintainer_sample"]],
               "all scored": scored}
    overview = pd.DataFrame({k: _scores(v) for k, v in subsets.items()}).T
    y = scored["label"].map(TYPE_CLASSES.index).to_numpy()
    p = scored["prediction"].map(TYPE_CLASSES.index).to_numpy()
    overview.loc["all scored", "macro_f1_ci"] = str([round(x, 3) for x in bootstrap_ci(y, p)])
    overview.loc["all scored", "macro_f1_ci_by_repo"] = str([round(x, 3) for x in bootstrap_ci(y, p, scored["repo"].to_numpy())])
    per_class = pd.DataFrame(classification_metrics(y, p, TYPE_CLASSES)["per_class"]).T
    confusion = pd.crosstab(scored["label"].rename("maintainer label"), scored["prediction"].rename("predicted"))
    per_mode_class = []
    for mode, key in MODES.items():
        for c in TYPE_CLASSES:
            m = scored[f"meets_{key}"] & (scored["prediction"] == c)
            per_mode_class.append({"mode": mode, "predicted": c, "labelled": int(m.sum()),
                                   "precision": float((scored.loc[m, "label"] == c).mean()) if m.any() else None,
                                   "recall_of_class": float((m & (scored["label"] == c)).sum() / max(1, (scored["label"] == c).sum()))})
    by = {}
    for col in ("length", "has_stack_trace", "has_code_block", "short_or_empty_body", "language", "repo", "label_source"):
        by[col] = pd.DataFrame({str(k): _scores(g) for k, g in scored.groupby(col, observed=True)}).T
    # What a maintainer would experience on the issues the Action actually acts on.
    m = subsets["maintainer-labelled"]
    helpful = []
    for mode, key in [("suggest", None)] + list(MODES.items()):
        if key is None:
            right = (m["prediction"] == m["label"]).mean()
            helpful.append({"mode": "suggest (top prediction shown)", "correct_suggestion": right, "wrong_suggestion": 1 - right,
                            "no_action": 0.0})
            continue
        acc = m[f"meets_{key}"]
        helpful.append({"mode": mode, "correct_label_applied": (acc & (m["prediction"] == m["label"])).mean(),
                        "wrong_label_applied": (acc & (m["prediction"] != m["label"])).mean(), "no_action": (~acc).mean()})
    ambiguous = frame[frame["ambiguous"]][["uid", "labels", "prediction", "confidence", "meets_precision_90", "url"]]
    return {"overview": overview, "per_class": per_class, "confusion": confusion,
            "per_mode_class": pd.DataFrame(per_mode_class), "helpfulness_maintainer_labelled": pd.DataFrame(helpful),
            "ambiguous": ambiguous, **{f"by_{k}": v for k, v in by.items()}}


def tfidf_realworld(df: pd.DataFrame, issues: pd.DataFrame, C: float, cleaning: dict) -> np.ndarray:
    """The TF-IDF + logistic regression baseline, refitted on the training split with its saved C,
    applied to the real-world issues under the same deployment condition (no boilerplate lines)."""
    from sklearn.linear_model import LogisticRegression

    from .baselines import TfidfFeatures, issue_text
    from .text import CleaningConfig, prepare_issue
    from .train import TrainConfig, select_rows

    train = select_rows(df, "train", TrainConfig("tfidf"))
    train = train[train["type_id"] >= 0]
    feats = TfidfFeatures()
    clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(feats.fit_transform(issue_text(train)),
                                                                              train["type_id"])
    cfg = CleaningConfig(**cleaning)
    cleaned = [prepare_issue(t, b if isinstance(b, str) else "", r, None, cfg)
               for t, b, r in zip(issues["title"], issues["body"], issues["repo"])]
    frame = pd.DataFrame(cleaned, columns=["title_clean", "body_clean"])
    return clf.predict(feats.transform(issue_text(frame)))


def manual_review_agreement(review_csv, frame: pd.DataFrame) -> pd.DataFrame:
    """After you fill in manual_review.csv: how often you agree with the maintainers and with the model."""
    r = pd.read_csv(review_csv)
    col = next(c for c in r.columns if c.startswith("your_label"))
    r = r[r[col].fillna("").str.strip() != ""].merge(frame[["uid", "prediction"]], on="uid")
    you = r[col].str.strip().str.lower()
    return pd.DataFrame({"n": [len(r)], "you_vs_maintainer": [(you == r["maintainer_label"]).mean()],
                         "you_vs_model": [(you == r["prediction"]).mean()],
                         "model_vs_maintainer": [(r["prediction"] == r["maintainer_label"]).mean()],
                         "you_unclear": [(you == "unclear").mean()]})


def apply_thresholds(frame: pd.DataFrame, thresholds: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    """The same predictions under another threshold set (e.g. the val_repo-only thresholds), so
    two pre-chosen threshold sets can be reported side by side without re-running the model."""
    out = frame.copy()
    for key, th in thresholds.items():
        out[f"meets_{key}"] = out["confidence"] >= out["prediction"].map(th)
    return out
