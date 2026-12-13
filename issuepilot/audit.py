"""Dataset-quality and error analysis.

Each function answers one question about *why* a model might score what it scores:

  label_profile        Which classes does each repository use, in what proportions?
  repo_prior_f1        How much of the label is predictable from repository identity alone?
  repo_identifiability How easily can the repository be recognised from cleaned text?
  top_ngrams           Which n-grams drive TF-IDF, and are they concentrated in one repo?
  repeated_lines       Is template text still left after cleaning, and is it label-specific?
  token_lengths        How much does a 256-token limit truncate?
  confident_errors / error_patterns   What do real mistakes look like?
  label_audit_sample / label_audit_summary   A reproducible manual label-quality audit.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .evaluate import macro_f1, softmax
from .repos import TYPE_CLASSES
from .text import normalize_line


def label_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Type-label distribution per repository. Repositories without a 'question' label
    cannot contribute question examples; their absence is a property of the labelling
    scheme, not of the issues."""
    t = df[df["type_id"] >= 0]
    prof = pd.crosstab(t["repo"], t["type_label"], normalize="index").reindex(columns=TYPE_CLASSES, fill_value=0)
    prof["n"] = t.groupby("repo").size()
    prof["split_v2"] = df.groupby("repo")["split_v2"].agg(lambda s: ",".join(sorted(set(s))))
    return prof.round(3).sort_values("question")


def repo_prior_f1(df: pd.DataFrame, split: str = "test_iid") -> float:
    """Macro-F1 of predicting each issue's type as its repository's most common training type.
    A model that only recognised repositories could reach this score without reading the issue."""
    t = df[df["type_id"] >= 0]
    prior = t[t["split_v2"] == "train"].groupby("repo")["type_id"].agg(lambda s: s.value_counts().idxmax())
    test = t[(t["split_v2"] == split) & t["repo"].isin(prior.index)]
    return macro_f1(test["type_id"].to_numpy(), test["repo"].map(prior).to_numpy())


def repo_identifiability(df: pd.DataFrame, max_train: int = 15000, seed: int = 0) -> float:
    """Accuracy of predicting the repository (not the label) from cleaned text. High values
    mean repo-specific vocabulary survives cleaning and is available as a shortcut."""
    tr = df[df["split_v2"] == "train"].sample(frac=1.0, random_state=seed).head(max_train)
    te = df[df["split_v2"] == "test_iid"]
    if tr["repo"].nunique() < 2 or te.empty:
        return float("nan")  # undefined with fewer than two training repositories
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.9, sublinear_tf=True, max_features=100_000)
    clf = LogisticRegression(C=1.0, max_iter=2000).fit(vec.fit_transform(tr["title_clean"] + " " + tr["body_clean"]),
                                                       tr["repo"])
    return float(np.mean(clf.predict(vec.transform(te["title_clean"] + " " + te["body_clean"])) == te["repo"]))


def top_ngrams(df: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """Most predictive word n-grams per type class (TF-IDF + logistic regression on train),
    with `top_repo_share`: the fraction of training issues containing the n-gram that come
    from its most common repository. A high share marks a repository-specific shortcut."""
    tr = df[(df["split_v2"] == "train") & (df["type_id"] >= 0)]
    text = tr["title_clean"] + " . " + tr["body_clean"]
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_df=0.9, sublinear_tf=True, max_features=100_000)
    X = vec.fit_transform(text)
    clf = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced").fit(X, tr["type_id"])
    vocab, repos, Xb = vec.get_feature_names_out(), tr["repo"].to_numpy(), (X > 0).tocsc()
    rows = []
    for k, cls in enumerate(TYPE_CLASSES):
        for j in np.argsort(-clf.coef_[k])[:n]:
            docs = Xb[:, j].nonzero()[0]
            share = Counter(repos[docs]).most_common(1)[0] if len(docs) else ("-", 0)
            rows.append({"class": cls, "ngram": vocab[j], "weight": round(float(clf.coef_[k, j]), 2),
                         "n_issues": len(docs), "top_repo": share[0],
                         "top_repo_share": round(share[1] / max(1, len(docs)), 2)})
    return pd.DataFrame(rows)


def repeated_lines(df: pd.DataFrame, min_issues: int = 40, top: int = 30) -> pd.DataFrame:
    """Lines that still occur verbatim in many cleaned bodies, with the type distribution of
    the issues containing them. A frequent line with ~100% one class is residual template
    leakage (the model can read it instead of the content)."""
    t = df[df["type_id"] >= 0]
    counts, by_class, by_repo = Counter(), defaultdict(Counter), defaultdict(Counter)
    for body, y, repo in zip(t["body_clean"], t["type_label"], t["repo"]):
        for ln in {normalize_line(l) for l in body.split("\n") if len(l.strip()) >= 12}:
            counts[ln] += 1
            by_class[ln][y] += 1
            by_repo[ln][repo] += 1
    rows = []
    for ln, c in counts.most_common():
        if c < min_issues or len(rows) >= top:
            break
        cls, n_cls = by_class[ln].most_common(1)[0]
        rows.append({"line": ln[:90], "issues": c, "majority_class": cls, "class_purity": round(n_cls / c, 2),
                     "repos": len(by_repo[ln]), "top_repo": by_repo[ln].most_common(1)[0][0]})
    return pd.DataFrame(rows)


def token_lengths(df: pd.DataFrame, tokenizer, sample: int = 3000, seed: int = 0) -> pd.DataFrame:
    """Token count of title + cleaned body, and the share of issues longer than common limits."""
    s = df[df["type_id"] >= 0]
    s = s.sample(min(sample, len(s)), random_state=seed)
    lengths = [len(x) for x in tokenizer((s["title_clean"] + " " + s["body_clean"]).tolist())["input_ids"]]
    s = s.assign(tokens=lengths)
    return s.groupby("type_label")["tokens"].agg(
        median="median", p90=lambda x: np.percentile(x, 90),
        over_256=lambda x: np.mean(x > 256), over_512=lambda x: np.mean(x > 512)).round(2)


# ----------------------------------------------------------------------------- errors
def load_predictions(run_dir, task: str = "type", v1: bool = False) -> Dict[str, dict]:
    """Logits/labels/uids per split from a run's predictions.npz. `v1=True` reads the v1
    format and renames v1 splits to their V2 names (test_unseen_repo -> dev_unseen)."""
    z = np.load(Path(run_dir) / "predictions.npz", allow_pickle=False)
    out = {}
    if v1:
        uids = z["uids"]
        for key in z.files:
            if key.endswith(f"__{task}__logits"):
                s = key.split("__")[0]
                name = {"test_unseen_repo": "dev_unseen", "val": "val_iid"}.get(s, s)
                out[name] = {"logits": z[key], "labels": z[f"{s}__{task}__labels"],
                             "uids": uids[z[f"{s}__{task}__index"]]}
    else:
        for key in z.files:
            if key.endswith(f"__{task}__logits"):
                s = key.split("__")[0]
                out[s] = {"logits": z[key], "labels": z[f"{s}__{task}__labels"], "uids": z[f"{s}__{task}__uids"]}
    return out


def prediction_frame(df: pd.DataFrame, pred: dict, classes=TYPE_CLASSES, temperature: float = 1.0) -> pd.DataFrame:
    p = softmax(pred["logits"], temperature)
    out = df.set_index("issue_uid").loc[pred["uids"]].reset_index()
    return out.assign(true=[classes[i] for i in pred["labels"]], pred=[classes[i] for i in p.argmax(1)],
                      confidence=p.max(1))


def confident_errors(frame: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    wrong = frame[frame["true"] != frame["pred"]].sort_values("confidence", ascending=False).head(n)
    return wrong.assign(body_start=wrong["body_clean"].str[:160], labels=wrong["post_labels"].map(lambda l: ", ".join(l)))[
        ["repo", "html_url", "true", "pred", "confidence", "title", "body_start", "labels"]]


def error_patterns(frame: pd.DataFrame) -> pd.DataFrame:
    """Error rate by simple, interpretable issue properties and by repository."""
    f = frame.assign(error=frame["true"] != frame["pred"],
                     body_length=pd.cut(frame["body_clean"].str.len(), [-1, 0, 300, 1500, 10**9],
                                        labels=["empty", "short", "medium", "long"]))
    parts = [f.groupby(col)["error"].agg(error_rate="mean", n="size").assign(property=col).rename_axis("value").reset_index()
             for col in ["repo", "true", "body_length", "has_traceback", "title_is_question", "has_code_block"]]
    return pd.concat(parts)[["property", "value", "n", "error_rate"]].round(3)


# ----------------------------------------------------------------------------- manual audit
def label_audit_sample(df: pd.DataFrame, n_per_class: int = 50, seed: int = 2026,
                       split: str = "val_repo") -> pd.DataFrame:
    """A fixed random sample for manual review. Annotators fill `annotator_label`
    (bug/feature/question/unclear) *without looking at the maintainer label* (hide that
    column while annotating) and may mark `ambiguous`. Nothing here changes ground truth."""
    t = df[(df["split_v2"] == split) & (df["type_id"] >= 0)]
    s = pd.concat([g.sample(min(n_per_class, len(g)), random_state=seed) for _, g in t.groupby("type_label")])
    s = s.sample(frac=1.0, random_state=seed)  # shuffle so classes are not in blocks
    return pd.DataFrame({"issue_uid": s["issue_uid"], "url": s["html_url"], "title": s["title"],
                         "body_excerpt": s["body"].str[:1500], "maintainer_label": s["type_label"],
                         "annotator_label": "", "ambiguous": "", "notes": ""})


def label_audit_summary(filled: pd.DataFrame) -> dict:
    """Agreement between annotator and maintainer labels on a completed audit sheet."""
    filled = filled.assign(annotator_label=filled["annotator_label"].fillna("").astype(str).str.strip().str.lower())
    done = filled[filled["annotator_label"] != ""]
    if done.empty:
        return {"annotated": 0}
    clear = done[done["annotator_label"] != "unclear"]
    agree = clear["annotator_label"] == clear["maintainer_label"]
    return {"annotated": int(len(done)), "unclear_share": float(1 - len(clear) / len(done)),
            "agreement": float(agree.mean()) if len(clear) else None,
            "agreement_by_maintainer_label": clear.assign(a=agree).groupby("maintainer_label")["a"].mean().round(3).to_dict(),
            "confusions": {f"{m} -> {a}": int(n) for (m, a), n in
                           clear[~agree].groupby(["maintainer_label", "annotator_label"]).size().items()}}
