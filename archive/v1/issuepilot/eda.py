"""Exploratory data analysis and data-quality reporting for the processed dataset."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from . import taxonomy


def overview(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([{
        "issues": len(df), "repositories": df["repo"].nunique(),
        "with_type_label": int(df["type_label"].notna().sum()),
        "with_priority_label": int(df["priority_label"].notna().sum()),
        "with_both": int((df["type_label"].notna() & df["priority_label"].notna()).sum()),
        "with_severity_label": int(df["severity_label"].notna().sum()),
        "empty_body_after_cleaning": int((~df["has_body"]).sum()),
        "median_raw_body_chars": int(df["body_chars"].median()),
        "p95_raw_body_chars": int(df["body_chars"].quantile(0.95)),
        "max_raw_body_chars": int(df["body_chars"].max()),
        "date_min": df["created_at"].min().date(), "date_max": df["created_at"].max().date(),
    }]).T.rename(columns={0: "value"})


def repo_table(df: pd.DataFrame, repo_meta: Optional[dict] = None) -> pd.DataFrame:
    t = pd.crosstab(df["repo"], df["type_label"].fillna("(none)"))
    p = pd.crosstab(df["repo"], df["priority_label"].fillna("(none)"))
    p = p[[c for c in taxonomy.PRIORITY_CLASSES + ["(none)"] if c in p.columns]]
    out = pd.concat({"type": t, "priority": p}, axis=1)
    out[("all", "issues")] = df.groupby("repo").size()
    out[("all", "split")] = df.groupby("repo")["split"].agg(lambda s: ",".join(sorted(s.unique())))
    if repo_meta:
        out[("all", "language")] = [repo_meta.get(r, {}).get("language") for r in out.index]
    return out.sort_values(("all", "issues"), ascending=False)


def label_coverage(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("repo")
    return pd.DataFrame({
        "issues": g.size(),
        "type_coverage": g["type_label"].apply(lambda s: s.notna().mean()),
        "priority_coverage": g["priority_label"].apply(lambda s: s.notna().mean()),
        "severity_coverage": g["severity_label"].apply(lambda s: s.notna().mean()),
    }).sort_values("issues", ascending=False)


def type_priority_crosstab(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df["type_label"].notna() & df["priority_label"].notna()]
    ct = pd.crosstab(d["type_label"], d["priority_label"], normalize="index")
    return ct[[c for c in taxonomy.PRIORITY_CLASSES if c in ct.columns]]


def priority_severity_crosstab(df: pd.DataFrame) -> pd.DataFrame:
    """Where both exist: how often does priority agree with severity? (Evidence for keeping
    them as separate concepts.)"""
    d = df[df["priority_label"].notna() & df["severity_label"].notna()]
    return pd.crosstab(d["severity_label"], d["priority_label"])


def text_quality(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("type_label", dropna=False).agg(
        n=("issue_uid", "size"), empty_body=("has_body", lambda s: 1 - s.mean()),
        median_body_chars=("body_chars", "median"), has_code_block=("has_code_block", "mean"),
        has_traceback=("has_traceback", "mean"), title_is_question=("title_is_question", "mean"),
        has_image=("has_image", "mean"))


def shortcut_audit(df: pd.DataFrame) -> pd.DataFrame:
    """How often do raw titles/bodies contain explicit type words that the cleaner removes?
    Measures how much 'free' label information templates provide."""
    import re

    pats = {"title_type_prefix": re.compile(r"^\s*[\[\(]?\s*(bug|feature|feat|enh|question|qst)\b", re.I),
            "body_mentions_bug_template": re.compile(r"(describe the bug|bug report|steps to reproduce)", re.I),
            "body_mentions_feature_template": re.compile(r"(feature request|is your feature request|proposal)", re.I)}
    rows = {}
    for name, pat in pats.items():
        col = df["title"] if name.startswith("title") else df["body"].fillna("")
        hit = col.str.contains(pat)
        rows[name] = df.assign(hit=hit).groupby("type_label")["hit"].mean()
    return pd.DataFrame(rows)


def plot_overview(df: pd.DataFrame, out_dir: Optional[Path] = None):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    df["type_label"].value_counts().reindex(taxonomy.TYPE_CLASSES).plot.bar(ax=axes[0, 0], color="#4C72B0")
    axes[0, 0].set_title("Issue type (labelled issues)")
    df["priority_label"].value_counts().reindex(taxonomy.PRIORITY_CLASSES).plot.bar(ax=axes[0, 1], color="#DD8452")
    axes[0, 1].set_title("Priority (normalised; unlabelled excluded)")
    df.groupby("repo").size().sort_values().plot.barh(ax=axes[1, 0], color="#55A868")
    axes[1, 0].set_title("Issues per repository")
    axes[1, 0].tick_params(axis="y", labelsize=7)
    np.log10(df["body_chars"].clip(lower=1)).plot.hist(bins=50, ax=axes[1, 1], color="#8172B3")
    axes[1, 1].set_title("Raw body length (log10 chars)")
    fig.tight_layout()
    if out_dir:
        fig.savefig(Path(out_dir) / "eda_overview.png", dpi=120)
    return fig


def plot_priority_by_repo(df: pd.DataFrame, out_dir: Optional[Path] = None):
    import matplotlib.pyplot as plt

    d = df[df["priority_label"].notna()]
    ct = pd.crosstab(d["repo"], d["priority_label"], normalize="index")[[c for c in taxonomy.PRIORITY_CLASSES if c in set(d["priority_label"])]]
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(ct) + 1.5))
    ct.plot.barh(stacked=True, ax=ax, color=["#9ecae1", "#4292c6", "#fd8d3c", "#d62728"][:ct.shape[1]])
    ax.set_title("Priority distribution per repository (rows sum to 1)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    if out_dir:
        fig.savefig(Path(out_dir) / "eda_priority_by_repo.png", dpi=120)
    return fig


def plot_temporal(df: pd.DataFrame, out_dir: Optional[Path] = None):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 3.5))
    d = df.assign(q=df["created_at"].dt.tz_localize(None).dt.to_period("Q").astype(str))
    pd.crosstab(d["q"], d["split"]).plot.bar(stacked=True, ax=ax, width=0.9)
    ax.set_title("Issues per quarter by split")
    ax.tick_params(axis="x", labelsize=7)
    fig.tight_layout()
    if out_dir:
        fig.savefig(Path(out_dir) / "eda_temporal.png", dpi=120)
    return fig
