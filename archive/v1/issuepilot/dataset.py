"""Build the processed, split dataset from raw collected issues.

Pipeline (order matters):

1. Drop bot-authored issues (automated test-failure reports dominate some repos and are
   trivially classifiable), empty titles.
2. Normalise labels per repository with the explicit mappings in `repos.py`:
   * issue type: an issue carrying two type classes (e.g. bug + feature) is ambiguous -> None
   * priority: only for repos with a usable multi-level scale; conflicting levels -> the highest
   * severity: stored separately, never used as a priority target
   Missing labels stay `None` (unknown) — they are never imputed.
3. Drop issues with neither target.
4. Template/boilerplate stripping (see `text.py`). Per-repo boilerplate lines are learned
   only from issues created *before* the temporal cut-off, i.e. from data that would have
   been available when the model was built.
5. Exact + near-duplicate removal *before* splitting (keep the earliest issue per cluster).
6. Optional per-repository cap so a handful of huge repos do not dominate.
7. Splits:
   * ``test_unseen_repo`` — every issue of the held-out repositories (any date)
   * ``test_temporal``    — seen repositories, created on/after the cut-off date
   * ``train`` / ``val`` / ``test_iid`` — seen repositories before the cut-off, random split
     stratified by repository and labels
"""
from __future__ import annotations

import hashlib
import json
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import taxonomy
from .config import DataConfig
from .dedup import exact_key, near_duplicate_clusters
from .repos import RepoSpec
from .text import clean_body, clean_title, content_features, find_boilerplate_lines, mask_repo_mentions

SPLITS = ["train", "val", "test_iid", "test_temporal", "test_unseen_repo"]
EVAL_SPLITS = ["val", "test_iid", "test_temporal", "test_unseen_repo"]


def normalise_labels(df: pd.DataFrame, specs: Dict[str, RepoSpec]) -> pd.DataFrame:
    type_l, prio_l, sev_l, prio_unusable, type_conf, prio_conf = [], [], [], [], [], []
    for repo, labels in zip(df["repo"], df["post_labels"]):
        spec = specs[repo]
        t, tc = taxonomy.resolve(labels, spec.type_labels, conflict="drop")
        p, pc = taxonomy.resolve(labels, spec.priority_labels, order=taxonomy.PRIORITY_CLASSES, conflict="highest")
        s, _ = taxonomy.resolve(labels, spec.severity_labels, order=taxonomy.SEVERITY_CLASSES, conflict="highest")
        type_l.append(t)
        type_conf.append(tc)
        prio_conf.append(pc)
        if spec.priority_usable:
            prio_l.append(p)
            prio_unusable.append(None)
        else:
            prio_l.append(None)
            prio_unusable.append(p)  # kept for analysis only
        sev_l.append(s)
    out = df.copy()
    out["type_label"] = type_l
    out["priority_label"] = prio_l
    out["severity_label"] = sev_l
    out["priority_label_unusable_scale"] = prio_unusable
    out["type_conflict"] = type_conf
    out["priority_conflict"] = prio_conf
    return out


def _stratified_cap(g: pd.DataFrame, cap: int, seed: int) -> pd.DataFrame:
    if len(g) <= cap:
        return g
    strata = g["type_label"].fillna("-") + "|" + g["priority_label"].fillna("-")
    frac = cap / len(g)
    parts = [s.sample(n=max(1, int(round(len(s) * frac))), random_state=seed) for _, s in g.groupby(strata)]
    # shuffle before trimming the rounding overflow so no stratum is systematically dropped
    return pd.concat(parts).sample(frac=1.0, random_state=seed).head(cap)


def assign_splits(df: pd.DataFrame, cfg: DataConfig) -> pd.Series:
    rng = np.random.default_rng(cfg.seed)
    split = pd.Series("train", index=df.index, dtype=object)
    cutoff = pd.Timestamp(cfg.temporal_cutoff, tz="UTC")
    unseen = df["repo"].isin(cfg.unseen_repos)
    split[unseen] = "test_unseen_repo"
    temporal = ~unseen & (df["created_at"] >= cutoff)
    split[temporal] = "test_temporal"
    pool = df[~unseen & ~temporal]
    strata = pool["repo"] + "|" + pool["type_label"].fillna("-") + "|" + pool["priority_label"].fillna("-")
    for _, idx in pool.groupby(strata).groups.items():
        idx = np.array(list(idx))
        rng.shuffle(idx)
        n = len(idx)
        n_val = int(round(n * cfg.val_frac))
        n_test = int(round(n * cfg.test_iid_frac))
        split[idx[:n_val]] = "val"
        split[idx[n_val:n_val + n_test]] = "test_iid"
    return split


def build_dataset(raw: pd.DataFrame, specs: Dict[str, RepoSpec], cfg: DataConfig = DataConfig()) -> Tuple[pd.DataFrame, dict]:
    report: Dict[str, object] = {"raw_issues": int(len(raw))}
    df = raw.copy()

    # 1. filters ---------------------------------------------------------------------------
    if cfg.drop_bot_authors:
        report["dropped_bot_authored"] = int(df["author_is_bot"].sum())
        df = df[~df["author_is_bot"]]
    df = df[df["title"].str.strip().str.len() > 0]

    # 2. labels -----------------------------------------------------------------------------
    df = normalise_labels(df, specs)
    report["type_label_conflicts_dropped"] = int(df["type_conflict"].sum())
    report["priority_label_conflicts_resolved_highest"] = int(df["priority_conflict"].sum())
    has_any = df["type_label"].notna() | df["priority_label"].notna()
    report["dropped_no_usable_label"] = int((~has_any).sum())
    df = df[has_any].copy()

    # 4. cleaning ---------------------------------------------------------------------------
    # Boilerplate lines are learned per repo from issue *bodies only* (no labels) created before the
    # temporal cut-off. This is transductive over train/val/test_iid and the unseen repos' history,
    # which mirrors deployment: an installed app can read a repository's past issues (or its
    # .github/ISSUE_TEMPLATE) before predicting. The learned sets are stored in the report and
    # travel with exported bundles, so inference strips exactly the same lines.
    cutoff = pd.Timestamp(cfg.temporal_cutoff, tz="UTC")
    boiler: Dict[str, set] = {}
    for repo, g in df.groupby("repo"):
        boiler[repo] = find_boilerplate_lines(g.loc[g["created_at"] < cutoff, "body"])
    report["boilerplate_lines_per_repo"] = {k: len(v) for k, v in boiler.items()}
    report["boilerplate"] = {k: sorted(v) for k, v in boiler.items()}
    report["cleaning"] = cfg.cleaning.as_dict()
    df = _apply_cleaning(df, cfg.cleaning, boiler)
    feats = pd.DataFrame([content_features(b) for b in df["body"]], index=df.index)
    df = pd.concat([df, feats.drop(columns=["is_question_title"])], axis=1)
    df["title_is_question"] = df["title_clean"].str.strip().str.endswith("?")
    df["has_body"] = df["body_clean"].str.len() > 0
    df["body_clean_chars"] = df["body_clean"].str.len()
    too_short = (df["title_clean"].str.len() + df["body_clean"].str.len()) < cfg.min_text_chars
    report["dropped_too_short"] = int(too_short.sum())
    df = df[~too_short]

    # 5. duplicates ---------------------------------------------------------------------------
    df = df.sort_values("created_at").reset_index(drop=True)
    df["exact_key"] = [exact_key(t, b) for t, b in zip(df["title_clean"], df["body_clean"])]
    dup_exact = df.duplicated("exact_key", keep="first")
    report["dropped_exact_duplicates"] = int(dup_exact.sum())
    df = df[~dup_exact].reset_index(drop=True)
    texts = (df["title_clean"] + " " + df["body_clean"].str[:3000]).tolist()
    clusters, pairs = near_duplicate_clusters(texts, threshold=cfg.near_dup_threshold, seed=cfg.seed)
    df["dup_cluster"] = clusters
    dup_near = df.duplicated("dup_cluster", keep="first")  # sorted by time -> keeps the earliest
    # How often do near-duplicates disagree on the label? (an estimate of label noise)
    conflicting = 0
    for i, j, _ in pairs:
        ti, tj = df.at[i, "type_label"], df.at[j, "type_label"]
        conflicting += int(ti is not None and tj is not None and ti != tj)
    report["near_duplicate_pairs"] = len(pairs)
    report["near_duplicate_pairs_with_conflicting_type"] = conflicting
    report["near_duplicate_pairs_cross_repo"] = int(sum(df.at[i, "repo"] != df.at[j, "repo"] for i, j, _ in pairs))
    report["dropped_near_duplicates"] = int(dup_near.sum())
    df = df[~dup_near].reset_index(drop=True)

    # 6. per-repo cap --------------------------------------------------------------------------
    if cfg.max_per_repo:
        before = len(df)
        df = pd.concat([_stratified_cap(g, cfg.max_per_repo, cfg.seed) for _, g in df.groupby("repo")])
        df = df.sort_values("created_at").reset_index(drop=True)
        report["dropped_by_repo_cap"] = int(before - len(df))

    # 7. splits ---------------------------------------------------------------------------------
    df["split"] = assign_splits(df, cfg)
    df["type_id"] = df["type_label"].map(taxonomy.TYPE2ID).fillna(-1).astype(int)
    df["priority_id"] = df["priority_label"].map(taxonomy.PRIORITY2ID).fillna(-1).astype(int)

    keep_cols = ["issue_uid", "repo", "number", "html_url", "created_at", "title", "body", "title_clean",
                 "body_clean", "author_association", "type_label", "priority_label", "severity_label",
                 "priority_label_unusable_scale", "type_id", "priority_id", "split", "has_body", "body_chars",
                 "body_clean_chars", "has_code_block", "has_traceback", "has_image", "has_url", "title_is_question",
                 "post_labels", "post_state", "post_state_reason", "post_comments"]
    df = df[keep_cols].copy()
    report["final_issues"] = int(len(df))
    report["data_version"] = dataset_version(df, cfg)
    return df, report


def _apply_cleaning(df: pd.DataFrame, cleaning, boiler: Dict[str, set]) -> pd.DataFrame:
    df = df.copy()
    df["title_clean"] = [clean_title(t, cleaning) for t in df["title"]]
    df["body_clean"] = [clean_body(b, cleaning, boiler.get(r)) for b, r in zip(df["body"], df["repo"])]
    if cleaning.mask_repo_name:
        df["title_clean"] = [mask_repo_mentions(t, r) for t, r in zip(df["title_clean"], df["repo"])]
        df["body_clean"] = [mask_repo_mentions(b, r) for b, r in zip(df["body_clean"], df["repo"])]
    return df


def with_cleaning(df: pd.DataFrame, cfg: DataConfig, data_report: dict) -> Tuple[pd.DataFrame, dict]:
    """Re-clean the *same* issues with a different CleaningConfig, keeping splits and labels.

    Used for the shortcut ablation (template stripping / name masking on vs off): because the
    issue set, splits and learned boilerplate sets are identical (taken from `data_report`), any
    score difference is caused by the cleaning switches. Returns (df, report); save both with
    `save_processed(..., set_latest=False)` so runs can record the preprocessing they used.
    """
    boiler = {r: set(v) for r, v in (data_report.get("boilerplate") or {}).items()}
    out = _apply_cleaning(df, cfg.cleaning, boiler)
    rep = {**data_report, "cleaning": cfg.cleaning.as_dict(), "derived_from": data_report.get("data_version")}
    rep["data_version"] = dataset_version(out, cfg)
    return out, rep


def dataset_version(df: pd.DataFrame, cfg: DataConfig) -> str:
    h = hashlib.sha1()
    h.update(json.dumps(cfg.as_dict(), sort_keys=True, default=str).encode())
    for row in df[["issue_uid", "type_label", "priority_label", "split"]].itertuples(index=False):
        h.update("|".join(map(str, row)).encode())
    return h.hexdigest()[:10]


def priority_view(df: pd.DataFrame, scheme: str = "4level") -> pd.Series:
    """Priority ids under the chosen scheme (`3level` merges critical into high)."""
    classes = taxonomy.priority_classes(scheme)
    lab = df["priority_label"].map(lambda x: taxonomy.map_priority_scheme(x, scheme))
    return lab.map({c: i for i, c in enumerate(classes)}).fillna(-1).astype(int)


def split_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for s in SPLITS:
        d = df[df["split"] == s]
        rows.append({"split": s, "issues": len(d), "repos": d["repo"].nunique(),
                     "with_type": int((d["type_id"] >= 0).sum()), "with_priority": int((d["priority_id"] >= 0).sum()),
                     "with_both": int(((d["type_id"] >= 0) & (d["priority_id"] >= 0)).sum()),
                     "date_min": d["created_at"].min(), "date_max": d["created_at"].max()})
    return pd.DataFrame(rows)


def save_processed(df: pd.DataFrame, report: dict, out_dir, set_latest: bool = True) -> str:
    from pathlib import Path

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ver = report["data_version"]
    df.to_parquet(out / f"issues_{ver}.parquet", index=False)
    (out / f"report_{ver}.json").write_text(json.dumps(report, indent=1, default=str))
    # Small sidecar read by training (recorded in each run's config.json) and by export.
    (out / f"preprocessing_{ver}.json").write_text(json.dumps(
        {"cleaning": report.get("cleaning"), "boilerplate": report.get("boilerplate", {})}, indent=1))
    if set_latest:
        (out / "LATEST").write_text(ver)
    return ver


def load_processed(out_dir, version: Optional[str] = None) -> Tuple[pd.DataFrame, dict]:
    from pathlib import Path

    out = Path(out_dir)
    version = version or (out / "LATEST").read_text().strip()
    df = pd.read_parquet(out / f"issues_{version}.parquet")
    report = json.loads((out / f"report_{version}.json").read_text())
    return df, report
