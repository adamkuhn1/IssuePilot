"""From raw issues to a labelled, de-duplicated, split dataset — and the V2 split view.

Normal use (V2): `load_dataset(processed_dir)` restores the dataset built in v1 from Google
Drive (read-only) and adds the V2 `split_v2` column. `build_dataset` is only needed to
rebuild from raw data; it reproduces the v1 output exactly (same rows, text, splits and
version hash). The test for that (tests/test_v1_compat.py, on synthetic data) was removed together
with the archived v1 code; both can be read at commit aa4dc49.

Build steps (order matters):
 1. drop bot-authored issues and empty titles
 2. map raw labels to classes per repository (repos.py); missing stays None, never "low"
 3. drop issues with neither a type nor a priority label
 4. clean text (text.py); per-repo boilerplate lines are learned from bodies only
 5. remove exact and near-duplicates *before* splitting, keeping the earliest copy
 6. cap each repository at `max_per_repo` issues (stratified by label)
 7. split: unseen repos / temporal (after the cut-off) / random train-val-test_iid
"""
from __future__ import annotations

import hashlib
import json
import re
import zlib
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .repos import BY_NAME, DEFAULT_UNSEEN_REPOS, DEV_UNSEEN_REPOS, FINAL_TEST_REPOS, PRIORITY_CLASSES, TYPE_CLASSES, VAL_REPOS, RepoSpec
from .text import CleaningConfig, clean_body, clean_title, content_features, find_boilerplate_lines, mask_repo_mentions

V2_SPLITS = ["train", "val_repo", "val_iid", "test_iid", "test_temporal", "dev_unseen", "test_final"]


@dataclass(frozen=True)
class DataConfig:
    """Field names/values are hashed into the v1 data version: do not rename."""
    cleaning: CleaningConfig = CleaningConfig()
    temporal_cutoff: str = "2025-07-01"
    unseen_repos: Tuple[str, ...] = tuple(DEFAULT_UNSEEN_REPOS)
    val_frac: float = 0.10
    test_iid_frac: float = 0.10
    near_dup_threshold: float = 0.8
    drop_bot_authors: bool = True
    min_text_chars: int = 15
    max_per_repo: Optional[int] = 2500
    seed: int = 13

    def as_dict(self) -> dict:
        return {**asdict(self), "unseen_repos": list(self.unseen_repos)}


# ----------------------------------------------------------------------------- labels
def resolve(labels, mapping: Dict[str, List[str]], order: Optional[List[str]] = None) -> Tuple[Optional[str], bool]:
    """Map raw label names to one class. Returns (class or None, had_conflict).
    Several type classes -> None (ambiguous). Several priority levels -> the highest
    (`order` given): an escalated issue sometimes keeps its old label too."""
    lowered = {l.lower() for l in labels}
    hits = [cls for cls, raws in mapping.items() if any(r.lower() in lowered for r in raws)]
    if len(hits) <= 1:
        return (hits[0] if hits else None), False
    return (max(hits, key=order.index) if order else None), True


def normalise_labels(df: pd.DataFrame, specs: Dict[str, RepoSpec]) -> pd.DataFrame:
    rows = []
    for repo, labels in zip(df["repo"], df["post_labels"]):
        spec = specs[repo]
        t, t_conflict = resolve(labels, spec.type_labels)
        p, p_conflict = resolve(labels, spec.priority_labels, PRIORITY_CLASSES)
        s, _ = resolve(labels, spec.severity_labels, PRIORITY_CLASSES)
        rows.append((t, p if spec.priority_usable else None, s, None if spec.priority_usable else p,
                     t_conflict, p_conflict))
    cols = ["type_label", "priority_label", "severity_label", "priority_label_unusable_scale",
            "type_conflict", "priority_conflict"]
    return df.assign(**dict(zip(cols, map(list, zip(*rows))))) if rows else df.assign(**{c: [] for c in cols})


# ----------------------------------------------------------------------------- duplicates
_TOKEN = re.compile(r"[a-z0-9_]+")
_PRIME = np.uint64((1 << 61) - 1)
_MAX32 = np.uint64((1 << 32) - 1)


def exact_key(title: str, body: str) -> str:
    return hashlib.sha1(" ".join(_TOKEN.findall(f"{title} {body[:5000]}".lower())).encode()).hexdigest()


def _shingles(text: str, k: int = 3, max_tokens: int = 600) -> set:
    toks = _TOKEN.findall(text.lower())[:max_tokens]
    if len(toks) < k:
        return {zlib.crc32(" ".join(toks).encode())} if toks else set()
    return {zlib.crc32(" ".join(toks[i:i + k]).encode()) for i in range(len(toks) - k + 1)}


def near_duplicate_clusters(texts: List[str], threshold: float = 0.8, num_perm: int = 128, bands: int = 16,
                            seed: int = 0) -> Tuple[np.ndarray, list]:
    """Cluster texts whose word-3-gram Jaccard similarity is >= threshold.

    MinHash compresses each text's shingle set into `num_perm` numbers whose agreement rate
    estimates Jaccard similarity; LSH puts texts that agree on a whole band of signatures into
    the same bucket, so only plausible pairs are compared (roughly linear instead of all pairs).
    Every candidate pair is then verified with the exact Jaccard similarity.
    """
    sets = [_shingles(t) for t in texts]
    rng = np.random.default_rng(seed)
    a = rng.integers(1, int(_PRIME), size=num_perm, dtype=np.uint64)
    b = rng.integers(0, int(_PRIME), size=num_perm, dtype=np.uint64)
    sigs = np.full((len(sets), num_perm), _MAX32, dtype=np.uint64)
    for i, s in enumerate(sets):
        if s:
            h = np.fromiter(s, dtype=np.uint64, count=len(s))
            sigs[i] = (((np.outer(a, h) + b[:, None]) % _PRIME) & _MAX32).min(axis=1)
    parent = list(range(len(texts)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    rows, verified, seen = num_perm // bands, [], set()
    for band in range(bands):
        buckets = defaultdict(list)
        for i in range(len(texts)):
            if sets[i]:
                buckets[sigs[i, band * rows:(band + 1) * rows].tobytes()].append(i)
        for members in buckets.values():
            if len(members) < 2:
                continue
            if len(members) > 200:  # huge bucket (templated issues): compare to the first member only
                pairs = [(members[0], m) for m in members[1:]]
            else:
                pairs = [(members[x], members[y]) for x in range(len(members)) for y in range(x + 1, len(members))]
            for i, j in pairs:
                if (i, j) in seen:
                    continue
                seen.add((i, j))
                inter = len(sets[i] & sets[j])
                jac = inter / (len(sets[i]) + len(sets[j]) - inter)
                if jac >= threshold:
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        parent[max(ri, rj)] = min(ri, rj)
                    verified.append((i, j, jac))
    return np.array([find(i) for i in range(len(texts))]), verified


# ----------------------------------------------------------------------------- build (v1)
def _stratified_cap(g: pd.DataFrame, cap: int, seed: int) -> pd.DataFrame:
    if len(g) <= cap:
        return g
    strata = g["type_label"].fillna("-") + "|" + g["priority_label"].fillna("-")
    frac = cap / len(g)
    parts = [s.sample(n=max(1, int(round(len(s) * frac))), random_state=seed) for _, s in g.groupby(strata)]
    return pd.concat(parts).sample(frac=1.0, random_state=seed).head(cap)


def assign_splits(df: pd.DataFrame, cfg: DataConfig) -> pd.Series:
    rng = np.random.default_rng(cfg.seed)
    split = pd.Series("train", index=df.index, dtype=object)
    unseen = df["repo"].isin(cfg.unseen_repos)
    temporal = ~unseen & (df["created_at"] >= pd.Timestamp(cfg.temporal_cutoff, tz="UTC"))
    split[unseen], split[temporal] = "test_unseen_repo", "test_temporal"
    pool = df[~unseen & ~temporal]
    strata = pool["repo"] + "|" + pool["type_label"].fillna("-") + "|" + pool["priority_label"].fillna("-")
    for _, idx in pool.groupby(strata).groups.items():
        idx = np.array(list(idx))
        rng.shuffle(idx)
        n_val, n_test = int(round(len(idx) * cfg.val_frac)), int(round(len(idx) * cfg.test_iid_frac))
        split[idx[:n_val]] = "val"
        split[idx[n_val:n_val + n_test]] = "test_iid"
    return split


def dataset_version(df: pd.DataFrame, cfg: DataConfig) -> str:
    h = hashlib.sha1(json.dumps(cfg.as_dict(), sort_keys=True, default=str).encode())
    for row in df[["issue_uid", "type_label", "priority_label", "split"]].itertuples(index=False):
        h.update("|".join(map(str, row)).encode())
    return h.hexdigest()[:10]


def clean_texts(df: pd.DataFrame, cleaning: CleaningConfig, boilerplate: Dict[str, set]) -> pd.DataFrame:
    df = df.copy()
    df["title_clean"] = [clean_title(t, cleaning) for t in df["title"]]
    df["body_clean"] = [clean_body(b, cleaning, boilerplate.get(r)) for b, r in zip(df["body"], df["repo"])]
    if cleaning.mask_repo_name:
        df["title_clean"] = [mask_repo_mentions(t, r) for t, r in zip(df["title_clean"], df["repo"])]
        df["body_clean"] = [mask_repo_mentions(b, r) for b, r in zip(df["body_clean"], df["repo"])]
    return df


def build_dataset(raw: pd.DataFrame, specs: Dict[str, RepoSpec] = BY_NAME,
                  cfg: DataConfig = DataConfig()) -> Tuple[pd.DataFrame, dict]:
    report: Dict[str, object] = {"raw_issues": int(len(raw))}
    df = raw.copy()
    if cfg.drop_bot_authors:  # bot-filed test failures dominate some repos and are trivially classified
        report["dropped_bot_authored"] = int(df["author_is_bot"].sum())
        df = df[~df["author_is_bot"]]
    df = normalise_labels(df[df["title"].str.strip().str.len() > 0], specs)
    report["type_label_conflicts_dropped"] = int(df["type_conflict"].sum())
    report["priority_label_conflicts_resolved_highest"] = int(df["priority_conflict"].sum())
    has_label = df["type_label"].notna() | df["priority_label"].notna()
    report["dropped_no_usable_label"] = int((~has_label).sum())
    df = df[has_label].copy()

    # Boilerplate is learned from bodies only (no labels) of issues before the temporal cut-off.
    cutoff = pd.Timestamp(cfg.temporal_cutoff, tz="UTC")
    boiler = {repo: find_boilerplate_lines(g.loc[g["created_at"] < cutoff, "body"]) for repo, g in df.groupby("repo")}
    report["boilerplate_lines_per_repo"] = {k: len(v) for k, v in boiler.items()}
    report["boilerplate"] = {k: sorted(v) for k, v in boiler.items()}
    report["cleaning"] = cfg.cleaning.as_dict()
    df = clean_texts(df, cfg.cleaning, boiler)
    feats = pd.DataFrame([content_features(b) for b in df["body"]], index=df.index)
    df = pd.concat([df, feats], axis=1)
    df["title_is_question"] = df["title_clean"].str.strip().str.endswith("?")
    df["has_body"] = df["body_clean"].str.len() > 0
    df["body_clean_chars"] = df["body_clean"].str.len()
    too_short = (df["title_clean"].str.len() + df["body_clean"].str.len()) < cfg.min_text_chars
    report["dropped_too_short"] = int(too_short.sum())
    df = df[~too_short].sort_values("created_at").reset_index(drop=True)

    df["exact_key"] = [exact_key(t, b) for t, b in zip(df["title_clean"], df["body_clean"])]
    dup = df.duplicated("exact_key", keep="first")
    report["dropped_exact_duplicates"] = int(dup.sum())
    df = df[~dup].reset_index(drop=True)
    clusters, pairs = near_duplicate_clusters((df["title_clean"] + " " + df["body_clean"].str[:3000]).tolist(),
                                              threshold=cfg.near_dup_threshold, seed=cfg.seed)
    df["dup_cluster"] = clusters
    report["near_duplicate_pairs"] = len(pairs)
    # Near-identical issues with different labels: a direct estimate of label noise.
    report["near_duplicate_pairs_with_conflicting_type"] = sum(
        int(df.at[i, "type_label"] is not None and df.at[j, "type_label"] is not None
            and df.at[i, "type_label"] != df.at[j, "type_label"]) for i, j, _ in pairs)
    report["near_duplicate_pairs_cross_repo"] = int(sum(df.at[i, "repo"] != df.at[j, "repo"] for i, j, _ in pairs))
    near = df.duplicated("dup_cluster", keep="first")  # sorted by time: keeps the earliest
    report["dropped_near_duplicates"] = int(near.sum())
    df = df[~near].reset_index(drop=True)

    if cfg.max_per_repo:
        before = len(df)
        df = pd.concat([_stratified_cap(g, cfg.max_per_repo, cfg.seed) for _, g in df.groupby("repo")])
        df = df.sort_values("created_at").reset_index(drop=True)
        report["dropped_by_repo_cap"] = int(before - len(df))

    df["split"] = assign_splits(df, cfg)
    df["type_id"] = df["type_label"].map({c: i for i, c in enumerate(TYPE_CLASSES)}).fillna(-1).astype(int)
    df["priority_id"] = df["priority_label"].map({c: i for i, c in enumerate(PRIORITY_CLASSES)}).fillna(-1).astype(int)
    keep = ["issue_uid", "repo", "number", "html_url", "created_at", "title", "body", "title_clean", "body_clean",
            "author_association", "type_label", "priority_label", "severity_label", "priority_label_unusable_scale",
            "type_id", "priority_id", "split", "has_body", "body_chars", "body_clean_chars", "has_code_block",
            "has_traceback", "has_image", "has_url", "title_is_question", "post_labels", "post_state",
            "post_state_reason", "post_comments"]
    df = df[keep].copy()
    report["final_issues"] = int(len(df))
    report["data_version"] = dataset_version(df, cfg)
    return df, report


def save_processed(df: pd.DataFrame, report: dict, processed_dir) -> str:
    out = Path(processed_dir)
    out.mkdir(parents=True, exist_ok=True)
    ver = report["data_version"]
    df.to_parquet(out / f"issues_{ver}.parquet", index=False)
    (out / f"report_{ver}.json").write_text(json.dumps(report, indent=1, default=str))
    (out / f"preprocessing_{ver}.json").write_text(json.dumps(
        {"cleaning": report.get("cleaning"), "boilerplate": report.get("boilerplate", {})}, indent=1))
    (out / "LATEST").write_text(ver)
    return ver


# ----------------------------------------------------------------------------- V2 view
def v2_split(df: pd.DataFrame) -> pd.Series:
    """V2 splits derived from the v1 splits (no recollection, no relabelling):

    * dev_unseen  — the v1 unseen-repository test set (ray, terminal, terraform, ClickHouse).
                    Inspected during v1, so it is now a development benchmark.
    * val_repo    — all issues of VAL_REPOS: repository-disjoint validation for early
                    stopping, temperature scaling and confidence thresholds.
    * test_final  — all issues of FINAL_TEST_REPOS: evaluated once, at the end.
    * train / val_iid / test_iid / test_temporal — the v1 assignment for the other 17 repos.
    """
    s = df["split"].replace({"val": "val_iid"}).copy()
    s[df["repo"].isin(DEV_UNSEEN_REPOS)] = "dev_unseen"
    s[df["repo"].isin(VAL_REPOS)] = "val_repo"
    s[df["repo"].isin(FINAL_TEST_REPOS)] = "test_final"
    return s


def v2_data_version(v1_version: str) -> str:
    design = json.dumps([DEV_UNSEEN_REPOS, VAL_REPOS, FINAL_TEST_REPOS])
    return f"{v1_version}-v2{hashlib.sha1(design.encode()).hexdigest()[:6]}"


def load_dataset(processed_dir, version: Optional[str] = None) -> Tuple[pd.DataFrame, dict]:
    """Restore the processed v1 dataset (read-only) and add the V2 split column."""
    processed_dir = Path(processed_dir)
    version = version or (processed_dir / "LATEST").read_text().strip()
    df = pd.read_parquet(processed_dir / f"issues_{version}.parquet")
    report = json.loads((processed_dir / f"report_{version}.json").read_text())
    df["split_v2"] = v2_split(df)
    report["v2_data_version"] = v2_data_version(version)
    return df, report


def split_summary(df: pd.DataFrame, split_col: str = "split_v2") -> pd.DataFrame:
    g = df.groupby(split_col)
    out = pd.DataFrame({"issues": g.size(), "repos": g["repo"].nunique(),
                        "with_type": g["type_id"].apply(lambda s: int((s >= 0).sum())),
                        "with_priority": g["priority_id"].apply(lambda s: int((s >= 0).sum()))})
    order = [s for s in V2_SPLITS + ["val", "test_unseen_repo"] if s in out.index]
    return out.loc[order]
