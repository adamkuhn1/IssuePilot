"""Resumable collection of labeled GitHub issues.

Sampling design
---------------
We query the search API per (repository, label, calendar year) with a per-cell cap:

    repo:{owner}/{repo} is:issue label:"{label}" created:{year}-01-01..{year}-12-31

Why not just page through ``/repos/{o}/{r}/issues?labels=...`` newest-first with a cap?
Because classes accumulate at very different rates: 1,500 newest bugs may span 6 months
while 1,500 newest questions span 5 years. Class would then be confounded with creation
date, and a temporal holdout would be dominated by one class. Per-year caps keep the time
distribution of each class comparable. (The search API returns at most 1,000 results per
query, which a per-year cell never needs.)

Storage / resume
----------------
Every (repo, label, year) cell is written as one gzip JSONL file under
``raw/{owner}__{repo}/``; a cell whose file exists is skipped on the next run. Interrupting
the notebook therefore loses at most one cell. Only fields we need are stored, and fields
that are *not* available at issue-creation time are prefixed ``post_`` so they cannot be
confused with model inputs.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import re
from datetime import date
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd

from .github import GitHubClient
from .repos import RepoSpec

# Fields that only exist after creation. Kept for EDA/analysis, never used as model input.
POST_CREATION_FIELDS = ("post_labels", "post_state", "post_state_reason", "post_closed_at",
                        "post_comments", "post_reactions", "post_assignees", "post_milestone")


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_").lower() or "x"


def strip_issue(item: dict, repo: str) -> Optional[dict]:
    if "pull_request" in item:  # the issues/search APIs also return PRs
        return None
    user = item.get("user") or {}
    login = user.get("login") or ""
    return {
        "issue_uid": f"{repo}#{item['number']}",
        "repo": repo,
        "number": item["number"],
        "github_id": item["id"],
        "html_url": item.get("html_url"),
        "title": item.get("title") or "",
        "body": item.get("body") or "",
        "created_at": item.get("created_at"),
        # author_association is reported as of *collection* time; it can drift (a contributor
        # may later become a member). Treated as approximately creation-time metadata.
        "author_association": item.get("author_association"),
        "author_is_bot": user.get("type") == "Bot" or login.endswith("[bot]") or login.endswith("-bot"),
        # Stable pseudonymous key (used only to analyse/group by author; logins are not stored).
        "author_hash": hashlib.sha256(login.encode()).hexdigest()[:16] if login else None,
        # ---- post-creation information (labels are the *targets*; the rest is analysis only)
        "post_labels": [l["name"] if isinstance(l, dict) else l for l in item.get("labels", [])],
        "post_state": item.get("state"),
        "post_state_reason": item.get("state_reason"),
        "post_closed_at": item.get("closed_at"),
        "post_comments": item.get("comments"),
        "post_reactions": (item.get("reactions") or {}).get("total_count"),
        "post_assignees": len(item.get("assignees") or []),
        "post_milestone": (item.get("milestone") or {}).get("title"),
    }


class Collector:
    def __init__(self, client: GitHubClient, raw_dir: Path, start_year: int = 2019,
                 end_date: str = "2026-11-30", per_cell_cap: int = 250, verbose: bool = True):
        self.client = client
        self.raw_dir = Path(raw_dir)
        self.start_year = start_year
        self.end_date = date.fromisoformat(end_date)
        self.per_cell_cap = per_cell_cap
        self.verbose = verbose

    def _cells(self, spec: RepoSpec) -> List[tuple]:
        cells = []
        for label in spec.labels_to_collect():
            for year in range(self.start_year, self.end_date.year + 1):
                lo = f"{year}-01-01"
                hi = min(date(year, 12, 31), self.end_date).isoformat()
                cells.append((label, year, lo, hi))
        return cells

    def cell_path(self, repo: str, label: str, year: int) -> Path:
        return self.raw_dir / repo.replace("/", "__") / f"{_slug(label)}__{year}__cap{self.per_cell_cap}.jsonl.gz"

    def collect_repo_metadata(self, spec: RepoSpec) -> dict:
        p = self.raw_dir / spec.name.replace("/", "__") / "_repo.json"
        if p.exists():
            return json.loads(p.read_text())
        meta, _ = self.client.get(f"repos/{spec.name}")
        if meta.get("full_name", spec.name).lower() != spec.name.lower():
            raise ValueError(f"{spec.name} was renamed/moved to {meta['full_name']}; update repos.py "
                             f"(the search API does not follow renames).")
        if meta.get("archived"):
            print(f"  ! {spec.name} is archived (labels/issues are frozen; still usable).")
        labels = []
        page = 1
        while True:
            batch, _ = self.client.get(f"repos/{spec.name}/labels", params={"per_page": 100, "page": page})
            labels += [{"name": l["name"], "description": l.get("description")} for l in batch]
            if len(batch) < 100:
                break
            page += 1
        out = {"name": spec.name, "language": meta.get("language"), "topics": meta.get("topics", []),
               "stars": meta.get("stargazers_count"), "created_at": meta.get("created_at"),
               "open_issues": meta.get("open_issues_count"), "labels": labels}
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=1))
        return out

    def collect_repo(self, spec: RepoSpec) -> Dict[str, int]:
        meta = self.collect_repo_metadata(spec)
        existing = {l["name"].lower() for l in meta["labels"]}
        missing = [l for l in spec.labels_to_collect() if l.lower() not in existing]
        if missing and self.verbose:
            print(f"  ! {spec.name}: labels not found in repo (renamed/deleted?): {missing}")
        n_new = n_skip = 0
        for label, year, lo, hi in self._cells(spec):
            if label.lower() not in existing:
                continue
            path = self.cell_path(spec.name, label, year)
            if path.exists():
                n_skip += 1
                continue
            items: List[dict] = []
            page = 1
            while len(items) < self.per_cell_cap:
                q = f'repo:{spec.name} is:issue label:"{label}" created:{lo}..{hi}'
                per_page = min(100, self.per_cell_cap - len(items))
                body, _ = self.client.get("search/issues", params={"q": q, "per_page": per_page, "page": page,
                                                                   "sort": "created", "order": "desc"})
                batch = body.get("items", [])
                items += [s for s in (strip_issue(it, spec.name) for it in batch) if s]
                if len(batch) < per_page:
                    break
                page += 1
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            with gzip.open(tmp, "wt") as f:
                for it in items:
                    f.write(json.dumps(it) + "\n")
            tmp.replace(path)  # atomic: a half-written cell is never mistaken for a finished one
            n_new += 1
        return {"cells_fetched": n_new, "cells_skipped_cached": n_skip}

    def collect(self, specs: Iterable[RepoSpec]) -> pd.DataFrame:
        rows = []
        for spec in specs:
            if self.verbose:
                print(f"→ {spec.name}")
            stats = self.collect_repo(spec)
            rows.append({"repo": spec.name, **stats})
            if self.verbose:
                print(f"  {stats}  client={self.client.stats}")
        return pd.DataFrame(rows)


def load_raw(raw_dir: Path, repos: Optional[Iterable[str]] = None) -> pd.DataFrame:
    """Read every collected cell, de-duplicate issues fetched via several labels."""
    raw_dir = Path(raw_dir)
    wanted = {r.replace("/", "__") for r in repos} if repos else None
    records = []
    for repo_dir in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        if wanted is not None and repo_dir.name not in wanted:
            continue
        for f in sorted(repo_dir.glob("*.jsonl.gz")):
            with gzip.open(f, "rt") as fh:
                records += [json.loads(line) for line in fh if line.strip()]
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame.from_records(records)
    df = df.drop_duplicates(subset="issue_uid", keep="first").reset_index(drop=True)
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True)
    return df


def load_repo_metadata(raw_dir: Path) -> Dict[str, dict]:
    out = {}
    for p in Path(raw_dir).glob("*/_repo.json"):
        m = json.loads(p.read_text())
        out[m["name"]] = m
    return out
