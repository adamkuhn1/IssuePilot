"""Collect labelled issues from the GitHub REST API (only needed to rebuild the dataset).

Sampling: one search query per (repository, label, calendar year), at most `per_cell_cap`
issues each. Sampling per year stops the class from being confounded with the creation
date ("newest N per label" would give frequent labels a few months and rare labels years).

Each cell is written to its own .jsonl.gz file, atomically. Re-running skips finished cells,
so an interrupted collection resumes where it stopped. The token comes from Colab Secrets /
an environment variable and is never stored.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import random
import re
import time
from datetime import date
from pathlib import Path
from typing import Iterable, List, Optional

import pandas as pd
import requests

from .repos import RepoSpec

API = "https://api.github.com"


class GitHubError(RuntimeError):
    pass


class GitHubClient:
    """GET requests with rate-limit handling and retries."""

    def __init__(self, token: Optional[str], max_retries: int = 7, min_remaining: int = 5, verbose: bool = True):
        self.session = requests.Session()
        self.session.headers.update({"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28",
                                     "User-Agent": "IssuePilot-research"})
        if token:
            self.session.headers["Authorization"] = f"Bearer {token}"
        self.max_retries, self.min_remaining, self.verbose = max_retries, min_remaining, verbose
        self.stats = {"requests": 0, "retries": 0, "rate_limit_sleeps": 0}

    def _sleep(self, seconds: float, reason: str) -> None:
        if self.verbose:
            print(f"[github] {reason}; sleeping {seconds:.0f}s", flush=True)
        time.sleep(seconds)

    def get(self, path: str, params: Optional[dict] = None):
        url = path if path.startswith("http") else f"{API}/{path.lstrip('/')}"
        for attempt in range(self.max_retries + 1):
            self.stats["requests"] += 1
            try:
                r = self.session.get(url, params=params, timeout=30)
            except (requests.ConnectionError, requests.Timeout) as e:
                self.stats["retries"] += 1
                self._sleep(min(300, 2 * 2 ** attempt) * (0.5 + random.random()), f"network error {type(e).__name__}")
                continue
            remaining = r.headers.get("X-RateLimit-Remaining")
            reset = float(r.headers.get("X-RateLimit-Reset", time.time() + 60))
            if r.status_code == 200:
                if remaining is not None and int(remaining) <= self.min_remaining:
                    # The search API allows 30 requests/minute: wait for the window to reset.
                    self.stats["rate_limit_sleeps"] += 1
                    self._sleep(max(1.0, reset - time.time() + 2), f"rate budget low ({remaining} left)")
                return r.json()
            if r.status_code in (403, 429):
                if r.headers.get("Retry-After"):
                    self._sleep(float(r.headers["Retry-After"]), "secondary rate limit")
                elif remaining == "0":
                    self.stats["rate_limit_sleeps"] += 1
                    self._sleep(max(1.0, reset - time.time() + 2), "rate limit exhausted")
                elif "rate limit" in r.text.lower():
                    self.stats["retries"] += 1
                    self._sleep(min(300, 30 * 2 ** attempt), "secondary rate limit")
                else:
                    raise GitHubError(f"403 for {url}: {r.text[:200]}")
                continue
            if r.status_code >= 500 or r.status_code == 408:
                self.stats["retries"] += 1
                self._sleep(min(300, 2 * 2 ** attempt) * (0.5 + random.random()), f"HTTP {r.status_code}")
                continue
            if r.status_code == 422 and "search" in url and "1000" in r.text:
                return {"items": []}  # "only the first 1000 search results are available"
            # Other 422s are real errors: e.g. search answers 422 for a *renamed* repository.
            raise GitHubError(f"HTTP {r.status_code} for {url} {params}: {r.text[:300]}")
        raise GitHubError(f"giving up on {url} after {self.max_retries} retries")


def strip_issue(item: dict, repo: str) -> Optional[dict]:
    """Keep the fields we need. Anything that only exists after creation is prefixed `post_`
    so it can never be mistaken for a model input (labels are the *targets*)."""
    if "pull_request" in item:  # the search API also returns PRs
        return None
    login = (item.get("user") or {}).get("login") or ""
    return {
        "issue_uid": f"{repo}#{item['number']}", "repo": repo, "number": item["number"], "github_id": item["id"],
        "html_url": item.get("html_url"), "title": item.get("title") or "", "body": item.get("body") or "",
        "created_at": item.get("created_at"), "author_association": item.get("author_association"),
        "author_is_bot": (item.get("user") or {}).get("type") == "Bot" or login.endswith(("[bot]", "-bot")),
        "author_hash": hashlib.sha256(login.encode()).hexdigest()[:16] if login else None,  # login itself not stored
        "post_labels": [l["name"] if isinstance(l, dict) else l for l in item.get("labels", [])],
        "post_state": item.get("state"), "post_state_reason": item.get("state_reason"),
        "post_closed_at": item.get("closed_at"), "post_comments": item.get("comments"),
        "post_reactions": (item.get("reactions") or {}).get("total_count"),
        "post_assignees": len(item.get("assignees") or []), "post_milestone": (item.get("milestone") or {}).get("title"),
    }


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_").lower() or "x"


def collect_repo(client: GitHubClient, spec: RepoSpec, raw_dir: Path, start_year: int = 2019,
                 end_date: str = "2026-11-30", per_cell_cap: int = 80) -> dict:
    repo_dir = Path(raw_dir) / spec.name.replace("/", "__")
    meta = client.get(f"repos/{spec.name}")
    if meta.get("full_name", spec.name).lower() != spec.name.lower():
        raise GitHubError(f"{spec.name} was renamed to {meta['full_name']}; the search API does not follow renames")
    existing, page = set(), 1
    while True:
        batch = client.get(f"repos/{spec.name}/labels", params={"per_page": 100, "page": page})
        existing |= {l["name"].lower() for l in batch}
        if len(batch) < 100:
            break
        page += 1
    end = date.fromisoformat(end_date)
    fetched = skipped = 0
    for label in spec.labels_to_collect():
        if label.lower() not in existing:
            print(f"  ! {spec.name}: label {label!r} not found (renamed/deleted?)")
            continue
        for year in range(start_year, end.year + 1):
            path = repo_dir / f"{_slug(label)}__{year}__cap{per_cell_cap}.jsonl.gz"
            if path.exists():
                skipped += 1
                continue
            q = f'repo:{spec.name} is:issue label:"{label}" created:{year}-01-01..{min(date(year, 12, 31), end)}'
            items: List[dict] = []
            page = 1
            while len(items) < per_cell_cap:
                per_page = min(100, per_cell_cap - len(items))
                batch = client.get("search/issues", params={"q": q, "per_page": per_page, "page": page,
                                                            "sort": "created", "order": "desc"}).get("items", [])
                items += [s for s in (strip_issue(it, spec.name) for it in batch) if s]
                if len(batch) < per_page:
                    break
                page += 1
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            with gzip.open(tmp, "wt") as f:
                f.writelines(json.dumps(it) + "\n" for it in items)
            tmp.replace(path)  # atomic: a half-written cell is never mistaken for a finished one
            fetched += 1
    return {"repo": spec.name, "cells_fetched": fetched, "cells_skipped": skipped}


def collect(client: GitHubClient, specs: Iterable[RepoSpec], raw_dir: Path, **kw) -> pd.DataFrame:
    rows = []
    for spec in specs:
        print(f"→ {spec.name}", flush=True)
        rows.append(collect_repo(client, spec, raw_dir, **kw))
    return pd.DataFrame(rows)


def load_raw(raw_dir: Path, repos: Optional[Iterable[str]] = None) -> pd.DataFrame:
    """All collected cells as one DataFrame; an issue fetched via several labels appears once."""
    wanted = {r.replace("/", "__") for r in repos} if repos else None
    records = []
    for repo_dir in sorted(p for p in Path(raw_dir).iterdir() if p.is_dir()):
        if wanted is None or repo_dir.name in wanted:
            for f in sorted(repo_dir.glob("*.jsonl.gz")):
                with gzip.open(f, "rt") as fh:
                    records += [json.loads(line) for line in fh if line.strip()]
    df = pd.DataFrame.from_records(records).drop_duplicates(subset="issue_uid", keep="first").reset_index(drop=True)
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True)
    return df
