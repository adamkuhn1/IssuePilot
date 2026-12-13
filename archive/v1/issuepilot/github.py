"""Minimal, robust GitHub REST client for research data collection.

Features
--------
* Token from Colab Secrets / env var (never hard-coded) — see `env.get_secret`.
* Primary rate limit: reads ``X-RateLimit-Remaining``/``Reset`` and sleeps until reset
  instead of failing. The search API has its own, smaller budget (30 req/min).
* Secondary rate limits / abuse detection: honours ``Retry-After``, else backs off.
* Transient failures (5xx, timeouts, connection resets): exponential backoff with jitter.
* Conditional requests: responses are cached on disk with their ETag; re-requests send
  ``If-None-Match`` and a ``304 Not Modified`` reply is served from cache and does not count
  against the primary rate limit. Re-running collection is therefore cheap.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import requests

API = "https://api.github.com"


class GitHubError(RuntimeError):
    pass


class GitHubClient:
    def __init__(self, token: Optional[str], cache_dir: Optional[Path] = None, max_retries: int = 7,
                 min_remaining: int = 5, timeout: float = 30.0, verbose: bool = True):
        self.session = requests.Session()
        self.session.headers.update({
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "IssuePilot-research",
        })
        if token:
            self.session.headers["Authorization"] = f"Bearer {token}"
        self.authenticated = bool(token)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_retries = max_retries
        self.min_remaining = min_remaining
        self.timeout = timeout
        self.verbose = verbose
        self.stats = {"requests": 0, "cache_hits_304": 0, "retries": 0, "rate_limit_sleeps": 0}

    # ------------------------------------------------------------------ caching
    def _cache_path(self, url: str, params: Optional[dict]) -> Optional[Path]:
        if not self.cache_dir:
            return None
        key = url + "?" + json.dumps(params or {}, sort_keys=True)
        h = hashlib.sha1(key.encode()).hexdigest()
        return self.cache_dir / h[:2] / f"{h}.json.gz"

    @staticmethod
    def _read_cache(p: Optional[Path]) -> Optional[dict]:
        if p and p.exists():
            try:
                with gzip.open(p, "rt") as f:
                    return json.load(f)
            except (OSError, json.JSONDecodeError):
                return None
        return None

    @staticmethod
    def _write_cache(p: Optional[Path], etag: Optional[str], body: Any) -> None:
        if not p or not etag:
            return
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        with gzip.open(tmp, "wt") as f:
            json.dump({"etag": etag, "body": body}, f)
        tmp.replace(p)

    # ------------------------------------------------------------------ requests
    def _log(self, msg: str) -> None:
        if self.verbose:
            print(f"[github] {msg}", flush=True)

    def _sleep_until(self, reset_epoch: float, reason: str) -> None:
        wait = max(1.0, reset_epoch - time.time() + 2)
        self.stats["rate_limit_sleeps"] += 1
        self._log(f"{reason}; sleeping {wait:.0f}s")
        time.sleep(wait)

    def get(self, path_or_url: str, params: Optional[dict] = None, use_cache: bool = True) -> Tuple[Any, Dict[str, str]]:
        url = path_or_url if path_or_url.startswith("http") else f"{API}/{path_or_url.lstrip('/')}"
        cache_p = self._cache_path(url, params) if use_cache else None
        cached = self._read_cache(cache_p)
        headers = {"If-None-Match": cached["etag"]} if cached else {}

        for attempt in range(self.max_retries + 1):
            try:
                self.stats["requests"] += 1
                r = self.session.get(url, params=params, headers=headers, timeout=self.timeout)
            except (requests.ConnectionError, requests.Timeout) as e:
                self._backoff(attempt, f"network error: {e.__class__.__name__}")
                continue

            remaining = r.headers.get("X-RateLimit-Remaining")
            reset = float(r.headers.get("X-RateLimit-Reset", time.time() + 60))

            if r.status_code == 304 and cached is not None:
                self.stats["cache_hits_304"] += 1
                return cached["body"], dict(r.headers)
            if r.status_code == 200:
                body = r.json()
                self._write_cache(cache_p, r.headers.get("ETag"), body)
                if remaining is not None and int(remaining) <= self.min_remaining:
                    self._sleep_until(reset, f"rate budget low ({remaining} left, resource={r.headers.get('X-RateLimit-Resource')})")
                return body, dict(r.headers)
            if r.status_code in (403, 429):
                if r.headers.get("Retry-After"):
                    self._sleep_until(time.time() + float(r.headers["Retry-After"]), "secondary rate limit (Retry-After)")
                elif remaining == "0":
                    self._sleep_until(reset, "primary rate limit exhausted")
                elif "rate limit" in r.text.lower():
                    self._backoff(attempt, "secondary rate limit", base=30)
                else:
                    raise GitHubError(f"403 Forbidden for {url}: {r.text[:200]}")
                continue
            if r.status_code >= 500 or r.status_code == 408:
                self._backoff(attempt, f"HTTP {r.status_code}")
                continue
            if r.status_code == 422 and "search" in url and "1000" in r.text:
                # "Only the first 1000 search results are available": an expected end of results.
                return {"items": [], "total_count": 0, "incomplete_results": True}, dict(r.headers)
            # Any other 422 is a real error. Notably, the search API answers 422 for a *renamed*
            # repository (REST redirects old names, search does not) — never treat it as "0 issues".
            raise GitHubError(f"HTTP {r.status_code} for {url} params={params}: {r.text[:300]}")
        raise GitHubError(f"Giving up on {url} after {self.max_retries} retries")

    def _backoff(self, attempt: int, reason: str, base: float = 2.0) -> None:
        self.stats["retries"] += 1
        wait = min(300.0, base * (2 ** attempt)) * (0.5 + random.random())
        self._log(f"{reason}; retry {attempt + 1}/{self.max_retries} in {wait:.0f}s")
        time.sleep(wait)

    def rate_limit(self) -> dict:
        body, _ = self.get("rate_limit", use_cache=False)
        return {k: {"remaining": v["remaining"], "limit": v["limit"], "reset": v["reset"]}
                for k, v in body.get("resources", {}).items() if k in ("core", "search")}
