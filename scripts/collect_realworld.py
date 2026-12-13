"""Collect the real-world evaluation set: issues from repositories that were never used in V1 or V2.

Ground truth is the category label a repository's maintainers use (bug / feature / question),
never a model's or an LLM's judgment. Sampling is random with a fixed seed and stratified by
repository and class; it is done before any prediction is made and never looks at the model.
For each sampled issue we also record *who applied the label* (a maintainer, the issue author
via an issue template, or a bot). Template labels exist the moment an issue is opened, so the
Action would skip those issues; the issues it actually acts on are the ones a maintainer had to
label. Two overlapping samples are therefore drawn per (repository, class) from one shuffled pool:
  random sample       the first 6 issues                        (in_random_sample)
  maintainer sample   the first 6 whose label a maintainer applied (in_maintainer_sample)

Issues carrying labels of two different classes are kept apart as "ambiguous": they are not
scored as right or wrong, only inspected.

    GITHUB_TOKEN=$(gh auth token) python scripts/collect_realworld.py
Outputs (artifacts/realworld/): realworld_issues.jsonl, manual_review.csv, collection.json
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from issuepilot.repos import REGISTRY  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "artifacts" / "realworld"
SEED, PER_CLASS, AMBIGUOUS_PER_REPO, MAX_WALK = 20261213, 6, 2, 60
CREATED_FROM, CREATED_TO = "2024-01-01", "2026-11-30"
# repository -> {class: [maintainer labels]}; chosen from each repository's label list before sampling.
REPOS = {
    "tokio-rs/tokio":           {"bug": ["C-bug"], "feature": ["C-feature-request", "C-enhancement"], "question": ["C-question"]},
    "python-poetry/poetry":     {"bug": ["kind/bug"], "feature": ["kind/feature", "kind/enhancement"], "question": ["kind/question"]},
    "nlohmann/json":            {"bug": ["kind: bug"], "feature": ["kind: enhancement/improvement"], "question": ["kind: question"]},
    "gohugoio/hugo":            {"bug": ["Bug"], "feature": ["Enhancement"], "question": ["Question"]},
    "rubocop/rubocop":          {"bug": ["bug"], "feature": ["feature request", "enhancement"], "question": ["question"]},
    "axios/axios":              {"bug": ["issue::bug"], "feature": ["issue::feature", "issue::enhancement"], "question": ["issue::question"]},
    "Alamofire/Alamofire":      {"bug": ["bug"], "feature": ["feature request", "enhancement"], "question": ["question", "support"]},
    "pydantic/pydantic":        {"bug": ["bug V2", "bug V1"], "feature": ["feature request"], "question": ["question"]},
    "tauri-apps/tauri":         {"bug": ["type: bug"], "feature": ["type: feature request"], "question": ["type: question"]},
    "jestjs/jest":              {"bug": [":bug: Bug"], "feature": [":rocket: Feature Request", ":rocket: Enhancement"],
                                 "question": [":speech_balloon: Question"]},
    "spring-projects/spring-boot": {"bug": ["type: bug"], "feature": ["type: enhancement"]},
}
LANGUAGE = {"tokio-rs/tokio": "Rust", "python-poetry/poetry": "Python", "nlohmann/json": "C++", "gohugoio/hugo": "Go",
            "rubocop/rubocop": "Ruby", "axios/axios": "JavaScript", "Alamofire/Alamofire": "Swift",
            "pydantic/pydantic": "Python", "tauri-apps/tauri": "Rust/TypeScript", "jestjs/jest": "JavaScript",
            "spring-projects/spring-boot": "Java"}


def session() -> requests.Session:
    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        sys.exit("set GITHUB_TOKEN (e.g. GITHUB_TOKEN=$(gh auth token)); it is read from the environment only")
    s = requests.Session()
    s.headers.update({"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"})
    return s


def get(s, url, **params):
    for attempt in range(5):
        r = s.get(url, params=params, timeout=60)
        if r.status_code in (403, 429) and "rate limit" in r.text.lower():
            time.sleep(60 * (attempt + 1))
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"rate limited: {url}")


def candidates(s, repo, label, pages=3):
    out = []
    for page in range(1, pages + 1):
        batch = get(s, f"https://api.github.com/repos/{repo}/issues", labels=label, state="all", per_page=100,
                    page=page, sort="created", direction="desc")
        out += [i for i in batch if "pull_request" not in i and CREATED_FROM <= i["created_at"][:10] <= CREATED_TO]
        if len(batch) < 100:
            break
    return out


def label_source(s, repo, issue, class_labels) -> dict:
    """Who applied the first category label: maintainer / author (issue template) / bot."""
    events = get(s, f"https://api.github.com/repos/{repo}/issues/{issue['number']}/events", per_page=100)
    for e in events:
        if e.get("event") == "labeled" and (e.get("label") or {}).get("name") in class_labels:
            actor = e.get("actor") or {}
            login = actor.get("login") or ""
            if actor.get("type") == "Bot" or login.endswith("[bot]"):
                kind = "bot"
            elif login == issue["user"]["login"]:
                kind = "author_or_template"
            else:
                kind = "maintainer"
            seconds = (time.mktime(time.strptime(e["created_at"], "%Y-%m-%dT%H:%M:%SZ"))
                       - time.mktime(time.strptime(issue["created_at"], "%Y-%m-%dT%H:%M:%SZ")))
            return {"label_source": kind, "labelled_after_s": int(seconds)}
    return {"label_source": "unknown", "labelled_after_s": None}


def main():
    used = {r.name.lower() for r in REGISTRY}
    assert not used & {r.lower() for r in REPOS}, "evaluation repositories must not overlap V1/V2"
    s, rng = session(), random.Random(SEED)
    rows, ambiguous = [], []
    for repo, mapping in REPOS.items():
        label_to_class = {l: c for c, ls in mapping.items() for l in ls}
        pools, seen = {}, {}
        for cls, labels in mapping.items():
            for label in labels:
                for i in candidates(s, repo, label):
                    seen[i["number"]] = i
        for i in seen.values():
            classes = {label_to_class[l["name"]] for l in i["labels"] if l["name"] in label_to_class}
            pools.setdefault("ambiguous" if len(classes) > 1 else classes.pop(), []).append(i)
        for cls in list(mapping) + ["ambiguous"]:
            pool = sorted(pools.get(cls, []), key=lambda i: i["number"])
            rng.shuffle(pool)
            k = AMBIGUOUS_PER_REPO if cls == "ambiguous" else PER_CLASS
            # Walk the shuffled pool: the first k issues form the random sample; keep walking (at most
            # MAX_WALK issues) until k issues whose label a maintainer applied are found as well.
            n_random = n_maint = 0
            for pos, i in enumerate(pool[:MAX_WALK]):
                in_random = pos < k
                src = label_source(s, repo, i, set(label_to_class))
                in_maint = cls != "ambiguous" and src["label_source"] == "maintainer" and n_maint < k
                if not (in_random or in_maint):
                    if n_maint >= k or cls == "ambiguous":
                        break
                    continue
                n_random += in_random
                n_maint += in_maint
                row = {"uid": f"{repo}#{i['number']}", "repo": repo, "language": LANGUAGE[repo],
                       "number": i["number"], "url": i["html_url"], "created_at": i["created_at"],
                       "state": i["state"], "title": i["title"], "body": (i.get("body") or "")[:100_000],
                       "labels": [l["name"] for l in i["labels"]], "label": None if cls == "ambiguous" else cls,
                       "ambiguous": cls == "ambiguous", "in_random_sample": in_random,
                       "in_maintainer_sample": in_maint, "author_association": i.get("author_association"), **src}
                (ambiguous if cls == "ambiguous" else rows).append(row)
                if pos + 1 >= k and (n_maint >= k or cls == "ambiguous"):
                    break
            print(f"{repo:30s} {cls:9s} pool={len(pool):4d} random={n_random} maintainer-labelled={n_maint}")
    OUT.mkdir(parents=True, exist_ok=True)
    data = rows + ambiguous
    path = OUT / "realworld_issues.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data))
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    (OUT / "collection.json").write_text(json.dumps({
        "seed": SEED, "per_class": PER_CLASS, "created_window": [CREATED_FROM, CREATED_TO], "repos": REPOS,
        "n_scored": len(rows), "n_ambiguous": len(ambiguous), "sha256": sha, "max_walk": MAX_WALK,
        "n_random_sample": sum(r["in_random_sample"] for r in rows),
        "n_maintainer_sample": sum(r["in_maintainer_sample"] for r in rows),
        "collected_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=1))
    write_manual_review(rows, random.Random(SEED + 1))
    print(f"{len(rows)} scored + {len(ambiguous)} ambiguous issues -> {path} (sha256 {sha[:12]})")


def write_manual_review(rows, rng, per_class=15):
    """A stratified sample (maintainer-labelled issues, by class) for independent human review:
    no model predictions, and the maintainer label is in the last column so you can cover it."""
    picked = []
    for cls in ("bug", "feature", "question"):
        pool = [r for r in rows if r["label"] == cls and r["in_maintainer_sample"]]
        picked += rng.sample(pool, min(per_class, len(pool)))
    rng.shuffle(picked)
    with open(OUT / "manual_review.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["uid", "url", "title", "body_excerpt", "your_label (bug/feature/question/unclear)",
                    "notes", "maintainer_label", "label_source"])
        for r in picked:
            body = re.sub(r"\s+", " ", r["body"])[:600]
            w.writerow([r["uid"], r["url"], r["title"], body, "", "", r["label"], r["label_source"]])


if __name__ == "__main__":
    main()
