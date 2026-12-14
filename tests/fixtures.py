"""SYNTHETIC fixture data for offline pipeline smoke tests.

!!! These issues are generated from templates. They exist only to exercise the code paths
!!! (cleaning, dedup, splits, training, calibration, export) without network access.
!!! Metrics computed on them are meaningless and must never be reported as results.

The generator deliberately includes the nasty cases the real pipeline must handle:
issue-template boilerplate, title type prefixes, code blocks and stack traces, empty
bodies, very long bodies, exact and near duplicates, bot authors, conflicting labels,
priority-only and type-only issues, and a repository with a one-sided priority scale.

The helpers at the end build the shared test artefacts (dataset, a tiny trained model, a
release asset). They are used by tests/conftest.py and scripts/make_test_asset.py.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from issuepilot.repos import RepoSpec

SYNTHETIC_REPOS: Dict[str, RepoSpec] = {
    "synthetic/alpha": RepoSpec("synthetic/alpha", "Python", "synthetic",
                                {"bug": ["bug"], "feature": ["enhancement"], "question": ["question"]},
                                {"critical": ["P0"], "high": ["P1"], "medium": ["P2"], "low": ["P3"]}, priority_usable=True),
    "synthetic/beta": RepoSpec("synthetic/beta", "Go", "synthetic",
                               {"bug": ["kind/bug"], "feature": ["kind/feature"], "question": ["kind/support"]},
                               {"critical": ["priority/critical-urgent"], "high": ["priority/important-soon"],
                                "medium": ["priority/important-longterm"], "low": ["priority/backlog"]}, priority_usable=True),
    "synthetic/gamma": RepoSpec("synthetic/gamma", "TypeScript", "synthetic",
                                {"bug": ["Bug"], "feature": ["Suggestion"], "question": ["Question"]},
                                {"high": ["high priority"]}, priority_usable=False),
    "synthetic/delta": RepoSpec("synthetic/delta", "Rust", "synthetic",
                                {"bug": ["C-bug"], "feature": ["C-feature-request"], "question": ["C-question"]},
                                {"critical": ["P-critical"], "high": ["P-high"], "medium": ["P-medium"], "low": ["P-low"]},
                                priority_usable=True),
}
SYNTHETIC_UNSEEN = ("synthetic/delta",)

_OBJ = ["parser", "config loader", "dashboard", "cache", "scheduler", "CLI", "plugin system", "export dialog",
        "login page", "HTTP client", "database driver", "file watcher", "renderer", "test runner"]
_BUG = ["{o} crashes when the input is empty", "{o} throws an exception after upgrading",
        "Segfault in {o} on large files", "{o} returns wrong results for unicode input",
        "Memory leak in {o} after repeated calls", "{o} hangs forever on timeout", "Regression: {o} broken since last release"]
_FEAT = ["Add support for YAML in {o}", "Allow configuring retries in {o}", "Feature: dark mode for {o}",
         "Support streaming output in {o}", "Option to disable telemetry in {o}", "Expose a public API for {o}"]
_QUES = ["How do I configure {o} for multiple users?", "What is the recommended way to use {o}?",
         "Is it possible to run {o} offline?", "Why does {o} need admin rights?", "How can I debug {o}?"]
_BUG_BODY = ["Steps to reproduce: open the app and call the {o}. Expected it to work, but it fails.",
             "After updating, the {o} stopped working and now raises an error every time.",
             "The {o} produces incorrect output; this is a regression from the previous version."]
_FEAT_BODY = ["It would be great if the {o} could support this. Currently users must write a workaround.",
              "Proposal: add an option to the {o}. This would help teams that deploy at scale.",
              "Many users asked for this improvement to the {o}; it would make the workflow simpler."]
_QUES_BODY = ["I read the docs but could not find how to use the {o} in this setup. Any advice?",
              "I am new to this project. Could someone explain how the {o} is supposed to be used?",
              "Is there an example of using the {o}? I tried a few things without success."]
_TRACE = "```\nTraceback (most recent call last):\n  File \"main.py\", line 3, in <module>\n    run()\nValueError: invalid state\n" + \
         "\n".join(f"  frame {i}" for i in range(30)) + "\n```"
_TEMPLATE = ("<!-- Please fill in the template below -->\n### Describe the issue\n{body}\n### Environment\n"
             "- [x] I have searched existing issues\n- OS: Linux\n_No response_\n")


def make_synthetic_raw(n_per_repo: int = 220, seed: int = 0) -> Tuple[pd.DataFrame, Dict[str, RepoSpec]]:
    rng = np.random.default_rng(seed)
    rows: List[dict] = []
    gid = 0
    for repo, spec in SYNTHETIC_REPOS.items():
        for k in range(n_per_repo):
            gid += 1
            cls = rng.choice(["bug", "feature", "question"], p=[0.5, 0.3, 0.2])
            o = rng.choice(_OBJ)
            title = rng.choice({"bug": _BUG, "feature": _FEAT, "question": _QUES}[cls]).format(o=o)
            body = rng.choice({"bug": _BUG_BODY, "feature": _FEAT_BODY, "question": _QUES_BODY}[cls]).format(o=o)
            if cls == "bug" and rng.random() < 0.4:
                body += "\n" + _TRACE
            if rng.random() < 0.6:
                body = _TEMPLATE.format(body=body)
            if rng.random() < 0.15:
                title = {"bug": "[Bug]: ", "feature": "[Feature Request] ", "question": "Question: "}[cls] + title
            if rng.random() < 0.05:
                body = ""
            if rng.random() < 0.02:
                body = body + ("very long log line\n" * 2000)
            labels = []
            if rng.random() < 0.85:
                labels.append(spec.type_labels[cls][0])
            # priority correlates with type and with crash/regression words (a learnable signal)
            if spec.priority_labels and rng.random() < 0.6:
                if spec.priority_usable:
                    levels = ["low", "medium", "high", "critical"]
                    base = {"bug": 1.6, "feature": 0.7, "question": 0.3}[cls]
                    base += 1.0 if any(w in title.lower() for w in ("crash", "segfault", "regression", "leak")) else 0
                    lvl = levels[int(np.clip(round(base + rng.normal(0, 0.7)), 0, 3))]
                    if lvl in spec.priority_labels:
                        labels.append(spec.priority_labels[lvl][0])
                else:
                    labels.append(spec.priority_labels["high"][0])
            if rng.random() < 0.02:  # conflicting type labels
                labels += [v[0] for v in spec.type_labels.values()]
            day = pd.Timestamp("2023-01-01", tz="UTC") + pd.Timedelta(days=int(rng.integers(0, 1400)))
            rows.append({
                "issue_uid": f"{repo}#{k + 1}", "repo": repo, "number": k + 1, "github_id": gid,
                "html_url": f"https://example.invalid/{repo}/issues/{k + 1}", "title": title, "body": body,
                "created_at": day, "author_association": rng.choice(["NONE", "CONTRIBUTOR", "MEMBER"]),
                "author_is_bot": bool(rng.random() < 0.03), "author_hash": f"u{int(rng.integers(0, 80))}",
                "post_labels": labels, "post_state": "closed", "post_state_reason": "completed",
                "post_closed_at": None, "post_comments": int(rng.integers(0, 10)), "post_reactions": 0,
                "post_assignees": 0, "post_milestone": None,
            })
    df = pd.DataFrame(rows)
    # exact + near duplicates (re-filed issues)
    dups = df.sample(15, random_state=seed).copy()
    dups["issue_uid"] = dups["issue_uid"] + "-dup"
    dups["number"] = dups["number"] + 10_000
    dups["created_at"] = dups["created_at"] + pd.Timedelta(days=3)
    dups.loc[dups.index[:7], "body"] = dups.loc[dups.index[:7], "body"] + " Thanks!"
    df = pd.concat([df, dups], ignore_index=True)
    return df, dict(SYNTHETIC_REPOS)


# ----------------------------------------------------------------------------- shared test artefacts
TINY_MODEL = "hf-internal-testing/tiny-random-DistilBertModel"

# Synthetic stand-in for the V2 design: alpha = training repo (train/val_iid/test_iid/test_temporal),
# beta = repository-disjoint validation (val_repo), delta = dev_unseen, gamma = test_final.
SYNTHETIC_V2 = {"synthetic/beta": "val_repo", "synthetic/delta": "dev_unseen", "synthetic/gamma": "test_final"}


def make_synthetic_dataset():
    """(df, report, raw, specs, cfg): the synthetic issues through the real dataset build."""
    from issuepilot.dataset import DataConfig, build_dataset

    raw, specs = make_synthetic_raw(n_per_repo=160, seed=0)
    cfg = DataConfig(unseen_repos=("synthetic/delta",), temporal_cutoff="2026-01-01", max_per_repo=None)
    df, report = build_dataset(raw, specs, cfg)
    df["split_v2"] = df["split"].replace({"val": "val_iid"})
    for repo, split in SYNTHETIC_V2.items():
        df.loc[df["repo"] == repo, "split_v2"] = split
    return df, report, raw, specs, cfg


def train_tiny(df: pd.DataFrame, runs_dir):
    """A tiny random DistilBERT trained for two epochs: (run_dir, metrics)."""
    from issuepilot.train import TrainConfig, run_experiment

    cfg = TrainConfig(name="tiny", model_name=TINY_MODEL, epochs=2, batch_size=16,
                      max_length=64, title_max_tokens=16, lr=1e-3, checkpoint_every=5)
    metrics = run_experiment(cfg, df, runs_dir, "synthetic-v", cache_dir=runs_dir / "cache")
    return runs_dir / cfg.name, metrics


def release_sample(df: pd.DataFrame, n: int = 30):
    """Issues and labels used to verify a release candidate."""
    dev = df[(df.split_v2 == "dev_unseen") & (df.type_id >= 0)].head(n)
    issues = [{"title": t, "body": b, "repo": r} for t, b, r in zip(dev.title, dev.body, dev.repo)]
    return issues, dev.type_id.to_numpy()
