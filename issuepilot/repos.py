"""Curated repository registry with explicit, audited label mappings.

Static data (not logic): which raw GitHub labels mean which normalised class, per repository.

Every mapping below was checked against the live label list *and label descriptions* of
the repository (survey: 2026-12-12, see `docs/label_survey.md`). Explicit mappings are
preferred over regex heuristics because label semantics differ between projects: "P1" is
the top bucket in Ansible ("Immediate Attention Required") but the second bucket in Flutter
("High-priority issues at the top of the work list", below P0).

Priority alignment to the shared ordinal scale (low < medium < high < critical) is a
*judgement call* recorded here so that it can be criticised and changed. Notes per repo
quote or paraphrase the label descriptions used to make the call.

Taxonomy
--------
* issue type: bug / feature / question. Docs, chores, CI failures etc. are out of scope.
* priority: a maintainer's *scheduling* decision, ordinal low < medium < high < critical.
* severity: technical impact; stored separately and never used as a priority target.
A missing label means *unknown*, never "low".

`priority_usable=False` marks repositories whose priority labels are present but do not form
a usable multi-level scale (e.g. Zulip applies "priority: high" ~2,000 times but
"priority: low" 13 times and "priority: medium" once). Using them would teach the model
"Zulip ⇒ high", so their priority labels are stored for analysis but masked from training.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass(frozen=True)
class RepoSpec:
    name: str
    language: str
    domain: str
    type_labels: Dict[str, List[str]] = field(default_factory=dict)
    priority_labels: Dict[str, List[str]] = field(default_factory=dict)
    severity_labels: Dict[str, List[str]] = field(default_factory=dict)
    priority_usable: bool = False
    notes: str = ""

    def labels_to_collect(self) -> List[str]:
        out: List[str] = []
        for mapping in (self.type_labels, self.priority_labels if self.priority_usable else {}):
            for raws in mapping.values():
                out += [r for r in raws if r not in out]
        return out


K8S_PRIORITY = {
    "critical": ["priority/critical-urgent"],
    "high": ["priority/important-soon"],
    "medium": ["priority/important-longterm"],
    "low": ["priority/backlog", "priority/awaiting-more-evidence"],
}

REGISTRY: List[RepoSpec] = [
    # ---------------------------------------------------------------- type + usable priority
    RepoSpec("kubernetes/kubernetes", "Go", "infrastructure",
             {"bug": ["kind/bug"], "feature": ["kind/feature"], "question": ["kind/support"]},
             K8S_PRIORITY, priority_usable=True,
             notes="critical-urgent='Must be actively worked on ... right now'; awaiting-more-evidence "
                   "is described as 'Lowest priority' and merged into low."),
    RepoSpec("rust-lang/rust", "Rust", "compiler",
             {"bug": ["C-bug"], "feature": ["C-feature-request", "C-enhancement"]},
             {"critical": ["P-critical"], "high": ["P-high"], "medium": ["P-medium"], "low": ["P-low"]},
             priority_usable=True, notes="Priorities are assigned by the compiler prioritization WG, mostly to bugs/regressions."),
    RepoSpec("cockroachdb/cockroach", "Go", "database",
             {"bug": ["C-bug"], "feature": ["C-enhancement"], "question": ["C-question"]},
             {"critical": ["P-0"], "high": ["P-1"], "medium": ["P-2"], "low": ["P-3"]},
             priority_usable=True, notes="P-n are fix SLAs (2 weeks / 1 month / 3 months / none). Many C-bug issues are "
                                         "bot-filed test failures; bot authors are removed in dataset.py."),
    RepoSpec("dart-lang/sdk", "Dart", "language/sdk",
             {"bug": ["type-bug"], "feature": ["type-enhancement"], "question": ["type-question"]},
             {"critical": ["P0"], "high": ["P1"], "medium": ["P2"], "low": ["P3", "P4"]},
             priority_usable=True, notes="P0='serious issue requiring immediate resolution'; P4 has no description, merged into low."),
    RepoSpec("flutter/flutter", "Dart", "ui-framework",
             {"bug": ["c: crash", "c: regression"], "feature": ["c: new feature", "c: proposal"]},
             {"critical": ["P0"], "high": ["P1"], "medium": ["P2"], "low": ["P3"]},
             priority_usable=True, notes="No generic bug label; crash/regression used as precise bug subsets. No question label."),
    RepoSpec("ray-project/ray", "Python", "ml-infrastructure",
             {"bug": ["bug"], "feature": ["enhancement"], "question": ["question"]},
             {"critical": ["P0"], "high": ["P1"], "medium": ["P2"], "low": ["P3"]},
             priority_usable=True, notes="P0='fixed in short order', P1='within a few weeks', P2='important, not time-critical'."),
    RepoSpec("keycloak/keycloak", "Java", "security/identity",
             {"bug": ["kind/bug"], "feature": ["kind/enhancement", "kind/feature"]},
             {"critical": ["priority/blocker"], "high": ["priority/important"], "medium": ["priority/normal"], "low": ["priority/low"]},
             {"critical": ["severity/critical"], "high": ["severity/high"], "medium": ["severity/medium"], "low": ["severity/low"]},
             priority_usable=True, notes="Separate priority/* and severity/* label families."),
    RepoSpec("microsoft/terminal", "C++", "developer-tools",
             {"bug": ["Issue-Bug"], "feature": ["Issue-Feature"], "question": ["Issue-Question"]},
             {"critical": ["Priority-0"], "high": ["Priority-1"], "medium": ["Priority-2"], "low": ["Priority-3"]},
             {"critical": ["Severity-Blocking", "Severity-DataLoss"], "high": ["Severity-Crash"]},
             priority_usable=True, notes="Severity-* (Crash/DataLoss/Blocking) is distinct from Priority-*."),
    RepoSpec("microsoft/PowerToys", "C#", "desktop-utilities",
             {"bug": ["Issue-Bug"], "feature": ["Idea-Enhancement", "Idea-New PowerToy", "Issue-Feature"], "question": ["Issue-Question"]},
             {"critical": ["Priority-0"], "high": ["Priority-1"], "medium": ["Priority-2"], "low": ["Priority-3"]},
             priority_usable=True, notes="Priority-n descriptions are bug-specific ('release-blocking', 'high', 'medium', 'low')."),
    RepoSpec("apache/airflow", "Python", "data-orchestration",
             {"bug": ["kind:bug"], "feature": ["kind:feature"]},
             {"critical": ["priority:critical"], "high": ["priority:high"], "medium": ["priority:medium"], "low": ["priority:low"]},
             priority_usable=True),
    RepoSpec("streamlit/streamlit", "Python", "web-framework",
             {"bug": ["type:bug"], "feature": ["type:enhancement"], "question": ["type:question"]},
             {"critical": ["priority:P0"], "high": ["priority:P1"], "medium": ["priority:P2"], "low": ["priority:P3", "priority:P4"]},
             priority_usable=True, notes="P2='medium-high, fix within two weeks' -> medium; P3='worth fixing without urgency' and "
                                         "P4='not worth fixing without additional signals' -> low (judgement call)."),
    RepoSpec("angular/angular", "TypeScript", "web-framework",
             {"bug": ["type: bug/fix"], "feature": ["feature"]},
             {"critical": ["P0"], "high": ["P1"], "medium": ["P2"], "low": ["P3", "P4", "P5"]},
             priority_usable=True, notes="Angular's P-scale is defined by user impact (P0 'outage, no workaround'), i.e. closer "
                                         "to severity than in other repos. Mostly P3/P4 in practice."),
    RepoSpec("ansible/ansible", "Python", "automation",
             {"bug": ["bug"], "feature": ["feature"]},
             {"critical": ["P1"], "high": ["P2"], "low": ["P3"]},
             priority_usable=True, notes="Three levels only: P1 'Immediate Attention Required', P2 'Issue Blocks Release', "
                                         "P3 'Approved, No Time Limitation'. No medium level."),
    RepoSpec("dotnet/aspnetcore", "C#", "web-framework",
             {"bug": ["bug"], "feature": ["enhancement"], "question": ["question"]},
             {"critical": ["Priority:0"], "high": ["Priority:1"], "medium": ["Priority:2"], "low": ["Priority:3"]},
             {"critical": ["severity-blocking"], "high": ["severity-major"], "medium": ["severity-minor"],
              "low": ["severity-nice-to-have"]},
             priority_usable=True),
    RepoSpec("dotnet/runtime", "C#", "runtime",
             {"bug": ["bug"], "feature": ["enhancement"], "question": ["question"]},
             {"critical": ["Priority:0"], "high": ["Priority:1"], "medium": ["Priority:2"], "low": ["Priority:3"]},
             priority_usable=True),
    # ---------------------------------------------------------------- type only
    RepoSpec("microsoft/vscode", "TypeScript", "editor",
             {"bug": ["bug"], "feature": ["feature-request"], "question": ["*question"]}),
    RepoSpec("microsoft/TypeScript", "TypeScript", "compiler",
             {"bug": ["Bug"], "feature": ["Suggestion"], "question": ["Question"]}),
    RepoSpec("pandas-dev/pandas", "Python", "data-science",
             {"bug": ["Bug"], "feature": ["Enhancement"], "question": ["Usage Question"]},
             notes="The single repository used by the original project."),
    RepoSpec("scikit-learn/scikit-learn", "Python", "machine-learning",
             {"bug": ["Bug"], "feature": ["New Feature", "Enhancement"], "question": ["Question"]},
             notes="Has 'High Priority'/'Low Priority' but no medium level and sparse use; not used for priority."),
    RepoSpec("hashicorp/terraform", "Go", "infrastructure-as-code",
             {"bug": ["bug"], "feature": ["enhancement"], "question": ["question"]}),
    RepoSpec("ziglang/zig", "Zig", "compiler",
             {"bug": ["bug"], "feature": ["enhancement", "proposal"], "question": ["question"]}),
    RepoSpec("ClickHouse/ClickHouse", "C++", "database",
             {"bug": ["bug"], "feature": ["enhancement"], "question": ["question"]}),
    RepoSpec("denoland/deno", "Rust/TypeScript", "runtime",
             {"bug": ["bug"], "feature": ["suggestion"], "question": ["question"]}),
    RepoSpec("dotnet/roslyn", "C#", "compiler",
             {"bug": ["Bug"], "feature": ["Feature Request"], "question": ["Question"]}),
    RepoSpec("MetaMask/metamask-extension", "JavaScript", "web3/browser-extension",
             {"bug": ["type-bug"], "feature": ["type-enhancement"]},
             severity_labels={"high": ["Sev1-high"], "medium": ["Sev2-normal"], "low": ["Sev3-low"]},
             notes="Uses severity (Sev1-3) rather than priority; 'Priority - High/Medium/Low' has <10 uses."),
    RepoSpec("opensearch-project/OpenSearch", "Java", "search-engine",
             {"bug": ["bug"], "feature": ["enhancement"], "question": ["question"]},
             notes="Priority-* labels exist but have <100 uses in total."),
    RepoSpec("zulip/zulip", "Python", "chat",
             {"bug": ["bug"], "feature": ["new feature"], "question": ["question"]},
             {"critical": ["priority: critical"], "high": ["priority: high"], "medium": ["priority: medium"], "low": ["priority: low"]},
             priority_usable=False, notes="Priority scale is effectively one-sided (high ~1,950, medium 1, low 13)."),
]

BY_NAME = {r.name: r for r in REGISTRY}

# Repositories held out entirely (never seen in training) to estimate cross-repository
# generalisation. Chosen for diversity of language/domain and so that both tasks are
# represented: two have usable priority labels, two are type-only.
DEFAULT_UNSEEN_REPOS = ["ray-project/ray", "microsoft/terminal", "hashicorp/terraform", "ClickHouse/ClickHouse"]

# ---------------------------------------------------------------------------------------------
# V2 evaluation design (see docs/RESEARCH.md §2). Derived from the v1 dataset without recollection.
# ---------------------------------------------------------------------------------------------
TYPE_CLASSES: List[str] = ["bug", "feature", "question"]
PRIORITY_CLASSES: List[str] = ["low", "medium", "high", "critical"]   # ascending
ELEVATED_PRIORITY = ("high", "critical")                               # the "elevated vs normal" view

# The v1 unseen-repository test set has been inspected many times, so in V2 it is a
# *development* benchmark for cross-repository generalisation.
DEV_UNSEEN_REPOS = list(DEFAULT_UNSEEN_REPOS)
# Repository-disjoint validation: used for early stopping, calibration and thresholds.
VAL_REPOS = ["kubernetes/kubernetes", "dotnet/aspnetcore", "pandas-dev/pandas"]
# Fresh repository-disjoint final test. V2 models never train on these repositories and
# nothing is tuned on them; evaluate once, at the end (train.evaluate_final).
FINAL_TEST_REPOS = ["dart-lang/sdk", "keycloak/keycloak", "zulip/zulip"]


def type_classes_used(repo: str) -> List[str]:
    """Issue-type classes a repository can express (7 repos have no 'question' label)."""
    return [c for c in TYPE_CLASSES if c in BY_NAME[repo].type_labels] if repo in BY_NAME else list(TYPE_CLASSES)


# Tiny subset for smoke tests (fast to collect, both tasks present).
SMOKE_REPOS = ["microsoft/terminal", "streamlit/streamlit", "ziglang/zig"]


def get_specs(names: Optional[List[str]] = None) -> List[RepoSpec]:
    if names is None:
        return list(REGISTRY)
    missing = [n for n in names if n not in BY_NAME]
    if missing:
        raise KeyError(f"Unknown repos (add a RepoSpec first): {missing}")
    return [BY_NAME[n] for n in names]
