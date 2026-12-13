"""Label taxonomy: issue type, priority, and severity.

Definitions used throughout the project
----------------------------------------
* **Issue type** — what the reporter is asking for: ``bug`` (behaviour deviates from
  intended), ``feature`` (new capability or enhancement of existing behaviour), ``question``
  (usage/support request). Documentation, chores, CI failures, tracking issues, etc. are
  *out of scope* and dropped rather than forced into one of the three classes.

* **Priority** — a *scheduling* decision made by maintainers: how soon the project intends
  to act. Normalised to an ordinal 4-level scale (ascending):

      low < medium < high < critical

* **Severity** — the *technical impact* of a defect (crash, data loss, cosmetic). Several
  repositories label it separately from priority (microsoft/terminal ``Severity-*``,
  keycloak ``severity/*``, OpenSearch ``Severity-*``, MetaMask ``Sev*``). Severity is
  collected and stored but is **not** used as a priority target: a crash in an obscure
  experimental feature may be high severity yet low priority.

Missing labels
--------------
An issue *without* a priority label has **unknown** priority, not low priority. Most issues
are never prioritised (untriaged, closed quickly, or the project does not use priorities).
We therefore store ``None`` and mask the example out of the priority loss. In addition, a
repository's priority labels are only used when the repository actually uses a multi-level
scale (see ``repos.RepoSpec.priority_usable``); a repository that only ever applies
"high priority" would otherwise teach the model that the repository identity *is* the label.
"""
from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional, Tuple

TYPE_CLASSES: List[str] = ["bug", "feature", "question"]
PRIORITY_CLASSES: List[str] = ["low", "medium", "high", "critical"]  # ascending, ordinal
SEVERITY_CLASSES: List[str] = ["low", "medium", "high", "critical"]

TYPE2ID = {c: i for i, c in enumerate(TYPE_CLASSES)}
PRIORITY2ID = {c: i for i, c in enumerate(PRIORITY_CLASSES)}

# Priority levels that count as "genuinely high priority" for the miss-rate metric.
HIGH_PRIORITY_LEVELS = ("high", "critical")


def priority_classes(scheme: str = "4level") -> List[str]:
    """`3level` merges critical into high (useful when critical is too rare to learn)."""
    if scheme == "4level":
        return list(PRIORITY_CLASSES)
    if scheme == "3level":
        return ["low", "medium", "high"]
    raise ValueError(scheme)


def map_priority_scheme(label: Optional[str], scheme: str = "4level") -> Optional[str]:
    if label is None:
        return None
    if scheme == "3level" and label == "critical":
        return "high"
    return label


# ---------------------------------------------------------------------------------------
# Applying an explicit per-repository mapping
# ---------------------------------------------------------------------------------------

def resolve(labels: Iterable[str], mapping: Dict[str, List[str]],
            order: Optional[List[str]] = None, conflict: str = "drop") -> Tuple[Optional[str], bool]:
    """Map raw GitHub label names to one normalised class.

    `mapping` is {normalised_class: [raw label names]} (matched case-insensitively).
    Returns (class or None, had_conflict).

    conflict="drop":    more than one class present -> None (ambiguous, used for issue type)
    conflict="highest": take the highest class in `order` (used for priority: an issue
                        escalated from P2 to P1 sometimes keeps both labels; the escalation
                        is the maintainers' latest view)
    """
    lowered = {l.lower() for l in labels}
    hits = [cls for cls, raws in mapping.items() if any(r.lower() in lowered for r in raws)]
    if not hits:
        return None, False
    if len(hits) == 1:
        return hits[0], False
    if conflict == "highest" and order:
        return max(hits, key=order.index), True
    return None, True


# ---------------------------------------------------------------------------------------
# Heuristic suggestions for repositories that are not yet in the curated registry.
# These are *suggestions to audit*, never applied silently: label semantics vary between
# projects (e.g. "P1" is the top priority in one project and the second in another).
# ---------------------------------------------------------------------------------------

_PREFIX = re.compile(r"^(type|kind|issue|t|c|category|class|>)\s*[:/\-_ ]\s*", re.IGNORECASE)
_EMOJI_AND_SHORTCODES = re.compile(r":[a-z_]+:|[^\w\s:/\-]", re.IGNORECASE)

_TYPE_VOCAB = {
    "bug": {"bug", "bug report", "defect", "confirmed bug", "regression", "crash", "bug/regression"},
    "feature": {"feature", "feature request", "feature-request", "new feature", "enhancement",
                "improvement", "suggestion", "proposal", "feature proposal"},
    "question": {"question", "support", "usage question", "usage", "how to", "how-to", "support request"},
}
_PRIORITY_PATTERNS = [
    (re.compile(r"^(priority|prio|pri)?[\s:/\-_]*(p-?0|0|critical|critical-urgent|urgent|blocker|immediate)$", re.I), "critical"),
    (re.compile(r"^(priority|prio|pri)?[\s:/\-_]*(p-?1|1|high|important-soon|important)$", re.I), "high"),
    (re.compile(r"^(priority|prio|pri)?[\s:/\-_]*(p-?2|2|medium|normal|important-longterm)$", re.I), "medium"),
    (re.compile(r"^(priority|prio|pri)?[\s:/\-_]*(p-?[3-9]|[3-9]|low|backlog|minor)$", re.I), "low"),
]
_SEVERITY_HINT = re.compile(r"sev|severity|impact", re.I)


def normalize_label_name(name: str) -> str:
    n = _EMOJI_AND_SHORTCODES.sub(" ", name).strip().lower()
    n = _PREFIX.sub("", n)
    return re.sub(r"\s+", " ", n).strip()


def suggest_type(name: str) -> Optional[str]:
    n = normalize_label_name(name)
    for cls, vocab in _TYPE_VOCAB.items():
        if n in vocab:
            return cls
    return None


def suggest_priority(name: str) -> Optional[str]:
    if _SEVERITY_HINT.search(name):
        return None  # severity/impact is not priority
    raw = name.strip()
    if not re.search(r"prio|^p-?\d$|^p\d$|priority", raw, re.I):
        return None  # bare "critical" / "urgent" labels are ambiguous; require explicit priority wording
    stripped = re.sub(r"^(priority|prio|pri)\s*[:/\-_ ]\s*", "", raw, flags=re.I)
    for pat, cls in _PRIORITY_PATTERNS:
        if pat.match(stripped) or pat.match(raw):
            return cls
    return None


def suggest_mapping(label_names: Iterable[str]) -> Dict[str, Dict[str, List[str]]]:
    """Propose {type: {...}, priority: {...}, severity_candidates: [...]} for manual review."""
    out: Dict[str, Dict[str, List[str]]] = {"type": {}, "priority": {}, "severity_candidates": {"labels": []}}
    for name in label_names:
        t = suggest_type(name)
        if t:
            out["type"].setdefault(t, []).append(name)
        p = suggest_priority(name)
        if p:
            out["priority"].setdefault(p, []).append(name)
        if _SEVERITY_HINT.search(name):
            out["severity_candidates"]["labels"].append(name)
    return out
