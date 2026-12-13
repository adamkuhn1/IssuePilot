"""Text normalisation for issue titles and bodies.

Design goals
------------
1. Remove *shortcuts* that would let a model read the label instead of the content.
   GitHub issue templates and issue forms frequently auto-apply the type label
   (``labels: [bug]`` in ``.github/ISSUE_TEMPLATE/bug.yml``), and the rendered body then
   contains headings such as ``### Describe the bug``. A model trained on those bodies
   learns "which template was used", which does not transfer to other repositories and
   says nothing about issues filed without a template.
2. Keep genuine signal that is available at issue-creation time: stack traces, error
   messages, reproduction code, expected/actual behaviour prose.
3. Bound the length of pathological bodies (multi-megabyte logs) before tokenisation.

Every step is switchable through :class:`CleaningConfig` so that the effect of template
stripping can be measured as an ablation instead of assumed.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, asdict
from typing import Iterable, Optional, Set

# Words that, when used as a bracketed or colon-terminated title prefix, encode the issue type.
_TYPE_WORDS = (
    r"bug(?:\s*report)?|bugfix|fix|regression|crash|defect|"
    r"feature(?:\s*request)?|feat|fr|enh|enhancement|improvement|proposal|suggestion|rfc|idea|request|"
    r"question|qst|qn|support|help|how\s*to|usage|"
    r"doc|docs|documentation"
)
# e.g. "[Bug]: ", "[BUG] ", "(feature request) ", "BUG: ", "feat(ui): ", "Question - "
_TITLE_PREFIX = re.compile(
    rf"^\s*(?:[\[\(【]\s*(?:{_TYPE_WORDS})\s*[\]\)】]\s*[:\-–]?|(?:{_TYPE_WORDS})\s*(?:\([^)]{{0,30}}\))?\s*[:\-–]\s)\s*",
    re.IGNORECASE,
)
# Emoji frequently used as type markers in titles (🐛 bug, ✨ feature, ❓ question, 🚀 feature, 💡 idea, 📝 docs).
_TYPE_EMOJI = re.compile(r"^\s*[\U0001F41B✨❓❔\U0001F680\U0001F4A1\U0001F4DD\U0001F527]+\s*")

_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+.*$", re.MULTILINE)
_CHECKBOX = re.compile(r"^\s*[-*+]\s*\[[ xX]\].*$", re.MULTILINE)
_NO_RESPONSE = re.compile(r"^\s*_?No response_?\s*$", re.MULTILINE | re.IGNORECASE)
_FENCE = re.compile(r"(```|~~~)[^\n]*\n(.*?)(?:\1|$)", re.DOTALL)
_DETAILS = re.compile(r"<details>(.*?)</details>", re.DOTALL | re.IGNORECASE)
_IMAGE_MD = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_IMAGE_HTML = re.compile(r"<img[^>]*>", re.IGNORECASE)
_URL = re.compile(r"https?://\S+")
_HTML_TAG = re.compile(r"</?[a-zA-Z][^>]{0,200}>")
_WS = re.compile(r"[ \t\r\f\v]+")
_MULTI_NL = re.compile(r"\n{3,}")


@dataclass(frozen=True)
class CleaningConfig:
    strip_title_type_markers: bool = True   # remove "[Bug]:" / "ENH:" / "🐛" prefixes from titles
    strip_html_comments: bool = True        # template instructions live in <!-- -->
    strip_headings: bool = True             # issue-form field headings ("### Describe the bug")
    strip_checkboxes: bool = True           # template checklists ("- [x] I searched existing issues")
    strip_boilerplate_lines: bool = True    # repo-specific lines that recur across many issues
    code_block_max_lines: int = 8           # keep the head of each code/log block (tracebacks matter)
    details_max_lines: int = 4              # <details> blocks are usually environment dumps
    replace_urls: bool = True
    mask_repo_name: bool = True             # "streamlit"/"zig" -> "[project]": repo identity is not a label signal
    max_body_chars: int = 6000              # hard cap before tokenisation (pathological logs)

    def as_dict(self) -> dict:
        return asdict(self)


def clean_title(title: Optional[str], cfg: CleaningConfig = CleaningConfig()) -> str:
    t = (title or "").strip()
    if cfg.strip_title_type_markers:
        # Repeat: titles like "[Bug] [Feature]: ..." or "🐛 [BUG]: ..." carry several markers.
        for _ in range(3):
            new = _TYPE_EMOJI.sub("", _TITLE_PREFIX.sub("", t))
            if new == t:
                break
            t = new
    return _WS.sub(" ", t).strip()


def _truncate_block(text: str, max_lines: int) -> str:
    lines = [ln for ln in text.strip("\n").split("\n")]
    if len(lines) <= max_lines:
        return "\n".join(lines)
    return "\n".join(lines[:max_lines] + [f"... [{len(lines) - max_lines} more lines]"])


def normalize_line(line: str) -> str:
    return _WS.sub(" ", line.strip().lower())


def find_boilerplate_lines(bodies: Iterable[Optional[str]], min_frac: float = 0.05,
                           min_count: int = 10, min_len: int = 6) -> Set[str]:
    """Return normalised lines that recur in many issues of one repository.

    Template prose ("Please make sure you have searched existing issues", "Steps to reproduce",
    "**Environment**") shows up in a large share of a repo's issues, while genuine content
    almost never repeats verbatim. Uses no labels, so it is safe to compute on unlabeled data;
    `dataset.py` computes it only from issues created before the temporal cut-off.
    """
    bodies = [b for b in bodies if b]
    if not bodies:
        return set()
    counts: Counter = Counter()
    for b in bodies:
        b = _HTML_COMMENT.sub("", b)
        counts.update({normalize_line(ln) for ln in b.split("\n") if len(normalize_line(ln)) >= min_len})
    threshold = max(min_count, int(min_frac * len(bodies)))
    return {ln for ln, c in counts.items() if c >= threshold}


def clean_body(body: Optional[str], cfg: CleaningConfig = CleaningConfig(),
               boilerplate: Optional[Set[str]] = None) -> str:
    b = (body or "").replace("\r\n", "\n")
    if not b.strip():
        return ""
    if cfg.strip_html_comments:
        b = _HTML_COMMENT.sub("", b)
    b = _FENCE.sub(lambda m: "\n" + _truncate_block(m.group(2), cfg.code_block_max_lines) + "\n", b)
    b = _DETAILS.sub(lambda m: "\n" + _truncate_block(_HTML_TAG.sub("", m.group(1)), cfg.details_max_lines) + "\n", b)
    if cfg.strip_checkboxes:
        b = _CHECKBOX.sub("", b)
    if cfg.strip_headings:
        b = _HEADING.sub("", b)
    b = _NO_RESPONSE.sub("", b)
    if cfg.strip_boilerplate_lines and boilerplate:
        b = "\n".join(ln for ln in b.split("\n") if normalize_line(ln) not in boilerplate)
    b = _IMAGE_MD.sub(" [image] ", b)
    b = _IMAGE_HTML.sub(" [image] ", b)
    if cfg.replace_urls:
        b = _URL.sub("[url]", b)
    b = _HTML_TAG.sub(" ", b)
    b = _WS.sub(" ", b)
    b = "\n".join(ln.strip() for ln in b.split("\n"))
    b = _MULTI_NL.sub("\n\n", b).strip()
    if len(b) > cfg.max_body_chars:
        # Keep head and tail: the problem statement is usually at the top, the error at the bottom.
        head = int(cfg.max_body_chars * 0.75)
        tail = cfg.max_body_chars - head
        b = b[:head] + "\n...\n" + b[-tail:]
    return b


# Generic words that happen to be repository names; masking them would delete ordinary vocabulary.
_REPO_NAME_STOPLIST = {"sdk", "core", "runtime", "frontend", "backend", "app", "cli", "api", "docs"}


def mask_repo_mentions(text: str, repo: Optional[str]) -> str:
    """Replace the repository's own owner/name tokens with "[project]".

    Classes are unevenly distributed across repositories, so a model can learn "mentions
    zig => question" — a shortcut that cannot transfer to unseen repositories. Masking the
    project's own name removes the most direct form of it (aliases such as `st.` for
    Streamlit are not caught).
    """
    if not text or not repo or "/" not in repo:
        return text
    owner, name = repo.split("/", 1)
    toks = {owner, name, name.replace("-", " "), name.replace("-", "")}
    for tok in sorted(toks, key=len, reverse=True):
        if len(tok) >= 3 and tok.lower() not in _REPO_NAME_STOPLIST:
            text = re.sub(rf"(?i)\b{re.escape(tok)}\b", "[project]", text)
    return text


# Lightweight content features that are available at creation time (used for EDA and as
# optional structured metadata). None of these use labels, comments, or later activity.
_TRACEBACK = re.compile(r"Traceback \(most recent call last\)|Exception in thread|panic:|"
                        r"\bat [\w.$]+\([\w.]+:\d+\)|Segmentation fault|stack trace|NullPointerException",
                        re.IGNORECASE)


def content_features(raw_body: Optional[str]) -> dict:
    b = raw_body or ""
    return {
        "body_chars": len(b),
        "has_code_block": "```" in b,
        "has_traceback": bool(_TRACEBACK.search(b)),
        "has_image": bool(_IMAGE_MD.search(b) or _IMAGE_HTML.search(b)),
        "has_url": bool(_URL.search(b)),
        "is_question_title": False,  # filled from title in dataset.py
    }
