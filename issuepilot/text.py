"""Turn raw GitHub issue text into model input.

Two goals pull in different directions:
1. Remove *shortcuts* — text that reveals the label without describing the problem. Issue
   templates are the big one: a repo's bug template auto-applies the `bug` label and leaves
   headings like "### Describe the bug" in the body, so a model can learn "which form was
   used" instead of "what the issue says". The repository's own name is another (classes are
   unevenly spread across repos).
2. Keep real evidence available when the issue is opened: error messages, stack traces,
   reproduction code, expected/actual behaviour.

The same functions run at training time (dataset.py) and inside the GitHub Action
(predict.py), which is what keeps training and serving consistent. Pure Python: no torch.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Iterable, Optional, Set

_TYPE_WORDS = (
    r"bug(?:\s*report)?|bugfix|fix|regression|crash|defect|"
    r"feature(?:\s*request)?|feat|fr|enh|enhancement|improvement|proposal|suggestion|rfc|idea|request|"
    r"question|qst|qn|support|help|how\s*to|usage|"
    r"doc|docs|documentation"
)
# "[Bug]: ", "[BUG] ", "(feature request) ", "BUG: ", "feat(ui): ", "Question - "
_TITLE_PREFIX = re.compile(
    rf"^\s*(?:[\[\(【]\s*(?:{_TYPE_WORDS})\s*[\]\)】]\s*[:\-–]?|(?:{_TYPE_WORDS})\s*(?:\([^)]{{0,30}}\))?\s*[:\-–]\s)\s*",
    re.IGNORECASE,
)
_TYPE_EMOJI = re.compile(r"^\s*[\U0001F41B✨❓❔\U0001F680\U0001F4A1\U0001F4DD\U0001F527]+\s*")  # 🐛 ✨ ❓ 🚀 💡 📝 🔧

_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+.*$", re.MULTILINE)
# Leading indentation is [ \t]*, not \s*: with MULTILINE, \s* would rescan runs of blank lines from
# every line start (quadratic; a crafted 65 kB issue took 50 s). The output is the same because
# blank lines are collapsed at the end anyway (checked on the full raw dataset).
_CHECKBOX = re.compile(r"^[ \t]*[-*+]\s*\[[ xX]\].*$", re.MULTILINE)
_NO_RESPONSE = re.compile(r"^[ \t]*_?No response_?\s*$", re.MULTILINE | re.IGNORECASE)
_FENCE = re.compile(r"(```|~~~)[^\n]*\n(.*?)(?:\1|$)", re.DOTALL)
_DETAILS_OPEN = re.compile(r"<details>", re.IGNORECASE)
_DETAILS_CLOSE = re.compile(r"</details>", re.IGNORECASE)
_IMAGE_MD = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_IMAGE_HTML = re.compile(r"<img[^>]*>", re.IGNORECASE)
_URL = re.compile(r"https?://\S+")
_HTML_TAG = re.compile(r"</?[a-zA-Z][^>]{0,200}>")
_WS = re.compile(r"[ \t\r\f\v]+")
_MULTI_NL = re.compile(r"\n{3,}")
_TRACEBACK = re.compile(r"Traceback \(most recent call last\)|Exception in thread|panic:|"
                        r"\bat [\w.$]+\([\w.]+:\d+\)|Segmentation fault|stack trace|NullPointerException",
                        re.IGNORECASE)
# Generic words that happen to be repository names; masking them would delete normal vocabulary.
_REPO_NAME_STOPLIST = {"sdk", "core", "runtime", "frontend", "backend", "app", "cli", "api", "docs"}


@dataclass(frozen=True)
class CleaningConfig:
    """Cleaning switches. The field names are part of the v1 dataset version hash, keep them."""
    strip_title_type_markers: bool = True
    strip_html_comments: bool = True
    strip_headings: bool = True
    strip_checkboxes: bool = True
    strip_boilerplate_lines: bool = True
    code_block_max_lines: int = 8           # keep the head of each code/log block (tracebacks matter)
    details_max_lines: int = 4              # <details> blocks are usually environment dumps
    replace_urls: bool = True
    mask_repo_name: bool = True
    max_body_chars: int = 6000              # cap pathological logs before tokenisation

    def as_dict(self) -> dict:
        return asdict(self)


def clean_title(title: Optional[str], cfg: CleaningConfig = CleaningConfig()) -> str:
    t = (title or "").strip()
    if cfg.strip_title_type_markers:
        for _ in range(3):  # titles like "🐛 [BUG]: ..." carry several markers
            new = _TYPE_EMOJI.sub("", _TITLE_PREFIX.sub("", t))
            if new == t:
                break
            t = new
    return _WS.sub(" ", t).strip()


def _truncate_block(text: str, max_lines: int) -> str:
    lines = text.strip("\n").split("\n")
    if len(lines) <= max_lines:
        return "\n".join(lines)
    return "\n".join(lines[:max_lines] + [f"... [{len(lines) - max_lines} more lines]"])


def normalize_line(line: str) -> str:
    return _WS.sub(" ", line.strip().lower())


def find_boilerplate_lines(bodies: Iterable[Optional[str]], min_frac: float = 0.05,
                           min_count: int = 10, min_len: int = 6) -> Set[str]:
    """Lines that recur verbatim in >= 5% of one repository's issues: template prose such as
    "Please make sure you searched existing issues". Real content almost never repeats
    verbatim. Uses no labels."""
    bodies = [b for b in bodies if b]
    if not bodies:
        return set()
    counts: Counter = Counter()
    for b in bodies:
        b = strip_html_comments(b)
        counts.update({normalize_line(ln) for ln in b.split("\n") if len(normalize_line(ln)) >= min_len})
    threshold = max(min_count, int(min_frac * len(bodies)))
    return {ln for ln, c in counts.items() if c >= threshold}


def strip_html_comments(b: str) -> str:
    """Same result as re.sub(r"<!--.*?-->", "", b, flags=re.DOTALL), but linear: once one
    comment is unclosed, no later one can close either, so stop (the regex re-scanned the
    rest of the text from every "<!--")."""
    out, pos = [], 0
    while (i := b.find("<!--", pos)) >= 0 and (j := b.find("-->", i + 4)) >= 0:
        out.append(b[pos:i])
        pos = j + 3
    out.append(b[pos:])
    return "".join(out)


def _replace_details(b: str, fn) -> str:
    """Same result as re.sub(r"<details>(.*?)</details>", fn(inner), DOTALL | IGNORECASE), linear."""
    out, pos = [], 0
    while (m := _DETAILS_OPEN.search(b, pos)) and (c := _DETAILS_CLOSE.search(b, m.end())):
        out.append(b[pos:m.start()] + fn(b[m.end():c.start()]))
        pos = c.end()
    out.append(b[pos:])
    return "".join(out)


def clean_body(body: Optional[str], cfg: CleaningConfig = CleaningConfig(),
               boilerplate: Optional[Set[str]] = None) -> str:
    b = (body or "").replace("\r\n", "\n")
    if not b.strip():
        return ""
    if cfg.strip_html_comments:
        b = strip_html_comments(b)
    b = _FENCE.sub(lambda m: "\n" + _truncate_block(m.group(2), cfg.code_block_max_lines) + "\n", b)
    b = _replace_details(b, lambda inner: "\n" + _truncate_block(_HTML_TAG.sub("", inner), cfg.details_max_lines) + "\n")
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
    if len(b) > cfg.max_body_chars:  # keep head (problem statement) and tail (error output)
        head = int(cfg.max_body_chars * 0.75)
        b = b[:head] + "\n...\n" + b[-(cfg.max_body_chars - head):]
    return b


def mask_repo_mentions(text: str, repo: Optional[str]) -> str:
    """Replace the repository's own owner/name with "[project]" so "mentions zig" cannot act
    as a proxy for the class distribution of the zig repository."""
    if not text or not repo or "/" not in repo:
        return text
    owner, name = repo.split("/", 1)
    toks = {owner, name, name.replace("-", " "), name.replace("-", "")}
    for tok in sorted(toks, key=len, reverse=True):
        if len(tok) >= 3 and tok.lower() not in _REPO_NAME_STOPLIST:
            text = re.sub(rf"(?i)\b{re.escape(tok)}\b", "[project]", text)
    return text


def prepare_issue(title: str, body: str, repo: Optional[str] = None, boilerplate: Optional[Set[str]] = None,
                  cfg: CleaningConfig = CleaningConfig()) -> tuple:
    """The complete cleaning used for model input: (clean title, clean body)."""
    t, b = clean_title(title, cfg), clean_body(body, cfg, boilerplate)
    if cfg.mask_repo_name and repo:
        t, b = mask_repo_mentions(t, repo), mask_repo_mentions(b, repo)
    return t, b


def content_features(raw_body: Optional[str]) -> dict:
    """Creation-time body characteristics used only for data analysis."""
    b = raw_body or ""
    return {"body_chars": len(b), "has_code_block": "```" in b, "has_traceback": bool(_TRACEBACK.search(b)),
            "has_image": bool(_IMAGE_MD.search(b) or _IMAGE_HTML.search(b)), "has_url": bool(_URL.search(b))}
