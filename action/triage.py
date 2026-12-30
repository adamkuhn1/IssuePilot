"""IssuePilot GitHub Action: suggest or apply a bug / feature / question label for a new issue.

Flow:  event payload -> config (.github/issuepilot.yml) -> skip_reason() -> pinned model bundle
       (sha256-checked) -> calibrated prediction -> decide() -> job summary, and (balanced/strict
       only) one label
Issues that need no prediction (opened by a bot, or already carrying a category label) are skipped
before the 245 MB model is downloaded.

Modes (action input `mode`):
  suggest   (default) report the predicted category and calibrated confidence in the job
            summary; change nothing
  balanced  apply the label when confidence clears the per-class threshold chosen for 90% precision
  strict    the same with the thresholds chosen for 95% precision (fewer labels)
The thresholds were chosen on held-out validation repositories. They are targets measured there,
not guarantees: precision on a new repository can be lower.
Optional input `comment: true`: when no label is applied but the model clears the balanced
threshold, post one suggestion comment (never repeated; needs `issues: write`).

Safety rules:
* The issue title/body are untrusted. They are read from the event JSON file by Python, never
  interpolated into a shell command, and never printed (a line starting with "::" in the log
  would be interpreted by GitHub as a workflow command).
* The model is a pinned, hash-verified data bundle (ONNX + JSON); no downloaded code runs.
* Labels already on the issue are never removed or overridden; if a maintainer (or an issue
  template) already set a category label, the Action does nothing.
* Labels that do not exist in the repository are not created.
* Bounded work: GitHub caps an issue body at 65,536 characters; text cleaning is linear for the
  patterns that were quadratic, and the worst crafted body measured ~2 s. Bundle entries are size-capped.
* Re-running is safe: labels are re-read from the API (the event may be stale), so a second run
  sees the first run's label and does nothing; the comment carries a marker and is posted once.
  They are read again just before writing, in case someone labelled the issue during the download.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import sys
import tarfile
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import requests

API = os.environ.get("GITHUB_API_URL", "https://api.github.com").rstrip("/")
MARKER = "<!-- issuepilot -->"
_LABEL = re.compile(r"[^`<>\r\n]{1,50}")   # label names end up in markdown: keep them inert
BUNDLE_FILES = {"config.json", "tokenizer.json", "model.onnx"}
CLASSES = ("bug", "feature", "question")
MODES = {"suggest": None, "balanced": "precision_90", "strict": "precision_95"}
DEFAULT_CONFIG = {
    "labels": {"bug": "bug", "feature": "enhancement", "question": "question"},
    "skip_bots": True,
}
HINTS = {401: "the token was rejected", 403: "the workflow needs `permissions: issues: write` for this mode",
         404: "not found: check the repository name / that the issue exists", 410: "issues are disabled"}


# ----------------------------------------------------------------------------- decision (pure)
@dataclass
class Decision:
    add_labels: List[str] = field(default_factory=list)
    comment: Optional[str] = None
    notes: List[str] = field(default_factory=list)


def suggestion_comment(cls: str, label: str, confidence: float) -> str:
    return (f"{MARKER}\n**IssuePilot suggestion:** this looks like a **{cls}** report "
            f"(calibrated confidence {confidence:.0%}). If you agree, add the `{label}` label.\n\n"
            "<sub>Automatic suggestion from a text classifier trained on public GitHub issues; it can be wrong. "
            "It is posted once and never changes labels.</sub>")


def skip_reason(issue: dict, config: dict) -> Optional[str]:
    """Why this issue needs no prediction, or None. Needs no model, so run() asks before downloading one."""
    if config.get("skip_bots", True) and (issue.get("user") or {}).get("type") == "Bot":
        return "skipped: opened by a bot"
    existing = {l["name"].lower() for l in issue.get("labels", [])}
    category = set(config["labels"].values()) | set(DEFAULT_CONFIG["labels"].values())   # configured or standard names
    already = sorted(l for l in category if l.lower() in existing)
    return f"left unchanged: already labelled {already}" if already else None


def decide(issue: dict, prediction: dict, config: dict, repo_labels: set, mode: str,
           comment: bool = False) -> Decision:
    """What to do for one issue. No I/O, so every rule is unit-tested."""
    d = Decision()
    t, type_labels = prediction["type"], config["labels"]
    meets = t["meets"]
    d.notes.append(f"prediction: {t['prediction']} (calibrated confidence {t['confidence']:.2f}; "
                   f"clears balanced threshold: {'yes' if meets['precision_90'] else 'no'}, "
                   f"strict threshold: {'yes' if meets['precision_95'] else 'no'})")
    skip = skip_reason(issue, config)
    if skip:
        d.notes.append(skip)
        return d
    key = MODES[mode]
    label = type_labels.get(t["prediction"])
    if key is None:
        d.notes.append("suggest mode: no labels applied")
    elif not meets[key]:
        d.notes.append(f"{mode} mode: abstained, below the {t['prediction']} threshold; left for human triage")
    elif not label:
        d.notes.append(f"{mode} mode: no label is configured for {t['prediction']}")
    elif label.lower() not in repo_labels:
        d.notes.append(f"{mode} mode: label {label!r} does not exist in this repository (not created)")
    else:
        d.add_labels.append(label)
        d.notes.append(f"{mode} mode: clears the {t['prediction']} threshold; adding {label!r}")
    # Optional comment: only when no label was applied and the model clears the balanced (90%)
    # threshold, so uncertain issues get no noise.
    if comment and not d.add_labels and label and meets["precision_90"]:
        d.comment = suggestion_comment(t["prediction"], label, t["confidence"])
    return d


# ----------------------------------------------------------------------------- model bundle
MAX_BUNDLE_BYTES = 400 * 1024 * 1024   # downloaded archive
MAX_FILE_BYTES = 600 * 1024 * 1024     # each unpacked file (bounds decompression)


def fetch_bundle(url: str, sha256: str, dest_dir: Path) -> Path:
    """Download the model bundle, check it against the pinned sha256, and unpack only known
    data files into a fresh directory. Nothing is cached between runs: a cache entry could be
    written by another workflow and would not be covered by the pinned hash."""
    sha256 = sha256.strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", sha256):
        raise ValueError("model-sha256 must be 64 hex characters")
    if not url.startswith("https://"):
        raise ValueError("model-url must be https")
    h, buf = hashlib.sha256(), io.BytesIO()
    with requests.get(url, timeout=120, stream=True) as r:   # no token is sent to the model host
        if r.status_code >= 400:
            raise ValueError(f"could not download the model (HTTP {r.status_code}): check that model-url points "
                             "to a published release asset")
        for chunk in r.iter_content(1 << 20):
            if buf.tell() + len(chunk) > MAX_BUNDLE_BYTES:
                raise ValueError("model bundle is larger than 400 MB")
            h.update(chunk)
            buf.write(chunk)
    if h.hexdigest() != sha256:
        raise ValueError(f"model bundle sha256 mismatch: expected {sha256}, got {h.hexdigest()}. The file at model-url "
                         "is not the pinned model; refusing to run it")
    target = Path(tempfile.mkdtemp(prefix="issuepilot_", dir=dest_dir))
    try:
        extract_bundle(buf.getvalue(), target)
    except (tarfile.TarError, OSError, EOFError) as e:
        raise ValueError(f"model bundle is not a valid .tar.gz ({e})") from None
    verify_bundle(target)
    return target


def extract_bundle(data: bytes, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        for member in tar.getmembers():
            # Only plain files with expected names: no paths, links or devices.
            if not member.isfile() or member.name not in BUNDLE_FILES:
                raise ValueError(f"unexpected entry in model bundle: {member.name!r}")
            if member.size > MAX_FILE_BYTES:
                raise ValueError(f"model bundle entry {member.name!r} is too large")
            (target / member.name).write_bytes(tar.extractfile(member).read())


def verify_bundle(bundle: Path) -> None:
    """The bundle must be complete, and every extracted file listed in config.json with a matching hash."""
    if not BUNDLE_FILES <= {p.name for p in bundle.iterdir()}:
        raise ValueError(f"model bundle must contain exactly {sorted(BUNDLE_FILES)}")
    config = json.loads((bundle / "config.json").read_text())
    files = config.get("files", {})
    if not set(files) <= BUNDLE_FILES:
        raise ValueError("config.json lists unexpected files")
    if config.get("onnx_file") != "model.onnx":
        raise ValueError(f"model bundle must contain exactly {sorted(BUNDLE_FILES)} with onnx_file = model.onnx")
    unlisted = {p.name for p in bundle.iterdir()} - set(files) - {"config.json"}
    if unlisted:
        raise ValueError(f"bundle files without a recorded hash: {sorted(unlisted)}")
    for name, digest in files.items():
        if name != "config.json" and hashlib.sha256((bundle / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"{name} does not match the hash recorded in config.json")


def validate_config(user) -> dict:
    if not isinstance(user, dict):
        raise ValueError(".github/issuepilot.yml must be a mapping")
    unknown = set(user) - set(DEFAULT_CONFIG)
    if unknown:
        raise ValueError(f".github/issuepilot.yml: unknown keys {sorted(unknown)} (the mode is set in the workflow)")
    labels = user.get("labels", DEFAULT_CONFIG["labels"])
    if not isinstance(labels, dict) or not set(labels) <= set(CLASSES) or \
            not all(isinstance(v, str) and _LABEL.fullmatch(v) for v in labels.values()):
        raise ValueError(".github/issuepilot.yml: `labels` must map bug/feature/question to label names "
                         "(at most 50 characters, no backticks, angle brackets or line breaks)")
    if not isinstance(user.get("skip_bots", True), bool):
        raise ValueError(".github/issuepilot.yml: `skip_bots` must be true or false")
    return {**DEFAULT_CONFIG, **user, "labels": labels}


# ----------------------------------------------------------------------------- GitHub API
class GitHub:
    def __init__(self, token: str, repo: str):
        self.repo = repo
        self.s = requests.Session()
        self.s.headers.update({"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
                               "X-GitHub-Api-Version": "2022-11-28"})

    def _check(self, r: requests.Response, what: str):
        if r.status_code >= 400:
            hint = HINTS.get(r.status_code, "")
            raise RuntimeError(f"GitHub API error while {what}: HTTP {r.status_code}" + (f" ({hint})" if hint else "")
                               + f": {r.text[:200]}")
        return r.json() if r.content else None

    def config(self) -> dict:
        r = self.s.get(f"{API}/repos/{self.repo}/contents/.github/issuepilot.yml", timeout=30)
        if r.status_code == 404:
            return dict(DEFAULT_CONFIG)
        import yaml  # safe_load never constructs arbitrary Python objects

        data = self._check(r, "reading .github/issuepilot.yml")
        if data.get("encoding") != "base64" or not data.get("content"):
            raise ValueError(".github/issuepilot.yml could not be read (is it over 1 MB?)")
        user = yaml.safe_load(base64.b64decode(data["content"])) or {}
        return validate_config(user)

    def repo_labels(self) -> set:
        names, page = set(), 1
        while True:
            batch = self._check(self.s.get(f"{API}/repos/{self.repo}/labels", params={"per_page": 100, "page": page},
                                           timeout=30), "listing labels")
            names |= {l["name"].lower() for l in batch}
            if len(batch) < 100:
                return names
            page += 1

    def issue_labels(self, number: int) -> List[dict]:
        """Current labels (a re-run replays the original event, whose label list may be stale)."""
        return self._check(self.s.get(f"{API}/repos/{self.repo}/issues/{number}/labels", params={"per_page": 100},
                                      timeout=30), "reading the issue's labels")

    def comment_once(self, number: int, body: str) -> bool:
        """Post `body` unless an IssuePilot comment (marker) is already on the issue."""
        page = 1
        while True:
            batch = self._check(self.s.get(f"{API}/repos/{self.repo}/issues/{number}/comments",
                                           params={"per_page": 100, "page": page}, timeout=30), "listing comments")
            if any(MARKER in (c.get("body") or "") for c in batch):
                return False
            if len(batch) < 100:
                break
            page += 1
        self._check(self.s.post(f"{API}/repos/{self.repo}/issues/{number}/comments", json={"body": body}, timeout=30),
                    "commenting")
        return True

    def add_labels(self, number: int, labels: List[str]) -> None:
        self._check(self.s.post(f"{API}/repos/{self.repo}/issues/{number}/labels", json={"labels": labels}, timeout=30),
                    "adding labels")


# ----------------------------------------------------------------------------- entry point
def run(event: dict, gh, predictor_factory, bundle_fetcher, mode: str, log=print, comment: bool = False) -> Decision:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {sorted(MODES)}")
    issue, repo = event["issue"], event["repository"]["full_name"]
    if "pull_request" in issue:
        log("skipped: pull request")
        return Decision()
    config = gh.config()
    may_write = bool(MODES[mode] or comment)

    def with_current_labels(issue: dict) -> dict:
        """The event's label list can be stale. Only modes that can write to the issue spend an API call on it."""
        return {**issue, "labels": gh.issue_labels(issue["number"])} if may_write else issue

    issue = with_current_labels(issue)
    skip = skip_reason(issue, config)
    if skip:                                   # decided without the model, so it is never downloaded
        log(f"#{issue['number']}: {skip}")
        return Decision(notes=[skip])
    predictor = predictor_factory(bundle_fetcher())
    prediction = predictor.predict_batch([{"title": issue.get("title") or "", "body": issue.get("body") or "",
                                           "repo": repo}], threshold_key=MODES[mode] or "precision_95")[0]
    issue = with_current_labels(issue)         # someone may have labelled it while the model was downloading
    decision = decide(issue, prediction, config, gh.repo_labels() if MODES[mode] else set(), mode, comment)
    for note in decision.notes:
        log(f"#{issue['number']}: {note}")
    if decision.add_labels:
        gh.add_labels(issue["number"], decision.add_labels)
        decision.notes.append(f"applied {', '.join(map(repr, decision.add_labels))}")
        log(f"#{issue['number']}: {decision.notes[-1]}")
    if decision.comment:
        posted = gh.comment_once(issue["number"], decision.comment)
        decision.notes.append("posted a one-time suggestion comment" if posted
                              else "suggestion comment already present; not posted again")
        log(f"#{issue['number']}: {decision.notes[-1]}")
    return decision


def main() -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the issuepilot package next to action/
    from issuepilot.predict import IssuePilot

    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    gh = GitHub(os.environ["GITHUB_TOKEN"], event["repository"]["full_name"])
    work = Path(os.environ.get("RUNNER_TEMP") or tempfile.gettempdir())
    fetch = lambda: fetch_bundle(os.environ["ISSUEPILOT_MODEL_URL"], os.environ["ISSUEPILOT_MODEL_SHA256"], work)
    try:
        decision = run(event, gh, IssuePilot, fetch, os.environ.get("ISSUEPILOT_MODE", "suggest").strip().lower(),
                       comment=os.environ.get("ISSUEPILOT_COMMENT", "false").strip().lower() == "true")
    except Exception as e:  # one clear line in the log instead of a stack trace with issue data
        msg = f"{type(e).__name__}: {str(e)[:300]}"
        # Workflow-command escaping, so a message cannot start a new "::command" line.
        msg = msg.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
        print(f"::error::IssuePilot failed: {msg}")
        return 1
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as f:
            f.write("### IssuePilot\n" + "\n".join(f"- {n}" for n in decision.notes) + "\n\n"
                    "_Thresholds target 90% (balanced) / 95% (strict) precision on validation repositories; "
                    "precision on this repository may be lower._\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
