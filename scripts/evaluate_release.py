"""Reproduce the fresh-repository evaluation from the published model, without Google Drive.

Downloads the model release pinned in action/action.yml, checks its SHA-256 exactly as the Action
does, and scores it on the 227 issues in artifacts/realworld/ (11 repositories never used for
training). CPU only; needs `pip install -r requirements.txt` (torch is not used).

    python scripts/evaluate_release.py                 # download the pinned release (245 MB)
    python scripts/evaluate_release.py --bundle FILE   # or use a local issuepilot-model.tar.gz
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "action")]

import pandas as pd  # noqa: E402

import triage  # noqa: E402
from issuepilot import release  # noqa: E402
from issuepilot.predict import IssuePilot  # noqa: E402


def pinned_release() -> tuple[str, str]:
    text = (ROOT / "action" / "action.yml").read_text()
    url = re.search(r"model-url:.*?default: (\S+)", text, re.S).group(1)
    sha = re.search(r"model-sha256:.*?default: (\S+)", text, re.S).group(1)
    return url, sha


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bundle", type=Path, help="local issuepilot-model.tar.gz instead of downloading")
    args = ap.parse_args()
    url, sha = pinned_release()
    with tempfile.TemporaryDirectory(prefix="issuepilot_eval_") as tmp:
        evaluate(url, sha, Path(tmp), args.bundle)


def evaluate(url: str, sha: str, work: Path, local_bundle: Path | None) -> None:
    if local_bundle:
        data = local_bundle.read_bytes()
        if hashlib.sha256(data).hexdigest() != sha:
            sys.exit(f"{local_bundle} does not match the pinned sha256 {sha}")
        bundle = work / "bundle"
        triage.extract_bundle(data, bundle)
        triage.verify_bundle(bundle)
    else:
        print(f"downloading {url}")
        bundle = triage.fetch_bundle(url, sha, work)
    print(f"model verified (sha256 {sha[:12]}…)")

    issues = release.load_realworld(ROOT / "artifacts" / "realworld" / "realworld_issues.jsonl")
    report = release.realworld_report(release.realworld_predictions(IssuePilot(bundle), issues))
    pd.set_option("display.width", 200)
    cols = ["n", "accuracy", "macro_f1", "balanced_coverage", "balanced_precision", "strict_coverage", "strict_precision"]
    print("\nFresh repositories (ground truth = each project's own label):")
    print(report["overview"][cols].astype(float).round(3).to_string())
    print("\nHow precise the applied labels are (95% Wilson interval, issues treated as independent):")
    print(report["overview"][[f"{m}_{c}" for m in ("balanced", "strict") for c in ("n_labelled", "precision_ci")]].to_string())
    print("\nPer class (all scored issues):")
    print(report["per_class"].round(3).to_string())


if __name__ == "__main__":
    main()
