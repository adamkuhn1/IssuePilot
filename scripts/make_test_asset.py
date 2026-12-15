"""Rebuild tests/data/tiny-release.tar.gz, the release asset the Action tests use.

    python scripts/make_test_asset.py

It goes through the real pipeline (synthetic dataset -> tiny random DistilBERT -> export ->
verification -> make_release), so it needs the full environment (torch, transformers).
Re-run it, and commit the result, whenever the bundle format changes; tests/test_release.py
fails until you do. The model is random: its predictions are meaningless.
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from issuepilot.export import export_run, make_release  # noqa: E402
from tests.conftest import TEST_ASSET  # noqa: E402
from tests.fixtures import make_synthetic_dataset, release_sample, train_tiny  # noqa: E402


def main() -> None:
    df, report, *_ = make_synthetic_dataset()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        run_dir, _ = train_tiny(df, tmp / "runs")
        bundle = export_run(run_dir, tmp / "bundle", report, quantize=False)
        issues, labels = release_sample(df)
        rel = make_release(run_dir, bundle, tmp / "release", issues, labels)
        TEST_ASSET.parent.mkdir(exist_ok=True)
        shutil.copyfile(rel["asset"], TEST_ASSET)
    print(f"{TEST_ASSET.relative_to(ROOT)}: {TEST_ASSET.stat().st_size / 1e6:.2f} MB, sha256 {rel['sha256']}")


if __name__ == "__main__":
    main()
