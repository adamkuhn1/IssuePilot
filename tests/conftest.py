"""Shared fixtures. All data here is SYNTHETIC (tests/fixtures.py): it exercises code paths,
and any metric computed on it is meaningless.

Imports are kept inside the fixtures: the Action tests (test_action.py, test_end_to_end.py)
run in an inference-only environment without torch or pandas.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("ISSUEPILOT_DEVICE", "cpu")  # deterministic, and MPS lacks some training kernels

# A release asset made by scripts/make_test_asset.py from the tiny synthetic model. It lets the
# Action be tested end to end without torch; test_release.py checks it still matches make_release.
TEST_ASSET = Path(__file__).parent / "data" / "tiny-release.tar.gz"


@pytest.fixture(scope="session")
def synthetic():
    from tests.fixtures import make_synthetic_dataset

    return make_synthetic_dataset()


@pytest.fixture(scope="session")
def tiny_run(synthetic, tmp_path_factory):
    from tests.fixtures import train_tiny

    return train_tiny(synthetic[0], tmp_path_factory.mktemp("runs"))


@pytest.fixture(scope="session")
def tiny_bundle(tiny_run, synthetic, tmp_path_factory):
    from issuepilot.export import export_run

    return export_run(tiny_run[0], tmp_path_factory.mktemp("export") / "bundle", synthetic[1])


@pytest.fixture(scope="session")
def release_asset(tiny_run, tiny_bundle, synthetic, tmp_path_factory):
    """A release asset (verified fp32 ONNX + tokenizer + config, .tar.gz) made now from the tiny model."""
    from issuepilot.export import make_release
    from tests.fixtures import release_sample

    issues, labels = release_sample(synthetic[0])
    return make_release(tiny_run[0], tiny_bundle, tmp_path_factory.mktemp("release"), issues, labels)


@pytest.fixture(scope="session")
def test_bundle(tmp_path_factory):
    """TEST_ASSET unpacked and verified the way the Action does it."""
    import triage

    out = tmp_path_factory.mktemp("test_bundle")
    triage.extract_bundle(TEST_ASSET.read_bytes(), out)
    triage.verify_bundle(out)
    return out
