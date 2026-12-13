"""Shared fixtures. All data here is SYNTHETIC (tests/fixtures.py): it exercises code paths,
and any metric computed on it is meaningless."""
from __future__ import annotations

import os

os.environ.setdefault("ISSUEPILOT_DEVICE", "cpu")  # deterministic, and MPS lacks some training kernels
import pandas as pd
import pytest

from tests.fixtures import make_synthetic_raw

TINY_MODEL = "hf-internal-testing/tiny-random-DistilBertModel"

# Synthetic stand-in for the V2 design: alpha = training repo (train/val_iid/test_iid/test_temporal),
# beta = repository-disjoint validation (has priority labels, like the real VAL_REPOS),
# delta = dev_unseen, gamma = test_final (type labels only).
SYNTHETIC_V2 = {"synthetic/beta": "val_repo", "synthetic/delta": "dev_unseen", "synthetic/gamma": "test_final"}


@pytest.fixture(scope="session")
def synthetic():
    from issuepilot.dataset import DataConfig, build_dataset

    raw, specs = make_synthetic_raw(n_per_repo=160, seed=0)
    cfg = DataConfig(unseen_repos=("synthetic/delta",), temporal_cutoff="2026-01-01", max_per_repo=None)
    df, report = build_dataset(raw, specs, cfg)
    df["split_v2"] = df["split"].replace({"val": "val_iid"})
    for repo, split in SYNTHETIC_V2.items():
        df.loc[df["repo"] == repo, "split_v2"] = split
    return df, report, raw, specs, cfg


@pytest.fixture(scope="session")
def tiny_run(synthetic, tmp_path_factory):
    from issuepilot.train import TrainConfig, run_experiment

    df = synthetic[0]
    runs = tmp_path_factory.mktemp("runs")
    cfg = TrainConfig(name="tiny_mtl", model_name=TINY_MODEL, tasks=("type", "priority"), epochs=2, batch_size=16,
                      max_length=64, title_max_tokens=16, lr=1e-3, checkpoint_every=5)
    metrics = run_experiment(cfg, df, runs, "synthetic-v", cache_dir=runs / "cache")
    return runs / cfg.name, metrics


@pytest.fixture(scope="session")
def tiny_bundle(tiny_run, synthetic, tmp_path_factory):
    from issuepilot.export import export_run

    return export_run(tiny_run[0], tmp_path_factory.mktemp("export") / "bundle", synthetic[1])


def make_v2_frame(rows):
    """Minimal frame for split logic tests: rows = [(repo, v1_split)]."""
    return pd.DataFrame(rows, columns=["repo", "split"])


@pytest.fixture(scope="session")
def release_asset(tiny_run, tiny_bundle, synthetic, tmp_path_factory):
    """A real release asset (verified fp32 ONNX + tokenizer + config, .tar.gz) from the tiny model."""
    from issuepilot.export import make_release

    df = synthetic[0]
    dev = df[(df.split_v2 == "dev_unseen") & (df.type_id >= 0)].head(30)
    issues = [{"title": t, "body": b, "repo": r} for t, b, r in zip(dev.title, dev.body, dev.repo)]
    return make_release(tiny_run[0], tiny_bundle, tmp_path_factory.mktemp("release"), issues, dev.type_id.to_numpy())
