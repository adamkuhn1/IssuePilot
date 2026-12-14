"""release.py on SYNTHETIC data: threshold review, real-world report, TF-IDF baseline.
Numbers are meaningless; the plumbing is the point."""
from __future__ import annotations

import tarfile

import numpy as np
import pandas as pd

from issuepilot import release
from issuepilot.repos import TYPE_CLASSES


def _realworld_frame(df):
    dev = df[(df.split_v2 == "dev_unseen") & (df.type_id >= 0)].head(40)
    f = pd.DataFrame({"uid": [f"x/y#{i}" for i in range(len(dev))], "repo": "x/y", "language": "Go",
                      "title": dev.title.to_numpy(), "body": dev.body.to_numpy(),
                      "label": [TYPE_CLASSES[i] for i in dev.type_id], "labels": [["l"]] * len(dev),
                      "url": "https://github.com/x/y", "label_source": "maintainer"})
    f["ambiguous"] = [i >= 36 for i in range(len(f))]
    f.loc[f.ambiguous, "label"] = None
    f["in_random_sample"] = ~f.ambiguous
    f["in_maintainer_sample"] = (~f.ambiguous) & (f.index % 2 == 0)
    f.loc[0, "body"] = ""
    return f


def test_threshold_review_and_per_repo(tiny_run, synthetic):
    df = synthetic[0]
    table, sets = release.threshold_review(tiny_run[0], df, min_accepted=5)
    assert set(table.fitted_on) == {"val_repo", "dev_unseen", "pooled"} and set(table.applied_to) == set(release.DEV_SPLITS)
    assert set(sets) == {"val_repo", "pooled"} and set(sets["pooled"]) == {"precision_90", "precision_95"}
    assert all(set(v) == set(TYPE_CLASSES) for v in sets["pooled"].values())
    per_repo = release.per_repo_precision(tiny_run[0], df, sets["pooled"])
    assert set(per_repo.repo) == {"synthetic/beta", "synthetic/delta"}


def test_realworld_report_through_the_release_asset(release_asset, synthetic, tmp_path):
    from issuepilot.predict import IssuePilot

    with tarfile.open(release_asset["asset"]) as tar:
        tar.extractall(tmp_path / "b", filter="data")
    frame = release.realworld_predictions(IssuePilot(tmp_path / "b"), _realworld_frame(synthetic[0]))
    assert frame["short_or_empty_body"].iloc[0] and frame["tokens"].max() <= 64
    rep = release.realworld_report(frame)
    assert list(rep["overview"].index) == ["random sample", "maintainer-labelled", "all scored"]
    assert rep["overview"].loc["random sample", "n"] == 36 and len(rep["ambiguous"]) == 4
    h = rep["helpfulness_maintainer_labelled"].set_index("mode")
    assert np.isclose(h.loc["strict", ["correct_label_applied", "wrong_label_applied", "no_action"]].sum(), 1.0)
    never = release.apply_thresholds(frame, {"precision_95": {c: 1.01 for c in TYPE_CLASSES}})
    assert not never["meets_precision_95"].any() and never["meets_precision_90"].equals(frame["meets_precision_90"])


def test_tfidf_baseline_on_realworld(synthetic):
    df, report = synthetic[0], synthetic[1]
    rw = _realworld_frame(df)
    pred = release.tfidf_realworld(df, rw, C=1.0, cleaning=report["cleaning"])
    assert len(pred) == len(rw) and set(pred) <= {0, 1, 2}


def _structure(x):
    return {k: _structure(v) for k, v in x.items()} if isinstance(x, dict) else type(x).__name__


def test_committed_test_asset_matches_the_current_release_format(release_asset):
    """tests/data/tiny-release.tar.gz stands in for a release in the torch-free Action tests.
    After a bundle format change, rebuild it: python scripts/make_test_asset.py"""
    import json

    from tests.conftest import TEST_ASSET

    def read(path):
        with tarfile.open(path) as tar:
            return sorted(tar.getnames()), json.load(tar.extractfile("config.json"))

    names, cfg = read(TEST_ASSET)
    fresh_names, fresh = read(release_asset["asset"])
    assert names == fresh_names and cfg["format_version"] == fresh["format_version"]
    assert _structure(cfg) == _structure(fresh)
