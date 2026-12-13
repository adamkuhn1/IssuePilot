"""release.py on SYNTHETIC data: threshold review, length review, real-world report, TF-IDF
baseline, manual-review agreement. Numbers are meaningless; the plumbing is the point."""
from __future__ import annotations

import tarfile
from pathlib import Path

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


def test_length_review(tiny_run, tiny_bundle, synthetic):
    from issuepilot.predict import IssuePilot

    out = release.length_review(tiny_run[0], synthetic[0], IssuePilot(tiny_bundle, session=False).encode)
    assert out["n"].sum() == (synthetic[0].query("split_v2 == 'dev_unseen'").type_id >= 0).sum()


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
    review = tmp_path / "review.csv"
    pd.DataFrame({"uid": frame.uid[:3], "your_label (bug/feature/question/unclear)": ["bug", "unclear", ""],
                  "maintainer_label": frame.label[:3]}).to_csv(review, index=False)
    assert release.manual_review_agreement(review, frame)["n"].iloc[0] == 2


def test_tfidf_baseline_on_realworld(synthetic):
    df, report = synthetic[0], synthetic[1]
    rw = _realworld_frame(df)
    pred = release.tfidf_realworld(df, rw, C=1.0, cleaning=report["cleaning"])
    assert len(pred) == len(rw) and set(pred) <= {0, 1, 2}
