"""Unit tests for cleaning, labels, de-duplication, splits, losses and metrics (fast, offline)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F

from issuepilot.dataset import near_duplicate_clusters, resolve, v2_split
from issuepilot.evaluate import (choose_thresholds, coverage_curve, evaluate_predictions, expected_calibration_error,
                                 fit_temperature, macro_f1, priority_metrics, selective_metrics, softmax)
from issuepilot.repos import (BY_NAME, DEV_UNSEEN_REPOS, FINAL_TEST_REPOS, PRIORITY_CLASSES, REGISTRY, VAL_REPOS,
                              type_classes_used)
from issuepilot.text import CleaningConfig, clean_body, clean_title, find_boilerplate_lines, mask_repo_mentions, prepare_issue
from issuepilot.train import batches, class_weights, masked_cross_entropy
from tests.conftest import make_v2_frame


# ----------------------------------------------------------------------------- text
@pytest.mark.parametrize("raw,expected", [
    ("[Bug]: App crashes", "App crashes"), ("BUG: read_csv fails", "read_csv fails"), ("ENH: add option", "add option"),
    ("feat(ui): dark mode", "dark mode"), ("🐛 [Bug]: double marker", "double marker"),
    ("Question - how to configure?", "how to configure?"),
    ("Bug in the parser when input empty", "Bug in the parser when input empty"),   # no marker: unchanged
])
def test_clean_title(raw, expected):
    assert clean_title(raw) == expected


def test_clean_body_removes_template_keeps_evidence():
    body = ("<!-- fill this in -->\n### Describe the bug\nThe parser crashes.\n- [x] I searched issues\n_No response_\n"
            "```\nTraceback (most recent call last):\n" + "\n".join(f"line {i}" for i in range(50)) + "\n```\n"
            "See https://example.com/x ![img](https://example.com/a.png)")
    out = clean_body(body)
    assert "fill this in" not in out and "Describe the bug" not in out and "searched" not in out
    assert "The parser crashes." in out and "Traceback" in out and "more lines" in out and "line 49" not in out
    assert "[url]" in out and "[image]" in out


def test_long_body_keeps_head_and_tail():
    out = clean_body("START " + "x " * 10000 + " END", CleaningConfig(max_body_chars=500))
    assert len(out) <= 510 and out.startswith("START") and out.endswith("END")


def test_repo_name_masking_and_boilerplate():
    assert mask_repo_mentions("zig build fails, not zigzag", "ziglang/zig") == "[project] build fails, not zigzag"
    assert mask_repo_mentions("the SDK runtime", "dotnet/runtime") == "the SDK runtime"
    bp = find_boilerplate_lines([f"Please search existing issues first.\nunique {i}" for i in range(40)])
    assert "please search existing issues first." in bp and not any("unique" in l for l in bp)
    t, b = prepare_issue("[Bug] zig crash", "Please search existing issues first.\nzig segfaults", "ziglang/zig", bp)
    assert t == "[project] crash" and b == "[project] segfaults"


# ----------------------------------------------------------------------------- labels and splits
def test_resolve_rules():
    mapping = {"bug": ["bug"], "feature": ["enhancement"]}
    assert resolve(["bug", "area/x"], mapping) == ("bug", False)
    assert resolve(["bug", "enhancement"], mapping) == (None, True)          # ambiguous type -> dropped
    prio = {"high": ["P1"], "low": ["P3"]}
    assert resolve(["P1", "P3"], prio, PRIORITY_CLASSES) == ("high", True)   # escalation keeps the highest
    assert resolve([], prio, PRIORITY_CLASSES) == (None, False)              # missing stays unknown


def test_v2_split_design_is_repository_disjoint():
    groups = [DEV_UNSEEN_REPOS, VAL_REPOS, FINAL_TEST_REPOS]
    assert all(r in BY_NAME for g in groups for r in g)
    assert len({r for g in groups for r in g}) == sum(len(g) for g in groups)
    assert sum(BY_NAME[r].priority_usable for r in VAL_REPOS) >= 2 and sum(BY_NAME[r].priority_usable for r in FINAL_TEST_REPOS) >= 2
    df = make_v2_frame([(r.name, s) for r in REGISTRY for s in ("train", "val", "test_iid", "test_temporal")])
    df["split_v2"] = v2_split(df)
    train_repos = set(df.loc[df.split_v2 == "train", "repo"])
    assert not train_repos & set(VAL_REPOS + FINAL_TEST_REPOS + DEV_UNSEEN_REPOS)
    assert set(df.loc[df.split_v2 == "test_final", "repo"]) == set(FINAL_TEST_REPOS)
    assert "val" not in set(df.split_v2)
    assert type_classes_used("rust-lang/rust") == ["bug", "feature"]


def test_near_duplicates_including_large_templated_clusters():
    base = "release checklist please verify docs changelog packaging signing upload announce "
    texts = [base * 3 + f"v{i}" for i in range(300)] + ["an unrelated crash in the parser when reading csv files"]
    clusters, _ = near_duplicate_clusters(texts)
    assert len(set(clusters[:300])) == 1 and clusters[300] != clusters[0]


# ----------------------------------------------------------------------------- loss
def test_masked_cross_entropy_matches_pytorch_and_ignores_missing():
    torch.manual_seed(0)
    logits, y = torch.randn(8, 3), torch.tensor([0, 1, 2, -1, 1, -1, 0, 2])
    w = torch.tensor([1.0, 2.0, 0.5])
    ours = masked_cross_entropy(logits, y, w)
    m = y >= 0
    assert torch.allclose(ours, F.cross_entropy(logits[m], y[m], weight=w), atol=1e-6)
    assert masked_cross_entropy(logits, torch.full((8,), -1), w) is None


def test_label_set_masking_gives_no_gradient_to_unused_class():
    logits = torch.zeros(2, 3, requires_grad=True)
    allowed = torch.tensor([[True, True, False], [True, True, True]])
    loss = masked_cross_entropy(logits, torch.tensor([0, 2]), torch.ones(3), label_smoothing=0.1, allowed=allowed)
    loss.backward()
    assert torch.isfinite(loss) and logits.grad[0, 2].item() == 0.0 and logits.grad[1, 2].item() != 0.0


def test_class_weights_and_batches():
    w = class_weights(np.array([0, 0, 0, 1, -1]), 3, power=1.0)
    assert w[1] > w[0] and np.isclose(float(w.mean()), 1.0)
    b1, b2 = batches(np.arange(100), 8, seed=3), batches(np.arange(100), 8, seed=3)
    assert all((x == y).all() for x, y in zip(b1, b2))                      # regenerable after a disconnect
    assert sorted(np.concatenate(b1).tolist()) == list(range(100))


# ----------------------------------------------------------------------------- metrics
def test_macro_f1_uses_present_classes():
    assert macro_f1(np.array([0, 0, 1, 1]), np.array([0, 0, 1, 1])) == 1.0


def test_temperature_scaling_fixes_overconfidence():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 4000)
    logits = rng.normal(size=(4000, 3))
    logits[np.arange(4000), y] += 1.0
    logits *= 4  # over-confident
    T = fit_temperature(logits, y)
    assert T > 2
    assert expected_calibration_error(softmax(logits, T), y)["ece"] < expected_calibration_error(softmax(logits), y)["ece"]


def test_per_class_thresholds_reach_target_precision_on_fit_data():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 3, 3000)
    logits = rng.normal(size=(3000, 3))
    logits[np.arange(3000), y] += 1.5
    probs = softmax(logits)
    th = choose_thresholds(probs, y, 0.95)
    sel = selective_metrics(probs, y, th, ["bug", "feature", "question"])
    assert sel["accuracy_accepted"] >= 0.95 and 0 < sel["coverage"] < 1
    assert all(v["precision"] is None or v["precision"] >= 0.95 for v in sel["per_class"].values())
    hopeless = choose_thresholds(np.full((50, 2), 0.5), np.zeros(50, int) + np.arange(50) % 2, 0.95)
    assert hopeless[0] > 1 and hopeless[1] > 1                              # never auto-apply
    curve = coverage_curve(probs, y)
    assert curve[0]["coverage"] == 1.0 and curve[-1]["accuracy"] >= curve[0]["accuracy"]


def test_priority_metrics():
    y = np.array([0, 1, 2, 3, 3])
    pred = np.array([0, 1, 1, 3, 0])
    probs = np.eye(4)[pred]
    r = priority_metrics(y, pred, probs, PRIORITY_CLASSES)
    assert r["mae_levels"] == pytest.approx((0 + 0 + 1 + 0 + 3) / 5)
    assert r["elevated"]["support"] == 3 and r["elevated"]["recall"] == pytest.approx(1 / 3)
    r2 = priority_metrics(np.array([0, 1, 1]), np.array([0, 1, 0]), np.eye(2)[[0, 1, 0]], ["normal", "elevated"])
    assert r2["elevated"]["recall"] == 0.5


def test_evaluate_predictions_fits_on_val_repo_only():
    rng = np.random.default_rng(2)
    make = lambda n: (rng.normal(size=(n, 3)) * 3, rng.integers(0, 3, n), np.array(["a/b"] * n))
    (lv, yv, rv), (lt, yt, rt) = make(300), make(200)
    out = evaluate_predictions({"val_repo": lv, "dev_unseen": lt}, {"val_repo": yv, "dev_unseen": yt},
                               {"val_repo": rv, "dev_unseen": rt}, ["bug", "feature", "question"], "type")
    assert out["temperature"] == pytest.approx(fit_temperature(lv, yv))
    assert set(out["splits"]) == {"val_repo", "dev_unseen"} and "precision_95" in out["thresholds"]


def test_label_audit_round_trip_through_csv(synthetic, tmp_path):
    import json

    from issuepilot.audit import label_audit_sample, label_audit_summary

    df = synthetic[0]
    sheet = label_audit_sample(df, n_per_class=5)
    assert set(sheet.maintainer_label) <= {"bug", "feature", "question"} and (sheet.annotator_label == "").all()
    sheet.to_csv(tmp_path / "a.csv", index=False)
    blank = pd.read_csv(tmp_path / "a.csv")
    assert label_audit_summary(blank) == {"annotated": 0}                    # nothing invented
    blank["annotator_label"] = blank["annotator_label"].astype(object)
    blank.loc[:3, "annotator_label"] = ["Bug", "feature", "unclear", "question"]
    summary = label_audit_summary(blank)
    assert summary["annotated"] == 4 and summary["unclear_share"] == 0.25
    json.dumps(summary)
