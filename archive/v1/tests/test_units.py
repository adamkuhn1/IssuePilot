"""Fast unit tests (no network, no model downloads). Run: pytest -q tests/test_units.py"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from issuepilot import taxonomy
from issuepilot.dedup import near_duplicate_clusters
from issuepilot.metrics import expected_calibration_error, ordinal_metrics, selective_prediction, threshold_for_accuracy
from issuepilot.modeling import coral_levels, coral_loss, coral_probs, compute_class_weights, multitask_loss
from issuepilot.repos import REGISTRY
from issuepilot.text import CleaningConfig, clean_body, clean_title, find_boilerplate_lines


# ---------------------------------------------------------------- text
@pytest.mark.parametrize("raw,expected", [
    ("[Bug]: App crashes", "App crashes"),
    ("[BUG] App crashes", "App crashes"),
    ("BUG: read_csv fails", "read_csv fails"),
    ("ENH: add option", "add option"),
    ("feat(ui): dark mode", "dark mode"),
    ("[Feature Request] Support YAML", "Support YAML"),
    ("🐛 [Bug]: double marker", "double marker"),
    ("Question - how to configure?", "how to configure?"),
    ("Bug in the parser when input empty", "Bug in the parser when input empty"),  # no marker: keep
    ("Featureless widget renders wrong", "Featureless widget renders wrong"),
])
def test_clean_title(raw, expected):
    assert clean_title(raw) == expected


def test_clean_title_can_be_disabled():
    assert clean_title("[Bug]: x", CleaningConfig(strip_title_type_markers=False)) == "[Bug]: x"


def test_clean_body_removes_template_but_keeps_content():
    body = ("<!-- fill this in -->\n### Describe the bug\nThe parser crashes.\n- [x] I searched issues\n"
            "_No response_\n```\nTraceback (most recent call last):\n" + "\n".join(f"line {i}" for i in range(50)) + "\n```\n"
            "See https://example.com/x ![img](https://example.com/a.png)")
    out = clean_body(body)
    assert "fill this in" not in out and "Describe the bug" not in out and "searched" not in out
    assert "No response" not in out
    assert "The parser crashes." in out and "Traceback" in out
    assert "line 49" not in out and "more lines" in out          # long code block truncated
    assert "[url]" in out and "[image]" in out


def test_clean_body_caps_length_head_and_tail():
    body = "START " + "x " * 10000 + " END"
    out = clean_body(body, CleaningConfig(max_body_chars=500))
    assert len(out) <= 510 and out.startswith("START") and out.endswith("END")


def test_mask_repo_mentions():
    from issuepilot.text import mask_repo_mentions

    assert mask_repo_mentions("Streamlit crashes; streamlit.io docs", "streamlit/streamlit") == "[project] crashes; [project].io docs"
    assert mask_repo_mentions("zig build fails, not zigzag", "ziglang/zig") == "[project] build fails, not zigzag"
    assert mask_repo_mentions("the SDK runtime", "dotnet/runtime") == "the SDK runtime"   # generic names kept
    assert mask_repo_mentions("metamask extension popup", "MetaMask/metamask-extension") == "[project] popup"


def test_boilerplate_detection():
    bodies = [f"Please search existing issues first.\nunique content {i}" for i in range(40)]
    bp = find_boilerplate_lines(bodies, min_frac=0.05, min_count=10)
    assert "please search existing issues first." in bp
    assert not any("unique content" in l for l in bp)


# ---------------------------------------------------------------- taxonomy
def test_resolve_type_conflict_dropped():
    m = {"bug": ["kind/bug"], "feature": ["kind/feature"]}
    assert taxonomy.resolve(["kind/bug"], m) == ("bug", False)
    assert taxonomy.resolve(["KIND/BUG", "other"], m) == ("bug", False)
    assert taxonomy.resolve(["kind/bug", "kind/feature"], m) == (None, True)
    assert taxonomy.resolve(["unrelated"], m) == (None, False)


def test_resolve_priority_takes_highest():
    m = {"high": ["P1"], "low": ["P3"]}
    assert taxonomy.resolve(["P3", "P1"], m, order=taxonomy.PRIORITY_CLASSES, conflict="highest") == ("high", True)


def test_suggestions():
    assert taxonomy.suggest_type("Type: Bug 🐛") == "bug"
    assert taxonomy.suggest_type("kind/feature") == "feature"
    assert taxonomy.suggest_type("help wanted") is None
    assert taxonomy.suggest_priority("priority/critical-urgent") == "critical"
    assert taxonomy.suggest_priority("P2") == "medium"
    assert taxonomy.suggest_priority("severity: high") is None   # severity is not priority
    assert taxonomy.suggest_priority("critical") is None         # ambiguous without 'priority'


def test_registry_is_consistent():
    names = [r.name for r in REGISTRY]
    assert len(names) == len(set(names)) and len(names) >= 20
    for r in REGISTRY:
        assert set(r.type_labels) <= set(taxonomy.TYPE_CLASSES)
        assert set(r.priority_labels) <= set(taxonomy.PRIORITY_CLASSES)
        if r.priority_usable:
            assert len(r.priority_labels) >= 3, r.name
    assert sum(r.priority_usable for r in REGISTRY) >= 10


def test_three_level_scheme():
    assert taxonomy.map_priority_scheme("critical", "3level") == "high"
    assert taxonomy.priority_classes("3level") == ["low", "medium", "high"]


# ---------------------------------------------------------------- dedup
def test_near_duplicates_found_and_distinct_kept():
    base = "the scheduler crashes when the configuration file contains unicode characters in the path " * 3
    texts = [base, base + " thanks", "completely different issue about adding dark mode support to the dashboard " * 3]
    clusters, pairs = near_duplicate_clusters(texts, threshold=0.8)
    assert clusters[0] == clusters[1] != clusters[2]
    assert len(pairs) == 1


# ---------------------------------------------------------------- losses / heads
def test_coral_probs_are_distribution_and_ordered():
    logits = torch.tensor([[5.0, 0.0, -5.0], [-5.0, -6.0, -7.0], [9.0, 8.0, 7.0]])
    p = coral_probs(logits)
    assert torch.allclose(p.sum(1), torch.ones(3), atol=1e-6)
    assert p[0].argmax() == 1 and p[1].argmax() == 0 and p[2].argmax() == 3


def test_coral_levels_and_loss():
    y = torch.tensor([0, 2, 3])
    assert coral_levels(y, 4).tolist() == [[0, 0, 0], [1, 1, 0], [1, 1, 1]]
    good = coral_loss(torch.tensor([[-9.0, -9, -9], [9, 9, -9], [9, 9, 9]]), y, 4)
    bad = coral_loss(torch.tensor([[9.0, 9, 9], [-9, -9, 9], [-9, -9, -9]]), y, 4)
    assert good < 0.01 < bad


def test_multitask_loss_masks_missing_labels():
    out = {"type": torch.randn(4, 3, requires_grad=True), "priority": torch.randn(4, 4, requires_grad=True)}
    labels = {"type": torch.tensor([0, 1, 2, 0]), "priority": torch.tensor([-1, -1, -1, -1])}
    loss, parts = multitask_loss(out, labels, {"type": "multiclass", "priority": "multiclass"},
                                 {"type": 3, "priority": 4}, {"type": 1.0, "priority": 1.0}, {})
    assert "priority" not in parts and torch.isfinite(loss)
    loss.backward()
    assert out["priority"].grad is None or torch.all(out["priority"].grad == 0)


def test_class_weights():
    w = compute_class_weights([0] * 90 + [1] * 10, 2, power=1.0)
    assert w[1] > w[0] and torch.isclose(w.mean(), torch.tensor(1.0))


# ---------------------------------------------------------------- metrics
def test_ece_perfect_and_overconfident():
    y = np.array([0, 1, 0, 1])
    perfect = np.array([[1.0, 0], [0, 1], [1, 0], [0, 1]])
    assert expected_calibration_error(perfect, y)["ece"] == pytest.approx(0.0)
    over = np.array([[0.99, 0.01]] * 4)  # always says class 0 with 99% -> 50% accurate
    assert expected_calibration_error(over, y)["ece"] == pytest.approx(0.49, abs=1e-6)


def test_ordinal_metrics():
    classes = taxonomy.PRIORITY_CLASSES
    y = np.array([3, 2, 0, 1])
    pred = np.array([0, 2, 0, 1])
    m = ordinal_metrics(y, pred, classes)
    assert m["mae_levels"] == pytest.approx(0.75)
    assert m["high_priority_miss_rate"] == pytest.approx(0.5)   # critical predicted low, high predicted high
    assert m["under_prioritization_rate"] == pytest.approx(0.25)


def test_selective_prediction_monotone_tradeoff():
    rng = np.random.default_rng(0)
    conf = rng.uniform(0.34, 1, 500)
    y = (rng.uniform(size=500) > conf).astype(int)  # higher confidence -> more often class 0
    probs = np.stack([conf, 1 - conf], 1)
    s = selective_prediction(probs, y)
    assert s["acc@cov50"] >= s["acc@cov100"]
    t = threshold_for_accuracy(probs, y, 0.8)
    assert t is None or 0 < t <= 1


def test_temperature_scaling_reduces_ece():
    from issuepilot.calibration import apply_temperature, fit_temperature

    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 2000)
    logits = rng.normal(0, 1, (2000, 3))
    logits[np.arange(2000), y] += 1.0
    logits *= 4  # make the model over-confident
    t = fit_temperature(logits, y)
    assert t > 1.5
    raw = expected_calibration_error(apply_temperature(logits, 1.0), y)["ece"]
    cal = expected_calibration_error(apply_temperature(logits, t), y)["ece"]
    assert cal < raw


# ---------------------------------------------------------------- github client (mocked HTTP)
class _Resp:
    def __init__(self, status, body=None, headers=None, text=""):
        self.status_code, self._body, self.headers, self.text = status, body, headers or {}, text

    def json(self):
        return self._body


def test_github_client_retries_rate_limit_and_uses_etag_cache(tmp_path, monkeypatch):
    from issuepilot.github import GitHubClient

    c = GitHubClient("t", cache_dir=tmp_path, verbose=False)
    sleeps = []
    monkeypatch.setattr("time.sleep", lambda s: sleeps.append(s))
    seq = [
        _Resp(403, headers={"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "0"}, text="rate limit"),
        _Resp(502),
        _Resp(200, {"ok": 1}, {"ETag": '"abc"', "X-RateLimit-Remaining": "100"}),
        _Resp(304, headers={"X-RateLimit-Remaining": "100"}),
    ]
    sent_headers = []

    def fake_get(url, params=None, headers=None, timeout=None):
        sent_headers.append(headers)
        return seq.pop(0)

    monkeypatch.setattr(c.session, "get", fake_get)
    assert c.get("repos/a/b")[0] == {"ok": 1}
    assert len(sleeps) == 2                      # rate-limit sleep + 5xx backoff
    assert c.get("repos/a/b")[0] == {"ok": 1}     # served from cache on 304
    assert sent_headers[-1] == {"If-None-Match": '"abc"'}
    assert c.stats["cache_hits_304"] == 1


def test_github_client_renamed_repo_search_422_raises(tmp_path, monkeypatch):
    from issuepilot.github import GitHubClient, GitHubError

    c = GitHubClient("t", cache_dir=tmp_path, verbose=False)
    monkeypatch.setattr(c.session, "get", lambda *a, **k: _Resp(422, text="Validation Failed: cannot be searched"))
    with pytest.raises(GitHubError):
        c.get("search/issues", params={"q": "repo:old/name"})


def test_strip_issue_skips_pull_requests():
    from issuepilot.collect import strip_issue

    assert strip_issue({"number": 1, "id": 1, "pull_request": {}}, "a/b") is None
    s = strip_issue({"number": 2, "id": 9, "title": "t", "body": None, "labels": [{"name": "bug"}],
                     "user": {"login": "dependabot[bot]", "type": "Bot"}, "created_at": "2024-01-01T00:00:00Z"}, "a/b")
    assert s["author_is_bot"] and s["post_labels"] == ["bug"] and s["body"] == ""
    assert "login" not in s and len(s["author_hash"]) == 16


# ---------------------------------------------------------------- dataset
def test_dataset_split_and_leakage_properties():
    from issuepilot.config import DataConfig
    from issuepilot.dataset import build_dataset
    from issuepilot.fixtures import SYNTHETIC_UNSEEN, make_synthetic_raw

    raw, specs = make_synthetic_raw(n_per_repo=150)
    cfg = DataConfig(unseen_repos=SYNTHETIC_UNSEEN, temporal_cutoff="2026-01-01", max_per_repo=None)
    df, rep = build_dataset(raw, specs, cfg)
    assert set(df.loc[df.split == "test_unseen_repo", "repo"]) == set(SYNTHETIC_UNSEEN)
    assert not df.loc[df.split != "test_unseen_repo", "repo"].isin(SYNTHETIC_UNSEEN).any()
    cutoff = pd.Timestamp(cfg.temporal_cutoff, tz="UTC")
    seen = df[df.split != "test_unseen_repo"]
    assert (seen.loc[seen.split == "test_temporal", "created_at"] >= cutoff).all()
    assert (seen.loc[seen.split.isin(["train", "val", "test_iid"]), "created_at"] < cutoff).all()
    assert df["issue_uid"].is_unique
    assert ((df["type_id"] >= 0) | (df["priority_id"] >= 0)).all()
    # deterministic
    df2, rep2 = build_dataset(raw, specs, cfg)
    assert rep["data_version"] == rep2["data_version"]


# --- regressions from the independent code review --------------------------------------------

def test_large_near_duplicate_bucket_is_deduplicated():
    base = "release checklist for version please verify docs changelog packaging signing upload announce "
    texts = [base * 3 + f"v{i}" for i in range(600)] + ["an unrelated crash in the parser when reading csv"]
    clusters, _ = near_duplicate_clusters(texts, threshold=0.8)
    assert len(set(clusters[:600])) == 1 and clusters[600] != clusters[0]


def test_macro_f1_ignores_classes_absent_from_split():
    from issuepilot.metrics import classification_metrics

    y = np.array([0, 0, 1, 1]); pred = np.array([0, 0, 1, 1])
    m = classification_metrics(y, pred, ["low", "medium", "high", "critical"])
    assert m["macro_f1"] == pytest.approx(1.0)
    assert m["macro_f1_all_classes"] == pytest.approx(0.5)
    # a predicted-but-absent class still counts as an error
    m2 = classification_metrics(np.array([0, 0]), np.array([0, 3]), ["low", "medium", "high", "critical"])
    assert m2["macro_f1"] < 1.0


def test_with_cleaning_reuses_boilerplate_and_round_trips():
    from issuepilot.config import DataConfig
    from issuepilot.dataset import build_dataset, with_cleaning
    from issuepilot.fixtures import SYNTHETIC_UNSEEN, make_synthetic_raw

    cfg = DataConfig(unseen_repos=SYNTHETIC_UNSEEN, max_per_repo=None)
    raw, specs = make_synthetic_raw(n_per_repo=150, seed=1)
    df, rep = build_dataset(raw, specs, cfg)
    assert "cleaning" in rep and "boilerplate" in rep
    same, rep2 = with_cleaning(df, cfg, rep)
    assert (same["body_clean"].values == df["body_clean"].values).all()
    assert rep2["data_version"] == rep["data_version"]
