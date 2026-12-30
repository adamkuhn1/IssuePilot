"""GitHub Action logic with representative webhook payloads. No network: the GitHub API and
the model are replaced by fakes; one test runs a real (tiny) ONNX bundle end to end in every mode."""
from __future__ import annotations

import hashlib
import io
import json
import tarfile
from pathlib import Path

import pytest
import yaml

import triage

CONFIG = {**triage.DEFAULT_CONFIG}
REPO_LABELS = {"bug", "enhancement", "question", "area/ui"}


def payload(title="App crashes on start", body="Traceback ...", labels=(), user_type="User", pr=False):
    issue = {"number": 7, "title": title, "body": body, "labels": [{"name": l} for l in labels],
             "user": {"login": "someone", "type": user_type}}
    if pr:
        issue["pull_request"] = {"url": "x"}
    return {"action": "opened", "issue": issue, "repository": {"full_name": "acme/widgets"}}


def prediction(label="bug", conf=0.97, t90=0.90, t95=0.95):
    return {"type": {"label": None, "prediction": label, "confidence": conf, "threshold": t95,
                     "accepted": conf >= t95, "meets": {"precision_90": conf >= t90, "precision_95": conf >= t95}}}


def decide(pred, mode="strict", labels=(), config=CONFIG, repo_labels=REPO_LABELS, user_type="User"):
    return triage.decide(payload(labels=labels, user_type=user_type)["issue"], pred, config, repo_labels, mode)


# ----------------------------------------------------------------------------- decide()
def test_suggest_mode_reports_but_never_labels():
    d = decide(prediction("feature", conf=0.99), mode="suggest")
    assert d.add_labels == [] and "feature" in d.notes[0] and "0.99" in d.notes[0]
    assert "balanced threshold: yes" in d.notes[0] and "suggest mode" in d.notes[-1]


def test_balanced_and_strict_use_their_own_thresholds():
    p = prediction("feature", conf=0.92)                            # clears 90% thresholds, not 95%
    assert decide(p, mode="balanced").add_labels == ["enhancement"]
    d = decide(p, mode="strict")
    assert d.add_labels == [] and "abstained" in d.notes[-1]
    assert decide(prediction("bug", conf=0.97), mode="strict").add_labels == ["bug"]


def test_existing_manual_type_label_is_never_overridden():
    for mode in ("balanced", "strict"):
        d = decide(prediction("feature"), mode=mode, labels=["Bug", "area/ui"])
        assert d.add_labels == [] and "left unchanged" in d.notes[-1]


def test_standard_category_label_blocks_even_with_partial_mapping():
    partial = {**CONFIG, "labels": {"bug": "bug"}}
    d = decide(prediction("bug"), labels=["enhancement"], config=partial)
    assert d.add_labels == [] and "left unchanged" in d.notes[-1]


def test_unrelated_existing_labels_do_not_block():
    assert decide(prediction("bug"), labels=["area/ui"]).add_labels == ["bug"]


def test_missing_repo_label_is_not_created():
    d = decide(prediction("question"), repo_labels={"bug", "enhancement"})
    assert d.add_labels == [] and "does not exist" in d.notes[-1]


def test_suggestion_comment_only_when_fairly_confident_and_unlabelled():
    d = triage.decide(payload()["issue"], prediction("bug", conf=0.92), CONFIG, REPO_LABELS, "strict", comment=True)
    assert d.add_labels == [] and d.comment.startswith(triage.MARKER) and "`bug`" in d.comment
    assert triage.decide(payload()["issue"], prediction("bug", conf=0.5), CONFIG, REPO_LABELS, "suggest", True).comment is None
    assert triage.decide(payload()["issue"], prediction("bug", conf=0.97), CONFIG, REPO_LABELS, "strict", True).comment is None
    assert triage.decide(payload(labels=["question"])["issue"], prediction("bug"), CONFIG, REPO_LABELS, "suggest",
                         True).comment is None


def test_set_model_release_pins_the_default(tmp_path, monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location("smr", Path(triage.__file__).parents[1] / "scripts" / "set_model_release.py")
    smr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smr)
    copy = tmp_path / "action.yml"
    copy.write_text((Path(triage.__file__).parent / "action.yml").read_text())
    monkeypatch.setattr(smr, "ACTION", copy)
    smr.main("https://github.com/o/r/releases/download/m/issuepilot-model.tar.gz", "A" * 64)
    import yaml
    inputs = yaml.safe_load(copy.read_text())["inputs"]
    assert inputs["model-url"]["default"].endswith("issuepilot-model.tar.gz") and inputs["model-sha256"]["default"] == "a" * 64
    assert inputs["mode"]["default"] == "suggest"


def test_custom_label_mapping_and_bots():
    cfg = {**CONFIG, "labels": {"bug": "kind/bug", "feature": "kind/feature", "question": "kind/support"}}
    assert decide(prediction("bug"), config=cfg, repo_labels={"kind/bug"}).add_labels == ["kind/bug"]
    assert decide(prediction("bug"), user_type="Bot").add_labels == []
    assert triage.skip_reason(payload(user_type="Bot")["issue"], {**CONFIG, "skip_bots": False}) is None
    partial = {**CONFIG, "labels": {"bug": "bug"}}                  # no label configured for question
    assert decide(prediction("question"), config=partial).add_labels == []


# ----------------------------------------------------------------------------- run()
class FakeGitHub:
    def __init__(self, config=CONFIG, labels=REPO_LABELS, current=()):
        self._config, self._labels, self.added = config, labels, []
        self.current = [{"name": l} for l in current]

    def config(self):
        return self._config

    def repo_labels(self):
        return self._labels

    def issue_labels(self, number):
        return list(self.current)

    def add_labels(self, number, labels):
        self.added.append((number, labels))
        self.current += [{"name": l} for l in labels if l not in {c["name"] for c in self.current}]

    def comment_once(self, number, body):
        self.comments = getattr(self, "comments", [])
        if any(triage.MARKER in c for c in self.comments):
            return False
        self.comments.append(body)
        return True


class FakeModel:
    seen = []

    def __init__(self, bundle):
        pass

    def predict_batch(self, issues, threshold_key=None):
        FakeModel.seen.append((issues, threshold_key))
        return [prediction("bug")]


def test_modes_pull_requests_and_unknown_mode():
    for mode, expected in (("suggest", []), ("balanced", [(7, ["bug"])]), ("strict", [(7, ["bug"])])):
        gh = FakeGitHub()
        triage.run(payload(), gh, FakeModel, lambda: "b", mode, log=lambda *_: None)
        assert gh.added == expected
    gh = FakeGitHub()
    triage.run(payload(pr=True), gh, FakeModel, lambda: "b", "strict", log=lambda *_: None)
    assert gh.added == []
    with pytest.raises(ValueError, match="mode"):
        triage.run(payload(), gh, FakeModel, lambda: "b", "aggressive", log=lambda *_: None)


def test_rerun_is_idempotent_and_respects_labels_changed_since_the_event():
    gh = FakeGitHub()
    for _ in range(3):                                              # re-runs replay the same (stale) event
        triage.run(payload(), gh, FakeModel, lambda: "b", "strict", log=lambda *_: None)
    assert gh.added == [(7, ["bug"])]
    gh = FakeGitHub(current=["enhancement"])                        # a maintainer labelled it after the event
    triage.run(payload(), gh, FakeModel, lambda: "b", "strict", log=lambda *_: None)
    assert gh.added == []


def no_download():
    raise AssertionError("the model was downloaded for an issue that needs no prediction")


def no_model(bundle):
    raise AssertionError("the model was loaded for an issue that needs no prediction")


@pytest.mark.parametrize("mode", ["suggest", "balanced", "strict"])
@pytest.mark.parametrize("comment", [False, True])
@pytest.mark.parametrize("event,current,reason", [
    (payload(user_type="Bot"), (), "skipped: opened by a bot"),
    (payload(labels=["Bug"]), ("Bug",), "left unchanged: already labelled"),
])
def test_bots_and_labelled_issues_are_skipped_before_the_model_download(event, current, reason, mode, comment):
    gh, logs = FakeGitHub(current=current), []
    d = triage.run(event, gh, no_model, no_download, mode, log=logs.append, comment=comment)
    assert gh.added == [] and d.comment is None and not hasattr(gh, "comments")
    assert len(d.notes) == 1 and d.notes[0].startswith(reason) and logs == [f"#7: {d.notes[0]}"]


def test_label_set_after_the_event_also_prevents_the_download():
    gh = FakeGitHub(current=["enhancement"])                        # the event still says "no labels"
    assert triage.run(payload(), gh, no_model, no_download, "strict", log=lambda *_: None).add_labels == []


def test_label_added_while_the_model_downloads_is_respected():
    gh = FakeGitHub()

    def slow_download():
        gh.current.append({"name": "question"})                    # a maintainer labels it meanwhile
        return "b"
    d = triage.run(payload(), gh, FakeModel, slow_download, "strict", log=lambda *_: None, comment=True)
    assert gh.added == [] and d.comment is None and "left unchanged" in d.notes[-1]


def test_unskipped_issues_still_download_exactly_once():
    calls = []
    open_to_bots = FakeGitHub(config={**CONFIG, "skip_bots": False})
    for event, gh in ((payload(), FakeGitHub()), (payload(labels=["area/ui"]), FakeGitHub(current=["area/ui"])),
                      (payload(user_type="Bot"), open_to_bots)):
        triage.run(event, gh, FakeModel, lambda: calls.append(1) or "b", "strict", log=lambda *_: None)
        assert gh.added == [(7, ["bug"])]
    assert len(calls) == 3


def test_applied_is_logged_only_after_the_label_write_succeeds():
    class ReadOnly(FakeGitHub):
        def add_labels(self, number, labels):
            raise RuntimeError("HTTP 403")
    logs = []
    with pytest.raises(RuntimeError):
        triage.run(payload(), ReadOnly(), FakeModel, lambda: "b", "strict", log=logs.append)
    assert not any("applied" in l for l in logs)                   # found in the live test: no false "applied"
    logs.clear()
    triage.run(payload(), FakeGitHub(), FakeModel, lambda: "b", "strict", log=logs.append)
    assert logs[-1] == "#7: applied 'bug'"


def test_hostile_issue_text_is_passed_as_data_only():
    nasty = '$(rm -rf /) `id` ${{ secrets.X }} \n::set-output name=x::y\n"; DROP TABLE'
    logs = []
    FakeModel.seen.clear()
    triage.run(payload(title=nasty, body=nasty), FakeGitHub(), FakeModel, lambda: "b", "suggest", log=logs.append)
    assert FakeModel.seen[0][0][0]["title"] == nasty                # reaches the model unchanged
    assert not any(nasty in l or "::set-output" in l for l in logs)  # never echoed into the log


def test_action_yaml_never_interpolates_issue_content():
    text = (Path(triage.__file__).parent / "action.yml").read_text()
    assert "github.event.issue" not in text and "${{ inputs" in text
    for line in text.splitlines():
        if line.strip().startswith("run:"):
            assert "${{" not in line                                # expressions only via env:
    assert all("@" not in l or len(l.split("@")[1].split()[0]) == 40 for l in text.splitlines() if "uses:" in l)
    assert "default: suggest" in text


def test_example_workflow_permissions_and_dependency_pins():
    import yaml

    action = Path(triage.__file__).parent
    wf = yaml.safe_load((action / "example-workflow.yml").read_text())
    assert wf["permissions"] == {"issues": "read", "contents": "read"}       # least privilege for suggest
    step = wf["jobs"]["triage"]["steps"][0]
    assert "with" not in step and len(step["uses"].split("@")) == 2          # zero-config default = suggest
    assert wf[True]["issues"]["types"] == ["opened"]                # YAML 1.1 reads the key `on` as True
    reqs = [l for l in (action / "requirements.txt").read_text().splitlines() if l and not l.startswith(("#", " "))]
    assert reqs and all("==" in l for l in reqs)
    text = (action / "requirements.txt").read_text()
    assert text.count("==") <= text.count("--hash=sha256:")         # every pinned package carries a hash
    assert "torch" not in text and "transformers" not in text


# ----------------------------------------------------------------------------- model bundle
def _tar(files: dict) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_bundle_hash_and_contents_are_enforced(tmp_path, monkeypatch):
    model, tok = b"onnx-bytes", b"{}"
    files = {"model.onnx": hashlib.sha256(model).hexdigest(), "tokenizer.json": hashlib.sha256(tok).hexdigest()}
    cfg = json.dumps({"onnx_file": "model.onnx", "files": files}).encode()
    good = _tar({"config.json": cfg, "model.onnx": model, "tokenizer.json": tok})

    class Resp:
        status_code = 200

        def __init__(self, content):
            self.content = content

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def raise_for_status(self):
            pass

        def iter_content(self, n):
            return [self.content[i:i + n] for i in range(0, len(self.content), n)]

    served = {"data": good}
    monkeypatch.setattr(triage.requests, "get", lambda url, timeout, stream: Resp(served["data"]))
    sha = hashlib.sha256(good).hexdigest()
    with pytest.raises(ValueError, match="https"):
        triage.fetch_bundle("http://example.com/b.tgz", sha, tmp_path)
    with pytest.raises(ValueError, match="64 hex"):
        triage.fetch_bundle("https://example.com/b.tgz", "../" + sha, tmp_path)
    with pytest.raises(ValueError, match="sha256 mismatch"):
        triage.fetch_bundle("https://example.com/b.tgz", "0" * 64, tmp_path)
    first = triage.fetch_bundle("https://example.com/b.tgz", sha.upper(), tmp_path)
    assert (first / "model.onnx").read_bytes() == model
    assert triage.fetch_bundle("https://example.com/b.tgz", sha, tmp_path) != first   # fresh dir every run
    for bad, match in (
            ({"config.json": cfg, "model.onnx": model, "tokenizer.json": tok, "model.int8.onnx": b"x"}, "unexpected"),
            ({"config.json": json.dumps({"onnx_file": "model.onnx", "files": {"model.onnx": files["model.onnx"]}}).encode(),
              "model.onnx": model, "tokenizer.json": tok}, "without a recorded hash"),
            ({"config.json": cfg, "model.onnx": b"tampered", "tokenizer.json": tok}, "does not match"),
            ({"config.json": cfg, "model.onnx": model}, "must contain")):
        served["data"] = _tar(bad)
        with pytest.raises(ValueError, match=match):
            triage.fetch_bundle("https://example.com/b.tgz", hashlib.sha256(served["data"]).hexdigest(), tmp_path)
    with pytest.raises(ValueError, match="unexpected entry"):
        triage.extract_bundle(_tar({"../evil.py": b"x"}), tmp_path / "x")


def test_config_file_is_validated(monkeypatch):
    import base64

    class Resp:
        status_code, text, content = 200, "", b"x"

        def __init__(self, body):
            self.body = body

        def json(self):
            return {"encoding": "base64", "content": base64.b64encode(self.body).decode()}

    gh = triage.GitHub("token", "acme/widgets")
    monkeypatch.setattr(gh.s, "get", lambda *a, **k: Resp(b"labels:\n  bug: kind/bug\n"))
    cfg = gh.config()
    assert cfg["labels"] == {"bug": "kind/bug"} and cfg["skip_bots"] is True
    for body, match in ((b"min_precision: 90\n", "unknown keys"), (b"labels:\n  priority: p1\n", "bug/feature"),
                        (b"labels:\n  bug: 3\n", "bug/feature"), (b"labels:\n  bug: 'x`@org/team'\n", "backticks"),
                        (b"skip_bots: 'false'\n", "skip_bots")):
        monkeypatch.setattr(gh.s, "get", lambda *a, _body=body, **k: Resp(_body))
        with pytest.raises(ValueError, match=match):
            gh.config()
    monkeypatch.setattr(gh.s, "get", lambda *a, **k: Resp(b"- just\n- a list\n"))
    with pytest.raises(ValueError, match="mapping"):
        gh.config()
    monkeypatch.setattr(gh.s, "get", lambda *a, **k: Resp(b"!!python/object/apply:os.system ['id']"))
    with pytest.raises(yaml.YAMLError):                             # safe_load refuses to build objects
        gh.config()


def test_github_client_errors_are_clear(monkeypatch):
    class Resp:
        status_code, text, content = 403, "Resource not accessible by integration", b"x"

    gh = triage.GitHub("token", "acme/widgets")
    monkeypatch.setattr(gh.s, "post", lambda *a, **k: Resp())
    with pytest.raises(RuntimeError, match="HTTP 403"):
        gh.add_labels(1, ["bug"])


def test_end_to_end_with_real_bundle_in_every_mode(test_bundle):
    from issuepilot.predict import IssuePilot

    for mode in ("suggest", "balanced", "strict"):
        logs = []
        d = triage.run(payload(title="Crash when saving", body="Segfault after upgrade"), FakeGitHub(), IssuePilot,
                       lambda: test_bundle, mode, log=logs.append)
        assert "calibrated confidence" in logs[0]
        assert all(l in ("bug", "enhancement", "question") for l in d.add_labels)
        assert mode != "suggest" or d.add_labels == []


def test_bad_config_and_error_output_are_safe(monkeypatch, capsys, tmp_path):
    event = tmp_path / "event.json"
    event.write_text(json.dumps(payload()))
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event))
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    monkeypatch.setenv("ISSUEPILOT_MODEL_URL", "https://example.com/m.tgz")
    monkeypatch.setenv("ISSUEPILOT_MODEL_SHA256", "0" * 64)

    def boom(*a, **k):
        raise RuntimeError("bad\n::add-mask::x")

    monkeypatch.setattr(triage, "run", boom)
    assert triage.main() == 1
    out = capsys.readouterr().out
    assert out.count("\n") == 1 and out.startswith("::error::") and "%0A::add-mask" in out
