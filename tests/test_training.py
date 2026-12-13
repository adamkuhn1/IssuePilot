"""Training, resume, evaluation guard, export and train/serve parity, on SYNTHETIC data with a
tiny random DistilBERT (CPU, ~1 minute). Scores here are meaningless; behaviour is the point."""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from issuepilot import train as train_mod
from issuepilot.train import TrainConfig, evaluate_final, run_experiment
from tests.conftest import TINY_MODEL

FAST = dict(model_name=TINY_MODEL, epochs=1, batch_size=16, max_length=64, title_max_tokens=16, lr=1e-3)


def test_multitask_run_completes_and_is_not_repeated(tiny_run, synthetic):
    run_dir, metrics = tiny_run
    assert (run_dir / "status").read_text() == "completed" and not (run_dir / "checkpoint.pt").exists()
    for task in ("type", "priority"):
        splits = metrics["tasks"][task]["splits"]
        assert {"val_repo", "dev_unseen"} <= set(splits) and "test_final" not in splits
    assert "elevated" in metrics["tasks"]["priority"]["splits"]["val_repo"]["priority"]
    z = np.load(run_dir / "predictions.npz")
    assert z["dev_unseen__type__logits"].shape[0] == len(z["dev_unseen__type__uids"])
    cfg = TrainConfig(**{**json.loads((run_dir / "config.json").read_text())["config"], "tasks": ("type", "priority")})
    again = run_experiment(cfg, synthetic[0], run_dir.parent, "synthetic-v")      # completed -> loaded, not retrained
    assert again["tasks"]["type"]["temperature"] == metrics["tasks"]["type"]["temperature"]
    with pytest.raises(ValueError):                                              # same name, different config
        run_experiment(cfg.__class__(**{**cfg.__dict__, "lr": 0.5}), synthetic[0], run_dir.parent, "synthetic-v")


def test_resume_after_interruption(synthetic, tmp_path, monkeypatch):
    cfg = TrainConfig(name="resume", **{**FAST, "epochs": 2}, checkpoint_every=3)
    real, calls = train_mod.masked_cross_entropy, {"n": 0}

    def crash_after_eight(*a, **k):
        calls["n"] += 1
        if calls["n"] == 8:
            raise KeyboardInterrupt("simulated Colab disconnect")
        return real(*a, **k)

    monkeypatch.setattr(train_mod, "masked_cross_entropy", crash_after_eight)
    with pytest.raises(KeyboardInterrupt):
        run_experiment(cfg, synthetic[0], tmp_path, "synthetic-v")
    state = torch.load(tmp_path / "resume" / "checkpoint.pt", weights_only=True)["state"]
    per_epoch = len(train_mod.batches(np.arange(len(train_mod.select_rows(synthetic[0], "train", cfg))), 16, cfg.seed))
    done = state["epoch"] * per_epoch + state["step_in_epoch"]
    assert 0 < done < 8                                                          # saved mid-training

    resumed = {"n": 0}

    def counting(*a, **k):
        resumed["n"] += 1
        return real(*a, **k)

    monkeypatch.setattr(train_mod, "masked_cross_entropy", counting)
    metrics = run_experiment(cfg, synthetic[0], tmp_path, "synthetic-v")
    assert resumed["n"] == 2 * per_epoch - done                                  # finished steps are not redone
    assert (tmp_path / "resume" / "status").read_text() == "completed" and len(metrics["history"]) == 2


@pytest.mark.parametrize("trainable_layers", [0, 1])
def test_frozen_probe_and_partial_fine_tuning(synthetic, tmp_path, trainable_layers):
    cfg = TrainConfig(name=f"strategy_{trainable_layers}", trainable_layers=trainable_layers, **FAST)
    m = run_experiment(cfg, synthetic[0], tmp_path, "synthetic-v")
    res = m["resources"]
    if trainable_layers == 0:
        head = (32 + 1) * 3                                                      # tiny model: hidden 32, 3 classes
        assert res["trainable"] == head and m["history"][0]["C"] > 0             # only the head: a linear probe
    else:
        assert 0 < res["trainable"] < res["total"]


def test_label_set_masking_and_two_level_priority_run(synthetic, tmp_path):
    cfg = TrainConfig(name="masked_2level", tasks=("type", "priority"), label_set_masking=True,
                      priority_scheme="2level", label_smoothing=0.1, **FAST)
    m = run_experiment(cfg, synthetic[0], tmp_path, "synthetic-v")
    assert m["tasks"]["priority"]["classes"] == ["normal", "elevated"]


def test_final_test_is_guarded(tiny_run, synthetic):
    with pytest.raises(RuntimeError):
        evaluate_final(tiny_run[0], synthetic[0])
    out = evaluate_final(tiny_run[0], synthetic[0], i_am_done_tuning=True)
    assert out["type"]["n"] == int(((synthetic[0].split_v2 == "test_final") & (synthetic[0].type_id >= 0)).sum())


def test_export_onnx_matches_torch_and_serving_matches_training(tiny_run, tiny_bundle, synthetic):
    from transformers import AutoTokenizer

    from issuepilot.model import IssueEncoder
    from issuepilot.predict import IssuePilot
    from issuepilot.train import load_trained, predict_logits

    df = synthetic[0]
    sample = df[df.split_v2 == "dev_unseen"].head(40)
    model, cfg, metrics = load_trained(tiny_run[0])
    enc = IssueEncoder(AutoTokenizer.from_pretrained(TINY_MODEL), cfg.max_length, cfg.title_max_tokens)
    train_ids = enc.encode(sample.title_clean.tolist(), sample.body_clean.tolist())
    fp32 = IssuePilot(tiny_bundle, onnx_file="model.onnx")
    serve_ids = [fp32.encode(t, b, r) for t, b, r in zip(sample.title, sample.body, sample.repo)]  # raw text in
    assert serve_ids == train_ids                                                # identical model input
    torch_logits = predict_logits(model, train_ids, enc.pad_id, "cpu")["type"]
    onnx_logits = np.concatenate([fp32.logits([s])["type"] for s in serve_ids])
    assert np.abs(torch_logits - onnx_logits).max() < 1e-3
    out = IssuePilot(tiny_bundle).predict(sample.title.iloc[0], sample.body.iloc[0], sample.repo.iloc[0])
    assert set(out) == {"type", "priority"} and out["priority"]["experimental"]
    assert out["type"]["meets"]["precision_95"] == out["type"]["accepted"]               # default threshold set
    assert (out["type"]["label"] is None) == (not out["type"]["accepted"])
    cfg_json = json.loads((tiny_bundle / "config.json").read_text())
    assert cfg_json["tasks"]["type"]["temperature"] == metrics["tasks"]["type"]["temperature"]


def test_benchmark_and_v1_checkpoint_export(tiny_run, tiny_bundle, synthetic, tmp_path):
    from issuepilot.export import benchmark, export_v1_run, package
    from issuepilot.predict import IssuePilot

    df = synthetic[0]
    sample = df[(df.split_v2 == "dev_unseen") & (df.type_id >= 0)].head(12)
    issues = [{"title": t, "body": b, "repo": r} for t, b, r in zip(sample.title, sample.body, sample.repo)]
    table = benchmark(tiny_bundle, issues, sample.type_id.to_numpy(), run_dir=tiny_run[0])
    assert list(table.index) == ["torch", "onnx_fp32", "onnx_int8"]          # torch is the reference
    assert table.loc["torch", "agreement_with_reference"] == 1.0 and table.loc["onnx_fp32", "agreement_with_reference"] == 1.0
    assert table.loc["torch", "p50_ms"] > 0 and 0 < table.loc["onnx_fp32", "peak_rss_mb"] < 4000
    assert len(package(tiny_bundle, tmp_path / "b.tar.gz")) == 64

    # A v1-format run directory (keys heads.type_task.fc.*) built from a fresh tiny model.
    from issuepilot.model import IssueClassifier

    v1_dir = tmp_path / "s1_v1"
    v1_dir.mkdir()
    m = IssueClassifier(TINY_MODEL, {"type": 3})
    state = {k.replace("heads.type_task.", "heads.type_task.fc."): v for k, v in m.state_dict().items()}
    torch.save({"state": state}, v1_dir / "best_model.pt")
    (v1_dir / "config.json").write_text(json.dumps({"data_version": "f4c62f64ed", "train_config": {
        "model_name": TINY_MODEL, "tasks": ["type"], "max_length": 64, "title_max_tokens": 16}}))
    rng = np.random.default_rng(0)
    np.savez(v1_dir / "predictions.npz", val__type__logits=rng.normal(size=(200, 3)), val__type__labels=rng.integers(0, 3, 200))
    bundle = export_v1_run(v1_dir, tmp_path / "v1_bundle", synthetic[1], quantize=False)
    assert IssuePilot(bundle).predict("crash on start", "segfault")["type"]["prediction"] in ("bug", "feature", "question")


def test_release_is_verified_single_backend_and_loadable_by_the_action(tiny_run, tiny_bundle, synthetic, tmp_path,
                                                                     monkeypatch):
    import hashlib
    import sys
    import tarfile
    from pathlib import Path

    from issuepilot import export
    from issuepilot.predict import IssuePilot

    df = synthetic[0]
    dev = df[(df.split_v2 == "dev_unseen") & (df.type_id >= 0)]
    issues = [{"title": t, "body": b, "repo": r} for t, b, r in zip(dev.title, dev.body, dev.repo)]
    idx = export.length_stratified_sample(tiny_bundle, issues, per_bucket=8)
    assert len(idx) == len(set(idx)) > 0
    issues, labels = [issues[i] for i in idx], dev.type_id.to_numpy()[idx]

    summary, details = export.verify_backends(tiny_run[0], tiny_bundle, issues, labels)
    fp32 = summary.loc["model.onnx"]
    assert fp32["passes"] and fp32["agreement"] == 1.0 and fp32["sweep_agreement"] == 1.0
    assert fp32["max_confidence_diff"] < 1e-3 and fp32["decision_agreement_precision_95"] == 1.0
    assert min(details["sweep_lengths"]) == 3 and max(details["sweep_lengths"]) == 64   # exact-length sweep

    rel = export.make_release(tiny_run[0], tiny_bundle, tmp_path / "release", issues, labels)
    asset = Path(rel["asset"])
    assert rel["sha256"] == hashlib.sha256(asset.read_bytes()).hexdigest()           # hash of the final archive
    with tarfile.open(asset) as tar:
        assert sorted(tar.getnames()) == ["config.json", "model.onnx", "tokenizer.json"]   # one backend only
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "action"))
    import triage

    unpacked = tmp_path / "unpacked"
    triage.extract_bundle(asset.read_bytes(), unpacked)
    triage.verify_bundle(unpacked)
    out = IssuePilot(unpacked).predict("Crash when saving", "Traceback ...")
    assert set(out) == {"type"} and set(out["type"]["meets"]) == {"precision_90", "precision_95"}   # no priority
    cfg = json.loads((unpacked / "config.json").read_text())
    assert cfg["verification"]["passes"] and cfg["backend"] == "model.onnx"

    monkeypatch.setitem(export.DEPLOY_RULE, "max_confidence_diff", -1.0)                # force a failure
    with pytest.raises(RuntimeError, match="failed verification"):
        export.make_release(tiny_run[0], tiny_bundle, tmp_path / "rejected", issues, labels)
    assert not (tmp_path / "rejected").exists()                                          # nothing packaged


def test_results_tables(tiny_run, tmp_path):
    from issuepilot.evaluate import results_table, v1_results_table

    table = results_table(tiny_run[0].parent, "priority")
    assert "tiny_mtl" in table.index and {"val_repo_f1", "dev_unseen_f1", "dev_unseen_elevated_recall"} <= set(table)
    assert not any(c.startswith("test_final") for c in table)
    v1 = tmp_path / "s1_distilbert_full_type__abc"
    v1.mkdir()
    (v1 / "metrics.json").write_text(json.dumps({"tasks": {"type": {"val": {"macro_f1": 0.768},
                                                                    "test_unseen_repo": {"macro_f1": 0.738}}}}))
    assert v1_results_table(tmp_path).loc[v1.name, "dev_unseen_f1"] == 0.738
