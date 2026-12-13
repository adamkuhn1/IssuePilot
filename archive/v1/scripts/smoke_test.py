"""End-to-end CPU smoke test on SYNTHETIC fixture data with tiny random-weight models.

Verifies that every code path runs: dataset build, EDA, baselines, all six training
strategies, all four architecture families (BERT/DistilBERT/RoBERTa/DeBERTa-v2 code paths),
multi-task + CORAL, checkpoint resume after an interruption, skip-if-completed, temperature
scaling, export, ONNX + INT8, standalone inference, and the backend benchmark.

The numbers it prints are meaningless (synthetic data, random tiny models).

    python scripts/smoke_test.py [--out DIR] [--quick]
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

from issuepilot import eda  # noqa: E402
from issuepilot.baselines import run_baselines  # noqa: E402
from issuepilot.config import DataConfig, TrainConfig  # noqa: E402
from issuepilot.dataset import build_dataset, split_summary  # noqa: E402
from issuepilot.env import Paths  # noqa: E402
from issuepilot.fixtures import SYNTHETIC_UNSEEN, make_synthetic_raw  # noqa: E402
from issuepilot.tracking import Registry  # noqa: E402
from issuepilot.training import run_experiment  # noqa: E402

TINY = {
    "bert": "hf-internal-testing/tiny-random-BertModel",
    "distilbert": "hf-internal-testing/tiny-random-DistilBertModel",
    "roberta": "hf-internal-testing/tiny-random-RobertaModel",
    "deberta-v2": "hf-internal-testing/tiny-random-DebertaV2Model",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts_smoke")
    ap.add_argument("--quick", action="store_true", help="skip the architecture sweep and ONNX")
    args = ap.parse_args()
    out = Path(args.out)
    shutil.rmtree(out, ignore_errors=True)
    paths = Paths(out).make()
    t_all = time.time()
    checks = []

    def ok(name):
        checks.append(name)
        print(f"  ✔ {name}")

    print("== data")
    raw, specs = make_synthetic_raw()
    dcfg = DataConfig(unseen_repos=SYNTHETIC_UNSEEN, temporal_cutoff="2026-01-01", max_per_repo=None)
    df, rep = build_dataset(raw, specs, dcfg)
    ver = rep["data_version"]
    print(split_summary(df).to_string())
    assert set(df["split"]) == {"train", "val", "test_iid", "test_temporal", "test_unseen_repo"}
    assert df.loc[df.repo == "synthetic/gamma", "priority_label"].isna().all(), "one-sided priority scale must be masked"
    assert not df["title_clean"].str.match(r"(?i)^\[?(bug|feature request)\]?:?\s").any(), "title prefixes must be stripped"
    assert not df["body_clean"].str.contains("<!--").any() and not df["body_clean"].str.contains("### ").any()
    assert df["body_clean"].str.len().max() <= dcfg.cleaning.max_body_chars + 10
    assert rep["dropped_bot_authored"] > 0 and rep["dropped_near_duplicates"] > 0
    assert df.groupby("dup_cluster").size().max() == 1 if "dup_cluster" in df else True
    ok("dataset build: splits, masking, cleaning, dedup, bot filter")
    eda.overview(df), eda.repo_table(df), eda.label_coverage(df), eda.type_priority_crosstab(df), eda.text_quality(df)
    eda.plot_overview(df, paths.figures)
    ok("EDA tables + plots")

    print("== baselines")
    run_baselines(df, ver, paths.runs, C_grid=(1.0,), verbose=False)
    assert len(Registry(paths.runs).results_table()) > 0
    ok("baselines (majority, TF-IDF+LR, TF-IDF+SVM)")

    base = TrainConfig(name="x", model_name=TINY["bert"], epochs=2, batch_size=8, grad_accum_steps=2, max_length=64,
                       title_max_tokens=16, learning_rate=1e-3, save_every_steps=5)

    print("== strategies (BERT code path)")
    for strat, extra in [("untrained_head", {}), ("frozen", {"epochs": 6}), ("frozen", {"cache_frozen_features": False}),
                         ("partial", {"num_frozen_layers": 3}), ("full", {}), ("gradual_unfreeze", {"epochs": 3, "unfreeze_layers_per_epoch": 2}),
                         ("lora", {"lora_r": 4, "lora_alpha": 8})]:
        cfg = base.with_(name=f"smoke_{strat}{'_nocache' if extra.get('cache_frozen_features') is False else ''}",
                         strategy=strat, **extra)
        m = run_experiment(cfg, df, ver, paths, verbose=False)
        assert "test_unseen_repo" in m["tasks"]["type"], m["tasks"]["type"].keys()
        r = m["resources"]
        print(f"    {cfg.name:28s} trainable={r['trainable_params']:>8,} / {r['total_params']:,}  "
              f"val F1={m['tasks']['type']['val']['macro_f1']:.3f}")
        if strat == "lora":
            assert r["trainable_params"] < 0.5 * r["total_params"]
        if strat == "untrained_head":
            # the evaluated random head is saved (heads only) so an export reproduces it exactly
            import torch
            saved = torch.load(paths.runs / m["run_id"] / "best_model.pt", weights_only=True)["state"]
            assert saved and all(k.startswith("heads.") for k in saved)
    ok("all 6 strategies")

    print("== skip completed")
    t0 = time.time()
    run_experiment(base.with_(name="smoke_full", strategy="full"), df, ver, paths, verbose=True)
    assert time.time() - t0 < 2
    ok("completed run is skipped")

    print("== multi-task + CORAL + metadata, then resume after interruption")
    mt = base.with_(name="smoke_mtl_coral", tasks=("type", "priority"), priority_head="coral", epochs=3,
                    metadata_fields=("author_association",), task_weights=(("type", 1.0), ("priority", 0.5)))
    import issuepilot.training as T

    orig = T._val_score
    calls = {"n": 0}

    def flaky(*a, **k):  # simulate a Colab disconnect during the 2nd epoch's validation
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt
        return orig(*a, **k)

    T._val_score = flaky
    try:
        run_experiment(mt, df, ver, paths, verbose=False)
    except KeyboardInterrupt:
        pass
    T._val_score = orig
    rid = Registry(paths.runs).run_id(mt, ver)
    assert Registry(paths.runs).status(rid) == "interrupted"
    assert (paths.runs / rid / "checkpoint" / "last.pt").exists()
    m = run_experiment(mt, df, ver, paths, verbose=True)
    assert len(m["history"]["epochs"]) == 3, m["history"]["epochs"]
    assert "ordinal" in m["tasks"]["priority"]["test_iid"]
    assert not (paths.runs / rid / "checkpoint").exists()
    ok("multi-task masking, CORAL, metadata prefix, interrupt + resume")

    if not args.quick:
        print("== architecture families")
        for fam, name in TINY.items():
            for strat in ("full", "lora", "partial"):
                cfg = base.with_(name=f"smoke_arch_{fam}_{strat}", model_name=name, strategy=strat, epochs=1,
                                 num_frozen_layers=1, tasks=("type", "priority"))
                m = run_experiment(cfg, df, ver, paths, verbose=False)
                print(f"    {fam:11s} {strat:8s} trainable={m['resources']['trainable_params']:,}")
        ok("BERT / DistilBERT / RoBERTa / DeBERTa-v2 × full / LoRA / partial")

    print("== export + inference")
    from issuepilot.export import export_bundle
    from issuepilot.inference import IssuePilotPredictor
    from issuepilot.benchmark import compare_backends

    for run_name in ("smoke_mtl_coral", "smoke_lora"):
        rid = next(r for r in Registry(paths.runs).list_runs() if r.startswith(run_name + "__"))
        bundle = export_bundle(paths.runs / rid, paths.exports / run_name, onnx=not args.quick, quantize=not args.quick)
        p = IssuePilotPredictor.load(bundle)
        res = p.predict("[Bug]: App crashes on startup", "Traceback (most recent call last): ValueError")
        print("    ", {k: (v["label"], round(v["confidence"], 3)) if isinstance(v, dict) and "label" in v else v
                       for k, v in res.items()})
        assert "issue_type" in res
        if not args.quick:
            po = IssuePilotPredictor.load(bundle, backend="onnx")
            ro = po.predict("[Bug]: App crashes on startup", "Traceback (most recent call last): ValueError")
            for k in ("issue_type", "priority"):
                if k in res:
                    diff = max(abs(res[k]["probabilities"][c] - ro[k]["probabilities"][c]) for c in res[k]["probabilities"])
                    assert diff < 1e-3, (k, diff)
            sample = df[df.split == "test_iid"].head(40)
            bench = compare_backends(bundle, sample, n_single=10)
            print(bench[["backend", "size_mb", "latency_ms_p50", "throughput_issues_per_s"]].to_string(index=False))
    ok("export bundle, torch inference" + ("" if args.quick else ", ONNX parity, INT8, benchmark"))

    from issuepilot.report import comparison_table, misclassified
    print(comparison_table(paths.runs, "type", "test_iid")[["name", "macro_f1", "ece_raw", "ece_calibrated"]].head(8).to_string())
    rid = next(r for r in Registry(paths.runs).list_runs() if r.startswith("smoke_full__"))
    assert len(misclassified(df, paths.runs, rid, "type", "test_iid", n=3)) >= 0
    ok("reporting + error analysis")
    print(f"\nALL {len(checks)} SMOKE CHECKS PASSED in {time.time() - t_all:.0f}s (synthetic data; metrics meaningless)")


if __name__ == "__main__":
    main()
