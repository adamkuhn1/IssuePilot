"""Export a trained model to an inference bundle, verify it against PyTorch, benchmark it on
CPU, and package exactly one verified backend as the release asset.

Working bundle (export_run):
  model.onnx         fp32 ONNX graph (input_ids, attention_mask -> logits per task)
  model.int8.onnx    dynamically quantised weights (int8), ~4x smaller (benchmark comparison only)
  tokenizer.json     the exact tokenizer
  config.json        classes, temperatures, per-class thresholds, cleaning settings, per-repo
                     boilerplate lines, sha256 of every file, headline validation metrics

Release asset (make_release): verify_backends() first; only if the chosen backend passes
DEPLOY_RULE is a new directory written with that one ONNX file + tokenizer.json + config.json
(type task only), packaged as .tar.gz, and its sha256 computed from the finished archive.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from .evaluate import choose_thresholds, expected_calibration_error, fit_temperature, softmax
from .model import IssueClassifier, load_v1_checkpoint
from .predict import BUNDLE_FORMAT, IssuePilot
from .repos import TYPE_CLASSES


class _OnnxWrapper(torch.nn.Module):
    def __init__(self, model: IssueClassifier):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        out = self.model(input_ids, attention_mask)
        return tuple(out[t] for t in self.model.tasks)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_bundle(model: IssueClassifier, model_name: str, tasks: Dict[str, dict], out_dir, boilerplate: dict,
                 cleaning: dict, encoding: dict, info: dict, quantize: bool = True,
                 default_threshold: str = "precision_95") -> Path:
    """`tasks`: {task: {"classes", "temperature", "thresholds": {key: {class: threshold}}}}."""
    from transformers import AutoTokenizer

    out = Path(out_dir)
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    model = model.cpu().eval()
    dummy = (torch.ones(1, 16, dtype=torch.long), torch.ones(1, 16, dtype=torch.long))
    torch.onnx.export(_OnnxWrapper(model), dummy, str(out / "model.onnx"), dynamo=False, opset_version=17,
                      input_names=["input_ids", "attention_mask"], output_names=list(model.tasks),
                      dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                                    **{t: {0: "batch"} for t in model.tasks}})
    if quantize:
        quantize_int8(out / "model.onnx", out / "model.int8.onnx")
    tok = AutoTokenizer.from_pretrained(model_name)
    with tempfile.TemporaryDirectory() as tmp:
        tok.save_pretrained(tmp)
        shutil.copy(Path(tmp) / "tokenizer.json", out / "tokenizer.json")
    config = {"format_version": BUNDLE_FORMAT, **info, "model_name": model_name, "tasks": tasks,
              "default_threshold": default_threshold, "onnx_file": "model.onnx",
              "encoding": encoding, "pad_id": tok.pad_token_id or 0, "cleaning": cleaning, "boilerplate": boilerplate,
              "files": {p.name: _sha256(p) for p in sorted(out.iterdir())}}
    (out / "config.json").write_text(json.dumps(config, indent=1))
    return out


def quantize_int8(src: Path, dst: Path) -> None:
    """Dynamic quantisation: weights stored as int8, activations quantised on the fly."""
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.quantization.shape_inference import quant_pre_process

    pre = src.with_name("model.pre.onnx")
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:  # onnxruntime writes temp files into the cwd
        os.chdir(tmp)
        try:
            quant_pre_process(str(src.resolve()), str(pre.resolve()), skip_symbolic_shape=True)
        finally:
            os.chdir(cwd)
    quantize_dynamic(str(pre), str(dst), weight_type=QuantType.QInt8)
    pre.unlink(missing_ok=True)


def export_run(run_dir, out_dir, data_report: dict, quantize: bool = True) -> Path:
    """Bundle a completed V2 run (its temperature/thresholds were fitted on val_repo)."""
    from .train import load_trained

    model, cfg, metrics = load_trained(run_dir)
    tasks = {t: {k: m[k] for k in ("classes", "temperature", "thresholds")} for t, m in metrics["tasks"].items()}
    headline = {t: {s: round(r["macro_f1"], 4) for s, r in m["splits"].items()} for t, m in metrics["tasks"].items()}
    info = {"run": cfg.name, "data_version": json.loads((Path(run_dir) / "config.json").read_text())["data_version"],
            "calibrated_on": "val_repo", "development_macro_f1": headline}
    return write_bundle(model, cfg.model_name, tasks, out_dir, data_report["boilerplate"], data_report["cleaning"],
                        {"max_length": cfg.max_length, "title_max_tokens": cfg.title_max_tokens}, info, quantize)


def export_v1_run(v1_run_dir, out_dir, data_report: dict, quantize: bool = True) -> Path:
    """Bundle a completed *v1* type model (e.g. s1_distilbert_full_type) without retraining.
    It is calibrated on v1's in-distribution validation split, because v1 trained on the V2
    validation repositories."""
    v1_run_dir = Path(v1_run_dir)
    saved = json.loads((v1_run_dir / "config.json").read_text())
    tc = saved["train_config"]
    if tuple(tc["tasks"]) != ("type",) or tc.get("head_type", "multiclass") != "multiclass":
        raise ValueError("only v1 single-task multiclass type models are supported")
    model = IssueClassifier(tc["model_name"], {"type": 3}, pretrained=False)
    load_v1_checkpoint(model, v1_run_dir / "best_model.pt")
    z = np.load(v1_run_dir / "predictions.npz")
    logits, y = z["val__type__logits"], z["val__type__labels"]
    T = fit_temperature(logits, y)
    probs = softmax(logits, T)
    thresholds = {f"precision_{int(p * 100)}": {TYPE_CLASSES[c]: v for c, v in choose_thresholds(probs, y, p).items()}
                  for p in (0.90, 0.95)}
    tasks = {"type": {"classes": list(TYPE_CLASSES), "temperature": T, "thresholds": thresholds}}
    info = {"run": f"v1/{v1_run_dir.name}", "data_version": saved["data_version"],
            "calibrated_on": "v1 val (in-distribution)"}
    return write_bundle(model, tc["model_name"], tasks, out_dir, data_report["boilerplate"], data_report["cleaning"],
                        {"max_length": tc["max_length"], "title_max_tokens": tc["title_max_tokens"]}, info, quantize)


def package(bundle_dir, out_file) -> str:
    """tar.gz of a bundle directory; returns the sha256 of the finished archive (pin it in the Action)."""
    with tarfile.open(out_file, "w:gz") as tar:
        for p in sorted(Path(bundle_dir).iterdir()):
            info = tar.gettarinfo(str(p), arcname=p.name)
            info.uid, info.gid, info.uname, info.gname = 0, 0, "", ""
            with open(p, "rb") as f:
                tar.addfile(info, f)
    return _sha256(Path(out_file))


# ----------------------------------------------------------------------------- verification + release
# A backend may ship only if, against the PyTorch model on the same development issues, it
# agrees on the predicted class, loses < 0.5 accuracy points, and makes the same apply/abstain
# decision (and label) under every validated threshold set. max_confidence_diff catches a
# numerically different graph (e.g. one traced for a fixed length) even when argmax agrees.
DEPLOY_RULE = {"min_agreement": 0.99, "max_accuracy_drop": 0.005, "min_decision_agreement": 0.99,
               "max_confidence_diff": 1e-3}
LENGTH_BUCKETS = [(0, 32), (33, 64), (65, 128), (129, 255), (256, 10**9)]
SWEEP_LENGTHS = (3, 4, 5, 8, 15, 16, 17, 31, 32, 33, 64, 100, 128, 129, 200, 255, 256)


def _bucket(n: int) -> str:
    return next(f"{lo}-{hi}" if hi < 10**9 else f"{lo}+" for lo, hi in LENGTH_BUCKETS if lo <= n <= hi)


def length_stratified_sample(bundle_dir, issues: List[dict], per_bucket: int = 60, seed: int = 0) -> List[int]:
    """Indices of up to `per_bucket` issues per token-length bucket, so short and long inputs
    are both covered (most issues are long, so a plain random sample has few short ones)."""
    enc = IssuePilot(bundle_dir, session=False)
    lengths = [len(enc.encode(i.get("title", ""), i.get("body", ""), i.get("repo"))) for i in issues]
    rng = np.random.default_rng(seed)
    chosen = []
    for lo, hi in LENGTH_BUCKETS:
        idx = [k for k, n in enumerate(lengths) if lo <= n <= hi]
        chosen += sorted(rng.choice(idx, size=min(per_bucket, len(idx)), replace=False).tolist()) if idx else []
    return chosen


def _sweep_sequences(seqs: List[List[int]], lengths=SWEEP_LENGTHS) -> List[List[int]]:
    """Valid sequences of exact lengths: a long encoded issue cut to n tokens, keeping its final [SEP]."""
    longest = max(seqs, key=len)
    return [longest[:n - 1] + longest[-1:] for n in lengths if n <= len(longest)]


def verify_backends(run_dir, bundle_dir, issues: List[dict], labels: Optional[np.ndarray] = None,
                    onnx_files=("model.onnx", "model.int8.onnx"), task: str = "type"):
    """Compare each ONNX file with the PyTorch model on the same encoded issues (one issue per
    call, as the Action runs), plus a sweep over exact input lengths and one padded batch.
    Returns (summary DataFrame indexed by onnx file, details dict). Use development issues only."""
    import pandas as pd
    from .train import load_trained

    bundle_dir = Path(bundle_dir)
    model, _, _ = load_trained(run_dir)
    info = json.loads((bundle_dir / "config.json").read_text())["tasks"][task]
    T, keys = info["temperature"], sorted(info["thresholds"])
    enc = IssuePilot(bundle_dir, session=False)
    seqs = [enc.encode(i.get("title", ""), i.get("body", ""), i.get("repo")) for i in issues]
    sweep = _sweep_sequences(seqs)

    def torch_logits(batch):
        with torch.no_grad():
            return model(torch.tensor(batch), torch.ones(len(batch), len(batch[0]), dtype=torch.long))[task].numpy()

    ref = np.concatenate([torch_logits([s]) for s in seqs])
    ref_sweep = np.concatenate([torch_logits([s]) for s in sweep])

    def decisions(probs):  # per threshold key: the label applied, or -1 for abstain
        top = probs.argmax(1)
        return {k: np.where(probs.max(1) >= np.array([info["thresholds"][k][info["classes"][c]] for c in top]), top, -1)
                for k in keys}

    p_ref, p_ref_sweep = softmax(ref, T), softmax(ref_sweep, T)
    d_ref = decisions(p_ref)
    rows, details = [], {"n": len(seqs), "lengths": [len(s) for s in seqs], "sweep_lengths": [len(s) for s in sweep]}
    for f in onnx_files:
        if not (bundle_dir / f).exists():
            continue
        sess = IssuePilot(bundle_dir, onnx_file=f)
        out = np.concatenate([sess.logits([s])[task] for s in seqs])
        out_sweep = np.concatenate([sess.logits([s])[task] for s in sweep])
        # One padded batch of mixed lengths must give the same probabilities as one-by-one.
        mixed = sweep[::3]
        batched = softmax(sess.logits(mixed)[task], T)
        p, p_sweep = softmax(out, T), softmax(out_sweep, T)
        d = decisions(p)
        lengths = np.array(details["lengths"])
        by_bucket = {}
        for lo, hi in LENGTH_BUCKETS:
            m = (lengths >= lo) & (lengths <= hi)
            if m.any():
                by_bucket[_bucket(lo)] = {"n": int(m.sum()), "agreement": float(np.mean(p[m].argmax(1) == p_ref[m].argmax(1))),
                                          "max_confidence_diff": float(np.abs(p[m] - p_ref[m]).max())}
        row = {"backend": f, "n": len(seqs), "agreement": float(np.mean(p.argmax(1) == p_ref.argmax(1))),
               "max_confidence_diff": float(max(np.abs(p - p_ref).max(), np.abs(p_sweep - p_ref_sweep).max(),
                                                np.abs(batched - softmax(out_sweep[::3], T)).max())),
               "sweep_agreement": float(np.mean(p_sweep.argmax(1) == p_ref_sweep.argmax(1))),
               **{f"decision_agreement_{k}": float(np.mean(d[k] == d_ref[k])) for k in keys},
               **{f"coverage_{k}": float(np.mean(d[k] >= 0)) for k in keys}}
        if labels is not None:
            row["accuracy_torch"] = float(np.mean(p_ref.argmax(1) == labels))
            row["accuracy"] = float(np.mean(p.argmax(1) == labels))
        row["passes"] = bool(row["agreement"] >= DEPLOY_RULE["min_agreement"]
                             and row["sweep_agreement"] == 1.0
                             and row["max_confidence_diff"] <= DEPLOY_RULE["max_confidence_diff"]
                             and all(row[f"decision_agreement_{k}"] >= DEPLOY_RULE["min_decision_agreement"] for k in keys)
                             and (labels is None or row["accuracy_torch"] - row["accuracy"] < DEPLOY_RULE["max_accuracy_drop"]))
        details[f] = {"by_length": by_bucket}
        rows.append(row)
    return pd.DataFrame(rows).set_index("backend"), details


def set_thresholds(bundle_dir, thresholds: Dict[str, Dict[str, float]], source: str, task: str = "type") -> None:
    """Replace a bundle's per-class thresholds ({"precision_90": {class: t}, ...}) before release;
    the previous values are kept in config.json for the record. config.json is not in its own
    hash list, so the file hashes stay valid."""
    path = Path(bundle_dir) / "config.json"
    config = json.loads(path.read_text())
    info = config["tasks"][task]
    if set(thresholds) != set(info["thresholds"]) or any(set(v) != set(info["classes"]) for v in thresholds.values()):
        raise ValueError("thresholds must cover the same keys and classes as the bundle")
    info.setdefault("thresholds_previous", info["thresholds"])
    info["thresholds"], info["thresholds_source"] = thresholds, source
    path.write_text(json.dumps(config, indent=1))


def make_release(run_dir, bundle_dir, out_dir, issues: List[dict], labels: Optional[np.ndarray] = None,
                 onnx_file: str = "model.onnx", asset_name: str = "issuepilot-model.tar.gz", task: str = "type") -> dict:
    """Verify `onnx_file` against PyTorch, then write a release bundle containing only that
    backend, tokenizer.json and config.json (the `task` head only), package it, and return
    {"asset", "sha256", "verification", ...}. Raises without writing anything if verification fails."""
    bundle_dir, out_dir = Path(bundle_dir), Path(out_dir)
    summary, details = verify_backends(run_dir, bundle_dir, issues, labels, onnx_files=(onnx_file,), task=task)
    if onnx_file not in summary.index or not summary.loc[onnx_file, "passes"]:
        raise RuntimeError(f"{onnx_file} failed verification against PyTorch; nothing was packaged:\n{summary.T}")
    verification = {"against": "pytorch best_model.pt", "rule": DEPLOY_RULE, "examples": "development issues only",
                    **{k: (bool(v) if isinstance(v, (bool, np.bool_)) else float(v))
                       for k, v in summary.loc[onnx_file].items()},
                    "by_length": details[onnx_file]["by_length"], "sweep_lengths": details["sweep_lengths"]}
    bundle_out = out_dir / "bundle"
    shutil.rmtree(bundle_out, ignore_errors=True)
    bundle_out.mkdir(parents=True)
    shutil.copy(bundle_dir / onnx_file, bundle_out / "model.onnx")
    shutil.copy(bundle_dir / "tokenizer.json", bundle_out / "tokenizer.json")
    config = json.loads((bundle_dir / "config.json").read_text())
    config["tasks"] = {task: config["tasks"][task]}
    config["development_macro_f1"] = {task: config.get("development_macro_f1", {}).get(task)}
    config.update(onnx_file="model.onnx", backend=onnx_file, verification=verification,
                  files={p.name: _sha256(p) for p in sorted(bundle_out.iterdir())})
    (bundle_out / "config.json").write_text(json.dumps(config, indent=1))
    asset = out_dir / asset_name
    sha = package(bundle_out, asset)
    (out_dir / f"{asset_name}.sha256").write_text(f"{sha}  {asset_name}\n")
    manifest = {"asset": str(asset), "sha256": sha, "bytes": asset.stat().st_size, "run": config.get("run"),
                "data_version": config.get("data_version"), "backend": onnx_file,
                "files": sorted(p.name for p in bundle_out.iterdir()), "verification": verification}
    (out_dir / "release_manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


# ----------------------------------------------------------------------------- benchmark
def _peak_rss_mb() -> float:
    """Peak resident memory of this process. On Linux, ru_maxrss of a process started by a
    large parent (a notebook kernel) can report the *parent's* peak, because the high-water
    mark survives fork+exec; /proc/self/status VmHWM belongs to this process's own memory."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024
    except OSError:
        pass
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS, KiB on Linux
    return rss / (1024 * 1024 if sys.platform == "darwin" else 1024)


def _bench_worker(spec: dict) -> dict:
    """Runs in a fresh process so cold start and peak memory are measured per backend."""
    t0 = time.perf_counter()
    if spec["backend"] == "torch":
        from .train import load_trained

        encoder = IssuePilot(spec["bundle"], session=False)
        model, _, _ = load_trained(spec["run_dir"])
        torch.set_num_threads(spec["threads"])

        def run(seqs):
            with torch.no_grad():
                out = model(torch.tensor(seqs), torch.ones(len(seqs), len(seqs[0]), dtype=torch.long))
            return {t: v.numpy() for t, v in out.items()}
    else:
        encoder = IssuePilot(spec["bundle"], onnx_file=spec["onnx_file"], threads=spec["threads"])
        run = encoder.logits
    seqs = [encoder.encode(i["title"], i["body"], i.get("repo")) for i in spec["issues"]]
    run([seqs[0]])
    cold_start = time.perf_counter() - t0
    latencies, logits = [], []
    for s in seqs:
        t = time.perf_counter()
        logits.append(run([s])["type"][0])
        latencies.append(1000 * (time.perf_counter() - t))
    return {"cold_start_s": cold_start, "p50_ms": float(np.median(latencies)), "p95_ms": float(np.percentile(latencies, 95)),
            "peak_rss_mb": _peak_rss_mb(), "logits": np.array(logits).tolist()}


def benchmark(bundle_dir, issues: List[dict], labels: Optional[np.ndarray] = None, run_dir=None, threads: int = 1):
    """Compare PyTorch / ONNX fp32 / ONNX int8 on single-issue CPU inference. Agreement is
    measured against the first backend (PyTorch when `run_dir` is given).
    `issues`: [{"title", "body", "repo"}]; `labels`: true type ids, for accuracy and ECE."""
    import pandas as pd

    bundle_dir = Path(bundle_dir)
    T = json.loads((bundle_dir / "config.json").read_text())["tasks"]["type"]["temperature"]
    backends = ([("torch", None)] if run_dir else []) + [("onnx_fp32", "model.onnx"), ("onnx_int8", "model.int8.onnx")]
    rows, reference = [], None  # reference = predictions of the first backend
    for name, onnx_file in backends:
        if onnx_file and not (bundle_dir / onnx_file).exists():
            continue
        spec = {"backend": "torch" if name == "torch" else "onnx", "bundle": str(bundle_dir), "onnx_file": onnx_file,
                "run_dir": str(run_dir) if run_dir else None, "threads": threads, "issues": issues}
        proc = subprocess.run([sys.executable, "-m", "issuepilot.export"], input=json.dumps(spec), text=True,
                              capture_output=True, cwd=str(Path(__file__).resolve().parents[1]))
        if proc.returncode != 0:
            raise RuntimeError(f"{name} benchmark failed:\n{proc.stderr[-2000:]}")
        res = json.loads(proc.stdout.strip().splitlines()[-1])
        logits = np.array(res.pop("logits"))
        pred = logits.argmax(1)
        reference = pred if reference is None else reference
        size = (bundle_dir / onnx_file).stat().st_size if onnx_file else Path(run_dir, "best_model.pt").stat().st_size
        row = {"backend": name, "model_mb": size / 1e6, **res, "agreement_with_reference": float(np.mean(pred == reference))}
        if labels is not None:
            row["accuracy"] = float(np.mean(pred == labels))
            row["ece"] = expected_calibration_error(softmax(logits, T), labels)["ece"]
        rows.append(row)
    return pd.DataFrame(rows).set_index("backend")


if __name__ == "__main__":  # benchmark worker: JSON spec on stdin, JSON result on stdout
    print(json.dumps(_bench_worker(json.loads(sys.stdin.read()))))
