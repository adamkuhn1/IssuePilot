"""Inference benchmarks, run separately from training.

Measures what matters for serving a GitHub App on modest hardware:
* single-issue latency (batch size 1, p50/p95) — a webhook triages one new issue at a time
* batched throughput — back-filling a repository's open issues
* prediction agreement between backends (fp32 PyTorch vs ONNX vs INT8) and accuracy on a
  labelled sample, so speedups are never reported without their accuracy cost
* on-disk size
"""
from __future__ import annotations

import os
import platform
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .inference import IssuePilotPredictor


def _dir_size_mb(paths: Sequence[Path]) -> float:
    total = 0
    for p in paths:
        p = Path(p)
        if p.is_file():
            total += p.stat().st_size
        elif p.is_dir():
            total += sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
    return total / 1024 ** 2


def benchmark_predictor(pred: IssuePilotPredictor, issues: List[dict], n_single: int = 100, batch_size: int = 16,
                        warmup: int = 5) -> dict:
    for i in issues[:warmup]:
        pred.predict(i["title"], i["body"], abstain=False)
    lat = []
    for i in issues[:n_single]:
        t0 = time.perf_counter()
        pred.predict(i["title"], i["body"], abstain=False)
        lat.append((time.perf_counter() - t0) * 1000)
    t0 = time.perf_counter()
    n = 0
    for s in range(0, len(issues), batch_size):
        pred.predict_batch(issues[s:s + batch_size], abstain=False)
        n += len(issues[s:s + batch_size])
    thr = n / (time.perf_counter() - t0)
    return {"latency_ms_p50": float(np.percentile(lat, 50)), "latency_ms_p95": float(np.percentile(lat, 95)),
            "latency_ms_mean": float(np.mean(lat)), "throughput_issues_per_s": float(thr), "n_single": len(lat),
            "n_batched": n, "batch_size": batch_size}


def compare_backends(bundle_dir: Path, sample: pd.DataFrame, backends: Sequence[str] = ("torch", "onnx", "onnx_int8"),
                     num_threads: Optional[int] = None, n_single: int = 100) -> pd.DataFrame:
    """`sample` needs title/body columns; type_label/priority_label columns enable accuracy."""
    bundle_dir = Path(bundle_dir)
    issues = [{"title": t, "body": b} for t, b in zip(sample["title"], sample["body"])]
    rows, ref = [], None
    for be in backends:
        f = {"torch": [bundle_dir / "encoder", bundle_dir / "heads.safetensors"],
             "onnx": [bundle_dir / "onnx" / "model.onnx"], "onnx_int8": [bundle_dir / "onnx" / "model.int8.onnx"]}[be]
        if not all(Path(p).exists() for p in f):
            continue
        p = IssuePilotPredictor.load(bundle_dir, backend=be, num_threads=num_threads)
        stats = benchmark_predictor(p, issues, n_single=n_single)
        preds = p.predict_batch(issues, abstain=False) if len(issues) <= 2000 else None
        row = {"backend": be, "size_mb": _dir_size_mb(f), **stats}
        if preds is not None:
            for task_key, col in (("issue_type", "type_label"), ("priority", "priority_label")):
                if task_key not in preds[0]:
                    continue
                labels = [r[task_key]["top_label"] for r in preds]
                if ref is None or task_key not in ref:
                    ref = ref or {}
                    ref[task_key] = labels
                row[f"{task_key}_agreement_vs_{backends[0]}"] = float(np.mean([a == b for a, b in zip(labels, ref[task_key])]))
                if col in sample:
                    m = sample[col].notna().to_numpy()
                    if m.any():
                        row[f"{task_key}_accuracy"] = float(np.mean(np.array(labels)[m] == sample[col].to_numpy()[m]))
        rows.append(row)
    df = pd.DataFrame(rows)
    df.attrs["machine"] = {"platform": platform.platform(), "processor": platform.processor(),
                           "cpu_count": os.cpu_count(), "num_threads": num_threads}
    return df
