"""File-based experiment registry.

Each run lives in ``runs/{run_id}/`` (on Google Drive in Colab):

    config.json        full TrainConfig + data version + hardware + library versions
    status.json        {"status": "running" | "completed" | "failed", ...}
    history.json       per-epoch train/val losses and metrics
    metrics.json       final metrics on every evaluation split (raw + calibrated)
    predictions.npz    logits/labels for every evaluation split (re-analyse without retraining)
    best_model.pt      weights of the best epoch (only parameters that were ever trainable)
    checkpoint/last.pt resumable training state (removed after completion by default)

`run_id = {name}__{hash(config, data_version)}` — changing any hyper-parameter or the
dataset produces a new run; re-running an identical config reuses the finished one.

A plain directory of JSON files is deliberately chosen over MLflow/W&B: no account or
server, survives Colab resets on Drive, and is trivially diffable. Swapping in a hosted
tracker later only touches this module.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import List, Optional

import pandas as pd

from .config import TrainConfig


def _json_default(o):
    import numpy as np

    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=_json_default))
    tmp.replace(path)


def read_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


class Registry:
    def __init__(self, runs_dir: Path):
        self.runs_dir = Path(runs_dir)
        self.runs_dir.mkdir(parents=True, exist_ok=True)

    def run_id(self, cfg: TrainConfig, data_version: str) -> str:
        return f"{cfg.name}__{cfg.config_hash(extra=data_version)}"

    def run_dir(self, run_id: str) -> Path:
        return self.runs_dir / run_id

    def status(self, run_id: str) -> str:
        return (read_json(self.run_dir(run_id) / "status.json", {}) or {}).get("status", "missing")

    def set_status(self, run_id: str, status: str, **extra) -> None:
        write_json(self.run_dir(run_id) / "status.json", {"status": status, "time": time.strftime("%Y-%m-%d %H:%M:%S"), **extra})

    def metrics(self, run_id: str) -> Optional[dict]:
        return read_json(self.run_dir(run_id) / "metrics.json")

    def delete(self, run_id: str) -> None:
        shutil.rmtree(self.run_dir(run_id), ignore_errors=True)

    def find(self, name: str, completed_only: bool = True) -> Optional[str]:
        """Most recently modified run whose id starts with `name__` (config hashes differ by overrides)."""
        cands = [p for p in self.runs_dir.glob(f"{name}__*") if p.is_dir()
                 and (not completed_only or self.status(p.name) == "completed")]
        return max(cands, key=lambda p: p.stat().st_mtime).name if cands else None

    def list_runs(self) -> List[str]:
        return sorted(p.name for p in self.runs_dir.iterdir() if p.is_dir())

    def results_table(self, splits=("val", "test_iid", "test_temporal", "test_unseen_repo"),
                      only_completed: bool = True) -> pd.DataFrame:
        """One row per (run, task, split) with headline metrics."""
        rows = []
        for rid in self.list_runs():
            if only_completed and self.status(rid) != "completed":
                continue
            m = self.metrics(rid) or {}
            cfg = read_json(self.run_dir(rid) / "config.json", {}) or {}
            tc = cfg.get("train_config", {})
            for task, by_split in (m.get("tasks") or {}).items():
                for split in splits:
                    r = (by_split or {}).get(split)
                    if not r:
                        continue
                    rows.append({
                        "run_id": rid, "name": tc.get("name", rid), "model": tc.get("model_name"),
                        "strategy": tc.get("strategy"), "tasks": "+".join(tc.get("tasks", [])),
                        "head": tc.get("priority_head") if task == "priority" else "multiclass",
                        "task": task, "split": split, "n": r.get("n"),
                        "accuracy": r.get("accuracy"), "macro_f1": r.get("macro_f1"), "weighted_f1": r.get("weighted_f1"),
                        "macro_f1_ci_lo": (r.get("macro_f1_ci95") or [None, None])[0],
                        "macro_f1_ci_hi": (r.get("macro_f1_ci95") or [None, None])[1],
                        "ece_raw": (r.get("calibration") or {}).get("ece"),
                        "ece_calibrated": (r.get("calibrated") or {}).get("ece"),
                        "aurc": (r.get("selective") or {}).get("aurc"),
                        "mae_levels": (r.get("ordinal") or {}).get("mae_levels"),
                        "high_miss_rate": (r.get("ordinal") or {}).get("high_priority_miss_rate"),
                        "qwk": (r.get("ordinal") or {}).get("quadratic_kappa"),
                        "train_minutes": (m.get("resources") or {}).get("train_seconds", 0) / 60,
                        "trainable_params": (m.get("resources") or {}).get("trainable_params"),
                        "total_params": (m.get("resources") or {}).get("total_params"),
                        "peak_gpu_gb": (m.get("resources") or {}).get("peak_gpu_memory_gb"),
                        "ms_per_example": (m.get("resources") or {}).get("eval_ms_per_example"),
                    })
        return pd.DataFrame(rows)
