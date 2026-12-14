"""Train and evaluate one experiment.

    run_experiment(cfg, df, runs_dir)   ->  runs_dir/<cfg.name>/
        config.json        the exact configuration + data version
        checkpoint.pt      resumable state (deleted when the run completes)
        best_model.pt      weights of the best epoch (selected on val_repo)
        metrics.json       evaluate.evaluate_predictions output for every split
        predictions.npz    logits/labels/issue ids per split, for later analysis
        status             "running" | "completed"

Re-running a completed run is a no-op; re-running an interrupted one resumes from
checkpoint.pt; re-running with a *different* config under the same name is refused.
The final test split is never touched here; see `evaluate_final`.
"""
from __future__ import annotations

import gc
import json
import os
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .evaluate import evaluate_predictions, macro_f1, softmax
from .model import IssueClassifier, IssueEncoder, count_parameters, pad_batch, set_trainable_layers
from .repos import TYPE_CLASSES, type_classes_used

EVAL_SPLITS = ["val_repo", "val_iid", "test_iid", "test_temporal", "dev_unseen"]


@dataclass(frozen=True)
class TrainConfig:
    name: str
    model_name: str = "distilbert-base-uncased"
    trainable_layers: Optional[int] = None      # None = full fine-tuning, 0 = frozen encoder, k = top-k layers
    lr: float = 5e-5
    epochs: int = 4
    batch_size: int = 32
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    dropout: float = 0.1
    label_smoothing: float = 0.0
    class_weight_power: float = 0.5             # 0 = unweighted, 1 = inverse frequency
    label_set_masking: bool = False             # type loss only over the classes the issue's repo uses
    max_length: int = 256
    title_max_tokens: int = 48
    head_fraction: float = 0.7                  # share of a long body kept from its start (rest from its end)
    patience: int = 2
    checkpoint_every: int = 400                 # optimizer steps
    seed: int = 42
    max_train_examples: Optional[int] = None    # smoke tests only
    max_eval_examples: Optional[int] = None


# Settings of removed experiments (priority prediction). Configs saved by older runs may contain
# them; they are accepted only with the values that mean "type classification only".
_REMOVED_SETTINGS = {"tasks": ["type"], "priority_scheme": "4level", "priority_loss_weight": 1.0}


def config_from_json(saved: dict) -> TrainConfig:
    saved = dict(saved)
    for k, default in _REMOVED_SETTINGS.items():
        value = saved.pop(k, default)
        if (list(value) if k == "tasks" else value) != default:
            raise ValueError(f"run uses a removed setting {k}={value!r}; use the code at commit aa4dc49")
    return TrainConfig(**saved)


# ----------------------------------------------------------------------------- data
def select_rows(df: pd.DataFrame, split: str, cfg: TrainConfig) -> pd.DataFrame:
    """Issues of one split that have a type label."""
    rows = df[(df["split_v2"] == split) & (df["type_id"] >= 0)]
    limit = cfg.max_train_examples if split == "train" else cfg.max_eval_examples
    return rows.sample(n=limit, random_state=cfg.seed) if limit and len(rows) > limit else rows


def tokenize(rows: pd.DataFrame, encoder: IssueEncoder, cache_file: Optional[Path]) -> List[List[int]]:
    """Token ids for every row; cached per (tokenizer settings, data version) on Drive."""
    cache = torch.load(cache_file, weights_only=True) if cache_file and cache_file.exists() else {}
    missing = [u for u in rows["issue_uid"] if u not in cache]
    if missing:
        m = rows.set_index("issue_uid").loc[missing]
        for start in range(0, len(m), 2000):
            part = m.iloc[start:start + 2000]
            cache.update(zip(part.index, encoder.encode(part["title_clean"].tolist(), part["body_clean"].tolist())))
        if cache_file:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            torch.save(cache, cache_file)
    return [cache[u] for u in rows["issue_uid"]]


def batches(lengths: np.ndarray, batch_size: int, seed: int) -> List[np.ndarray]:
    """Random order that depends only on `seed` (so it can be regenerated after a disconnect),
    with similar lengths grouped inside each batch to reduce padding (~1.5-2x faster)."""
    rng = np.random.default_rng(seed)
    idx, out = rng.permutation(len(lengths)), []
    for start in range(0, len(idx), batch_size * 50):
        chunk = idx[start:start + batch_size * 50]
        chunk = chunk[np.argsort(-lengths[chunk], kind="stable")]
        out += [chunk[i:i + batch_size] for i in range(0, len(chunk), batch_size)]
    return [out[i] for i in rng.permutation(len(out))]


# ----------------------------------------------------------------------------- loss
def masked_cross_entropy(logits: torch.Tensor, y: torch.Tensor, class_weight: torch.Tensor,
                         label_smoothing: float = 0.0, allowed: Optional[torch.Tensor] = None) -> Optional[torch.Tensor]:
    """Cross-entropy over the examples that have a label (y >= 0); None if there are none.

    `allowed` (examples x classes, bool) restricts the softmax to the classes an example's
    repository actually uses: a rust issue labelled "bug" was never a candidate for
    "question" (rust has no question label), so it should not teach the model "not question".
    """
    labelled = y >= 0
    if not labelled.any():
        return None
    logits, y = logits[labelled].float(), y[labelled]
    allowed = torch.ones_like(logits, dtype=torch.bool) if allowed is None else allowed[labelled]
    log_p = F.log_softmax(logits.masked_fill(~allowed, -1e4), dim=-1)
    loss = -log_p.gather(1, y[:, None]).squeeze(1)
    if label_smoothing:  # spread a little target mass over the other allowed classes (label noise)
        uniform = -(log_p.masked_fill(~allowed, 0.0)).sum(1) / allowed.sum(1)
        loss = (1 - label_smoothing) * loss + label_smoothing * uniform
    w = class_weight[y]
    return (w * loss).sum() / w.sum()


def class_weights(y: np.ndarray, n_classes: int, power: float) -> torch.Tensor:
    counts = np.bincount(y[y >= 0], minlength=n_classes).astype(float)
    w = (counts.sum() / np.maximum(counts, 1)) ** power
    return torch.tensor(w / w.mean(), dtype=torch.float)


# ----------------------------------------------------------------------------- inference
@torch.no_grad()
def predict_logits(model: IssueClassifier, seqs: List[List[int]], pad_id: int, device: str,
                   batch_size: int = 64) -> Dict[str, np.ndarray]:
    """{"type": logits}, in the order of `seqs`."""
    model.eval()
    order = np.argsort([len(s) for s in seqs])  # similar lengths together = little padding
    out = {t: np.zeros((len(seqs), model.head(t).out_features), dtype=np.float32) for t in model.tasks}
    for i in range(0, len(seqs), batch_size):
        idx = order[i:i + batch_size]
        batch = {k: v.to(device) for k, v in pad_batch([seqs[j] for j in idx], pad_id).items()}
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            logits = model(**batch)
        for t in out:
            out[t][idx] = logits[t].float().cpu().numpy()
    return out


# ----------------------------------------------------------------------------- training
def _atomic_save(obj, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)  # a disconnect mid-write never corrupts the previous file


def _device() -> str:
    """CUDA (Colab) > Apple MPS > CPU. ISSUEPILOT_DEVICE=cpu forces CPU (tests; MPS lacks some kernels)."""
    if os.environ.get("ISSUEPILOT_DEVICE"):
        return os.environ["ISSUEPILOT_DEVICE"]
    return "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


def fine_tune(model, cfg: TrainConfig, train_seqs, train_y: np.ndarray, allowed, val_seqs, val_y: np.ndarray,
              pad_id, device, run_dir: Path):
    """Standard supervised fine-tuning loop with early stopping on val_repo macro-F1."""
    torch.manual_seed(cfg.seed)
    params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    no_decay = lambda n: "bias" in n or "LayerNorm" in n or "layer_norm" in n
    optimizer = torch.optim.AdamW([{"params": [p for n, p in params if not no_decay(n)], "weight_decay": cfg.weight_decay},
                                   {"params": [p for n, p in params if no_decay(n)], "weight_decay": 0.0}], lr=cfg.lr)
    lengths = np.array([len(s) for s in train_seqs])
    steps_per_epoch = -(-len(train_seqs) // cfg.batch_size)
    total, warmup = steps_per_epoch * cfg.epochs, int(steps_per_epoch * cfg.epochs * cfg.warmup_ratio)
    # learning rate: linear warm-up, then linear decay to 0
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: s / max(1, warmup) if s < warmup else max(0.0, (total - s) / max(1, total - warmup)))
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")  # fp16 needs loss scaling
    weights = class_weights(train_y, len(TYPE_CLASSES), cfg.class_weight_power).to(device)
    state = {"epoch": 0, "step_in_epoch": 0, "best_score": -1.0, "bad_epochs": 0, "history": [], "skipped_steps": 0}

    ckpt_path, best_path = run_dir / "checkpoint.pt", run_dir / "best_model.pt"
    if ckpt_path.exists():  # resume after a Colab disconnect
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        state = ckpt["state"]
        state.setdefault("skipped_steps", 0)   # checkpoints written before this counter existed
        print(f"  resumed at epoch {state['epoch'] + 1}, step {state['step_in_epoch']}")

    def save_checkpoint():
        _atomic_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                      "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "state": state}, ckpt_path)

    while state["epoch"] < cfg.epochs and state["bad_epochs"] < cfg.patience:
        model.train()
        epoch_batches = batches(lengths, cfg.batch_size, seed=cfg.seed * 1000 + state["epoch"])
        running, n = 0.0, 0
        for b_idx in epoch_batches[state["step_in_epoch"]:]:
            batch = {k: v.to(device) for k, v in pad_batch([train_seqs[i] for i in b_idx], pad_id).items()}
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                logits = model(**batch)
            loss = masked_cross_entropy(logits["type"], torch.as_tensor(train_y[b_idx], device=device), weights,
                                        cfg.label_smoothing, None if allowed is None else allowed[b_idx].to(device))
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_([p for _, p in params], 1.0)
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            # fp16: the scaler skips the update when gradients overflow (and lowers the scale). The schedule
            # still advances one step. Expected and harmless; PyTorch warns ("lr_scheduler.step() before
            # optimizer.step()") only if the very first update is skipped. Counted so it can be checked.
            state["skipped_steps"] += int(scaler.is_enabled() and scaler.get_scale() < scale)
            scheduler.step()
            running, n = running + loss.item(), n + 1
            state["step_in_epoch"] += 1
            if state["step_in_epoch"] % cfg.checkpoint_every == 0:
                save_checkpoint()
        # ---- end of epoch: validate on the repository-disjoint validation split
        val_logits = predict_logits(model, val_seqs, pad_id, device)["type"]
        record = {"epoch": state["epoch"] + 1, "train_loss": running / max(1, n),
                  "skipped_optimizer_steps": state["skipped_steps"],
                  "val_type_loss": float(F.cross_entropy(torch.as_tensor(val_logits), torch.as_tensor(val_y))),
                  "val_type_macro_f1": macro_f1(val_y, val_logits.argmax(1))}
        record["val_score"] = record["val_type_macro_f1"]
        improved = record["val_score"] > state["best_score"]
        if improved:
            state["best_score"], state["bad_epochs"] = record["val_score"], 0
            _atomic_save(model.state_dict(), best_path)
        else:
            state["bad_epochs"] += 1
        state["history"].append(record)
        print("  " + " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in record.items())
              + ("  ★ best" if improved else ""), flush=True)
        state["epoch"], state["step_in_epoch"] = state["epoch"] + 1, 0
        save_checkpoint()
    model.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=True))
    return state["history"]


def run_experiment(cfg: TrainConfig, df: pd.DataFrame, runs_dir, data_version: str, cache_dir=None,
                   force: bool = False) -> dict:
    run_dir = Path(runs_dir) / cfg.name
    record = {"config": asdict(cfg), "data_version": data_version}
    if (run_dir / "config.json").exists():
        saved = json.loads((run_dir / "config.json").read_text())
        saved = {"config": asdict(config_from_json(saved["config"])), "data_version": saved["data_version"]}
        if json.loads(json.dumps(saved)) != json.loads(json.dumps(record)) and not force:
            raise ValueError(f"{run_dir} exists with a different config/data version; use a new name")
        if (run_dir / "status").exists() and (run_dir / "status").read_text() == "completed" and not force:
            print(f"✓ {cfg.name} already completed — loading its metrics")
            return json.loads((run_dir / "metrics.json").read_text())
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(record, indent=1))
    (run_dir / "status").write_text("running")

    device = _device()
    import transformers
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    encoder = IssueEncoder(tokenizer, cfg.max_length, cfg.title_max_tokens, cfg.head_fraction)
    hf = "" if cfg.head_fraction == 0.7 else f"_h{cfg.head_fraction}"   # unchanged cache names for V2 runs
    key = f"{cfg.model_name.replace('/', '_')}_{cfg.max_length}_{cfg.title_max_tokens}{hf}_{data_version}"
    cache_file = Path(cache_dir) / f"tokens_{key}.pt" if cache_dir else None
    rows = {s: select_rows(df, s, cfg) for s in ["train"] + EVAL_SPLITS}
    seqs = {s: tokenize(r, encoder, cache_file) for s, r in rows.items()}
    labels = {s: r["type_id"].to_numpy() for s, r in rows.items()}
    print(f"▶ {cfg.name} on {device}: " + ", ".join(f"{s}={len(r)}" for s, r in rows.items()), flush=True)
    for s in ("train", "val_repo"):  # model selection, temperature and thresholds all need validation labels
        if len(labels[s]) < 10:
            raise ValueError(f"split {s!r} has fewer than 10 labelled issues; check the split design")

    # The task heads are freshly initialised here: seed first, or their initial weights come from an
    # unseeded generator and a run cannot be reproduced (a resumed run loads its weights, so is unaffected).
    torch.manual_seed(cfg.seed)
    model = IssueClassifier(cfg.model_name, {"type": len(TYPE_CLASSES)}, cfg.dropout).to(device)
    set_trainable_layers(model, cfg.trainable_layers)
    params = count_parameters(model)
    print(f"  parameters: total={params['total'] / 1e6:.1f}M trainable={params['trainable'] / 1e6:.2f}M")
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    allowed = None
    if cfg.label_set_masking:
        used = [type_classes_used(r) for r in rows["train"]["repo"]]
        allowed = torch.tensor([[c in u for c in TYPE_CLASSES] for u in used])
    history = fine_tune(model, cfg, seqs["train"], labels["train"], allowed, seqs["val_repo"], labels["val_repo"],
                        encoder.pad_id, device, run_dir)
    train_seconds = time.time() - t0

    # ---- evaluate every split with the best weights
    t1 = time.time()
    logits = {s: predict_logits(model, seqs[s], encoder.pad_id, device)["type"] for s in EVAL_SPLITS}
    eval_ms = 1000 * (time.time() - t1) / max(1, sum(len(seqs[s]) for s in EVAL_SPLITS))
    metrics = {"name": cfg.name, "tasks": {}, "history": history, "resources": {
        **params, "train_minutes": train_seconds / 60, "eval_ms_per_issue": eval_ms, "device": device,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else None,
        "torch": torch.__version__, "transformers": transformers.__version__}}
    present = [s for s in EVAL_SPLITS if len(labels[s])]
    arrays = {}
    for s in present:   # file layout kept from the multi-task version, so older runs read the same way
        arrays[f"{s}__type__logits"], arrays[f"{s}__type__labels"] = logits[s], labels[s]
        arrays[f"{s}__type__uids"] = rows[s]["issue_uid"].to_numpy(dtype=str)
    metrics["tasks"]["type"] = evaluate_predictions({s: logits[s] for s in present}, {s: labels[s] for s in present},
                                                    {s: rows[s]["repo"].to_numpy() for s in present}, TYPE_CLASSES)
    print("  " + "  ".join(f"{s}: F1={r['macro_f1']:.3f}" for s, r in metrics["tasks"]["type"]["splits"].items()))
    np.savez_compressed(run_dir / "predictions.npz", **arrays)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float))
    (run_dir / "status").write_text("completed")
    (run_dir / "checkpoint.pt").unlink(missing_ok=True)
    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return metrics


def load_trained(run_dir) -> Tuple[IssueClassifier, TrainConfig, dict]:
    """Rebuild a completed run's model on CPU with its best weights."""
    run_dir = Path(run_dir)
    cfg = config_from_json(json.loads((run_dir / "config.json").read_text())["config"])
    model = IssueClassifier(cfg.model_name, {"type": len(TYPE_CLASSES)}, cfg.dropout)
    model.load_state_dict(torch.load(run_dir / "best_model.pt", map_location="cpu", weights_only=True))
    return model.eval(), cfg, json.loads((run_dir / "metrics.json").read_text())


def evaluate_final(run_dir, df: pd.DataFrame, i_am_done_tuning: bool = False) -> dict:
    """Score a finished model on the fresh repository-disjoint test set, using the temperature
    and thresholds already chosen on val_repo. Run this once, after all model selection."""
    if not i_am_done_tuning:
        raise RuntimeError("test_final is for the final report only; pass i_am_done_tuning=True when selection is done")
    from transformers import AutoTokenizer

    from .evaluate import classification_metrics, expected_calibration_error, selective_metrics

    run_dir = Path(run_dir)
    model, cfg, metrics = load_trained(run_dir)
    device = _device()
    model.to(device)
    encoder = IssueEncoder(AutoTokenizer.from_pretrained(cfg.model_name), cfg.max_length, cfg.title_max_tokens,
                           cfg.head_fraction)
    rows = select_rows(df, "test_final", replace(cfg, max_eval_examples=None))
    lg = predict_logits(model, encoder.encode(rows["title_clean"].tolist(), rows["body_clean"].tolist()),
                        encoder.pad_id, device)["type"]
    y, info = rows["type_id"].to_numpy(), metrics["tasks"]["type"]
    probs = softmax(lg, info["temperature"])
    r = classification_metrics(y, lg.argmax(1), TYPE_CLASSES)
    r["calibration"] = expected_calibration_error(probs, y)
    r["selective"] = {k: selective_metrics(probs, y, {TYPE_CLASSES.index(c): v for c, v in th.items()}, TYPE_CLASSES)
                      for k, th in info["thresholds"].items()}
    out = {"type": r}
    (run_dir / "final_test_metrics.json").write_text(json.dumps({"evaluated_at": time.ctime(), **out}, indent=1))
    return out
