"""Training framework.

`run_experiment(cfg, df, data_version, paths)` is the single entry point. It

1. skips the run if an identical config already completed (unless ``force=True``),
2. tokenises (cached on disk) and builds per-split example lists,
3. builds the model and applies the training strategy,
4. trains with mixed precision, gradient accumulation, warmup + linear decay, gradient
   clipping, early stopping, and resumable checkpoints,
5. evaluates the best epoch on every evaluation split, fits temperature scaling on
   validation, derives abstention thresholds from validation, and writes everything to
   the run directory.

Strategies (all start from the same pretrained checkpoint)
----------------------------------------------------------
untrained_head    pretrained encoder + randomly initialised head, no training. A sanity
                  floor: it should be near chance, proving the head must be learned.
frozen            encoder frozen, only the head is trained ("linear probe"). With
                  `cache_frozen_features` the encoder runs once and the head trains on
                  cached sentence embeddings — exact (no dropout in frozen eval-mode encoder)
                  and ~epochs x faster.
partial           bottom `num_frozen_layers` layers (+ embeddings) frozen, rest fine-tuned.
full              everything fine-tuned.
gradual_unfreeze  epoch 0 trains the head only; each later epoch unfreezes
                  `unfreeze_layers_per_epoch` more layers from the top (ULMFiT).
lora              encoder weights frozen, low-rank adapters on attention projections
                  trained together with the head.
"""
from __future__ import annotations

import json
import math
import os
import platform
import random
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch

from . import taxonomy
from .calibration import apply_temperature, fit_temperature
from .config import TrainConfig
from .dataset import EVAL_SPLITS, priority_view
from .encoding import IssueEncoder, LengthGroupedBatches, collate_features, metadata_prefix
from .env import Paths, detect_hardware, release_memory, set_seed
from .metrics import evaluate_task, expected_calibration_error, macro_f1, selective_prediction, threshold_for_accuracy
from .modeling import (IssueModel, apply_lora, compute_class_weights, count_parameters, encoder_layers, freeze_bottom,
                       multitask_loss, set_encoder_trainable, task_predict, task_probs, unfreeze_top)
from .tracking import Registry, read_json, write_json


# =========================================================================== tasks / data
def task_specs(cfg: TrainConfig) -> Dict[str, dict]:
    specs = {}
    for t in cfg.tasks:
        if t == "type":
            specs[t] = {"classes": list(taxonomy.TYPE_CLASSES), "head": "multiclass"}
        else:
            specs[t] = {"classes": taxonomy.priority_classes(cfg.priority_scheme), "head": cfg.priority_head}
    return specs


def tokenize_dataframe(df: pd.DataFrame, encoder: IssueEncoder, cfg: TrainConfig, cache_dir: Optional[Path],
                       data_version: str) -> Dict[str, list]:
    """Tokenise every row once per (tokenizer, length settings, metadata, dataset) and cache it."""
    key = "__".join([cfg.model_name.replace("/", "_"), str(cfg.max_length), str(cfg.title_max_tokens), cfg.truncation,
                     "-".join(cfg.metadata_fields) or "nometa", data_version])
    path = Path(cache_dir) / f"tok__{key}.pt" if cache_dir else None
    if path and path.exists():
        cached = torch.load(path, weights_only=True)
        if cached.get("issue_uid") == df["issue_uid"].tolist():
            return cached
    titles = df["title_clean"].tolist()
    if cfg.metadata_fields:
        titles = [metadata_prefix(r, cfg.metadata_fields) + t for r, t in zip(df.to_dict("records"), titles)]
    out = {"issue_uid": df["issue_uid"].tolist(), "input_ids": [], "token_type_ids": []}
    bs = 2048
    for s in range(0, len(df), bs):
        enc = encoder.encode_batch(titles[s:s + bs], df["body_clean"].iloc[s:s + bs].tolist())
        out["input_ids"] += enc["input_ids"]
        out["token_type_ids"] += enc.get("token_type_ids", [])
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(out, path)
    return out


def build_split_items(df: pd.DataFrame, tok: Dict[str, list], cfg: TrainConfig, splits: Sequence[str]) -> Dict[str, List[dict]]:
    labels = {"type": df["type_id"].to_numpy(), "priority": priority_view(df, cfg.priority_scheme).to_numpy()}
    has_tt = len(tok["token_type_ids"]) == len(df)
    split_col = df["split"].to_numpy()
    rng = np.random.default_rng(cfg.seed)
    out = {}
    for split in splits:
        idx = np.where(split_col == split)[0]
        # keep rows that carry a label for at least one active task
        keep = np.zeros(len(idx), dtype=bool)
        for t in cfg.tasks:
            keep |= labels[t][idx] >= 0
        idx = idx[keep]
        cap = cfg.max_train_samples if split == "train" else cfg.max_eval_samples
        if cap and len(idx) > cap:
            idx = np.sort(rng.choice(idx, cap, replace=False))
        items = []
        for i in idx:
            it = {"input_ids": tok["input_ids"][i], "index": int(i),
                  "type_label": int(labels["type"][i]) if "type" in cfg.tasks else -1,
                  "priority_label": int(labels["priority"][i]) if "priority" in cfg.tasks else -1}
            if has_tt:
                it["token_type_ids"] = tok["token_type_ids"][i]
            items.append(it)
        out[split] = items
    return out


# =========================================================================== helpers
def resolve_precision(cfg: TrainConfig, device: str) -> Optional[torch.dtype]:
    if device != "cuda" or cfg.precision == "fp32":
        return None
    hw = detect_hardware()
    if cfg.precision == "bf16" or (cfg.precision == "auto" and hw.supports_bf16):
        return torch.bfloat16
    return torch.float16  # T4: fp16 tensor cores, no bf16


def _to(batch: dict, device: str) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def _trainable_names(model: torch.nn.Module) -> set:
    return {n for n, p in model.named_parameters() if p.requires_grad}


def _subset_state(model: torch.nn.Module, names: set) -> dict:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in names}


def _atomic_torch_save(obj, dest: Path, scratch: Optional[Path] = None) -> None:
    """Write to fast local disk first, then move/copy into place (Drive writes are slow and
    a crash mid-write must not corrupt the previous checkpoint)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_local = (scratch or dest.parent) / f".{dest.name}.{os.getpid()}.tmp"
    tmp_local.parent.mkdir(parents=True, exist_ok=True)
    torch.save(obj, tmp_local)
    tmp_dest = dest.with_name(dest.name + ".tmp")
    shutil.move(str(tmp_local), str(tmp_dest))
    os.replace(tmp_dest, dest)


def _lr_lambda(warmup: int, total: int):
    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(1, warmup)
        return max(0.0, (total - step) / max(1, total - warmup))
    return f


@torch.no_grad()
def predict_logits(model: IssueModel, items: List[dict], device: str, amp_dtype, pad_id: int,
                   batch_size: int = 64) -> (Dict[str, np.ndarray], float):
    """Logits for each task, in the order of `items`. Sorted by length for speed."""
    model.eval()
    order = np.argsort([len(it["input_ids"]) for it in items])
    outs: Dict[str, List[np.ndarray]] = {t: [] for t in model.task_names}
    t0 = time.perf_counter()
    for s in range(0, len(items), batch_size):
        chunk = [items[i] for i in order[s:s + batch_size]]
        batch = _to(collate_features(chunk, pad_id), device)
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            res = model(**batch)
        for t, v in res.items():
            outs[t].append(v.float().cpu().numpy())
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    return {t: (np.concatenate(v)[inv] if v else np.zeros((0, 1))) for t, v in outs.items()}, elapsed


def _val_score(model, items, device, amp_dtype, pad_id, specs, class_weights, cfg) -> dict:
    logits, _ = predict_logits(model, items, device, amp_dtype, pad_id)
    res = {}
    f1s = []
    total_loss = 0.0
    for t, sp in specs.items():
        y = np.array([it[f"{t}_label"] for it in items])
        m = y >= 0
        if not m.any():
            continue
        lg = torch.as_tensor(logits[t][m])
        yt = torch.as_tensor(y[m])
        loss, _ = multitask_loss({t: lg}, {t: yt}, {t: sp["head"]}, {t: len(sp["classes"])}, {t: 1.0},
                                 {t: None})  # unweighted val loss = plain NLL-type loss
        pred = task_predict(lg, sp["head"]).numpy()
        f1 = macro_f1(y[m], pred)
        res[f"{t}_macro_f1"] = float(f1)
        res[f"{t}_loss"] = float(loss)
        total_loss += cfg.task_weight_map.get(t, 1.0) * float(loss)
        f1s.append(f1)
    res["loss"] = total_loss
    res["score"] = float(np.mean(f1s)) if f1s else float("nan")
    return res


# =========================================================================== main entry point
def run_experiment(cfg: TrainConfig, df: pd.DataFrame, data_version: str, paths: Paths, force: bool = False,
                   eval_splits: Sequence[str] = tuple(EVAL_SPLITS), verbose: bool = True) -> dict:
    cfg.validate()
    reg = Registry(paths.runs)
    run_id = reg.run_id(cfg, data_version)
    run_dir = reg.run_dir(run_id)
    status = reg.status(run_id)
    if status == "completed" and not force:
        if verbose:
            print(f"✓ {run_id} already completed — loading stored metrics (force=True to retrain).")
        return reg.metrics(run_id)
    if force and status != "missing":
        reg.delete(run_id)

    hw = detect_hardware()
    device = hw.device if hw.device == "cuda" else "cpu"  # MPS lacks some ops we use; CPU is the safe fallback
    amp_dtype = resolve_precision(cfg, device)
    import transformers
    pre_path = Path(paths.processed) / f"preprocessing_{data_version}.json"
    preprocessing = read_json(pre_path) if pre_path.exists() else None
    if preprocessing is None and verbose:
        print(f"⚠ no {pre_path.name}: the run will not record its text cleaning; pass cleaning= to export_bundle")
    write_json(run_dir / "config.json", {
        "run_id": run_id, "train_config": cfg.as_dict(), "data_version": data_version, "hardware": hw.as_dict(),
        "preprocessing": preprocessing,
        "precision": str(amp_dtype) if amp_dtype else "fp32",
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "python": platform.python_version()},
    })
    reg.set_status(run_id, "running")
    if verbose:
        print(f"▶ {run_id} | {cfg.model_name} | strategy={cfg.strategy} | tasks={cfg.tasks} | device={device} "
              f"precision={amp_dtype or 'fp32'}")

    model = None
    try:
        set_seed(cfg.seed)
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
        encoder = IssueEncoder(tokenizer, cfg.max_length, cfg.title_max_tokens, cfg.truncation)
        tok = tokenize_dataframe(df, encoder, cfg, paths.processed / "tokenized", data_version)
        items = build_split_items(df, tok, cfg, ["train", *eval_splits])
        specs = task_specs(cfg)
        if verbose:
            print("  examples: " + ", ".join(f"{s}={len(v)}" for s, v in items.items()))
        if len(items["train"]) == 0:
            raise ValueError("No training examples for the selected tasks.")

        set_seed(cfg.seed)  # identical head initialisation regardless of tokenisation cache hits
        model = IssueModel(cfg.model_name, {t: len(s["classes"]) for t, s in specs.items()},
                           {t: s["head"] for t, s in specs.items()}, cfg.pooling, cfg.head_dropout)
        base_commit = getattr(model.encoder.config, "_commit_hash", None)
        _apply_strategy(model, cfg)
        model.to(device)
        params = count_parameters(model)
        if verbose:
            print(f"  params: total={params['total_params'] / 1e6:.1f}M trainable={params['trainable_params'] / 1e6:.2f}M")

        class_weights = {}
        for t, sp in specs.items():
            ys = [it[f"{t}_label"] for it in items["train"]]
            class_weights[t] = (compute_class_weights(ys, len(sp["classes"]), cfg.class_weight_power).to(device)
                                if cfg.class_weighted_loss and cfg.class_weight_power > 0 else None)

        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t_start = time.perf_counter()
        history: dict = {"epochs": [], "steps": []}
        if cfg.strategy == "untrained_head":
            # keep the exact random head that is evaluated, so an export reproduces it
            best_state = {f"heads.{k}": v.detach().cpu().clone() for k, v in model.heads.state_dict().items()}
        elif cfg.strategy == "frozen" and cfg.cache_frozen_features:
            best_state, history = _train_frozen_cached(model, cfg, items, specs, class_weights, device, amp_dtype,
                                                       encoder.pad_id, paths, data_version, run_dir, verbose)
        else:
            best_state, history = _train_loop(model, cfg, items, specs, class_weights, device, amp_dtype,
                                              encoder.pad_id, paths, run_dir, verbose)
        # wall-clock training time, including time spent before an interruption/resume
        train_seconds = time.perf_counter() - t_start + history.get("previous_seconds", 0)
        if best_state is not None:
            missing = model.load_state_dict(best_state, strict=False)
            assert not missing.unexpected_keys, missing.unexpected_keys

        # ------------------------------------------------------------------ evaluation
        results, preds_npz, temps, thresholds = {}, {}, {}, {}
        eval_seconds = eval_examples = 0
        logits_by_split = {}
        for split in eval_splits:
            if not items.get(split):
                continue
            if cfg.strategy == "frozen" and cfg.cache_frozen_features and history.get("feature_cache"):
                feats = history["feature_cache"][split]
                with torch.no_grad():
                    model.eval()
                    lg = model.heads_forward(feats.to(device))
                logits = {t: v.float().cpu().numpy() for t, v in lg.items()}
                elapsed = 0.0
            else:
                logits, elapsed = predict_logits(model, items[split], device, amp_dtype, encoder.pad_id)
            eval_seconds += elapsed
            eval_examples += len(items[split])
            logits_by_split[split] = logits
        for t, sp in specs.items():
            if "val" in logits_by_split:
                yv = np.array([it[f"{t}_label"] for it in items["val"]])
                mv = yv >= 0
                temps[t] = fit_temperature(logits_by_split["val"][t][mv], yv[mv], sp["head"])
                pv = apply_temperature(logits_by_split["val"][t][mv], temps[t], sp["head"])
                pred_v = task_predict(torch.as_tensor(logits_by_split["val"][t][mv]), sp["head"]).numpy()
                thresholds[t] = {f"acc{int(a * 100)}": threshold_for_accuracy(pv, yv[mv], a, pred=pred_v)
                                 for a in (0.8, 0.9, 0.95)}
            else:
                temps[t] = 1.0
            results[t] = {}
            for split, logits in logits_by_split.items():
                y = np.array([it[f"{t}_label"] for it in items[split]])
                idx = np.array([it["index"] for it in items[split]])
                m = y >= 0
                if not m.any():
                    continue
                lg = logits[t][m]
                raw_p = task_probs(torch.as_tensor(lg), sp["head"]).numpy()
                pred = task_predict(torch.as_tensor(lg), sp["head"]).numpy()
                groups = df["repo"].to_numpy()[idx[m]]
                r = evaluate_task(raw_p, y[m], sp["classes"], pred=pred, ordinal=(t == "priority"), groups=groups)
                cal_p = apply_temperature(lg, temps[t], sp["head"])
                r["calibrated"] = expected_calibration_error(cal_p, y[m], pred=pred)
                r["calibrated_selective"] = selective_prediction(cal_p, y[m], pred)
                r["temperature"] = temps[t]
                results[t][split] = r
                preds_npz[f"{split}__{t}__logits"] = lg
                preds_npz[f"{split}__{t}__labels"] = y[m]
                preds_npz[f"{split}__{t}__index"] = idx[m]
        np.savez_compressed(run_dir / "predictions.npz", **preds_npz,
                            uids=np.array(df["issue_uid"].tolist(), dtype=str))

        resources = {
            **params, "train_seconds": train_seconds,
            "trainable_params": history.get("max_trainable_params", params["trainable_params"]),
            "peak_gpu_memory_gb": (torch.cuda.max_memory_allocated() / 1024 ** 3) if device == "cuda" else None,
            "eval_ms_per_example": (1000 * eval_seconds / eval_examples) if eval_examples and eval_seconds else None,
            "eval_batch_size": 64, "device": device, "gpu": hw.gpu_name, "base_model_commit": base_commit,
        }
        metrics = {"run_id": run_id, "tasks": results, "temperatures": temps, "abstain_thresholds": thresholds,
                   "resources": resources, "history": {k: v for k, v in history.items() if k != "feature_cache"},
                   "classes": {t: s["classes"] for t, s in specs.items()},
                   "head_types": {t: s["head"] for t, s in specs.items()}}
        write_json(run_dir / "metrics.json", metrics)
        write_json(run_dir / "history.json", metrics["history"])
        if best_state is not None and not (run_dir / "best_model.pt").exists():
            _atomic_torch_save({"state": best_state}, run_dir / "best_model.pt", paths.local_scratch)
        if not cfg.keep_checkpoint_after_completion:
            shutil.rmtree(run_dir / "checkpoint", ignore_errors=True)
        reg.set_status(run_id, "completed")
        if verbose:
            _print_summary(metrics)
        return metrics
    except KeyboardInterrupt:
        reg.set_status(run_id, "interrupted")
        print(f"⏸ {run_id} interrupted — re-run the same config to resume from the last checkpoint.")
        raise
    except Exception as e:
        reg.set_status(run_id, "failed", error=f"{type(e).__name__}: {e}")
        raise
    finally:
        release_memory(model)


def _apply_strategy(model: IssueModel, cfg: TrainConfig) -> None:
    s = cfg.strategy
    if s in ("untrained_head", "frozen", "gradual_unfreeze"):
        set_encoder_trainable(model, False)
    elif s == "partial":
        n = len(encoder_layers(model))
        if not 0 < cfg.num_frozen_layers < n:
            raise ValueError(f"num_frozen_layers must be in 1..{n - 1} for this model")
        freeze_bottom(model, cfg.num_frozen_layers, cfg.freeze_embeddings)
    elif s == "full":
        set_encoder_trainable(model, True)
    elif s == "lora":
        apply_lora(model, cfg.lora_r, cfg.lora_alpha, cfg.lora_dropout, cfg.lora_targets)


def _print_summary(metrics: dict) -> None:
    for t, by_split in metrics["tasks"].items():
        line = [f"  [{t}]"]
        for split, r in by_split.items():
            line.append(f"{split}: F1={r['macro_f1']:.3f} acc={r['accuracy']:.3f} (n={r['n']})")
        print("  ".join(line))
    r = metrics["resources"]
    print(f"  train={r['train_seconds'] / 60:.1f} min, peak GPU={r['peak_gpu_memory_gb'] or 0:.2f} GB, "
          f"T={ {k: round(v, 2) for k, v in metrics['temperatures'].items()} }")


# =========================================================================== full training loop
def _train_loop(model, cfg: TrainConfig, items, specs, class_weights, device, amp_dtype, pad_id, paths, run_dir, verbose):
    train = items["train"]
    sampler = LengthGroupedBatches([len(it["input_ids"]) for it in train], cfg.batch_size, cfg.seed, cfg.group_by_length)
    micro_per_epoch = len(sampler)
    steps_per_epoch = math.ceil(micro_per_epoch / cfg.grad_accum_steps)
    total_steps = steps_per_epoch * cfg.epochs
    warmup = int(cfg.warmup_ratio * total_steps)

    head_ids = {id(p) for p in model.heads.parameters()}
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight", "LayerNorm.bias")
    groups = {"enc_decay": [], "enc_nodecay": [], "head": []}
    for n, p in model.named_parameters():
        if id(p) in head_ids:
            groups["head"].append(p)
        elif any(nd in n for nd in no_decay):
            groups["enc_nodecay"].append(p)
        else:
            groups["enc_decay"].append(p)
    # Only parameters that can ever train go to the optimizer (LoRA: adapters only).
    if cfg.strategy == "lora":
        groups = {k: [p for p in v if p.requires_grad] for k, v in groups.items()}
    head_lr = cfg.head_learning_rate or cfg.learning_rate
    opt = torch.optim.AdamW([
        {"params": groups["enc_decay"], "lr": cfg.learning_rate, "weight_decay": cfg.weight_decay},
        {"params": groups["enc_nodecay"], "lr": cfg.learning_rate, "weight_decay": 0.0},
        {"params": groups["head"], "lr": head_lr, "weight_decay": cfg.weight_decay},
    ])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda(warmup, total_steps))
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    state = {"epoch": 0, "micro_in_epoch": 0, "global_step": 0, "best_score": -math.inf, "best_epoch": -1,
             "bad_epochs": 0, "history": {"epochs": [], "steps": []}, "ever_trainable": sorted(_trainable_names(model)),
             "elapsed_seconds": 0.0}
    ckpt_path = run_dir / "checkpoint" / "last.pt"
    best_path = run_dir / "best_model.pt"
    if ckpt_path.exists():
        # weights_only=False is required to restore NumPy/Python RNG state. This file is written
        # by this code into the user's own run directory; never point it at untrusted files.
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if ck["epoch"] > 0 or ck["micro_in_epoch"] > 0:
            # Re-apply the unfreezing of the epoch being resumed before loading optimizer state.
            if cfg.strategy == "gradual_unfreeze":
                unfreeze_top(model, ck["epoch"] * cfg.unfreeze_layers_per_epoch)
            model.load_state_dict(ck["model"], strict=False)
            opt.load_state_dict(ck["optimizer"])
            sched.load_state_dict(ck["scheduler"])
            scaler.load_state_dict(ck["scaler"])
            for k in state:
                state[k] = ck.get(k, state[k])
            torch.set_rng_state(ck["rng"]["torch"])
            np.random.set_state(ck["rng"]["numpy"])
            random.setstate(ck["rng"]["python"])
            if device == "cuda" and ck["rng"].get("cuda") is not None:
                torch.cuda.set_rng_state_all(ck["rng"]["cuda"])
            if verbose:
                print(f"  ↻ resuming at epoch {state['epoch']} micro-batch {state['micro_in_epoch']} "
                      f"(step {state['global_step']}/{total_steps})")

    def save_checkpoint():
        ever = set(state["ever_trainable"]) | _trainable_names(model)
        state["ever_trainable"] = sorted(ever)
        ck = {**state, "model": _subset_state(model, ever), "optimizer": opt.state_dict(),
              "scheduler": sched.state_dict(), "scaler": scaler.state_dict(),
              "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate(),
                      "cuda": torch.cuda.get_rng_state_all() if device == "cuda" else None}}
        _atomic_torch_save(ck, ckpt_path, paths.local_scratch)

    best_state = torch.load(best_path, map_location="cpu", weights_only=True)["state"] if best_path.exists() else None
    t0 = time.perf_counter()
    prev_elapsed = state["elapsed_seconds"]

    try:
        from tqdm.auto import tqdm
    except ImportError:  # pragma: no cover
        tqdm = None

    # A run that already early-stopped (and was interrupted during final evaluation) must not
    # train further on resume.
    start_epoch = cfg.epochs if state["bad_epochs"] >= cfg.early_stopping_patience else state["epoch"]
    for epoch in range(start_epoch, cfg.epochs):
        state["epoch"] = epoch
        if cfg.strategy == "gradual_unfreeze":
            n_top = unfreeze_top(model, epoch * cfg.unfreeze_layers_per_epoch,
                                 include_embeddings=epoch * cfg.unfreeze_layers_per_epoch >= len(encoder_layers(model)))
            state["ever_trainable"] = sorted(set(state["ever_trainable"]) | _trainable_names(model))
            if verbose:
                print(f"  epoch {epoch}: {n_top} top layers trainable, "
                      f"{sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.2f}M params")
        model.train()
        batches = sampler.epoch_batches(epoch)
        skip = state["micro_in_epoch"]
        running, n_run, task_running = 0.0, 0, {}
        it = range(skip, len(batches))
        bar = tqdm(it, desc=f"epoch {epoch + 1}/{cfg.epochs}", leave=False, disable=not verbose) if tqdm else it
        opt.zero_grad(set_to_none=True)
        for b in bar:
            batch = _to(collate_features([train[i] for i in batches[b]], pad_id), device)
            labels = {t: batch[f"{t}_label"] for t in specs}
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                out = model(**batch)
            loss, parts = multitask_loss(out, labels, {t: s["head"] for t, s in specs.items()},
                                         {t: len(s["classes"]) for t, s in specs.items()}, cfg.task_weight_map, class_weights)
            scaler.scale(loss / cfg.grad_accum_steps).backward()
            running += float(loss.detach())
            n_run += 1
            for k, v in parts.items():
                task_running[k] = task_running.get(k, 0.0) + v
            is_boundary = (b + 1) % cfg.grad_accum_steps == 0 or b + 1 == len(batches)
            if is_boundary:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], cfg.max_grad_norm)
                scaler.step(opt)  # skipped automatically if fp16 gradients overflowed
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)
                state["global_step"] += 1
                state["micro_in_epoch"] = b + 1
                if state["global_step"] % 50 == 0:
                    state["history"]["steps"].append({"step": state["global_step"], "train_loss": running / max(1, n_run),
                                                      "lr": sched.get_last_lr()[0]})
                if hasattr(bar, "set_postfix"):
                    bar.set_postfix(loss=f"{running / max(1, n_run):.4f}")
                if cfg.save_every_steps and state["global_step"] % cfg.save_every_steps == 0:
                    state["elapsed_seconds"] = prev_elapsed + time.perf_counter() - t0
                    save_checkpoint()
        # ---------------------------------------------------------- end of epoch: validate
        val = _val_score(model, items["val"], device, amp_dtype, pad_id, specs, class_weights, cfg) if items.get("val") else {}
        rec = {"epoch": epoch + 1, "train_loss": running / max(1, n_run),
               **{f"train_{k}_loss": v / max(1, n_run) for k, v in task_running.items()},
               **{f"val_{k}": v for k, v in val.items()}}
        state["history"]["epochs"].append(rec)
        score = val.get("score", -rec["train_loss"])
        if cfg.monitor == "val_loss":
            score = -val.get("loss", rec["train_loss"])
        improved = score > state["best_score"] + 1e-4
        if improved:
            state["best_score"], state["best_epoch"], state["bad_epochs"] = score, epoch + 1, 0
            best_state = _subset_state(model, set(state["ever_trainable"]) | _trainable_names(model))
            _atomic_torch_save({"state": best_state, "epoch": epoch + 1, "score": score}, best_path, paths.local_scratch)
        else:
            state["bad_epochs"] += 1
        if verbose:
            print(f"  epoch {epoch + 1}: train_loss={rec['train_loss']:.4f} "
                  + " ".join(f"{k}={v:.4f}" for k, v in rec.items() if k.startswith("val_"))
                  + ("  ★" if improved else ""))
        state["epoch"] = epoch + 1
        state["micro_in_epoch"] = 0
        state["elapsed_seconds"] = prev_elapsed + time.perf_counter() - t0
        save_checkpoint()
        if state["bad_epochs"] >= cfg.early_stopping_patience:
            if verbose:
                print(f"  early stopping (no improvement for {cfg.early_stopping_patience} epochs)")
            break
    hist = state["history"]
    hist["best_epoch"] = state["best_epoch"]
    # For gradual unfreezing the number of trainable parameters grows; report the maximum.
    names = set(state["ever_trainable"]) | _trainable_names(model)
    hist["max_trainable_params"] = int(sum(p.numel() for n, p in model.named_parameters() if n in names))
    hist["previous_seconds"] = prev_elapsed
    return best_state, hist


# =========================================================================== frozen encoder + cached features
@torch.no_grad()
def _encode_all(model, items_list, device, amp_dtype, pad_id, batch_size=128):
    model.eval()
    order = np.argsort([len(it["input_ids"]) for it in items_list])
    feats = []
    for s in range(0, len(items_list), batch_size):
        chunk = [items_list[i] for i in order[s:s + batch_size]]
        b = _to(collate_features(chunk, pad_id), device)
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            feats.append(model.encode(b["input_ids"], b["attention_mask"], b.get("token_type_ids")).float().cpu())
    f = torch.cat(feats) if feats else torch.zeros((0, 1))
    out = torch.empty_like(f)
    out[torch.as_tensor(order)] = f
    return out


def _train_frozen_cached(model, cfg, items, specs, class_weights, device, amp_dtype, pad_id, paths, data_version,
                         run_dir, verbose):
    key = "__".join([cfg.model_name.replace("/", "_"), cfg.pooling, str(cfg.max_length), str(cfg.title_max_tokens),
                     cfg.truncation, "-".join(cfg.metadata_fields) or "nometa", data_version])
    cache_path = paths.processed / "features" / f"feat__{key}.pt"
    all_idx = sorted({it["index"] for v in items.values() for it in v})
    cache = torch.load(cache_path, weights_only=True) if cache_path.exists() else {"index": [], "feats": torch.zeros(0)}
    have = dict(zip(cache["index"], range(len(cache["index"]))))
    need = [i for i in all_idx if i not in have]
    if need:
        if verbose:
            print(f"  encoding {len(need)} issues once with the frozen encoder (cached for reuse)…")
        by_index = {it["index"]: it for v in items.values() for it in v}
        new = _encode_all(model, [by_index[i] for i in need], device, amp_dtype, pad_id)
        feats = torch.cat([cache["feats"], new]) if len(cache["index"]) else new
        cache = {"index": cache["index"] + need, "feats": feats}
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(cache, cache_path)
        have = dict(zip(cache["index"], range(len(cache["index"]))))

    def feats_for(split):
        return cache["feats"][[have[it["index"]] for it in items[split]]]

    feature_cache = {s: feats_for(s) for s in items}
    X = feature_cache["train"].to(device)
    Y = {t: torch.tensor([it[f"{t}_label"] for it in items["train"]], device=device) for t in specs}
    head_lr = cfg.head_learning_rate or 1e-3
    opt = torch.optim.AdamW(model.heads.parameters(), lr=head_lr, weight_decay=cfg.weight_decay)
    g = torch.Generator().manual_seed(cfg.seed)
    bs = max(64, cfg.batch_size * cfg.grad_accum_steps)
    history = {"epochs": [], "steps": []}
    best, best_score, bad = None, -math.inf, 0
    for epoch in range(cfg.epochs):
        model.heads.train()
        perm = torch.randperm(len(X), generator=g).to(device)
        tot, n = 0.0, 0
        for s in range(0, len(X), bs):
            idx = perm[s:s + bs]
            out = model.heads_forward(X[idx])
            loss, _ = multitask_loss(out, {t: Y[t][idx] for t in specs}, {t: sp["head"] for t, sp in specs.items()},
                                     {t: len(sp["classes"]) for t, sp in specs.items()}, cfg.task_weight_map, class_weights)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss)
            n += 1
        # validation on cached features
        model.heads.eval()
        with torch.no_grad():
            lv = model.heads_forward(feature_cache["val"].to(device)) if items.get("val") else {}
        f1s, rec = [], {"epoch": epoch + 1, "train_loss": tot / max(1, n)}
        for t, sp in specs.items():
            if not lv:
                break
            y = np.array([it[f"{t}_label"] for it in items["val"]])
            m = y >= 0
            if m.any():
                pred = task_predict(lv[t][torch.as_tensor(m, device=device)].cpu(), sp["head"]).numpy()
                f1 = macro_f1(y[m], pred)
                rec[f"val_{t}_macro_f1"] = float(f1)
                f1s.append(f1)
        score = float(np.mean(f1s)) if f1s else -rec["train_loss"]
        history["epochs"].append(rec)
        if score > best_score + 1e-4:
            best_score, bad = score, 0
            best = {f"heads.{k}": v.detach().cpu().clone() for k, v in model.heads.state_dict().items()}
            history["best_epoch"] = epoch + 1
        else:
            bad += 1
        if verbose and (epoch % 5 == 0 or epoch == cfg.epochs - 1):
            print(f"  epoch {epoch + 1}: train_loss={rec['train_loss']:.4f} "
                  + " ".join(f"{k}={v:.4f}" for k, v in rec.items() if k.startswith("val_")))
        if bad >= max(cfg.early_stopping_patience, 5):
            break
    history["feature_cache"] = feature_cache
    return best, history
