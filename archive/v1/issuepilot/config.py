"""Configuration dataclasses.

A `TrainConfig` fully determines an experiment. Its hash (together with the dataset
version) is the experiment id, so re-running a notebook cell with an identical config finds
the completed run on Drive and skips training instead of silently repeating it.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, replace
from typing import Dict, List, Optional, Tuple

from .repos import DEFAULT_UNSEEN_REPOS
from .text import CleaningConfig


@dataclass(frozen=True)
class CollectionConfig:
    repos: Optional[Tuple[str, ...]] = None      # None = full registry
    start_year: int = 2019
    end_date: str = "2026-11-30"
    # Max issues per (repo, label, year). 80 keeps every cell to one search page (≤ ~1,170 requests
    # for the full registry, ≈ 40 min at 30 req/min) and lands near the 10k–50k target after caps.
    per_cell_cap: int = 80


@dataclass(frozen=True)
class DataConfig:
    cleaning: CleaningConfig = CleaningConfig()
    temporal_cutoff: str = "2025-07-01"           # issues created on/after this date -> temporal test set
    unseen_repos: Tuple[str, ...] = tuple(DEFAULT_UNSEEN_REPOS)
    val_frac: float = 0.10
    test_iid_frac: float = 0.10
    near_dup_threshold: float = 0.8               # word-3-gram Jaccard
    drop_bot_authors: bool = True
    min_text_chars: int = 15                      # cleaned title+body shorter than this is dropped
    max_per_repo: Optional[int] = 2500            # cap dominant repos (stratified by labels); None = no cap
    seed: int = 13

    def as_dict(self) -> dict:
        d = asdict(self)
        d["unseen_repos"] = list(self.unseen_repos)
        return d


STRATEGIES = ("untrained_head", "frozen", "partial", "full", "gradual_unfreeze", "lora")


@dataclass(frozen=True)
class TrainConfig:
    name: str
    model_name: str = "distilbert-base-uncased"
    tasks: Tuple[str, ...] = ("type",)            # ("type",) | ("priority",) | ("type", "priority")
    strategy: str = "full"                        # one of STRATEGIES
    # ---- freezing / PEFT
    num_frozen_layers: int = 0                    # strategy=partial: bottom-N transformer layers frozen
    freeze_embeddings: bool = True                # strategy=partial: also freeze the embedding layer
    unfreeze_layers_per_epoch: int = 2            # strategy=gradual_unfreeze
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    lora_targets: str = "attention"               # "attention" (q,v) | "all_linear"
    cache_frozen_features: bool = True            # strategy=frozen: encode once, train heads on cached features
    # ---- heads / loss
    pooling: str = "mean"                         # "mean" | "cls"
    head_dropout: float = 0.1
    priority_head: str = "multiclass"             # "multiclass" | "coral" (ordinal)
    priority_scheme: str = "4level"               # "4level" | "3level" (critical merged into high)
    task_weights: Tuple[Tuple[str, float], ...] = (("type", 1.0), ("priority", 1.0))
    class_weighted_loss: bool = True
    class_weight_power: float = 0.5               # 1.0 = inverse frequency, 0.5 = sqrt (less extreme), 0 = off
    # ---- optimisation
    learning_rate: float = 3e-5
    head_learning_rate: Optional[float] = None    # default: learning_rate (x30 for frozen/lora)
    batch_size: int = 16
    grad_accum_steps: int = 2
    max_length: int = 256
    title_max_tokens: int = 48
    truncation: str = "head_tail"                 # "head" | "head_tail"
    epochs: int = 3
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    max_grad_norm: float = 1.0
    precision: str = "auto"                       # "auto" | "fp32" | "fp16" | "bf16"
    early_stopping_patience: int = 2              # epochs without improvement on monitor
    monitor: str = "auto"                         # "auto" -> val macro-F1 of the first task (mean over tasks for MTL)
    group_by_length: bool = True
    # ---- inputs
    metadata_fields: Tuple[str, ...] = ()         # e.g. ("author_association",) — creation-time metadata only
    # ---- bookkeeping
    seed: int = 42
    max_train_samples: Optional[int] = None       # smoke tests
    max_eval_samples: Optional[int] = None
    # Mid-epoch checkpoint interval in optimizer steps (0 = end of epoch only). A full-fine-tuning
    # checkpoint includes AdamW state (~3x model size: ~0.8 GB DistilBERT, ~2.2 GB DeBERTa-v3-base),
    # so very frequent saves to Drive cost real time.
    save_every_steps: int = 1000
    keep_checkpoint_after_completion: bool = False

    def as_dict(self) -> dict:
        d = asdict(self)
        d["tasks"] = list(self.tasks)
        d["task_weights"] = dict(self.task_weights)
        d["metadata_fields"] = list(self.metadata_fields)
        return d

    @property
    def task_weight_map(self) -> Dict[str, float]:
        return dict(self.task_weights)

    def config_hash(self, extra: str = "") -> str:
        d = self.as_dict()
        d.pop("name")
        for k in ("save_every_steps", "keep_checkpoint_after_completion"):  # do not change results
            d.pop(k)
        return hashlib.sha1((json.dumps(d, sort_keys=True) + extra).encode()).hexdigest()[:10]

    def with_(self, **kw) -> "TrainConfig":
        return replace(self, **kw)

    def validate(self) -> None:
        assert self.strategy in STRATEGIES, f"strategy must be one of {STRATEGIES}"
        assert set(self.tasks) <= {"type", "priority"} and self.tasks, self.tasks
        assert self.priority_head in ("multiclass", "coral")
        assert self.pooling in ("mean", "cls")
        assert self.truncation in ("head", "head_tail")
        assert self.title_max_tokens < self.max_length - 8
