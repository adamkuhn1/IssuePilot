"""Named experiment catalogue (mirrors EXPERIMENT_PLAN.md).

Nothing here runs by itself. The notebook picks experiments by name:

    run("s1_distilbert_full_type")

Hyper-parameters are chosen per backbone from commonly used fine-tuning ranges and sized
for a 16 GB T4 at max_length=256 with fp16. Every run in a comparison shares the same
pretrained checkpoint, data version, splits, seed, max_length, and epochs budget; any
intentional difference (e.g. the higher learning rate LoRA needs) is listed in
`DOCUMENTED_DIFFERENCES`.
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Dict, Optional

from .config import TrainConfig

MODELS = {
    "distilbert": "distilbert-base-uncased",   # 66M params, 6 layers
    "bert": "bert-base-uncased",               # 110M, 12 layers
    "roberta": "roberta-base",                 # 125M, 12 layers
    "deberta": "microsoft/deberta-v3-base",    # 184M (86M backbone + 98M embeddings), 12 layers
}
N_LAYERS = {"distilbert": 6, "bert": 12, "roberta": 12, "deberta": 12}

# Per-backbone defaults for full fine-tuning on a T4 (effective batch 32).
BACKBONE_DEFAULTS = {
    "distilbert": dict(learning_rate=5e-5, batch_size=32, grad_accum_steps=1),
    "bert": dict(learning_rate=3e-5, batch_size=16, grad_accum_steps=2),
    "roberta": dict(learning_rate=2e-5, batch_size=16, grad_accum_steps=2),
    "deberta": dict(learning_rate=2e-5, batch_size=8, grad_accum_steps=4),
}

DOCUMENTED_DIFFERENCES = {
    "frozen": "Head-only training on cached features: 30 epochs at lr 1e-3 (a linear probe needs many cheap epochs; "
              "4 epochs at 2e-5 would under-train it and make the comparison unfair).",
    "lora": "Adapters + head at lr 5e-4 (LoRA's low-rank updates need ~10x the full-fine-tuning learning rate); "
            "rank 16, alpha 32, dropout 0.1, on attention query/value projections.",
    "gradual_unfreeze": "4 epochs; epoch 0 trains the head only and each later epoch unfreezes a further third of the "
                        "layers from the top (4/epoch for 12-layer models, 2/epoch for DistilBERT), so the whole stack "
                        "(+ embeddings) trains in the last epoch. Same peak learning rate as full fine-tuning.",
    "partial": "Bottom half of the layers + embeddings frozen; same learning rate as full fine-tuning.",
}

# Planning estimates of *training* throughput (examples/s) on a T4, fp16, max_length 256,
# full fine-tuning. These are rough priors for budgeting, NOT measurements; every run
# records its real wall-clock time and peak memory.
_T4_TRAIN_EX_PER_S = {"distilbert": 110, "bert": 55, "roberta": 55, "deberta": 28}
_STRATEGY_SPEED = {"full": 1.0, "partial": 1.35, "gradual_unfreeze": 1.25, "lora": 1.25, "frozen": 3.0,
                   "untrained_head": 3.0}


def _family(model_name: str) -> str:
    for fam, name in MODELS.items():
        if name == model_name:
            return fam
    return "bert"


def estimate_minutes(cfg: TrainConfig, n_train: int, n_eval: int) -> float:
    fam = _family(cfg.model_name)
    ex_s = _T4_TRAIN_EX_PER_S[fam] * (256 / cfg.max_length) ** 0.9 * _STRATEGY_SPEED.get(cfg.strategy, 1.0)
    infer_ex_s = 3 * _T4_TRAIN_EX_PER_S[fam] * (256 / cfg.max_length) ** 0.9
    if cfg.strategy == "frozen" and cfg.cache_frozen_features:
        return (n_train + n_eval) / infer_ex_s / 60  # one encoding pass; head epochs on cached features are ~free
    if cfg.strategy == "untrained_head":
        return n_eval / infer_ex_s / 60
    train = cfg.epochs * n_train / ex_s
    evals = (cfg.epochs + 1) * n_eval / infer_ex_s  # per-epoch validation + final evaluation (upper bound)
    return (train + evals) / 60


def _base(fam: str, name: str, **kw) -> TrainConfig:
    d = dict(name=name, model_name=MODELS[fam], epochs=4, max_length=256, **BACKBONE_DEFAULTS[fam])
    d.update(kw)
    return TrainConfig(**d)


def _strategy(fam: str, name: str, strategy: str, **kw) -> TrainConfig:
    L = N_LAYERS[fam]
    extra: Dict = {}
    if strategy == "frozen":
        extra = dict(epochs=30, head_learning_rate=1e-3, early_stopping_patience=5)
    elif strategy == "lora":
        extra = dict(learning_rate=5e-4, lora_r=16, lora_alpha=32, lora_dropout=0.1)
    elif strategy == "partial":
        extra = dict(num_frozen_layers=L // 2, freeze_embeddings=True)
    elif strategy == "gradual_unfreeze":
        extra = dict(unfreeze_layers_per_epoch=max(1, L // 3), epochs=4)
    elif strategy == "untrained_head":
        extra = dict(epochs=1)
    extra.update(kw)
    return _base(fam, name, strategy=strategy, **extra)


def catalogue() -> "OrderedDict[str, dict]":
    """name -> {"config": TrainConfig, "stage": str, "hypothesis": str}"""
    C: "OrderedDict[str, dict]" = OrderedDict()

    def add(cfg: TrainConfig, stage: str, hypothesis: str):
        C[cfg.name] = {"config": cfg, "stage": stage, "hypothesis": hypothesis}

    # ---------------- Stage 1: training strategies (DistilBERT, issue type)
    for s, h in [
        ("untrained_head", "Near chance: a pretrained encoder alone does not know our label space."),
        ("frozen", "Clearly above TF-IDF? If not, generic sentence features are not enough for this task."),
        ("partial", "Within ~1 F1 of full fine-tuning at lower cost."),
        ("full", "Best in-distribution F1 among strategies."),
        ("gradual_unfreeze", "Matches full FT; may generalise slightly better to unseen repos (less forgetting)."),
        ("lora", "Within ~1-2 F1 of full FT with ~1-2% trainable parameters and a ~10 MB adapter."),
    ]:
        add(_strategy("distilbert", f"s1_distilbert_{s}_type", s, tasks=("type",)), "1-strategy", h)

    # ---------------- Stage 2: backbones (full FT + LoRA, issue type)
    for fam in ("bert", "roberta", "deberta"):
        add(_strategy(fam, f"s2_{fam}_full_type", "full", tasks=("type",)), "2-backbone",
            "Larger/better-pretrained encoders improve unseen-repo F1 more than in-distribution F1.")
    for fam in ("roberta", "deberta"):
        add(_strategy(fam, f"s2_{fam}_lora_type", "lora", tasks=("type",)), "2-backbone",
            "LoRA closes most of the gap to full FT on larger backbones.")

    # ---------------- Stage 3: learned priority (backbone chosen after stage 2; default DistilBERT)
    for fam in ("distilbert", "roberta"):
        add(_strategy(fam, f"s3_{fam}_A_priority_multiclass", "full", tasks=("priority",)), "3-priority",
            "Architecture A, priority only: beats the majority and TF-IDF baselines on macro-F1 and high-priority miss rate.")
        add(_strategy(fam, f"s3_{fam}_A_priority_coral", "full", tasks=("priority",), priority_head="coral"), "3-priority",
            "Ordinal (CORAL) head lowers MAE and high-priority miss rate vs multiclass, at similar macro-F1.")
        add(_strategy(fam, f"s3_{fam}_B_mtl_multiclass", "full", tasks=("type", "priority")), "3-priority",
            "Architecture B: priority benefits from type supervision (more data through the shared encoder) "
            "without hurting type F1 by more than ~1 point.")
        add(_strategy(fam, f"s3_{fam}_B_mtl_coral", "full", tasks=("type", "priority"), priority_head="coral"), "3-priority",
            "Combines both effects.")
    add(_strategy("distilbert", "s3_distilbert_B_mtl_coral_w05", "full", tasks=("type", "priority"),
                  priority_head="coral", task_weights=(("type", 1.0), ("priority", 0.5))), "3-priority",
        "Down-weighting the noisier priority loss protects type performance.")
    add(_strategy("distilbert", "s3_distilbert_B_mtl_coral_3level", "full", tasks=("type", "priority"),
                  priority_head="coral", priority_scheme="3level"), "3-priority",
        "Merging critical into high (rare class) improves macro-F1 and stability.")

    # ---------------- Stage 4: creation-time metadata
    add(_strategy("distilbert", "s4_distilbert_B_mtl_coral_meta", "full", tasks=("type", "priority"),
                  priority_head="coral", metadata_fields=("author_association",)), "4-metadata",
        "Author association (member vs first-time contributor) helps priority more than type.")

    # ---------------- Stage 5: robustness / variance
    for seed in (1, 2):
        add(_strategy("distilbert", f"s5_distilbert_full_type_seed{seed}", "full", tasks=("type",), seed=seed), "5-variance",
            "Seed-to-seed spread is smaller than the differences we claim between strategies.")
    add(_strategy("distilbert", "s5_distilbert_full_type_len128", "full", tasks=("type",), max_length=128), "5-ablation",
        "Halving sequence length costs little F1 (titles + first sentences carry most signal) and ~2x speed.")
    add(_strategy("distilbert", "s5_distilbert_full_type_len512", "full", tasks=("type",), max_length=512,
                  batch_size=16, grad_accum_steps=2), "5-ablation",
        "Longer context helps only marginally, at ~2x cost.")
    return C


def smoke_config(model_name: str = "distilbert-base-uncased") -> TrainConfig:
    """A few minutes on a T4 (or ~2 min on a laptop CPU with a tiny model)."""
    return TrainConfig(name="smoke_distilbert_mtl", model_name=model_name, tasks=("type", "priority"), strategy="full",
                       priority_head="coral", epochs=1, batch_size=16, grad_accum_steps=1, max_length=128,
                       learning_rate=5e-5, max_train_samples=800, max_eval_samples=300, save_every_steps=0)


def describe(cat: Optional["OrderedDict[str, dict]"] = None, n_train: int = 25_000, n_eval: int = 12_000):
    import pandas as pd

    cat = cat or catalogue()
    rows = []
    for name, e in cat.items():
        c: TrainConfig = e["config"]
        rows.append({"name": name, "stage": e["stage"], "model": c.model_name, "strategy": c.strategy,
                     "tasks": "+".join(c.tasks), "head": c.priority_head if "priority" in c.tasks else "",
                     "est_T4_minutes": round(estimate_minutes(c, n_train, n_eval)), "hypothesis": e["hypothesis"]})
    return pd.DataFrame(rows)
