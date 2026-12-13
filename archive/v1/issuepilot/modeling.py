"""Transformer encoder with one classification head per task.

* Architecture A (independent classifiers) = an `IssueModel` with tasks=("type",) and a
  second one with tasks=("priority",).
* Architecture B (multi-task learning)      = one `IssueModel` with tasks=("type", "priority"):
  a shared encoder, separate heads, and a masked, weighted sum of task losses.

Heads
-----
* multiclass: dropout + linear layer, softmax cross-entropy.
* coral: CORAL ordinal regression (Cao, Mirjalili & Raschka, Pattern Recognition Letters
  2020). For K ordered classes the head predicts K-1 binary events "y > k" with a *shared*
  weight vector and K-1 biases. Sharing the weights makes the predicted cumulative
  probabilities rank-consistent (P(y>0) >= P(y>1) >= ...), and the loss penalises
  predicting "low" for a "critical" issue more than predicting "high".
"""
from __future__ import annotations

import inspect
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------------------- heads
class MulticlassHead(nn.Module):
    def __init__(self, hidden: int, num_classes: int, dropout: float):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, num_classes)

    def forward(self, x):
        return self.fc(self.drop(x))


class CoralHead(nn.Module):
    def __init__(self, hidden: int, num_classes: int, dropout: float):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, 1, bias=False)
        # Initialise biases in decreasing order so the thresholds start rank-ordered.
        self.biases = nn.Parameter(torch.arange(num_classes - 1, 0, -1).float() / (num_classes - 1) - 0.5)

    def forward(self, x):
        score = self.fc(self.drop(x))  # (B, 1): one shared projection -> rank consistency
        # Explicit expand (instead of implicit broadcasting) keeps ONNX INT8 quantisation from
        # fusing MatMul+Add into a kernel that assumes the bias matches the MatMul width.
        return score.expand(-1, self.biases.shape[0]) + self.biases  # (B, K-1) logits of P(y > k)


def coral_levels(y: torch.Tensor, num_classes: int) -> torch.Tensor:
    ks = torch.arange(num_classes - 1, device=y.device)
    return (y.unsqueeze(1) > ks.unsqueeze(0)).float()


def coral_loss(logits: torch.Tensor, y: torch.Tensor, num_classes: int,
               sample_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
    levels = coral_levels(y, num_classes)
    per_ex = F.binary_cross_entropy_with_logits(logits.float(), levels, reduction="none").sum(1)
    if sample_weight is not None:
        return (per_ex * sample_weight).sum() / sample_weight.sum()
    return per_ex.mean()


def coral_probs(logits: torch.Tensor) -> torch.Tensor:
    """Convert K-1 cumulative logits into a K-class distribution."""
    p_gt = torch.sigmoid(logits.float())                     # P(y > k)
    ones = torch.ones_like(p_gt[:, :1])
    zeros = torch.zeros_like(p_gt[:, :1])
    cum = torch.cat([ones, p_gt, zeros], dim=1)             # P(y > -1)=1 ... P(y > K-1)=0
    probs = (cum[:, :-1] - cum[:, 1:]).clamp_min(0)
    return probs / probs.sum(1, keepdim=True).clamp_min(1e-12)


def task_probs(logits: torch.Tensor, head_type: str, temperature: float = 1.0) -> torch.Tensor:
    if head_type == "coral":
        return coral_probs(logits / temperature)
    return torch.softmax(logits.float() / temperature, dim=-1)


def task_predict(logits: torch.Tensor, head_type: str) -> torch.Tensor:
    if head_type == "coral":
        return (torch.sigmoid(logits.float()) > 0.5).sum(1)  # number of thresholds exceeded
    return logits.argmax(-1)


# ------------------------------------------------------------------------------- model
def head_key(task: str) -> str:
    return f"{task}_task"


def _mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * m).sum(1) / m.sum(1).clamp_min(1.0)


class IssueModel(nn.Module):
    def __init__(self, model_name: str, task_classes: Dict[str, int], head_types: Dict[str, str],
                 pooling: str = "mean", head_dropout: float = 0.1, encoder: Optional[nn.Module] = None,
                 revision: Optional[str] = None):
        super().__init__()
        from transformers import AutoModel

        self.encoder = encoder if encoder is not None else AutoModel.from_pretrained(model_name, revision=revision)
        cfg = self.encoder.config
        hidden = cfg.hidden_size if hasattr(cfg, "hidden_size") else cfg.dim
        self.pooling = pooling
        self.task_classes = dict(task_classes)
        self.head_types = dict(head_types)
        # nn.Module already has a `.type()` method, so task names cannot be ModuleDict keys directly.
        self.task_names = list(task_classes)
        self.heads = nn.ModuleDict({
            head_key(t): (CoralHead if head_types.get(t) == "coral" else MulticlassHead)(hidden, k, head_dropout)
            for t, k in task_classes.items()
        })
        fwd = inspect.signature(self._base_encoder().forward).parameters
        # DistilBERT has no segment embeddings, DeBERTa-v3 has type_vocab_size=0, RoBERTa=1.
        self._use_tt = "token_type_ids" in fwd and getattr(cfg, "type_vocab_size", 0) > 1

    def _base_encoder(self) -> nn.Module:
        enc = self.encoder
        # PEFT wraps the model: PeftModel.base_model (LoraModel).model -> original module
        while hasattr(enc, "base_model") and enc.base_model is not enc and hasattr(enc.base_model, "model"):
            enc = enc.base_model.model
        return enc

    def encode(self, input_ids, attention_mask, token_type_ids=None) -> torch.Tensor:
        kw = {"input_ids": input_ids, "attention_mask": attention_mask}
        if self._use_tt and token_type_ids is not None:
            kw["token_type_ids"] = token_type_ids
        hidden = self.encoder(**kw).last_hidden_state
        if self.pooling == "cls":
            return hidden[:, 0]
        return _mean_pool(hidden, attention_mask)

    def heads_forward(self, pooled: torch.Tensor) -> Dict[str, torch.Tensor]:
        return {t: self.heads[head_key(t)](pooled) for t in self.task_names}

    def forward(self, input_ids, attention_mask, token_type_ids=None, **_) -> Dict[str, torch.Tensor]:
        return self.heads_forward(self.encode(input_ids, attention_mask, token_type_ids))


# ------------------------------------------------------------------------------- loss
def multitask_loss(outputs: Dict[str, torch.Tensor], labels: Dict[str, torch.Tensor], head_types: Dict[str, str],
                   task_classes: Dict[str, int], task_weights: Dict[str, float],
                   class_weights: Dict[str, Optional[torch.Tensor]]) -> (torch.Tensor, Dict[str, float]):
    """Weighted sum of per-task losses with *label masking*.

    A label of -1 means "unknown for this task". Those rows are excluded from that task's
    loss (but still contribute to the other task), so an issue with a type label and no
    priority label still trains the shared encoder through the type head.
    """
    total = None
    parts: Dict[str, float] = {}
    for task, logits in outputs.items():
        y = labels[task]
        mask = y >= 0
        if not mask.any():
            continue
        lg, yt = logits[mask], y[mask]
        w = class_weights.get(task)
        if head_types.get(task) == "coral":
            loss = coral_loss(lg, yt, task_classes[task], sample_weight=w[yt] if w is not None else None)
        else:
            loss = F.cross_entropy(lg.float(), yt, weight=w)
        parts[task] = float(loss.detach())
        weighted = task_weights.get(task, 1.0) * loss
        total = weighted if total is None else total + weighted
    if total is None:  # batch with no labels for any active task
        total = sum(o.sum() * 0.0 for o in outputs.values())
    return total, parts


def compute_class_weights(y: Sequence[int], num_classes: int, power: float = 0.5) -> torch.Tensor:
    """Inverse-frequency weights raised to `power` and normalised to mean 1.

    power=1 is the classic 'balanced' weighting; power=0.5 dampens it, which is usually
    more stable when a class is very rare (e.g. 'critical' priority).
    """
    y = torch.as_tensor([v for v in y if v >= 0])
    counts = torch.bincount(y, minlength=num_classes).float().clamp_min(1.0)
    w = (counts.sum() / (num_classes * counts)) ** power
    return w / w.mean()


# ------------------------------------------------------------------------------- freezing
def encoder_layers(model: IssueModel) -> List[nn.Module]:
    base = model._base_encoder()
    for path in ("encoder.layer", "transformer.layer", "layers", "encoder.layers"):
        obj = base
        try:
            for p in path.split("."):
                obj = getattr(obj, p)
            return list(obj)
        except AttributeError:
            continue
    raise ValueError(f"Cannot locate transformer layers in {type(base).__name__}")


def embeddings_module(model: IssueModel) -> nn.Module:
    return model._base_encoder().embeddings


def set_encoder_trainable(model: IssueModel, trainable: bool) -> None:
    for p in model.encoder.parameters():
        p.requires_grad = trainable


def freeze_bottom(model: IssueModel, n_layers: int, freeze_embeddings: bool = True) -> None:
    set_encoder_trainable(model, True)
    if freeze_embeddings:
        for p in embeddings_module(model).parameters():
            p.requires_grad = False
    for layer in encoder_layers(model)[:n_layers]:
        for p in layer.parameters():
            p.requires_grad = False


def unfreeze_top(model: IssueModel, n_top: int, include_embeddings: bool = False) -> int:
    """Gradual unfreezing (ULMFiT, Howard & Ruder 2018): make the top `n_top` layers trainable."""
    layers = encoder_layers(model)
    n_top = min(n_top, len(layers))
    for layer in layers[len(layers) - n_top:]:
        for p in layer.parameters():
            p.requires_grad = True
    if include_embeddings:
        for p in embeddings_module(model).parameters():
            p.requires_grad = True
    return n_top


LORA_TARGETS = {
    "distilbert": ["q_lin", "v_lin"],
    "bert": ["query", "value"],
    "roberta": ["query", "value"],
    "deberta-v2": ["query_proj", "value_proj"],
}
LORA_ALL_LINEAR = {
    "distilbert": ["q_lin", "k_lin", "v_lin", "out_lin", "lin1", "lin2"],
    "bert": ["query", "key", "value", "dense"],
    "roberta": ["query", "key", "value", "dense"],
    "deberta-v2": ["query_proj", "key_proj", "value_proj", "dense"],
}


def apply_lora(model: IssueModel, r: int, alpha: int, dropout: float, targets: str = "attention") -> None:
    """Wrap the encoder with LoRA adapters (Hu et al., 2021). Heads stay fully trainable.

    LoRA freezes the pretrained weight W and learns a low-rank update ΔW = B·A
    (rank r), so only ~0.5-2% of parameters are trained and stored per experiment.
    """
    from peft import LoraConfig, get_peft_model

    mtype = model.encoder.config.model_type
    table = LORA_ALL_LINEAR if targets == "all_linear" else LORA_TARGETS
    if mtype not in table:
        raise ValueError(f"No LoRA target modules defined for model_type={mtype}")
    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=table[mtype], bias="none")
    model.encoder = get_peft_model(model.encoder, cfg)
    for p in model.heads.parameters():
        p.requires_grad = True


def count_parameters(model: nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": total, "trainable_params": trainable}
