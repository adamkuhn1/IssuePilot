"""The transformer classifier and its input encoding (training/export side; uses torch).

Input:  [CLS] title [SEP] body [SEP]   (at most `max_length` tokens)
        (exact rule: predict.build_input_ids, shared with serving)
Model:  pretrained encoder -> one contextual vector per token -> mean over real tokens
        (attention_mask) -> dropout -> one linear layer per task ("classification head").
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import torch
from torch import nn

from .predict import PROBE_A, PROBE_B, PairTemplate, build_input_ids


class IssueEncoder:
    """Hugging Face tokenizer -> lists of token ids, using the shared `build_input_ids`."""

    def __init__(self, tokenizer, max_length: int = 256, title_max_tokens: int = 48, head_fraction: float = 0.7):
        self.tok, self.max_length, self.title_max_tokens = tokenizer, max_length, title_max_tokens
        self.head_fraction = head_fraction
        tokenizer.model_max_length = int(1e9)  # we truncate ourselves
        ids = lambda texts: tokenizer(texts, add_special_tokens=False)["input_ids"]
        self.template = PairTemplate.from_ids(tokenizer(PROBE_A, PROBE_B)["input_ids"], *ids([PROBE_A, PROBE_B]))
        self.pad_id = tokenizer.pad_token_id or 0

    def encode(self, titles: Sequence[str], bodies: Sequence[str]) -> List[List[int]]:
        t_ids = self.tok(list(titles), add_special_tokens=False)["input_ids"]
        b_ids = self.tok(list(bodies), add_special_tokens=False)["input_ids"]
        return [build_input_ids(t, b, self.template, self.max_length, self.title_max_tokens, self.head_fraction)
                for t, b in zip(t_ids, b_ids)]


def pad_batch(sequences: List[List[int]], pad_id: int) -> Dict[str, torch.Tensor]:
    """Dynamic padding: pad to the longest sequence in this batch (rounded up to a multiple
    of 8 for fp16 tensor cores), and build the attention mask (1 = real token, 0 = padding)."""
    length = -(-max(len(s) for s in sequences) // 8) * 8
    ids = torch.full((len(sequences), length), pad_id, dtype=torch.long)
    mask = torch.zeros((len(sequences), length), dtype=torch.long)
    for i, s in enumerate(sequences):
        ids[i, :len(s)] = torch.tensor(s)
        mask[i, :len(s)] = 1
    return {"input_ids": ids, "attention_mask": mask}


class IssueClassifier(nn.Module):
    def __init__(self, model_name: str, num_classes: Dict[str, int], dropout: float = 0.1, pretrained: bool = True):
        super().__init__()
        from transformers import AutoConfig, AutoModel

        self.encoder = (AutoModel.from_pretrained(model_name) if pretrained
                        else AutoModel.from_config(AutoConfig.from_pretrained(model_name)))
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        # A linear head on the pooled representation, keyed by task ("type"). The keyed layout is what
        # saved checkpoints and the bundle format use. Keys get a "_task" suffix because nn.Module has .type().
        self.tasks = list(num_classes)
        self.heads = nn.ModuleDict({f"{task}_task": nn.Linear(hidden, n) for task, n in num_classes.items()})

    def head(self, task: str) -> nn.Linear:
        return self.heads[f"{task}_task"]

    def pool(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        return (hidden * mask).sum(1) / mask.sum(1).clamp_min(1.0)  # mean over real tokens only

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        pooled = self.dropout(self.pool(input_ids, attention_mask))
        return {task: self.head(task)(pooled) for task in self.tasks}


def set_trainable_layers(model: IssueClassifier, trainable_layers) -> None:
    """Transfer-learning strategy.
    None -> full fine-tuning (everything trains)
    0    -> frozen encoder: only the heads train (a "linear probe")
    k    -> partial fine-tuning: embeddings and lower layers frozen, top k layers + heads train
    Lower layers hold general language features; upper layers are the most task-specific."""
    if trainable_layers is None:
        return
    for p in model.encoder.parameters():
        p.requires_grad = False
    layers = (model.encoder.transformer.layer if hasattr(model.encoder, "transformer")   # DistilBERT
              else model.encoder.encoder.layer)                                         # BERT/RoBERTa
    for layer in list(layers)[len(layers) - trainable_layers:] if trainable_layers > 0 else []:
        for p in layer.parameters():
            p.requires_grad = True


def count_parameters(model: nn.Module) -> dict:
    return {"total": sum(p.numel() for p in model.parameters()),
            "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad)}
