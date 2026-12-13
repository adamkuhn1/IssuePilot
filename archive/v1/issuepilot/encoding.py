"""Tokenisation of (title, body) pairs with head+tail truncation and dynamic padding.

Input format
------------
The title and body are encoded as a *sentence pair* (``[CLS] title [SEP] body [SEP]`` for
BERT, ``<s> title </s></s> body </s>`` for RoBERTa). The title is short and the most
informative part of an issue, so it gets a reserved budget (`title_max_tokens`) and is
never truncated away by a long body.

Head+tail truncation
--------------------
Sun et al. (2019, "How to Fine-Tune BERT for Text Classification?") found that keeping the
head *and* tail of long documents beats keeping only the head. For issues this is
intuitive: the problem statement is at the top, error output and "expected behaviour"
often at the bottom.

Version robustness
------------------
transformers 5 removed ``build_inputs_with_special_tokens`` from tokenizers. Instead of
depending on that API we *derive* each tokenizer's pair template once by encoding a probe
pair, so the same code works for BERT, DistilBERT, RoBERTa and DeBERTa-v3 on v4 and v5.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch


def _find_sub(seq: List[int], sub: List[int], start: int = 0) -> int:
    for i in range(start, len(seq) - len(sub) + 1):
        if seq[i:i + len(sub)] == sub:
            return i
    raise ValueError("probe tokens not found in encoded pair")


@dataclass
class PairTemplate:
    prefix: List[int]
    middle: List[int]
    suffix: List[int]
    use_token_type_ids: bool

    @classmethod
    def from_tokenizer(cls, tok) -> "PairTemplate":
        a_txt, b_txt = "alpha", "omega"
        a = tok(a_txt, add_special_tokens=False)["input_ids"]
        b = tok(b_txt, add_special_tokens=False)["input_ids"]
        enc = tok(a_txt, b_txt)
        ids = enc["input_ids"]
        ia = _find_sub(ids, a)
        ib = _find_sub(ids, b, ia + len(a))
        tt = enc.get("token_type_ids")
        use_tt = tt is not None and len(set(tt)) > 1  # only BERT-style models use segment ids
        return cls(prefix=ids[:ia], middle=ids[ia + len(a):ib], suffix=ids[ib + len(b):], use_token_type_ids=use_tt)

    @property
    def n_special(self) -> int:
        return len(self.prefix) + len(self.middle) + len(self.suffix)


class IssueEncoder:
    def __init__(self, tokenizer, max_length: int = 256, title_max_tokens: int = 48, truncation: str = "head_tail",
                 head_fraction: float = 0.7):
        self.tok = tokenizer
        # We truncate ourselves; silence "sequence longer than model_max_length" warnings.
        tokenizer.model_max_length = int(1e9)
        self.max_length = max_length
        self.title_max_tokens = title_max_tokens
        self.truncation = truncation
        self.head_fraction = head_fraction
        self.template = PairTemplate.from_tokenizer(tokenizer)
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    def _truncate_body(self, body: List[int], budget: int) -> List[int]:
        if len(body) <= budget:
            return body
        if self.truncation == "head" or budget < 16:
            return body[:budget]
        head = int(budget * self.head_fraction)
        return body[:head] + body[len(body) - (budget - head):]

    def encode_batch(self, titles: Sequence[str], bodies: Sequence[str]) -> Dict[str, List[List[int]]]:
        t_ids = self.tok(list(titles), add_special_tokens=False, truncation=False)["input_ids"]
        # Bodies are already char-capped in text.py, so tokenising them fully is bounded.
        b_ids = self.tok(list(bodies), add_special_tokens=False, truncation=False)["input_ids"]
        out_ids, out_tt = [], []
        tpl = self.template
        for t, b in zip(t_ids, b_ids):
            t = t[: self.title_max_tokens]
            budget = self.max_length - tpl.n_special - len(t)
            b = self._truncate_body(b, budget)
            ids = tpl.prefix + t + tpl.middle + b + tpl.suffix
            out_ids.append(ids)
            if tpl.use_token_type_ids:
                first = len(tpl.prefix) + len(t) + len(tpl.middle)
                out_tt.append([0] * first + [1] * (len(ids) - first))
        res = {"input_ids": out_ids}
        if tpl.use_token_type_ids:
            res["token_type_ids"] = out_tt
        return res

    def encode_one(self, title: str, body: str) -> Dict[str, torch.Tensor]:
        enc = self.encode_batch([title], [body])
        return collate_features([{k: v[0] for k, v in enc.items()}], self.pad_id)


def collate_features(items: List[Dict[str, List[int]]], pad_id: int, pad_to_multiple_of: int = 8) -> Dict[str, torch.Tensor]:
    """Dynamic padding: pad only to the longest sequence in *this* batch (rounded up to a
    multiple of 8, which lets fp16 tensor cores run at full speed)."""
    max_len = max(len(it["input_ids"]) for it in items)
    if pad_to_multiple_of:
        max_len = int(np.ceil(max_len / pad_to_multiple_of) * pad_to_multiple_of)
    n = len(items)
    input_ids = torch.full((n, max_len), pad_id, dtype=torch.long)
    attn = torch.zeros((n, max_len), dtype=torch.long)
    has_tt = "token_type_ids" in items[0]
    tt = torch.zeros((n, max_len), dtype=torch.long) if has_tt else None
    for i, it in enumerate(items):
        L = len(it["input_ids"])
        input_ids[i, :L] = torch.tensor(it["input_ids"])
        attn[i, :L] = 1
        if has_tt:
            tt[i, :L] = torch.tensor(it["token_type_ids"])
    batch = {"input_ids": input_ids, "attention_mask": attn}
    if has_tt:
        batch["token_type_ids"] = tt
    for key in ("type_label", "priority_label", "index"):
        if key in items[0]:
            batch[key] = torch.tensor([it[key] for it in items], dtype=torch.long)
    return batch


def metadata_prefix(row, fields: Sequence[str]) -> str:
    """Render creation-time metadata as a short text prefix for the title.

    Representing metadata as text keeps the architecture identical across experiments and
    lets the pretrained encoder interpret values such as 'FIRST_TIME_CONTRIBUTOR'.
    """
    parts = []
    for f in fields:
        v = row.get(f) if hasattr(row, "get") else getattr(row, f, None)
        if v is not None and v == v:
            parts.append(f"{f.replace('_', ' ')}: {str(v).lower().replace('_', ' ')}")
    return (" | ".join(parts) + " | ") if parts else ""


class LengthGroupedBatches:
    """Deterministic, resumable batch order.

    Shuffles indices, splits them into "mega-batches" of 50 batches, sorts each mega-batch
    by length and cuts it into batches. Batches then contain similar lengths (less padding,
    often 1.5-2x faster) while the order stays random. The order depends only on
    (seed, epoch), so after an interruption we can regenerate it and skip the batches that
    were already processed.
    """

    def __init__(self, lengths: Sequence[int], batch_size: int, seed: int, group_by_length: bool = True, mega: int = 50):
        self.lengths = np.asarray(lengths)
        self.batch_size = batch_size
        self.seed = seed
        self.group = group_by_length
        self.mega = mega

    def epoch_batches(self, epoch: int) -> List[List[int]]:
        rng = np.random.default_rng(self.seed * 1000 + epoch)
        idx = rng.permutation(len(self.lengths))
        if not self.group:
            return [idx[i:i + self.batch_size].tolist() for i in range(0, len(idx), self.batch_size)]
        batches = []
        m = self.batch_size * self.mega
        for s in range(0, len(idx), m):
            chunk = idx[s:s + m]
            chunk = chunk[np.argsort(-self.lengths[chunk], kind="stable")]
            batches += [chunk[i:i + self.batch_size].tolist() for i in range(0, len(chunk), self.batch_size)]
        order = rng.permutation(len(batches))
        return [batches[i] for i in order]

    def __len__(self) -> int:
        return int(np.ceil(len(self.lengths) / self.batch_size))
