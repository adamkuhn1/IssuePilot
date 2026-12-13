"""Inference: (title, body) -> issue type and priority, with calibrated confidence.

Deliberately light: onnxruntime + tokenizers + numpy (no torch, no transformers), so the
GitHub Action installs in seconds. The bundle directory contains only data — an ONNX graph,
a tokenizer.json and a config.json — never pickled Python objects, so loading a bundle
cannot execute code.

This module also defines exactly how an issue becomes model input (`PairTemplate`,
`build_input_ids`); training (model.py) imports the same functions.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .text import CleaningConfig, prepare_issue

BUNDLE_FORMAT = 2
PROBE_A, PROBE_B = "alpha", "omega"


@dataclass
class PairTemplate:
    """Special tokens around a (title, body) pair, e.g. [CLS] title [SEP] body [SEP]. Derived
    by encoding a probe pair, so it works for any tokenizer without hard-coding token ids."""
    prefix: List[int]
    middle: List[int]
    suffix: List[int]

    @classmethod
    def from_ids(cls, pair_ids: List[int], a_ids: List[int], b_ids: List[int]) -> "PairTemplate":
        ia = next(i for i in range(len(pair_ids)) if pair_ids[i:i + len(a_ids)] == a_ids)
        ib = next(i for i in range(ia + len(a_ids), len(pair_ids)) if pair_ids[i:i + len(b_ids)] == b_ids)
        return cls(pair_ids[:ia], pair_ids[ia + len(a_ids):ib], pair_ids[ib + len(b_ids):])


def build_input_ids(title_ids: List[int], body_ids: List[int], tpl: PairTemplate, max_length: int = 256,
                    title_max_tokens: int = 48, head_fraction: float = 0.7) -> List[int]:
    """[CLS] title [SEP] body [SEP] in at most `max_length` tokens. The title keeps up to 48
    tokens; a long body keeps its head (70%) and tail (30%): the problem statement is at the
    top, error output and expected/actual behaviour often at the bottom."""
    title_ids = title_ids[:title_max_tokens]
    budget = max_length - len(tpl.prefix) - len(tpl.middle) - len(tpl.suffix) - len(title_ids)
    if len(body_ids) > budget:
        head = int(budget * head_fraction) if budget >= 16 else budget
        body_ids = body_ids[:head] + body_ids[len(body_ids) - (budget - head):]
    return tpl.prefix + title_ids + tpl.middle + body_ids + tpl.suffix


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class IssuePilot:
    def __init__(self, bundle_dir, onnx_file: Optional[str] = None, threads: int = 1, session: bool = True):
        from tokenizers import Tokenizer

        self.dir = Path(bundle_dir)
        self.config = json.loads((self.dir / "config.json").read_text())
        if self.config.get("format_version") != BUNDLE_FORMAT:
            raise ValueError(f"unsupported bundle format {self.config.get('format_version')}")
        self.cleaning = CleaningConfig(**self.config["cleaning"])
        self.tok = Tokenizer.from_file(str(self.dir / "tokenizer.json"))
        self.tok.no_truncation()
        self.tok.no_padding()
        ids = lambda text: self.tok.encode(text, add_special_tokens=False).ids
        self.template = PairTemplate.from_ids(self.tok.encode(PROBE_A, PROBE_B).ids, ids(PROBE_A), ids(PROBE_B))
        self.pad_id = self.config.get("pad_id", 0)
        self.session = None
        if session:
            import onnxruntime as ort
            ort.set_default_logger_severity(3)   # errors only: hide hardware-discovery warnings on CI runners

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = threads
            self.session = ort.InferenceSession(str(self.dir / (onnx_file or self.config["onnx_file"])), opts,
                                                providers=["CPUExecutionProvider"])
            self.output_names = [o.name for o in self.session.get_outputs()]  # one output per trained task

    def encode(self, title: str, body: str, repo: Optional[str] = None) -> List[int]:
        boiler = set(self.config.get("boilerplate", {}).get(repo or "", []))
        t, b = prepare_issue(title, body, repo, boiler, self.cleaning)
        enc = self.config["encoding"]
        return build_input_ids(self.tok.encode(t, add_special_tokens=False).ids,
                               self.tok.encode(b, add_special_tokens=False).ids,
                               self.template, enc["max_length"], enc["title_max_tokens"])

    def logits(self, sequences: List[List[int]]) -> Dict[str, np.ndarray]:
        length = max(len(s) for s in sequences)
        ids = np.full((len(sequences), length), self.pad_id, dtype=np.int64)
        mask = np.zeros_like(ids)
        for i, s in enumerate(sequences):
            ids[i, :len(s)], mask[i, :len(s)] = s, 1
        outputs = self.session.run(None, {"input_ids": ids, "attention_mask": mask})
        return dict(zip(self.output_names, outputs))

    def predict_batch(self, issues: List[dict], threshold_key: Optional[str] = None) -> List[dict]:
        """`issues`: [{"title", "body", "repo"?}]. Each task in config.json returns the top label,
        calibrated confidence, and whether it clears that class's threshold (chosen on validation
        data for a target precision; `meets` gives the answer for every threshold set). `label`
        is None when the model abstains."""
        key = threshold_key or self.config["default_threshold"]
        logits = self.logits([self.encode(i.get("title", ""), i.get("body", ""), i.get("repo")) for i in issues])
        results = [{} for _ in issues]
        for task, info in self.config["tasks"].items():
            probs = _softmax(logits[task] / info["temperature"])
            for r, p in zip(results, probs):
                top = info["classes"][int(p.argmax())]
                threshold = info["thresholds"][key][top]
                accepted = bool(p.max() >= threshold)
                r[task] = {"label": top if accepted else None, "prediction": top, "confidence": float(p.max()),
                           "threshold": threshold, "accepted": accepted,
                           "meets": {k: bool(p.max() >= v[top]) for k, v in info["thresholds"].items()},
                           "probabilities": {c: round(float(x), 4) for c, x in zip(info["classes"], p)}}
                if task == "priority":
                    r[task]["experimental"] = True  # priority is repository-dependent: a suggestion only
        return results

    def predict(self, title: str, body: str = "", repo: Optional[str] = None) -> dict:
        return self.predict_batch([{"title": title, "body": body, "repo": repo}])[0]
