"""Standalone inference: issue title + description -> structured triage prediction.

Loads an exported bundle (see `export.py`) and applies *exactly* the preprocessing used in
training (cleaning config, pair encoding, head+tail truncation), the calibrated temperature
of each head, and the abstention threshold selected on validation data.

    from issuepilot.inference import IssuePilotPredictor
    p = IssuePilotPredictor.load("exports/my_bundle")            # backend="torch" | "onnx" | "onnx_int8"
    p.predict("App crashes when opening settings", "Steps: ... Traceback ...")

Only creation-time information is used: title, body, and optionally the metadata fields the
model was trained with.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .encoding import IssueEncoder, collate_features, metadata_prefix
from .text import CleaningConfig, clean_body, clean_title, mask_repo_mentions

BUNDLE_FORMAT_VERSION = 1


def _softmax(x: np.ndarray, t: float) -> np.ndarray:
    z = x / t
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def _coral_probs(x: np.ndarray, t: float) -> np.ndarray:
    p_gt = 1 / (1 + np.exp(-x / t))
    n = len(p_gt)
    cum = np.concatenate([np.ones((n, 1)), p_gt, np.zeros((n, 1))], 1)
    p = np.clip(cum[:, :-1] - cum[:, 1:], 0, None)
    return p / np.clip(p.sum(1, keepdims=True), 1e-12, None)


class IssuePilotPredictor:
    def __init__(self, bundle_dir: Path, meta: dict, backend: str, tokenizer, model=None, session=None):
        self.bundle_dir = Path(bundle_dir)
        self.meta = meta
        self.backend = backend
        self.tokenizer = tokenizer
        enc = meta["encoding"]
        self.encoder = IssueEncoder(tokenizer, enc["max_length"], enc["title_max_tokens"], enc["truncation"],
                                    enc.get("head_fraction", 0.7))
        self.cleaning = CleaningConfig(**meta["cleaning"])
        self.model = model
        self.session = session
        self.tasks: List[str] = list(meta["tasks"].keys())

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, bundle_dir, backend: str = "torch", device: str = "cpu", num_threads: Optional[int] = None):
        from transformers import AutoModel, AutoTokenizer

        bundle_dir = Path(bundle_dir)
        meta = json.loads((bundle_dir / "issuepilot.json").read_text())
        if meta.get("format_version") != BUNDLE_FORMAT_VERSION:
            raise ValueError(f"Unsupported bundle format {meta.get('format_version')}")
        tok = AutoTokenizer.from_pretrained(bundle_dir / "tokenizer")
        if num_threads:
            torch.set_num_threads(num_threads)
        if backend == "torch":
            from safetensors.torch import load_file

            from .modeling import IssueModel

            enc = AutoModel.from_pretrained(bundle_dir / "encoder")
            model = IssueModel(meta["base_model"], {t: len(v["classes"]) for t, v in meta["tasks"].items()},
                               {t: v["head_type"] for t, v in meta["tasks"].items()}, meta["pooling"], 0.0, encoder=enc)
            model.heads.load_state_dict(load_file(str(bundle_dir / "heads.safetensors")))
            model.to(device).eval()
            obj = cls(bundle_dir, meta, backend, tok, model=model)
            obj.device = device
            return obj
        if backend in ("onnx", "onnx_int8"):
            import onnxruntime as ort

            fname = "model.onnx" if backend == "onnx" else "model.int8.onnx"
            so = ort.SessionOptions()
            if num_threads:
                so.intra_op_num_threads = num_threads
            sess = ort.InferenceSession(str(bundle_dir / "onnx" / fname), so, providers=["CPUExecutionProvider"])
            return cls(bundle_dir, meta, backend, tok, session=sess)
        raise ValueError(backend)

    # ------------------------------------------------------------------ inference
    def preprocess(self, title: str, body: str, metadata: Optional[dict] = None,
                   boilerplate: Optional[set] = None, repo: Optional[str] = None) -> Tuple[str, str]:
        """`repo` ("owner/name") enables the same project-name masking used in training;
        `boilerplate` overrides the repo's template lines; by default the lines learned for `repo` at
        training time are used (unknown repos: none — pass lines parsed from .github/ISSUE_TEMPLATE)."""
        if boilerplate is None and repo:
            known = self.meta.get("boilerplate", {}).get(repo)
            boilerplate = set(known) if known else None
        t = clean_title(title, self.cleaning)
        b = clean_body(body, self.cleaning, boilerplate)
        if self.cleaning.mask_repo_name and repo:
            t, b = mask_repo_mentions(t, repo), mask_repo_mentions(b, repo)
        fields = self.meta.get("metadata_fields") or []
        if fields:
            t = metadata_prefix(metadata or {}, fields) + t
        return t, b

    def _logits(self, titles: Sequence[str], bodies: Sequence[str]) -> Dict[str, np.ndarray]:
        enc = self.encoder.encode_batch(titles, bodies)
        items = [{k: v[i] for k, v in enc.items()} for i in range(len(titles))]
        batch = collate_features(items, self.encoder.pad_id)
        if self.backend == "torch":
            with torch.inference_mode():
                out = self.model(**{k: v.to(self.device) for k, v in batch.items()})
            return {t: out[t].float().cpu().numpy() for t in self.tasks}
        feeds = {"input_ids": batch["input_ids"].numpy(), "attention_mask": batch["attention_mask"].numpy()}
        if "token_type_ids" in {i.name for i in self.session.get_inputs()}:
            feeds["token_type_ids"] = batch.get("token_type_ids", torch.zeros_like(batch["input_ids"])).numpy()
        outs = self.session.run([f"logits_{t}" for t in self.tasks], feeds)
        return dict(zip(self.tasks, outs))

    def predict_batch(self, issues: Sequence[dict], abstain: bool = True,
                      threshold_key: Optional[str] = None) -> List[dict]:
        """`issues`: [{"title": ..., "body": ..., "repo": "owner/name", "metadata": {...}}]."""
        pre = [self.preprocess(i.get("title", ""), i.get("body", ""), i.get("metadata"), repo=i.get("repo"))
               for i in issues]
        logits = self._logits([p[0] for p in pre], [p[1] for p in pre])
        results = [{"model": {"run_id": self.meta["run_id"], "base_model": self.meta["base_model"],
                              "backend": self.backend}} for _ in issues]
        for task in self.tasks:
            tm = self.meta["tasks"][task]
            lg = logits[task]
            if tm["head_type"] == "coral":
                probs = _coral_probs(lg, tm["temperature"])
                pred = (1 / (1 + np.exp(-lg)) > 0.5).sum(1)
            else:
                probs = _softmax(lg, tm["temperature"])
                pred = probs.argmax(1)
            key = threshold_key or tm.get("default_threshold_key")
            thr = (tm.get("abstain_thresholds") or {}).get(key) if (abstain and key) else None
            for i in range(len(issues)):
                conf = float(probs[i, pred[i]])
                abst = thr is not None and conf < thr
                out = {"label": None if abst else tm["classes"][int(pred[i])],
                       "top_label": tm["classes"][int(pred[i])],
                       "confidence": conf, "abstained": bool(abst), "threshold": thr,
                       "probabilities": {c: float(p) for c, p in zip(tm["classes"], probs[i])}}
                if task == "priority":
                    out["note"] = ("Priority is learned from maintainers' labels in a few repositories; treat it as a "
                                   "triage suggestion, not a decision.")
                results[i]["issue_type" if task == "type" else task] = out
        return results

    def predict(self, title: str, body: str = "", repo: Optional[str] = None, metadata: Optional[dict] = None,
                abstain: bool = True) -> dict:
        return self.predict_batch([{"title": title, "body": body, "repo": repo, "metadata": metadata}], abstain=abstain)[0]
