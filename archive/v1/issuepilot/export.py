"""Export a trained run as a self-contained inference bundle (+ optional ONNX / INT8).

Bundle layout::

    {bundle}/
      issuepilot.json        label maps, head types, temperatures, abstention thresholds,
                             preprocessing + encoding config, provenance, headline metrics
      encoder/               transformer weights (LoRA adapters merged in) + config
      tokenizer/             tokenizer files
      heads.safetensors      task head weights
      onnx/model.onnx        optional fp32 ONNX graph (encoder + heads)
      onnx/model.int8.onnx   optional dynamically-quantised INT8 graph

Everything needed for inference is inside the bundle: no access to the training data,
the run directory, or the Hugging Face Hub is required.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Optional

import torch

from .config import TrainConfig
from .inference import BUNDLE_FORMAT_VERSION
from .modeling import IssueModel, apply_lora
from .text import CleaningConfig
from .tracking import read_json


def load_trained_model(run_dir: Path) -> (IssueModel, dict, dict):
    run_dir = Path(run_dir)
    cfg_json = read_json(run_dir / "config.json")
    metrics = read_json(run_dir / "metrics.json")
    if not cfg_json or not metrics:
        raise FileNotFoundError(f"{run_dir} is not a completed run")
    tc = cfg_json["train_config"]
    model = IssueModel(tc["model_name"], {t: len(c) for t, c in metrics["classes"].items()}, metrics["head_types"],
                       tc["pooling"], tc["head_dropout"])
    if tc["strategy"] == "lora":
        apply_lora(model, tc["lora_r"], tc["lora_alpha"], tc["lora_dropout"], tc["lora_targets"])
    best = run_dir / "best_model.pt"
    if best.exists():
        state = torch.load(best, map_location="cpu", weights_only=True)["state"]
        res = model.load_state_dict(state, strict=False)
        assert not res.unexpected_keys, res.unexpected_keys
    if tc["strategy"] == "lora":
        model.encoder = model.encoder.merge_and_unload()  # fold ΔW = BA into W: no PEFT needed at inference
    model.eval()
    return model, cfg_json, metrics


class _OnnxWrapper(torch.nn.Module):
    def __init__(self, model: IssueModel, tasks, with_tt: bool):
        super().__init__()
        self.model, self.tasks, self.with_tt = model, list(tasks), with_tt

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        out = self.model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        return tuple(out[t] for t in self.tasks)


def export_bundle(run_dir: Path, out_dir: Path, cleaning: Optional[CleaningConfig] = None,
                  default_threshold_key: Optional[str] = "acc90", onnx: bool = False, quantize: bool = False,
                  opset: int = 17) -> Path:
    from safetensors.torch import save_file
    from transformers import AutoTokenizer

    model, cfg_json, metrics = load_trained_model(run_dir)
    tc = cfg_json["train_config"]
    # Preprocessing must match training exactly: prefer what the run recorded.
    pre = cfg_json.get("preprocessing") or {}
    if cleaning is None:
        if pre.get("cleaning"):
            cleaning = CleaningConfig(**pre["cleaning"])
        else:
            import warnings
            warnings.warn("run did not record its cleaning config; exporting CleaningConfig() defaults")
            cleaning = CleaningConfig()
    elif pre.get("cleaning") and cleaning.as_dict() != pre["cleaning"]:
        raise ValueError("cleaning= differs from the cleaning this run was trained with: "
                         f"{cleaning.as_dict()} vs {pre['cleaning']}")
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    (out / "tokenizer").mkdir(parents=True)
    model.encoder.save_pretrained(out / "encoder", safe_serialization=True)
    save_file({k: v.contiguous() for k, v in model.heads.state_dict().items()}, str(out / "heads.safetensors"))
    AutoTokenizer.from_pretrained(tc["model_name"]).save_pretrained(out / "tokenizer")

    tasks = {}
    for t, classes in metrics["classes"].items():
        tasks[t] = {"classes": classes, "head_type": metrics["head_types"][t],
                    "temperature": metrics["temperatures"].get(t, 1.0),
                    "abstain_thresholds": (metrics.get("abstain_thresholds") or {}).get(t, {}),
                    "default_threshold_key": default_threshold_key}
    headline = {t: {s: {k: r.get(k) for k in ("macro_f1", "accuracy", "n")} for s, r in by.items()}
                for t, by in metrics["tasks"].items()}
    meta = {
        "format_version": BUNDLE_FORMAT_VERSION, "run_id": cfg_json["run_id"], "data_version": cfg_json["data_version"],
        "base_model": tc["model_name"], "base_model_commit": metrics["resources"].get("base_model_commit"),
        "strategy": tc["strategy"], "pooling": tc["pooling"], "tasks": tasks,
        "encoding": {"max_length": tc["max_length"], "title_max_tokens": tc["title_max_tokens"],
                     "truncation": tc["truncation"], "head_fraction": 0.7},
        "cleaning": cleaning.as_dict(), "metadata_fields": tc.get("metadata_fields", []),
        # per-repo template lines learned at training time (applied when `repo` is given at inference)
        "boilerplate": pre.get("boilerplate", {}),
        "versions": cfg_json.get("versions"), "metrics": headline,
    }
    (out / "issuepilot.json").write_text(json.dumps(meta, indent=1))
    if onnx:
        export_onnx(model, out, list(tasks), opset=opset)
        if quantize:
            quantize_onnx(out)
    return out


def export_onnx(model: IssueModel, out: Path, tasks, opset: int = 17) -> Path:
    from transformers import AutoTokenizer

    from .encoding import IssueEncoder

    tok = AutoTokenizer.from_pretrained(out / "tokenizer")
    enc = IssueEncoder(tok, 64, 16)
    sample = enc.encode_one("Example issue title", "Example body with some text")
    with_tt = model._use_tt
    wrapper = _OnnxWrapper(model.cpu().eval(), tasks, with_tt)
    names = ["input_ids", "attention_mask"] + (["token_type_ids"] if with_tt else [])
    args = tuple(sample[n] for n in names)
    dyn = {n: {0: "batch", 1: "sequence"} for n in names}
    dyn.update({f"logits_{t}": {0: "batch"} for t in tasks})
    (out / "onnx").mkdir(exist_ok=True)
    path = out / "onnx" / "model.onnx"
    torch.onnx.export(wrapper, args, str(path), input_names=names, output_names=[f"logits_{t}" for t in tasks],
                      dynamic_axes=dyn, opset_version=opset, dynamo=False)
    return path


def quantize_onnx(out: Path) -> Path:
    """Dynamic INT8 quantisation: weights stored as int8, activations quantised on the fly.
    Typically ~4x smaller and 1.5-3x faster on CPU with a small accuracy cost that must be
    measured (see benchmark.compare_backends)."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    src = out / "onnx" / "model.onnx"
    dst = out / "onnx" / "model.int8.onnx"
    try:  # recommended by onnxruntime: shape inference + graph optimisation before quantisation
        from onnxruntime.quantization.shape_inference import quant_pre_process

        pre = out / "onnx" / "model.pre.onnx"
        # onnxruntime writes temporary model/external-data files into the *current* directory;
        # run it from a scratch directory so nothing is left in the project folder.
        import tempfile
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                quant_pre_process(str(Path(src).resolve()), str(pre.resolve()), skip_symbolic_shape=True)
            finally:
                os.chdir(cwd)
        src = pre
    except Exception as e:  # pragma: no cover - optional step
        print(f"[export] quant_pre_process skipped: {type(e).__name__}: {e}")
    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8)
    if src.name == "model.pre.onnx":
        src.unlink(missing_ok=True)
    return dst
