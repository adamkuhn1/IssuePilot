"""Runtime environment helpers: hardware detection, seeding, Colab/Drive, secrets."""
from __future__ import annotations

import gc
import os
import platform
import random
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import numpy as np


def in_colab() -> bool:
    return "google.colab" in sys.modules or os.environ.get("COLAB_RELEASE_TAG") is not None


@dataclass
class Hardware:
    device: str
    gpu_name: Optional[str]
    gpu_memory_gb: Optional[float]
    compute_capability: Optional[str]
    supports_bf16: bool
    supports_fp16: bool
    cpu_count: int
    python: str
    torch: str
    in_colab: bool

    def as_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        if self.device == "cuda":
            return (f"CUDA GPU: {self.gpu_name} ({self.gpu_memory_gb:.1f} GB, cc {self.compute_capability}), "
                    f"fp16={self.supports_fp16} bf16={self.supports_bf16}")
        return f"{self.device.upper()} only ({self.cpu_count} CPU cores) — training will be slow; use smoke mode."


def detect_hardware() -> Hardware:
    import torch

    device = "cpu"
    name = mem = cc = None
    bf16 = fp16 = False
    if torch.cuda.is_available():
        device = "cuda"
        props = torch.cuda.get_device_properties(0)
        name = props.name
        mem = props.total_memory / 1024**3
        cc = f"{props.major}.{props.minor}"
        fp16 = True
        # T4 is compute capability 7.5: it has fast fp16 tensor cores but no native bf16.
        bf16 = props.major >= 8 and torch.cuda.is_bf16_supported()
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        device = "mps"
    return Hardware(device=device, gpu_name=name, gpu_memory_gb=mem, compute_capability=cc,
                    supports_bf16=bf16, supports_fp16=fp16, cpu_count=os.cpu_count() or 1,
                    python=platform.python_version(), torch=torch.__version__, in_colab=in_colab())


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed every RNG we use. `deterministic=True` trades speed for bitwise reproducibility."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def release_memory(*objs) -> None:
    """Drop references and return cached GPU memory to the driver between experiments."""
    import torch

    for o in objs:
        del o
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def get_secret(name: str) -> Optional[str]:
    """Read a credential from Colab Secrets, falling back to an environment variable.

    Never hard-code tokens. In Colab: left sidebar -> key icon -> add `GITHUB_TOKEN`
    and enable notebook access. Locally: `export GITHUB_TOKEN=...`.
    """
    if in_colab():
        try:
            from google.colab import userdata  # type: ignore

            value = userdata.get(name)
            if value:
                return value
        except Exception:  # SecretNotFoundError / NotebookAccessError
            pass
    return os.environ.get(name) or None


def mount_drive(mount_point: str = "/content/drive") -> bool:
    if not in_colab():
        return False
    from google.colab import drive  # type: ignore

    if not Path(mount_point, "MyDrive").exists():
        drive.mount(mount_point)
    return True


@dataclass
class Paths:
    """All persistent locations. In Colab `root` lives on Google Drive so it survives resets."""

    root: Path

    @property
    def raw(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def processed(self) -> Path:
        return self.root / "data" / "processed"

    @property
    def runs(self) -> Path:
        return self.root / "runs"

    @property
    def exports(self) -> Path:
        return self.root / "exports"

    @property
    def figures(self) -> Path:
        return self.root / "figures"

    @property
    def local_scratch(self) -> Path:
        # Fast local disk for temporary files (checkpoints are written here, then copied to Drive).
        return Path("/content/scratch") if in_colab() else self.root / ".scratch"

    def make(self) -> "Paths":
        for p in (self.raw, self.processed, self.runs, self.exports, self.figures, self.local_scratch):
            p.mkdir(parents=True, exist_ok=True)
        return self


def default_paths(project_dir: Optional[str] = None) -> Paths:
    if project_dir:
        return Paths(Path(project_dir)).make()
    if in_colab() and mount_drive():
        return Paths(Path("/content/drive/MyDrive/IssuePilot")).make()
    return Paths(Path.cwd() / "artifacts").make()
