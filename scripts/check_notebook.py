"""Execute notebooks/training.ipynb, then notebooks/release.ipynb, locally (CPU) against a fake
"Google Drive" in the exact V1 layout.

The fake Drive is produced by the *archived V1 code* from SYNTHETIC issues, with repository
names mapped onto the real V2 roles (val_repo / dev_unseen / test_final). This checks that
every notebook cell runs and that V2 restores V1-format data; the scores are meaningless.
Downloads distilbert-base-uncased (~260 MB) once; takes ~10 minutes on a laptop CPU.

    python scripts/check_notebook.py [--keep]
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
MAKE_V1_DRIVE = """
import sys, json
import pandas as pd
from issuepilot.config import DataConfig
from issuepilot.dataset import build_dataset, save_processed
from issuepilot.fixtures import make_synthetic_raw
ROLE = {"synthetic/beta": "kubernetes/kubernetes", "synthetic/delta": "ray-project/ray", "synthetic/gamma": "zulip/zulip"}
raw, specs = make_synthetic_raw(n_per_repo=220, seed=0)
df, report = build_dataset(raw, specs, DataConfig(unseen_repos=("synthetic/delta",), temporal_cutoff="2026-01-01",
                                                  max_per_repo=None))
df["repo"] = df["repo"].replace(ROLE)
report["boilerplate"] = {ROLE.get(k, k): v for k, v in report["boilerplate"].items()}
print(save_processed(df, report, sys.argv[1]))
"""


def main(keep: bool = False) -> None:
    work = Path(tempfile.mkdtemp(prefix="ip_nb_"))
    drive = work / "IssuePilot" / "full"
    proc = subprocess.run([sys.executable, "-c", MAKE_V1_DRIVE, str(drive / "data" / "processed")],
                          cwd=ROOT / "archive" / "v1", capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": str(ROOT / "archive" / "v1")})
    if proc.returncode:
        sys.exit(proc.stderr)
    version = proc.stdout.strip().splitlines()[-1]
    nb = nbformat.read(ROOT / "notebooks" / "training.ipynb", 4)
    for cell in nb.cells:  # local data has another version id; experiments trimmed to stay CPU-friendly
        cell.source = cell.source.replace('V1_VERSION = "f4c62f64ed"', f'V1_VERSION = "{version}"')
        cell.source = cell.source.replace("RUN_E0 = True", "RUN_E0 = False").replace("RUN_P1 = True", "RUN_P1 = False")
        cell.source = cell.source.replace("sample(200, random_state=0)", "sample(40, random_state=0)")
    os.environ.update(IP_PROJECT_DIR=str(drive), ISSUEPILOT_DEVICE="cpu")
    client = NotebookClient(nb, timeout=3600, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}})
    try:
        client.execute()
    finally:
        out = work / "executed.ipynb"
        nbformat.write(nb, out)
        print("executed notebook:", out)
    print("✅ all V2 cells ran. V2 outputs:", sorted(p.name for p in (drive / "v2" / "runs").iterdir()))
    rel = nbformat.read(ROOT / "notebooks" / "release.ipynb", 4)
    for cell in rel.cells:
        cell.source = cell.source.replace('V1_VERSION = "f4c62f64ed"', f'V1_VERSION = "{version}"')
    client = NotebookClient(rel, timeout=3600, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}})
    try:
        client.execute()
    finally:
        nbformat.write(rel, work / "executed_release.ipynb")
        print("executed release notebook:", work / "executed_release.ipynb")
    print("✅ all release cells ran:", sorted(p.name for p in (drive / "v2" / "release").iterdir()))
    if not keep:
        shutil.rmtree(drive)


if __name__ == "__main__":
    main(keep="--keep" in sys.argv)
