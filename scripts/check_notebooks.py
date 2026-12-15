"""Run notebooks/training.ipynb and then notebooks/release.ipynb, every cell, on a laptop CPU.

The "Google Drive" is a temporary folder holding a SYNTHETIC dataset built with the current
dataset code (tests/fixtures.py), with repositories renamed onto the real val_repo / dev_unseen /
test_final roles. The recipe's model is swapped for a tiny random one. This checks that the
notebooks run and write their outputs; every score they print is meaningless. About 2 minutes.

    python scripts/check_notebooks.py [--keep]
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from issuepilot.dataset import save_processed  # noqa: E402
from issuepilot.repos import DEV_UNSEEN_REPOS, FINAL_TEST_REPOS, VAL_REPOS  # noqa: E402
from tests.fixtures import TINY_MODEL, make_synthetic_dataset  # noqa: E402

ROLES = {"synthetic/beta": VAL_REPOS[0], "synthetic/delta": DEV_UNSEEN_REPOS[0], "synthetic/gamma": FINAL_TEST_REPOS[0]}
REAL_DATA = '"f4c62f64ed"'
REAL_RECIPE = "TrainConfig(CHOSEN, lr=5e-5, epochs=4, label_set_masking=True)"
TINY_RECIPE = (f'TrainConfig(CHOSEN, lr=1e-3, epochs=2, label_set_masking=True, model_name="{TINY_MODEL}", '
               "max_length=64, title_max_tokens=16)")


def fake_drive(drive: Path) -> str:
    df, report, *_ = make_synthetic_dataset()
    df = df.drop(columns="split_v2")
    df["repo"] = df["repo"].replace(ROLES)
    report["boilerplate"] = {ROLES.get(k, k): v for k, v in report["boilerplate"].items()}
    return save_processed(df, report, drive / "data" / "processed")


def run(name: str, version: str, work: Path) -> None:
    nb = nbformat.read(ROOT / "notebooks" / f"{name}.ipynb", 4)
    text = "".join(c.source for c in nb.cells)
    assert REAL_DATA in text and (name != "training" or REAL_RECIPE in text), f"{name}: check patterns are stale"
    for cell in nb.cells:
        cell.source = cell.source.replace(REAL_DATA, f'"{version}"').replace(REAL_RECIPE, TINY_RECIPE)
    client = NotebookClient(nb, timeout=1800, kernel_name="python3",
                            resources={"metadata": {"path": str(ROOT / "notebooks")}})
    try:
        client.execute()
    finally:
        nbformat.write(nb, work / f"{name}.executed.ipynb")
    print(f"✓ {name}.ipynb: all {len(nb.cells)} cells ran")


def main(keep: bool) -> None:
    work = Path(tempfile.mkdtemp(prefix="issuepilot_nb_"))
    drive = work / "drive"
    os.environ.update(IP_PROJECT_DIR=str(drive), ISSUEPILOT_DEVICE="cpu")
    try:
        version = fake_drive(drive)
        run("training", version, work)
        run("release", version, work)
        rel = drive / "v2" / "release"
        for f in ("issuepilot-model.tar.gz", "issuepilot-model.tar.gz.sha256", "benchmark.csv",
                  "realworld_predictions.csv", "release_report.md"):
            assert (rel / f).exists(), f"release.ipynb did not write {f}"
        print("✓ release outputs:", sorted(p.name for p in rel.iterdir()))
    finally:
        if keep:
            print("kept:", work)
        else:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main(keep="--keep" in sys.argv)
