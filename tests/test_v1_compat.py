"""V2 must read the v1 Google Drive data and reproduce v1 preprocessing exactly, so nothing
needs to be re-collected and completed runs stay valid. The archived v1 code runs in a
separate process (both packages are called `issuepilot`)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd

from issuepilot.dataset import DataConfig, build_dataset, load_dataset
from tests.fixtures import make_synthetic_raw

ROOT = Path(__file__).resolve().parents[1]
V1_SCRIPT = """
import sys
from issuepilot.config import DataConfig
from issuepilot.dataset import build_dataset, save_processed
from issuepilot.fixtures import make_synthetic_raw
raw, specs = make_synthetic_raw(n_per_repo=160, seed=0)
cfg = DataConfig(unseen_repos=("synthetic/delta",), temporal_cutoff="2026-01-01", max_per_repo=120)
df, report = build_dataset(raw, specs, cfg)
print(save_processed(df, report, sys.argv[1]))
"""


def test_v2_reproduces_v1_dataset_and_reads_v1_files(tmp_path):
    proc = subprocess.run([sys.executable, "-c", V1_SCRIPT, str(tmp_path)], cwd=ROOT / "archive" / "v1",
                          capture_output=True, text=True, env={"PYTHONPATH": str(ROOT / "archive" / "v1"), "PATH": ""})
    assert proc.returncode == 0, proc.stderr[-2000:]
    v1_version = proc.stdout.strip().splitlines()[-1]

    raw, specs = make_synthetic_raw(n_per_repo=160, seed=0)
    cfg = DataConfig(unseen_repos=("synthetic/delta",), temporal_cutoff="2026-01-01", max_per_repo=120)
    v2_df, v2_report = build_dataset(raw, specs, cfg)
    assert v2_report["data_version"] == v1_version                  # same hash -> same Drive paths

    v1_df, v1_report = load_dataset(tmp_path)                       # reads v1 LATEST/parquet/report
    assert v1_report["data_version"] == v1_version and "split_v2" in v1_df
    cols = ["issue_uid", "title_clean", "body_clean", "type_label", "priority_label", "split", "type_id", "priority_id"]
    pd.testing.assert_frame_equal(v1_df[cols].reset_index(drop=True), v2_df[cols].reset_index(drop=True),
                                  check_dtype=False)  # parquet round-trip changes string dtype only
    assert v1_report["boilerplate"] == v2_report["boilerplate"]
