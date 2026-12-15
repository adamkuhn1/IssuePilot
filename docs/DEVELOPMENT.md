# Development

## Setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt       # on Linux add --extra-index-url https://download.pytorch.org/whl/cpu
pytest -q
ruff check .
```

There are three dependency files:

| file | what it is for |
|---|---|
| `requirements.txt` | Everything (training, export, tests, lint), pinned to the versions tested together. CPU PyTorch is enough. |
| `action/requirements.txt` | What the Action installs on a runner: ONNX Runtime, `tokenizers`, NumPy, PyYAML and `requests`, pinned by hash for Linux x86-64. Generated from `action/requirements.in` (command in its header). |
| `pyproject.toml` | Package metadata and tool settings. `pip install .` installs the inference-only package (`issuepilot.predict`); the `train` and `dev` extras list the rest, unpinned. |

## Tests

| level | what | how |
|---|---|---|
| unit and integration | text cleaning, tokenization parity between training and serving, training on a tiny model, ONNX export and the release gate, every Action decision rule, bundle verification, hostile input | `pytest -q` (about a minute; synthetic data and a tiny random model, downloaded once) |
| simulated end to end | `action/triage.py`'s `main()` with a real event file and step-summary file, talking over HTTP to a local server that imitates the GitHub REST API | `tests/test_end_to_end.py` |
| live | the published Action and model on a real repository and runner | [LIVE_TEST.md](LIVE_TEST.md), done by hand with `gh` |

CI (`.github/workflows/tests.yml`) runs three jobs on every push and pull request: `ruff check`, the full test
suite, and the Action tests (`test_action.py`, `test_end_to_end.py`) in an environment that has exactly
`action/requirements.txt` plus pytest. That last job keeps serving from depending on PyTorch or pandas.

The Action tests use `tests/data/tiny-release.tar.gz`, a 0.3 MB release asset built by the real pipeline from
the tiny synthetic model. After a change to the bundle format, rebuild it with
`python scripts/make_test_asset.py`; `tests/test_release.py` fails until you do.

## Reproducing results

**Without Google Drive** (anyone):

```bash
python scripts/evaluate_release.py
```

This downloads release `model-v2.0.0`, checks its SHA-256 against the value pinned in `action/action.yml`, and
scores it on the 227 fresh-repository issues in `artifacts/realworld/`. It reproduces the published numbers
exactly: macro-F1 0.721, accuracy 74.9%. It takes about a minute on a laptop CPU.

To re-collect the fresh-repository set from the GitHub API (read-only calls, fixed seed), run
`GITHUB_TOKEN=$(gh auth token) python scripts/collect_realworld.py`.

**Training and the release pipeline** need the 52,415-issue dataset, which lives on the author's Google Drive
and is not redistributed (see [LICENSING.md](LICENSING.md)). It was collected with `issuepilot/collect.py`.

| notebook | what it does | runtime |
|---|---|---|
| `notebooks/training.ipynb` | restore the dataset, baselines, train the shipped recipe, development metrics, the one-time final test | Colab GPU: training ~10 min on a T4, TF-IDF baseline ~5 min |
| `notebooks/release.ipynb` | thresholds on development data, ONNX export and release gate, release asset, CPU benchmark, fresh-repository evaluation, release report | Colab CPU, ~20 min |

Open a notebook in Colab and choose Runtime → Run all. Each notebook clones this repository at `REF`, which is pinned to
`41c3db7`, the commit both notebooks were verified at (any branch, tag or commit works). It installs four pinned
packages on top of Colab's own. `SMOKE_TEST = True` runs every cell on a small sample and writes to separate folders. Data paths
default to `MyDrive/IssuePilot/full/` (override with `IP_PROJECT_DIR`). Completed runs are loaded from Drive,
and an interrupted run resumes from its checkpoint.

`python scripts/check_notebooks.py` runs both notebooks, every cell, on a laptop CPU against a synthetic
stand-in for the Drive data, with a tiny model in place of DistilBERT (about two minutes). It checks that the
cells run and write their outputs; the scores mean nothing.

The research experiments that are not part of the shipped recipe (RESEARCH.md §4–6) are in the code at commit
[`aa4dc49`](https://github.com/adamkuhn1/IssuePilot/tree/aa4dc49).

## Publishing a model release

1. Run `notebooks/release.ipynb`. It writes `issuepilot-model.tar.gz`, `issuepilot-model.tar.gz.sha256` and
   `release_report.md` to `MyDrive/IssuePilot/full/v2/release/`.
2. Check the file: `shasum -a 256 issuepilot-model.tar.gz`.
3. Publish it:
   `gh release create <tag> issuepilot-model.tar.gz --title "IssuePilot model <tag>" --notes-file release_report.md`.
4. Pin it: `python scripts/set_model_release.py https://github.com/adamkuhn1/IssuePilot/releases/download/<tag>/issuepilot-model.tar.gz <sha256>`.
   Commit and push. Users pin the new commit SHA in `uses:`.
5. Repeat the live checks in [LIVE_TEST.md](LIVE_TEST.md).

## Layout

```
action/              the GitHub Action: action.yml, triage.py (event handling, decision rules, GitHub API),
                     hash-locked requirements, example workflow and label config
issuepilot/
  repos.py           the 27 repositories and how their labels map to bug / feature / question
  collect.py         GitHub API collection (read only)
  text.py            issue cleaning, shared by training and serving
  dataset.py         de-duplication, splits, dataset versions
  baselines.py       majority class and TF-IDF + logistic regression
  model.py, train.py DistilBERT classifier; training loop with checkpoints, resume and the final-test guard
  evaluate.py        metrics, temperature scaling, abstention thresholds
  release.py         threshold choice on development data, fresh-repository evaluation
  export.py          ONNX export, verification against PyTorch, release packaging
  predict.py         inference with ONNX Runtime and tokenizers only (what the Action imports)
notebooks/           training.ipynb, release.ipynb (Colab)
scripts/             evaluate_release, collect_realworld, set_model_release, make_test_asset, check_notebooks
tests/               unit, training, export/release, Action and simulated end-to-end tests; data/ holds the test asset
artifacts/realworld/ the fresh-repository evaluation set and how it was collected
docs/                architecture, research, live test, label survey, licensing
```
