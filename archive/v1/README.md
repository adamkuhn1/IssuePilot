# IssuePilot

**Learned triage for GitHub issues.** IssuePilot predicts an issue's **type** (bug / feature /
question) and **priority** (low → critical) from its title and description, reports
calibrated confidence, and abstains when unsure. It is evaluated on repositories it has never
seen. The eventual product is an installable GitHub App. This repository is the research and
ML-engineering phase: data, models, reproducible experiments, and inference packaging.

> **Status (2026-12-12):** the pipeline is implemented and tested end to end on CPU (see
> [What has been tested](#what-has-been-tested)). **No full-scale experiment has been run
> yet, so this README contains no model-quality results.** They will be added from the
> stored run metrics once the GPU experiments in [`EXPERIMENT_PLAN.md`](EXPERIMENT_PLAN.md)
> have run.

| Document | Contents |
|---|---|
| [`IssuePilot_Research.ipynb`](IssuePilot_Research.ipynb) | Colab notebook: collection → dataset → EDA → baselines → transformer experiments → calibration → export |
| [`AUDIT.md`](AUDIT.md) | Audit of the original university project and what was kept or replaced |
| [`EXPERIMENT_PLAN.md`](EXPERIMENT_PLAN.md) | Experiment stages, hypotheses, decision criteria, compute budget |
| [`docs/label_survey.md`](docs/label_survey.md) | Live survey of labels in ~35 candidate repositories (counts and descriptions) |

---

## Quick start (Google Colab)

1. Open `IssuePilot_Research.ipynb` in Colab (upload it, or *File → Open notebook → GitHub*
   once the repo is public). The notebook embeds the `issuepilot` package, so nothing else
   needs to be uploaded.
2. Set *Runtime → Change runtime type* to **T4 GPU**.
3. In 🔑 *Secrets*, add **`GITHUB_TOKEN`** (a classic token with no scopes, or a
   fine-grained token with read-only public access) and enable notebook access. `HF_TOKEN`
   is optional.
4. Keep `RUN_MODE = "smoke"` and choose *Runtime → Run all* (≈ 5–10 min). Artifacts are
   written to `MyDrive/IssuePilot/smoke/`.
5. Set `RUN_MODE = "full"`. Run sections 1–6 once (data collection takes ≈ 40–60 min, mostly
   waiting on the search API's 30 requests/min; it is resumable). Then select experiments
   by name in §7.3.

Once the repository is on GitHub, set `GITHUB_REPO_URL` in the first cell to clone the
package instead of using the embedded copy.

## Local setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q tests/                          # 36 unit tests, ~5 s, offline
python scripts/smoke_test.py              # end-to-end CPU smoke test on synthetic data, ~3 min
export GITHUB_TOKEN=...                   # or: export GITHUB_TOKEN=$(gh auth token)
jupyter lab IssuePilot_Research.ipynb     # RUN_MODE="smoke" runs on CPU in ~3 min
python scripts/build_notebook.py          # regenerate the notebook after editing issuepilot/
```

## Project structure

```
issuepilot/
  env.py          hardware detection, seeding, Colab Secrets, Drive paths, GPU memory release
  repos.py        27 repositories with audited type/priority/severity label mappings
  taxonomy.py     label definitions (type, ordinal priority, severity), conflict rules
  github.py       REST client: rate limits, Retry-After, backoff, ETag cache, rename detection
  collect.py      resumable per-(repo, label, year) collection; creation-time vs post_ fields
  text.py         template/boilerplate stripping, title-marker removal, project-name masking
  dedup.py        exact + MinHash-LSH near-duplicate clustering
  dataset.py      label normalisation, filters, dedup, per-repo caps, 5-way split, versioning
  eda.py          distributions, coverage, data-quality and shortcut audits, plots
  baselines.py    majority, TF-IDF + logistic regression, TF-IDF + linear SVM
  encoding.py     title/body pair encoding, head+tail truncation, dynamic padding, length-grouped batches
  modeling.py     encoder + heads (multiclass, CORAL ordinal), masked multi-task loss, freezing, LoRA
  training.py     training loop: AMP, accumulation, 6 strategies, early stopping, resumable checkpoints
  calibration.py  temperature scaling
  metrics.py      per-class / bootstrap & repo-cluster CIs / ordinal / ECE / risk–coverage metrics
  tracking.py     file-based experiment registry (skip completed runs, results tables)
  experiments.py  named experiment catalogue + T4 compute estimates
  report.py       comparison tables, reliability & coverage plots, error analysis
  export.py       self-contained inference bundle, ONNX export, INT8 dynamic quantisation
  inference.py    standalone predictor: title + body -> structured prediction (torch / ONNX)
  benchmark.py    CPU latency/throughput and backend agreement
  fixtures.py     SYNTHETIC data for offline tests only
scripts/  build_notebook.py, smoke_test.py
tests/    test_units.py
```

---

## Methodology

### 1. Data

**Sources.** Public GitHub issues from 27 repositories across 11 primary languages and
domains ranging from compilers and databases to UI frameworks, ML infrastructure, editors,
and security tooling. Repositories were selected after a live survey of label usage
([`docs/label_survey.md`](docs/label_survey.md)). A repository was included only if its
labels separate issue types clearly and are used often.

**Sampling.** The search API is queried once per (repository, label, calendar year),
2019 → 2026-11, capped at 80 issues per cell (one search page). Per-year caps prevent the class from being
confounded with creation date. That would happen with "newest N per label", where frequent
labels cover months and rare labels cover years. The full configuration has 1,168 cells (146 labels × 8 years), so at most ~1,170
search requests and ~93k issue fetches, which overlap heavily because one issue often has
both a type and a priority label. A stratified cap of 2,500 issues per repository then limits
dominant repositories. The expected size after filtering and deduplication is in the
10k–50k target range. The exact number is reported by the dataset builder
and is not claimed here.

**Collection engineering.** Authenticated requests using Colab Secrets. Primary and
secondary rate limits are handled (sleep until reset, `Retry-After`, exponential backoff
with jitter). Responses are cached with ETags (`304`s are free). Each cell is written
atomically as gzip JSONL on Drive, so an interrupted run resumes cell by cell. Pull requests
are excluded. Renamed repositories are detected: the search API answers 422 for an old name
while REST silently redirects, and the collector raises an error instead of recording 0
issues.

**Leakage control.** Model inputs are the title, body and (optionally) creation-time
metadata only. Everything that happens after creation (labels, state, comments, reactions,
assignees, milestone, close date) is stored under a `post_` prefix and never used as input.
Text cleaning removes shortcuts that reveal the label without describing the issue:

* issue-template scaffolding: HTML comments, issue-form headings, checklists, `_No response_`
* repo-specific boilerplate lines that recur in ≥ 5% of a repository's issues, learned only
  from issues before the temporal cut-off
* type markers in titles (`[Bug]:`, `ENH:`, `feat(x):`, 🐛)
* the repository's own name (`[project]`). In a smoke sample, TF-IDF's top "question" features
  included `zig` and `zig build`, because classes are unevenly distributed across
  repositories.

Code blocks and tracebacks are **kept** (truncated). They are legitimate creation-time
evidence. Bodies are capped at 6,000 characters (head + tail), and empty bodies are kept,
since title-only issues are real.

**De-duplication.** Exact duplicates (normalised text hash) and near-duplicates (MinHash-LSH
over word 3-grams, verified Jaccard ≥ 0.8) are removed *before* splitting, keeping the
earliest issue. Near-duplicate pairs with conflicting labels are counted as a label-noise
estimate.

### 2. Labels

* **Type:** bug / feature / question. Out-of-scope labels (docs, chores, CI) are not mapped.
  Issues carrying two type classes are dropped as ambiguous.
* **Priority** is a maintainer's *scheduling* decision. Each repository's scale is aligned to
  `low < medium < high < critical` using the label descriptions, and every judgement call is
  written next to its mapping in `repos.py`. Conflicting levels resolve to the highest (an
  escalation).
* **Severity** is *technical impact*. Where projects label it separately (microsoft/terminal
  `Severity-*`, Keycloak `severity/*`, aspnetcore `severity-*`, MetaMask `Sev*`), it is stored
  and cross-tabulated against priority, never used as a priority target.
* **Missing ≠ low.** An unlabelled issue has *unknown* priority (`None`, masked from the
  loss). Repositories whose priority labels are one-sided are excluded from priority
  training. For example, Zulip has ~1,950 "high" and 13 "low"; training on it would teach
  "this repo ⇒ high".
* **No synthetic labels.** No keyword rules or LLMs generate ground truth. If priority data
  turns out to be insufficient, that is reported as a limitation.

### 3. Splits

| Split | Content | Measures |
|---|---|---|
| `train` / `val` / `test_iid` | Seen repositories, before 2025-07-01, 80/10/10 stratified by repo × labels | In-distribution performance. `val` alone is used for early stopping, model selection, calibration and abstention thresholds. |
| `test_temporal` | Seen repositories, created on or after 2025-07-01 | Drift over time |
| `test_unseen_repo` | All issues of ray-project/ray, microsoft/terminal, hashicorp/terraform, ClickHouse/ClickHouse | Generalisation to new installations. Two of these four have priority labels. |

The dataset version is a hash of the data config, issue ids, labels and splits. Every run id
contains it.

### 4. Models

* **Baselines:** majority class; TF-IDF (word 1–2-grams + char 3–5-grams) with logistic
  regression or linear SVM, class-balanced, C chosen on `val`.
* **Transformers:** DistilBERT, BERT-base, RoBERTa-base, DeBERTa-v3-base. Input is the pair
  `[CLS] title [SEP] body [SEP]` with a reserved title budget and head+tail truncation of the
  body, mean pooling, and one head per task.
* **Training strategies:** untrained head (sanity floor), frozen encoder (linear probe on
  cached embeddings), partial freezing (bottom N layers + embeddings), full fine-tuning,
  gradual unfreezing (ULMFiT), and LoRA (PEFT, on attention query/value).
* **Priority:** Architecture A uses independent models. Architecture B is multi-task: a
  shared encoder, with each task's loss computed only over issues that have that label, and
  configurable task weights. Heads are either multiclass softmax or **CORAL** ordinal (K−1
  rank-consistent cumulative logits).
* **Optimisation:** AdamW (no decay on bias/LayerNorm), warmup + linear decay, gradient
  clipping, class-weighted loss (inverse frequency^0.5), early stopping on validation
  macro-F1, fp16/bf16 autocast with loss scaling, gradient accumulation, dynamic padding
  with length-grouped batches.

### 5. Evaluation

For every run and every evaluation split, `metrics.json` stores:

* accuracy, macro-F1 and weighted F1, each with a bootstrap 95% CI (and a repository-cluster
  CI for multi-repo splits)
* per-class precision/recall/F1, confusion matrix, per-repository macro-F1
* ECE / MCE / NLL / Brier before and after temperature scaling, with reliability-diagram data
* risk–coverage curve, AURC, accuracy at fixed coverage, and abstention thresholds chosen on
  `val`
* for priority: MAE in levels, quadratic-weighted kappa, high-priority miss rate and
  precision, under-prioritisation rate
* training/validation loss per epoch, training time, total and trainable parameters, peak
  GPU memory, evaluation latency
* raw logits for every split (`predictions.npz`), so analysis can be redone without retraining

Inference is benchmarked separately on CPU: PyTorch fp32 vs ONNX fp32 vs ONNX INT8, measuring
p50/p95 latency at batch 1, throughput, size, and prediction agreement.

### 6. Reproducibility and Colab engineering

* Run id = `name__hash(config + data_version)`. Re-running a completed config is skipped.
* Resumable checkpoints (trainable weights, AdamW, scheduler, GradScaler, RNG states,
  position within the epoch) are written to local disk, then moved atomically to Drive.
  After a disconnect, rerunning the same cell resumes training. Only ever-trainable
  parameters are saved, so frozen and LoRA runs store only a few MB.
* Tokenisation and frozen-encoder features are cached on Drive.
* GPU memory is released after each run, and hardware is auto-detected (fp16 on T4, bf16 on
  Ampere+, CPU fallback).
* Library versions are pinned (`requirements.txt`). On Colab, only version-sensitive packages
  are installed, and the preinstalled CUDA build of torch is kept.

### Approximate compute (T4, planning estimates, not measurements)

| Run type | Est. time | Notes |
|---|---|---|
| Data collection (full) | 40–60 min, once | bounded by the search API's 30 requests/min |
| Baselines | 2–10 min | CPU |
| DistilBERT full FT, 4 epochs, ~25k issues | ~20 min | effective batch 32, fp16 |
| BERT / RoBERTa full FT | ~35–40 min | |
| DeBERTa-v3 full FT | ~70 min | most expensive; checkpoint with AdamW ≈ 2.2 GB |
| LoRA | ~80% of full FT time | backward still traverses all layers; tiny checkpoints |
| Frozen linear probe | ~2 min | one encoding pass, then head epochs on cached features |
| Whole catalogue (26 runs) | ~11 h | spread over several sessions; see `EXPERIMENT_PLAN.md` |

---

## What has been tested

**Executed locally (CPU, macOS arm64, Python 3.12, versions as pinned):**

* `pytest tests/` — 36 unit tests: text cleaning, label resolution, registry consistency,
  dedup, CORAL math, masked multi-task loss, class weights, ECE, ordinal and selective
  metrics, temperature scaling, the GitHub client against mocked rate-limit / 5xx / 304 /
  422 responses, PR filtering, and split/leakage properties of the dataset builder.
* `scripts/smoke_test.py` on **synthetic** data with tiny random models (9 checks):
  * all six strategies, and all four architecture families (BERT, DistilBERT, RoBERTa,
    DeBERTa-v2 code paths) × full / LoRA / partial
  * multi-task + CORAL + metadata
  * a simulated mid-training interruption with resume from the checkpoint
  * skipping of completed runs
  * export; ONNX parity with PyTorch (max probability difference < 1e-3); INT8
  * benchmark and reporting
* **Real GitHub API:** smoke collection of 3 repositories (38 cells, 458 issues). This
  exercised pagination, a proactive search-rate-limit sleep, and resume: the second pass
  skipped all cells in 0.0 s.
* **The notebook itself**, executed top to bottom with `nbclient` in smoke mode, from an
  empty directory (testing the embedded package path), on real data. It completed in 152 s:
  real `distilbert-base-uncased` training on CPU, calibration, error analysis, export, ONNX,
  INT8 and benchmark.
* One engineering measurement (latency only; accuracy depends on training): exported
  DistilBERT, max_length 256, 4 CPU threads, Apple-silicon laptop, batch 1:

  | backend | p50 latency | size |
  |---|---|---|
  | PyTorch fp32 | 26 ms | 253 MB |
  | ONNX fp32 | 36 ms | 253 MB |
  | ONNX INT8 | 14 ms | 64 MB |

  INT8 agreed with fp32 on 98.4% of type predictions in that run. ONNX fp32 being slower than
  PyTorch is specific to this ARM machine. Re-measure on the deployment target.

**Not yet executed (requires a Colab GPU and the full dataset):** full data collection, every
catalogue experiment, all comparisons, calibration and abstention results at scale, and
error analysis of real models. The smoke-mode metrics come from 1 epoch on ~100 issues; they
show only that the pipeline runs and are not results.

## Related work and datasets

* **NLBSE tool competitions (2022–2024)** — issue report classification
  (bug / enhancement / question) on GitHub issues. Kallis et al., *The NLBSE'22 Tool
  Competition* (DOI 10.1145/3528588.3528664); 2023 edition with ~1.4M issues
  (DOI 10.1109/NLBSE59153.2023.00007); 2024 edition with 3,000 issues from 5 projects.
  Labels come from GitHub labels, with the same noise caveats as ours. A candidate for
  external validation of the type model, after checking for overlap with our repositories.
* **Ticket Tagger** (Kallis et al., ICSME 2019) — the fastText baseline of NLBSE'22.
* **Izadi, Akbari & Heydarnoori**, *Predicting the objective and priority of issue reports in
  software repositories*, Empirical Software Engineering 27(2), 2022 (arXiv:2012.10951). The
  closest prior work: bug / enhancement / support and **High/Low** priority from GitHub labels.
  It reports 82% accuracy for type with fine-tuned RoBERTa and 75% for priority with random
  forest. The data is on Zenodo. Our design differs in using a 4-level ordinal scale aligned
  per repository, masking missing labels instead of treating them as low, and holding out
  entire repositories and time periods.
* **Montgomery, Lüders & Maalej**, *An Alternative Issue Tracking Dataset of Public Jira
  Repositories*, MSR 2022 (arXiv:2201.08368). 16 public Jira instances, 2.7M issues, with
  native priority fields. The largest public priority source, but Jira priorities and
  vocabulary differ from GitHub; a possible pretraining or transfer source.
* **Bugzilla datasets** (Eclipse/Mozilla; Lamkanfi et al., MSR 2013) have explicit priority
  (P1–P5) *and* severity fields, and are the classic priority-prediction benchmark (e.g. Tian
  et al., DRONE, 2013). Not GitHub, and from a different era.
* **Label noise:** Herzig, Just & Zeller, *It's not a bug, it's a feature*, ICSE 2013.
* **Methods:** Sun et al. 2019 (head+tail truncation); Howard & Ruder 2018 (ULMFiT, gradual
  unfreezing); Hu et al. 2021 (LoRA); Cao, Mirjalili & Raschka 2020 (CORAL, Pattern
  Recognition Letters 140); Guo et al. 2017 (temperature scaling); Geifman & El-Yaniv 2017
  (selective classification).

## Known limitations

* Labels are the maintainers' *current* labels, and bodies are the *current* text. The API
  does not provide the state at triage time, and bodies can be edited after creation.
* Priority semantics differ between projects, and the alignment is a judgement call.
  Priority is mostly assigned to bugs (type and priority are correlated). Expect weak
  cross-repository transfer for priority.
* Only labelled issues are visible. Unlabelled issues may differ systematically (selection
  bias).
* `author_association` reflects collection time, not creation time.
* Masking the project name does not catch aliases (e.g. `st.` for Streamlit). The TF-IDF
  feature audit in §6 of the notebook is the check for residual shortcuts.
* The search API returns at most 1,000 results per query. Per-year cells stay far below
  that, but a cap above 1,000 would silently truncate.

## Roadmap

1. Run the experiment plan; publish results tables generated from `runs/`.
2. Duplicate and similar-issue retrieval (sentence embeddings + ANN index; evaluated on
   `post_state_reason == "duplicate"` links).
3. Serving: FastAPI service around `IssuePilotPredictor` (ONNX INT8 on CPU), with model
   version and calibration metadata in every response.
4. GitHub App: webhook on `issues.opened`, suggestions as labels or comments with
   confidence, abstention, and a maintainer feedback loop.
