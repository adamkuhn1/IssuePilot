"""Generate IssuePilot_Research.ipynb.

The notebook is generated (not hand-edited) so that:
* its narrative and code live in reviewable Python source, and
* it embeds an exact, hash-stamped copy of the `issuepilot/` package. Opening the notebook
  in a clean Colab runtime is enough — nothing needs to be uploaded or reconstructed.
  (If the repo is pushed to GitHub, the bootstrap cell can clone it instead.)

    python scripts/build_notebook.py
"""
from __future__ import annotations

import base64
import hashlib
import io
import tarfile
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "issuepilot"
OUT = ROOT / "IssuePilot_Research.ipynb"

COLAB_PINS = ["transformers==5.27.1", "peft==0.22.0", "accelerate==1.16.0", "safetensors==0.8.0",
              "sentencepiece==0.2.3", "onnx==1.23.2", "onnxruntime==1.32.0", "onnxscript==0.7.2"]


def package_payload() -> tuple[str, str]:
    buf = io.BytesIO()
    files = sorted(p for p in PKG.rglob("*.py"))
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=9) as tar:
        for f in files:
            info = tar.gettarinfo(str(f), arcname=str(f.relative_to(ROOT)))
            info.mtime, info.uid, info.gid, info.uname, info.gname = 0, 0, 0, "", ""
            with open(f, "rb") as fh:
                tar.addfile(info, fh)
    raw = buf.getvalue()
    h = hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()[:12]
    return base64.b64encode(raw).decode(), h


def md(s: str):
    return nbf.v4.new_markdown_cell(s.strip("\n"))


def code(s: str, form: bool = False):
    c = nbf.v4.new_code_cell(s.strip("\n"))
    if form:
        c.metadata["cellView"] = "form"
    return c


def build() -> None:
    payload, pkg_hash = package_payload()
    pins = " ".join(f'"{p}"' for p in COLAB_PINS)
    cells = []

    # =====================================================================================
    cells += [md(r"""
# IssuePilot — Research Notebook

**Goal:** learn to triage GitHub issues — *type* (bug / feature / question) and *priority* (low → critical) —
from real issues across ~27 open-source repositories, with credible evaluation (unseen repositories, temporal
holdout), calibrated confidence, and the option to abstain.

This notebook is the experimental front-end of the `issuepilot` package. Every step is resumable and cached on
Google Drive, so you can stop at any point and continue later without re-downloading, re-processing, or re-training.

| Section | What happens | Typical cost |
|---|---|---|
| 1. Setup | install pinned deps, load package, detect GPU, mount Drive | 1–2 min |
| 2. Audit recap | why the original project needed a redesign | — |
| 3. Data collection | GitHub search API, rate-limited, resumable | smoke ≈ 2 min · full ≈ 40–60 min (once) |
| 4. Dataset | label normalisation, template stripping, dedup, splits | < 2 min |
| 5. EDA | distributions, coverage, data quality, shortcut audit | < 1 min |
| 6. Baselines | majority, TF-IDF + LR / SVM (CPU) | 2–10 min |
| 7. Transformer experiments | select by name; each run skipped if already completed | see estimates |
| 8. Results & error analysis | tables, calibration, coverage curves, mistakes | — |
| 9. Deployment prep | export bundle, ONNX, INT8, inference + CPU benchmark | 2–5 min |

### How to run
1. `Runtime → Change runtime type → T4 GPU` (CPU works for smoke mode, just slower).
2. Add a GitHub token: left sidebar 🔑 **Secrets** → name `GITHUB_TOKEN` (a classic token with *no scopes* or a
   fine-grained token with public-repo read access is enough) → enable *Notebook access*. Optionally add `HF_TOKEN`.
3. Leave `RUN_MODE = "smoke"` for the first run and choose `Runtime → Run all`.
4. Switch to `RUN_MODE = "full"`, then run sections 3–6 once, and select experiments in section 7.

> **Honesty rule.** Smoke mode uses a tiny sample and 1 epoch on 800 issues: its numbers only prove that the
> pipeline works and must not be reported as results. If no GitHub token is available, smoke mode falls back to a
> clearly labelled **synthetic** fixture.
"""),
              md(r"""
## 1. Setup

### 1.1 Run mode
`smoke` — tiny real sample (3 repos, 2 years, ≤15 issues per label-year), 1 short training run, export.
`full` — full registry (27 repos, 2019 → 2026-11), experiments chosen by name in section 7.
"""),
              code(r"""
RUN_MODE = "smoke"  #@param ["smoke", "full"]
SEED = 42
GITHUB_REPO_URL = ""  #@param {type:"string"}
# ^ optional: once this project is pushed to GitHub, put its URL here to clone the package instead of
#   using the copy embedded in this notebook.
""", form=True),
              md(r"""
### 1.2 Dependencies and the `issuepilot` package
Colab already ships compatible `torch`, `numpy`, `pandas`, `scikit-learn`, `matplotlib`, and `pyarrow`.
Re-installing those would force a runtime restart and could break the CUDA build of PyTorch, so only the
version-sensitive libraries are pinned and installed. `requirements.txt` pins *every* package for local use.

The package source is embedded below (compressed, hash-stamped). The bootstrap cell prefers, in order:
a local checkout next to the notebook → `GITHUB_REPO_URL` → the embedded copy.
"""),
              code(f"""
#@title Embedded `issuepilot` package (auto-generated by scripts/build_notebook.py — do not edit)
ISSUEPILOT_PKG_HASH = "{pkg_hash}"
ISSUEPILOT_PKG_B64 = "{payload}"
""", form=True),
              code(rf"""
import os, sys, subprocess, importlib, base64, io, tarfile, hashlib
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ
if IN_COLAB:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", {pins}], check=True)

def _pkg_hash(root: Path) -> str:
    files = sorted((root / "issuepilot").rglob("*.py"))
    return hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()[:12]

def bootstrap_package() -> str:
    here = Path.cwd()
    if (here / "issuepilot" / "__init__.py").exists():                      # 1. local checkout
        if _pkg_hash(here) != ISSUEPILOT_PKG_HASH:
            print("ℹ local issuepilot/ differs from the embedded copy (edited since the notebook was built) — using local.")
        sys.path.insert(0, str(here)); return f"local checkout ({{here}})"
    if GITHUB_REPO_URL:                                                       # 2. git clone
        dest = Path("/content/IssuePilot") if IN_COLAB else here / "IssuePilot_clone"
        if not dest.exists():
            subprocess.run(["git", "clone", "--depth", "1", GITHUB_REPO_URL, str(dest)], check=True)
        sys.path.insert(0, str(dest)); return f"git clone of {{GITHUB_REPO_URL}}"
    dest = Path("/content/issuepilot_embedded") if IN_COLAB else here / ".issuepilot_embedded"   # 3. embedded
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(ISSUEPILOT_PKG_B64)), mode="r:gz") as tar:
        tar.extractall(dest, filter="data")
    assert _pkg_hash(dest) == ISSUEPILOT_PKG_HASH, "embedded package corrupted"
    sys.path.insert(0, str(dest)); return f"embedded copy (hash {{ISSUEPILOT_PKG_HASH}})"

source = bootstrap_package()
for m in [m for m in list(sys.modules) if m.startswith("issuepilot")]:
    del sys.modules[m]
import issuepilot
print("issuepilot", issuepilot.__version__, "from", source)
"""),
              code(r"""
import warnings, json, time
warnings.filterwarnings("ignore", category=FutureWarning)
import numpy as np, pandas as pd, torch, transformers, sklearn
import matplotlib.pyplot as plt
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 80)
transformers.logging.set_verbosity_error()   # hide "UNEXPECTED key" load reports (pretraining heads we do not use)

from issuepilot.env import detect_hardware, set_seed, default_paths, get_secret, in_colab
from issuepilot import taxonomy, eda
from issuepilot.repos import REGISTRY, BY_NAME, SMOKE_REPOS, DEFAULT_UNSEEN_REPOS, get_specs
from issuepilot.config import CollectionConfig, DataConfig, TrainConfig
from issuepilot.github import GitHubClient
from issuepilot.collect import Collector, load_raw, load_repo_metadata
from issuepilot.dataset import build_dataset, save_processed, load_processed, split_summary
from issuepilot.baselines import run_baselines, top_features
from issuepilot.experiments import catalogue, describe, smoke_config, estimate_minutes, DOCUMENTED_DIFFERENCES
from issuepilot.training import run_experiment
from issuepilot.tracking import Registry
from issuepilot import report

hw = detect_hardware()
print(hw.summary())
print(f"torch {torch.__version__} | transformers {transformers.__version__} | scikit-learn {sklearn.__version__} | python {hw.python}")
if hw.device != "cuda" and RUN_MODE == "full":
    print("⚠ No GPU detected: full-mode transformer experiments would take many hours on CPU.")
if hf := get_secret("HF_TOKEN"):
    os.environ["HF_TOKEN"] = hf   # optional: avoids anonymous Hub rate limits
set_seed(SEED)

# Persistent storage: Google Drive in Colab (survives runtime resets); ./artifacts locally.
# Smoke and full mode are kept apart so a smoke run can never contaminate full results.
paths = default_paths(os.environ.get("IP_PROJECT_DIR"))
from issuepilot.env import Paths
paths = Paths(paths.root / RUN_MODE).make()
print("artifacts →", paths.root)
"""),

              # ============================================================================
              md(r"""
## 2. Audit recap (full analysis in `AUDIT.md`)

The original notebook reached **0.83 accuracy / 0.83 macro-F1 on 108 test issues**. That number is not a reliable
estimate of real-world performance:

* **One repository** (pandas), 539 closed issues → nothing can be said about other projects.
* **Template leakage.** pandas issue templates differ per type; residual template text ("INSTALLED VERSIONS",
  "Feature Type") identifies the class. The model can learn *which form was used*, not *what the issue says*.
* **No validation split.** Hyper-parameters (100 → 200 issues/class, 10 epochs) were chosen while watching the
  test score; training loss fell to 0.06 (memorisation), with no early stopping.
* **Tiny, noisy test set.** With n = 108 the 95% CI of accuracy is roughly ±7 points.
* **Reproducibility.** The code says `distilbert-base-uncased` but the saved output shows `bert-base-uncased`
  weights being loaded — reported numbers may come from a different model than the code.
* **Priority was keyword rules** ("crash" → High), never evaluated against ground truth.
* **Uncalibrated confidence:** the 0.60 "manual review" threshold was arbitrary.

**Kept:** the three-class type taxonomy, transformer fine-tuning with class-weighted loss, mean pooling, the idea of
abstaining. **Replaced:** data collection, preprocessing, splits, evaluation, priority model, persistence.
"""),

              # ============================================================================
              md(r"""
## 3. Data collection

### Sampling design
For every repository in the registry and every **label** we map, we query the GitHub search API once per
**calendar year** with a per-cell cap:

`repo:OWNER/NAME is:issue label:"LABEL" created:YYYY-01-01..YYYY-12-31`

*Why per year?* If we simply took the newest N issues per label, frequent labels (bugs) would cover a few months
and rare ones (questions) several years — creation date would become a proxy for the class, and a temporal test
set would be dominated by one class.

### Engineering
* **Pagination** via `page`/`per_page`; **rate limits**: the client reads `X-RateLimit-*`, sleeps until reset,
  honours `Retry-After`, and backs off exponentially on 5xx/network errors. The search API allows 30 requests/min.
* **Caching / resume:** each (repo, label, year) cell is written atomically to Drive as gzip JSONL; finished cells
  are skipped on re-run. HTTP responses are cached with ETags (a `304 Not Modified` is free).
* **Pull requests excluded** (`is:issue`, and any item with a `pull_request` key is dropped).
* **Leakage guard:** only creation-time fields are kept as candidate inputs. Everything that happens later
  (labels, state, comments, reactions, assignees, milestone) is stored with a `post_` prefix and is never fed to a model.
* **Credentials** come from Colab Secrets (`GITHUB_TOKEN`) — never from code.

### Label mappings
`issuepilot/repos.py` holds an explicit, audited mapping per repository (verified against each repo's label list
and label *descriptions*). Priority scales are aligned to `low < medium < high < critical`; each judgement call is
written next to the mapping. Repositories whose priority labels are one-sided (e.g. Zulip: ~1,950 "high", 13 "low")
are excluded from priority training — otherwise the model would learn "this repo ⇒ high".
"""),
              code(r"""
reg_df = pd.DataFrame([{"repo": r.name, "language": r.language, "domain": r.domain,
                        "type_classes": ",".join(r.type_labels), "priority_usable": r.priority_usable,
                        "priority_levels": ",".join(r.priority_labels) if r.priority_usable else "",
                        "severity_labels": bool(r.severity_labels), "unseen_holdout": r.name in DEFAULT_UNSEEN_REPOS}
                       for r in REGISTRY])
print(f"{len(reg_df)} repositories, {reg_df.priority_usable.sum()} with a usable priority scale, "
      f"{reg_df.language.nunique()} primary languages")
reg_df
"""),
              code(r"""
if RUN_MODE == "smoke":
    COLLECTION = CollectionConfig(repos=tuple(SMOKE_REPOS), start_year=2024, end_date="2025-12-31", per_cell_cap=15)
else:
    COLLECTION = CollectionConfig()  # full registry, 2019 → 2026-11-30, ≤80 issues per (repo, label, year)

specs = get_specs(list(COLLECTION.repos) if COLLECTION.repos else None)
n_cells = sum(len(s.labels_to_collect()) for s in specs) * (int(COLLECTION.end_date[:4]) - COLLECTION.start_year + 1)
pages_per_cell = -(-COLLECTION.per_cell_cap // 100)
print(f"{len(specs)} repos, {n_cells} (repo,label,year) cells; worst case ≈ {n_cells * pages_per_cell / 30:.0f} min "
      "at the search API's 30 requests/min (cached cells are skipped)")

GITHUB_TOKEN = get_secret("GITHUB_TOKEN")
USE_SYNTHETIC = False
if GITHUB_TOKEN is None:
    if RUN_MODE == "full":
        raise RuntimeError("Add a GITHUB_TOKEN Colab secret (see the top of the notebook).")
    print("⚠ No GITHUB_TOKEN found → smoke mode will use the SYNTHETIC fixture. Numbers will be meaningless.")
    USE_SYNTHETIC = True
"""),
              code(r"""
if not USE_SYNTHETIC:
    client = GitHubClient(GITHUB_TOKEN, cache_dir=paths.raw.parent / "http_cache")
    print("rate limits:", client.rate_limit())
    collector = Collector(client, paths.raw, start_year=COLLECTION.start_year, end_date=COLLECTION.end_date,
                          per_cell_cap=COLLECTION.per_cell_cap)
    t0 = time.time()
    collection_report = collector.collect(specs)
    print(f"collection finished in {(time.time() - t0) / 60:.1f} min; client stats: {client.stats}")
    raw = load_raw(paths.raw, repos=[s.name for s in specs])
    repo_meta = load_repo_metadata(paths.raw)
    label_specs = BY_NAME
else:
    from issuepilot.fixtures import make_synthetic_raw, SYNTHETIC_UNSEEN
    raw, label_specs = make_synthetic_raw()
    repo_meta = {}
print(f"raw issues: {len(raw):,} from {raw['repo'].nunique()} repos")
"""),

              # ============================================================================
              md(r"""
## 4. Dataset construction

`build_dataset` (see `issuepilot/dataset.py`) applies, in order:

1. **Bot filter** — automated reports (CI flake trackers, dependency bots) are trivially classifiable and inflate scores.
2. **Label normalisation** — issue type (conflicting type labels ⇒ dropped as ambiguous), priority (conflicts ⇒ highest
   level; only repos with usable scales), severity (stored separately, *never* used as priority). **A missing label
   is unknown, not "low"**: it is stored as `None` and masked out of that task's loss.
3. **Text cleaning** — strips issue-template scaffolding: HTML comments, issue-form headings, checklists,
   `_No response_`, and repo-specific boilerplate lines (lines recurring in ≥5% of a repo's issues, learned only
   from issues *before* the temporal cut-off). Title prefixes like `[Bug]:` / `ENH:` / 🐛 are removed. Code blocks
   and tracebacks are **kept** (truncated) — they are legitimate creation-time evidence of a bug. Bodies are capped
   at 6,000 characters (head + tail). The repository's own owner/name tokens are masked as `[project]`: classes are
   unevenly distributed across repos, so "mentions zig ⇒ question" is a shortcut that cannot transfer.
4. **De-duplication before splitting** — exact (normalised text hash) and near-duplicate (MinHash-LSH over word
   3-grams, verified Jaccard ≥ 0.8); the earliest issue of each cluster is kept. Otherwise copies of the same issue
   could sit in train and test.
5. **Per-repo cap** (stratified by labels) so a few very large repositories do not dominate.
6. **Splits**
   * `test_unseen_repo` — all issues of held-out repositories (never seen in training): cross-project generalisation.
   * `test_temporal` — seen repositories, created on/after the cut-off date: robustness to drift.
   * `train` / `val` / `test_iid` — seen repositories before the cut-off, 80/10/10 stratified by repo × labels.
   `val` is the only split used for model selection, early stopping, calibration, and abstention thresholds.
"""),
              code(r"""
if USE_SYNTHETIC:
    DATA = DataConfig(unseen_repos=SYNTHETIC_UNSEEN, temporal_cutoff="2026-01-01", max_per_repo=None)
elif RUN_MODE == "smoke":
    DATA = DataConfig(unseen_repos=("microsoft/terminal",), temporal_cutoff="2025-07-01", max_per_repo=None)
else:
    DATA = DataConfig()  # unseen: ray, terminal, terraform, ClickHouse; temporal cut-off 2025-07-01

df, data_report = build_dataset(raw, label_specs, DATA)
DATA_VERSION = save_processed(df, data_report, paths.processed)
print("data version:", DATA_VERSION)
print(json.dumps({k: v for k, v in data_report.items() if k not in ("boilerplate_lines_per_repo", "boilerplate")}, indent=1))
split_summary(df)
"""),
              md(r"""
Reading the report: `near_duplicate_pairs_with_conflicting_type` estimates **label noise** — near-identical issues
that maintainers labelled differently. Herzig et al. (ICSE 2013) found roughly a third of "bug" reports in their
sample were not bugs; GitHub labels are similarly noisy, which caps achievable accuracy.
"""),

              # ============================================================================
              md("## 5. Exploratory data analysis"),
              code(r"""
display(eda.overview(df))
display(split_summary(df))
eda.plot_overview(df, paths.figures); plt.show()
"""),
              code(r"""
print("Label coverage per repository (fraction of collected issues with each label):")
display(eda.label_coverage(df).round(2))
print("Counts per repository:")
display(eda.repo_table(df, repo_meta))
"""),
              code(r"""
eda.plot_priority_by_repo(df, paths.figures); plt.show()
eda.plot_temporal(df, paths.figures); plt.show()
print("P(priority | type) — priority is mostly assigned to bugs, so type and priority are correlated:")
display(eda.type_priority_crosstab(df).round(2))
print("Severity vs priority where both exist (if they were the same concept this would be diagonal):")
display(eda.priority_severity_crosstab(df))
"""),
              code(r"""
print("Text characteristics by type (raw body):")
display(eda.text_quality(df).round(3))
print("Shortcut audit — fraction of RAW issues whose title/body contains template wording that reveals the type.")
print("The cleaner removes these; the TF-IDF feature list in section 6 verifies that it worked:")
display(eda.shortcut_audit(df).round(3))
"""),

              # ============================================================================
              md(r"""
## 6. Classical baselines

Before spending GPU hours we need to know what cheap models achieve on *the same splits and metrics*:

* **Majority class** — the floor; its macro-F1 is ≈ 1/K × (share of the majority class) and reveals imbalance.
* **TF-IDF + logistic regression** — word 1–2-grams + character 3–5-grams, class-balanced; C selected on `val`.
* **TF-IDF + linear SVM** — same features, hinge loss (margins temperature-scaled for calibration metrics).

A transformer is only worth deploying if it beats these by a margin larger than the confidence intervals —
especially on **unseen repositories**, where lexical models tend to overfit project-specific vocabulary.
"""),
              code(r"""
baseline_results = run_baselines(df, DATA_VERSION, paths.runs, tasks=("type", "priority"))
display(report.comparison_table(paths.runs, "type", "test_iid"))
"""),
              code(r"""
print("Most predictive n-grams per type class (TF-IDF + LR). Template words here would indicate leakage:")
display(top_features(df, "type", n=15))
if (df["priority_id"] >= 0).sum() > 50:
    print("Most predictive n-grams per priority level:")
    display(top_features(df, "priority", n=12))
"""),

              # ============================================================================
              md(r"""
## 7. Transformer experiments

### 7.1 Concepts
**Transfer learning.** A pretrained encoder (BERT-family) has learned general language structure from large
corpora. Fine-tuning adapts it to our labels with comparatively little data. Each issue is encoded as a sentence
pair `[CLS] title [SEP] body [SEP]`; the title has a reserved token budget, long bodies keep their head *and* tail
(Sun et al., 2019). Token vectors are mean-pooled into one issue vector, which feeds one linear head per task.

**Strategies compared** (all from the same pretrained checkpoint):

| strategy | what trains | why it is interesting |
|---|---|---|
| `untrained_head` | nothing | sanity floor: should be ≈ chance |
| `frozen` | head only (linear probe on cached embeddings) | how good are generic features? cheapest |
| `partial` | top half of layers + head | lower layers hold general syntax; adapt only task-specific upper layers |
| `full` | everything | the usual strong default; risk of overfitting/forgetting |
| `gradual_unfreeze` | head first, then layers top-down (ULMFiT) | protects pretrained knowledge early in training |
| `lora` | low-rank adapters ΔW = B·A on attention projections + head | ~1–2% of parameters; tiny per-task checkpoints |

**Optimisation details.** AdamW with decoupled weight decay (not applied to biases/LayerNorm), linear warmup then
linear decay, gradient clipping at 1.0, class-weighted loss (inverse frequency^0.5), early stopping on validation
macro-F1. **Mixed precision** (fp16 autocast + dynamic loss scaling on a T4; bf16 on Ampere+) roughly halves memory
and doubles throughput. **Gradient accumulation** reaches an effective batch of 32 when only 8–16 issues fit in
memory. **Dynamic padding + length grouping** pad each batch only to its own longest issue.

**Multi-task learning (Architecture B).** One shared encoder, two heads. The loss is
`w_type · L_type + w_priority · L_priority`, where each term averages only over examples that *have* that label
(label = −1 is masked). Issues without priority still train the encoder through the type head.

**Ordinal priority.** Priority is ordered. Plain cross-entropy treats "critical predicted as low" the same as
"critical predicted as high". The **CORAL** head (Cao et al., 2020) predicts the K−1 binary events *y > k* with a
shared weight vector, giving rank-consistent cumulative probabilities and penalising larger ordinal errors more.

### 7.2 Reproducibility and checkpoints
A run's id is `name__hash(config + data version)`. Re-running an identical config **skips** it and loads its stored
metrics (`force=True` retrains). Training state (trainable weights, optimizer, scheduler, grad-scaler, RNG states,
position inside the epoch) is checkpointed to Drive every `save_every_steps` optimizer steps and at each epoch end;
after a disconnect, re-running the same cell resumes where it stopped. GPU memory is released after every run.
"""),
              code(r"""
CATALOGUE = catalogue()
n_train = int(((df.split == "train") & ((df.type_id >= 0) | (df.priority_id >= 0))).sum())
n_eval = int(((df.split != "train") & ((df.type_id >= 0) | (df.priority_id >= 0))).sum())
print(f"train issues: {n_train:,} | evaluation issues: {n_eval:,}")
print("Estimated T4 minutes are planning priors (throughput assumptions), not measurements:")
describe(CATALOGUE, n_train=max(n_train, 1), n_eval=max(n_eval, 1))
"""),
              code(r"""
print("Documented, intentional hyper-parameter differences between strategies:")
for k, v in DOCUMENTED_DIFFERENCES.items():
    print(f"• {k}: {v}")
print("\nExpensive configurations: DeBERTa-v3 full fine-tuning (largest memory/time), max_length=512 runs, and "
      "any full-FT checkpoint (AdamW state ≈ 3× model size written to Drive).")
""" ),
              code(r"""
def run(name_or_cfg, force: bool = False, **overrides):
    "Run one catalogue experiment by name (or a TrainConfig). Completed runs are skipped."
    cfg = CATALOGUE[name_or_cfg]["config"] if isinstance(name_or_cfg, str) else name_or_cfg
    if overrides:
        cfg = cfg.with_(**overrides)
    if isinstance(name_or_cfg, str):
        print("hypothesis:", CATALOGUE[name_or_cfg]["hypothesis"])
    print(f"estimated ≈ {estimate_minutes(cfg, n_train, n_eval):.0f} min on a T4")
    return run_experiment(cfg, df, DATA_VERSION, paths, force=force)

registry = Registry(paths.runs)
"""),
              md(r"""
### 7.3 Run experiments
**Smoke mode** runs one short multi-task job (DistilBERT, CORAL priority head, 800 training issues, 1 epoch).

**Full mode:** list the experiments to run in `EXPERIMENTS_TO_RUN`. Recommended order (see `EXPERIMENT_PLAN.md`):
stage 1 (strategies on DistilBERT) → stage 2 (backbones) → stage 3 (priority A vs B, multiclass vs CORAL) →
stage 4 (metadata) → stage 5 (variance/ablations). Nothing is trained unless you list it.
"""),
              code(r"""
if RUN_MODE == "smoke":
    SMOKE_CFG = smoke_config()
    if hw.device != "cuda":
        SMOKE_CFG = SMOKE_CFG.with_(max_train_samples=400, max_eval_samples=200)
    smoke_metrics = run(SMOKE_CFG)
    EXPERIMENTS_TO_RUN = []
else:
    EXPERIMENTS_TO_RUN = [
        "s1_distilbert_full_type",
        # "s1_distilbert_untrained_head_type", "s1_distilbert_frozen_type", "s1_distilbert_partial_type",
        # "s1_distilbert_gradual_unfreeze_type", "s1_distilbert_lora_type",
        # "s2_roberta_full_type", "s2_deberta_lora_type", ...
    ]
for name in EXPERIMENTS_TO_RUN:
    run(name)
"""),

              md(r"""
### 7.4 Optional: shortcut ablation
Does template stripping / project-name masking matter? This re-cleans the **same issues with the same splits**
with all stripping disabled and trains the same configuration. A large gain *in distribution* but not on
`test_unseen_repo` is the signature of shortcut learning.
"""),
              code(r"""
RUN_SHORTCUT_ABLATION = False  #@param {type:"boolean"}
ABLATION_EXPERIMENT = "s1_distilbert_full_type"
if RUN_SHORTCUT_ABLATION:
    import dataclasses
    from issuepilot.text import CleaningConfig
    from issuepilot.dataset import with_cleaning
    no_strip = CleaningConfig(strip_title_type_markers=False, strip_html_comments=False, strip_headings=False,
                              strip_checkboxes=False, strip_boilerplate_lines=False, mask_repo_name=False)
    DATA_RAW = dataclasses.replace(DATA, cleaning=no_strip)
    df_raw_text, rep_raw = with_cleaning(df, DATA_RAW, data_report)
    v_raw = save_processed(df_raw_text, rep_raw, paths.processed, set_latest=False)
    print("ablation data version:", v_raw)
    run_baselines(df_raw_text, v_raw, paths.runs, tasks=("type",), models=("tfidf_lr",))
    cfg = CATALOGUE[ABLATION_EXPERIMENT]["config"]
    run_experiment(cfg.with_(name=cfg.name + "_NOSTRIP"), df_raw_text, v_raw, paths)
""", form=False),

              # ============================================================================
              md(r"""
## 8. Results, calibration and error analysis

Everything below reads the stored run directories, so it works after a runtime reset without retraining.

**How to read the numbers**
* **Macro-F1** (unweighted mean over classes) is the headline metric: accuracy hides failure on minority classes.
* `macro_f1_ci_lo/hi` — 95% bootstrap interval over issues. Differences smaller than these intervals are not evidence.
* `test_unseen_repo` is the number that matters for a GitHub App installed on *new* repositories.
* **ECE** (expected calibration error): average gap between confidence and accuracy (15 bins). `ece_calibrated` is
  after temperature scaling fitted on validation — it should be lower; accuracy is unchanged by construction.
* **AURC** (area under the risk–coverage curve, lower is better): how well confidence ranks right above wrong answers.
* Priority: **MAE in levels**, **quadratic weighted kappa**, and the **high-priority miss rate** (share of truly
  high/critical issues predicted below high — the operationally dangerous error).
"""),
              code(r"""
results = registry.results_table()
for task in ("type", "priority"):
    for split in ("test_iid", "test_unseen_repo"):
        t = report.comparison_table(paths.runs, task, split)
        if len(t):
            print(f"\n=== {task} / {split}")
            display(t.round(3))
"""),
              code(r"""
for task in ("type", "priority"):
    g = report.generalisation_table(paths.runs, task)
    if len(g):
        print(f"macro-F1 across evaluation settings — {task}")
        display(g.round(3))
"""),
              code(r"""
# Pick the run to inspect: the smoke run, or set ANALYSE = "s1_distilbert_full_type" etc.
ANALYSE = (SMOKE_CFG.name if RUN_MODE == "smoke" else (EXPERIMENTS_TO_RUN[0] if EXPERIMENTS_TO_RUN else None))
rid = registry.find(ANALYSE) if ANALYSE else None
if rid:
    m = registry.metrics(rid)
    for task in m["tasks"]:
        fig, axes = plt.subplots(1, 4, figsize=(20, 4))
        report.plot_confusion(m, task, "test_iid", ax=axes[0])
        if "test_unseen_repo" in m["tasks"][task]:
            report.plot_confusion(m, task, "test_unseen_repo", ax=axes[1])
        report.plot_reliability(m, task, "test_iid", ax=axes[2])
        report.plot_coverage({ANALYSE: m}, task, "test_iid", ax=axes[3])
        plt.tight_layout(); plt.show()
        sel = m["tasks"][task]["test_iid"]["calibrated_selective"]["by_threshold"]
        print(f"[{task}] confidence threshold → coverage / accuracy (test_iid, calibrated):")
        display(pd.DataFrame(sel).round(3))
        if task == "priority":
            print("ordinal metrics:", {k: round(v, 3) if isinstance(v, float) else v
                                       for k, v in m["tasks"][task]["test_iid"]["ordinal"].items()})
    report.plot_learning_curves(m); plt.show()
    print("abstention thresholds chosen on validation:", m["abstain_thresholds"])
    print("resources:", {k: v for k, v in m["resources"].items()})
"""),
              code(r"""
# Compare coverage/accuracy curves across several runs (fill in completed run names):
COMPARE = [n for n in [ANALYSE, "s1_distilbert_lora_type", "s2_roberta_full_type"] if n and registry.find(n)]
if len(COMPARE) > 1:
    report.plot_coverage({n: registry.metrics(registry.find(n)) for n in COMPARE}, "type", "test_unseen_repo")
    plt.show()
"""),
              md(r"""
### Error analysis
The model's **most confident mistakes** are the most informative: they are either label noise (the issue really is
what the model says), genuinely ambiguous issues (a "bug" that is a missing feature), or blind spots. Read 10–20 of
them per run and categorise before drawing conclusions.
"""),
              code(r"""
if rid:
    for task in registry.metrics(rid)["tasks"]:
        for split in ("test_iid", "test_unseen_repo"):
            mis = report.misclassified(df, paths.runs, rid, task, split, n=8)
            if len(mis):
                print(f"\n=== most confident mistakes: {task} / {split}")
                display(mis)
"""),

              # ============================================================================
              md(r"""
## 9. Deployment preparation

`export_bundle` writes a self-contained directory: transformer weights (LoRA merged), tokenizer, head weights,
label maps, temperatures, abstention thresholds chosen on validation, preprocessing/encoding config, provenance
(run id, data version, library versions) and headline metrics. Optional: an ONNX graph and a dynamically quantised
**INT8** graph (weights stored as int8, activations quantised on the fly — typically ~4× smaller and faster on CPU;
the accuracy cost is measured, not assumed).

Inference is benchmarked **separately from training**, on CPU, because the planned GitHub App will run on
modest CPU instances: single-issue latency (a webhook triages one issue at a time) and batched throughput.
"""),
              code(r"""
from issuepilot.export import export_bundle
from issuepilot.inference import IssuePilotPredictor
from issuepilot.benchmark import compare_backends

EXPORT = ANALYSE  # name of the completed run to export
export_rid = registry.find(EXPORT) if EXPORT else None
if export_rid:
    bundle = export_bundle(paths.runs / export_rid, paths.exports / EXPORT, onnx=True, quantize=True)
    print("bundle:", bundle)
    print(json.dumps(json.loads((bundle / "issuepilot.json").read_text())["tasks"], indent=1)[:1500])
"""),
              code(r"""
if export_rid:
    predictor = IssuePilotPredictor.load(bundle, backend="torch")
    examples = [
        ("DataFrame crashes when exporting to CSV", "Calling to_csv on a large DataFrame segfaults and the file is truncated. Reproducible on 2.2."),
        ("Add support for exporting to XML", "It would be useful to have an option to customise the XML output when exporting."),
        ("How do I merge two DataFrames?", "I am new to pandas. What is the recommended way to combine two frames on a column?"),
    ]
    for title, body in examples:
        r = predictor.predict(title, body)
        print(f"{title[:50]:52s}", {k: (v['label'], round(v['confidence'], 2), 'abstained' if v['abstained'] else '')
                                    for k, v in r.items() if k != 'model'})
"""),
              code(r"""
if export_rid:
    sample = df[df.split == "test_iid"].sample(min(200, (df.split == "test_iid").sum()), random_state=0)
    bench = compare_backends(bundle, sample, num_threads=2, n_single=50)   # 2 threads ≈ a small cloud VM
    print("CPU benchmark on", bench.attrs["machine"])
    display(bench.round(3))
"""),
              md(r"""
## 10. Limitations and next steps
* **Labels are maintainers' final labels, collected today.** We cannot reconstruct the label at triage time, and
  the issue body may have been edited after creation (GitHub's REST API exposes only the current body).
* **Priority semantics differ by project**; alignment to one ordinal scale is a documented judgement call, and
  priority is mostly assigned to bugs. Expect priority to transfer to unseen repositories much worse than type.
* **Coverage bias:** we only see issues that maintainers labelled; unlabelled issues may be systematically different.
* `author_association` is reported as of collection time (it can drift) — treat metadata results with caution.
* Duplicate-issue detection, the GitHub App, and the API service are future work (see `README.md`).
"""),
              ]

    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata = {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                   "language_info": {"name": "python"}}
    nbf.validate(nb)
    OUT.write_text(nbf.writes(nb))
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB, package hash {pkg_hash})")


if __name__ == "__main__":
    build()
