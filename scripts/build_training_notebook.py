"""Generate notebooks/training.ipynb.

The notebook embeds an exact, hash-stamped copy of `issuepilot/`, so a fresh Colab runtime
needs no uploads. Its narrative and code live here, in reviewable Python.

    python scripts/build_training_notebook.py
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
OUT = ROOT / "notebooks" / "training.ipynb"
COLAB_PINS = ["transformers==5.27.1", "onnx==1.23.2", "onnxruntime==1.32.0", "onnxscript==0.7.2"]


def package_payload() -> tuple[str, str]:
    buf = io.BytesIO()
    files = sorted(PKG.glob("*.py"))
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=9) as tar:
        for f in files:
            info = tar.gettarinfo(str(f), arcname=f"issuepilot/{f.name}")
            info.mtime, info.uid, info.gid, info.uname, info.gname = 0, 0, 0, "", ""
            with open(f, "rb") as fh:
                tar.addfile(info, fh)
    digest = hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()[:12]
    return base64.b64encode(buf.getvalue()).decode(), digest


def md(s):
    return nbf.v4.new_markdown_cell(s.strip("\n"))


def code(s, form=False):
    c = nbf.v4.new_code_cell(s.strip("\n"))
    if form:
        c.metadata["cellView"] = "form"
    return c


def bootstrap_cells() -> list:
    """The embedded package + install + import cells, shared with build_notebook_release.py."""
    payload, pkg_hash = package_payload()
    pins = ", ".join(f'"{p}"' for p in COLAB_PINS)
    return [
        code(f"""
#@title Embedded copy of the issuepilot package (generated; do not edit)
ISSUEPILOT_PKG_HASH = "{pkg_hash}"
ISSUEPILOT_PKG_B64 = "{payload}"
""", form=True),
        code(rf"""
import os, sys, subprocess, base64, io, tarfile, hashlib
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ
if IN_COLAB:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", {pins}], check=True)

def _pkg_hash(root):
    return hashlib.sha256(b"".join(f.read_bytes() for f in sorted((root / "issuepilot").glob("*.py")))).hexdigest()[:12]

def bootstrap_package():
    here = Path.cwd()
    if (here / "issuepilot" / "__init__.py").exists():                           # local checkout
        sys.path.insert(0, str(here)); return f"local checkout (hash {{_pkg_hash(here)}})"
    if GITHUB_REPO_URL:
        dest = Path("/content/IssuePilot")
        if not dest.exists():
            subprocess.run(["git", "clone", "--depth", "1", GITHUB_REPO_URL, str(dest)], check=True)
        sys.path.insert(0, str(dest)); return f"git clone (hash {{_pkg_hash(dest)}})"
    dest = Path("/content/issuepilot_v2") if IN_COLAB else here / ".issuepilot_v2"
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
    ]


def build() -> None:
    payload, pkg_hash = package_payload()
    pins = ", ".join(f'"{p}"' for p in COLAB_PINS)
    cells = [md(r"""
# IssuePilot V2: GitHub issue triage you can trust

**What this notebook does.** It restores the dataset and models collected and trained in V1 from Google Drive
(nothing is re-collected), checks the data quality, runs a small set of focused experiments, and exports the
chosen model for the GitHub Action.

| Section | What | Time on a T4 |
|---|---|---|
| 1 | Setup and GPU check | 1 min |
| 2 | Restore V1 data and results from Drive | 1 min |
| 3 | Data quality and error analysis | 3 min (CPU) |
| 4 | Baselines (TF-IDF + logistic regression) on the V2 splits | 5 min (CPU) |
| 5 | Model improvements: pick experiments with the checkboxes | 3–15 min each |
| 6 | Learned priority (A: dedicated model, B: shared multi-task model) | 10–15 min each |
| 7 | Calibration, abstention and model choice (plus the one-time final test) | 1 min |
| 8 | Export to ONNX and a CPU benchmark | 3 min |
| 9 | Inference on example issues | <1 min |

**Splits (V2).** Hyper-parameters, early stopping, temperature and thresholds use only `val_repo`, which holds
three repositories that are not in training. The V1 unseen repositories are now `dev_unseen`. They have already
been looked at, so they are a development benchmark, not a final test. Three further repositories form
`test_final`, which is scored once at the very end. See `docs/RESEARCH.md`.

**After a disconnect:** re-run sections 1 and 2 (about 2 minutes), then the cell you were in. Completed
experiments are loaded from Drive, not retrained, and an interrupted experiment resumes from its last checkpoint.
"""),
             md("## 1 · Setup"),
             code(r"""
#@title Options
SMOKE_TEST = True     #@param {type:"boolean"}
#@markdown ↑ Runs a 3-minute end-to-end check on a small sample before you spend GPU time. Untick when it has passed once.
GITHUB_REPO_URL = ""  #@param {type:"string"}
#@markdown ↑ Optional: clone the code from GitHub instead of using the copy embedded in this notebook.
""", form=True),
             *bootstrap_cells(),
             code(r"""
import json, warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import numpy as np, pandas as pd, torch, transformers
import matplotlib.pyplot as plt
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 90)
transformers.logging.set_verbosity_error()

from issuepilot import audit
from issuepilot.dataset import load_dataset, split_summary
from issuepilot.baselines import run_tfidf_baseline, majority_baseline
from issuepilot.train import TrainConfig, run_experiment, evaluate_final, load_trained
from issuepilot.evaluate import results_table, v1_results_table
from issuepilot.repos import VAL_REPOS, DEV_UNSEEN_REPOS, FINAL_TEST_REPOS

if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"GPU: {p.name}, {p.total_memory / 1e9:.1f} GB")
else:
    print("⚠ No GPU. Sections 3, 4, 7 and 9 run on CPU; sections 5, 6 and 8 need Runtime → Change runtime type → GPU.")
"""),
             md("## 2 · Restore V1 data and results from Google Drive"),
             code(r"""
V1_VERSION = "f4c62f64ed"   # the dataset collected and verified in V1 (52,415 issues, 27 repositories)

if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
ROOT = Path(os.environ.get("IP_PROJECT_DIR", "/content/drive/MyDrive/IssuePilot/full"))
PROCESSED, V1_RUNS = ROOT / "data" / "processed", ROOT / "runs"     # V1 locations: read only
V2 = ROOT / "v2"                                                   # everything V2 writes goes here
RUNS, CACHE, EXPORTS = V2 / "runs", V2 / "cache", V2 / "exports"
for d in (RUNS, CACHE, EXPORTS):
    d.mkdir(parents=True, exist_ok=True)

if not (PROCESSED / f"issues_{V1_VERSION}.parquet").exists():
    raise FileNotFoundError(
        f"{PROCESSED}/issues_{V1_VERSION}.parquet not found. Check that Drive is mounted and that the V1 project "
        "folder is MyDrive/IssuePilot/full (or set IP_PROJECT_DIR). This notebook never re-collects data.")
df, report = load_dataset(PROCESSED, V1_VERSION)
DATA_VERSION = report["v2_data_version"]
print(f"restored {len(df):,} issues · V1 version {report['data_version']} · V2 split version {DATA_VERSION}")
split_summary(df)
"""),
             code(r"""
# V1 results, unchanged. V1 trained on the repositories that V2 uses for val_repo and test_final,
# so only the dev_unseen column is comparable with V2 runs.
print("type (macro-F1)"); display(v1_results_table(V1_RUNS, "type").round(3))
print("priority (macro-F1)"); display(v1_results_table(V1_RUNS, "priority").round(3))
V1_DISTILBERT = next(iter(sorted(V1_RUNS.glob("s1_distilbert_full_type__*"))), None)
print("V1 DistilBERT run:", V1_DISTILBERT)
"""),
             md(r"""
## 3 · Data quality and error analysis

Questions this section answers with measurements:
1. **Label distribution:** how do classes and priority levels differ by repository?
2. **Repository shortcut:** how well can you predict an issue's type from *its repository alone*? If that is
   high, a model can score well in-distribution without understanding the text, and drop on new repositories.
3. **Repository identifiability:** how easily does the text reveal the repository (via templates and jargon)?
4. **Predictive n-grams:** do the strongest features come from one repository (template leakage)?
5. **Repeated lines** that survived template cleaning.
6. **Truncation:** how many issues exceed the 256-token input?
7. **Errors of the V1 DistilBERT model on unseen repositories:** per repository, by confusion, and the most
   confident mistakes, read as text.
"""),
             code(r"""
display(audit.label_profile(df))
print(f"repository-prior macro-F1 on test_iid: {audit.repo_prior_f1(df):.3f}  (predict each repo's most common type)")
print(f"repository identifiability from text: {audit.repo_identifiability(df):.3f} accuracy over 27 repositories")
"""),
             code(r"""
display(audit.top_ngrams(df, n=20))          # top_repo_share near 1.0 = the feature is one repository's template
display(audit.repeated_lines(df).head(20))
from transformers import AutoTokenizer
display(audit.token_lengths(df, AutoTokenizer.from_pretrained("distilbert-base-uncased")))
"""),
             code(r"""
if V1_DISTILBERT is None:
    print("V1 DistilBERT run not found under", V1_RUNS, "- skipping the V1 error analysis")
else:
    pred = audit.load_predictions(V1_DISTILBERT, "type", v1=True)["dev_unseen"]
    frame = audit.prediction_frame(df, pred)
    print("V1 DistilBERT, per unseen repository:")
    display(frame.groupby("repo").apply(lambda g: pd.Series({"n": len(g), "accuracy": (g.true == g.pred).mean()})).round(3))
    display(pd.crosstab(frame.true, frame.pred, margins=True))
    display(audit.error_patterns(frame))
    display(audit.confident_errors(frame, n=25))
"""),
             md(r"""
### Manual label audit (you do this; nothing here is filled in automatically)

The cell below writes a stratified sample of `val_repo` issues to Drive as a CSV with **empty** `annotator_label`,
`ambiguous` and `notes` columns. Label it yourself from the title and body (bug / feature / question), without
looking at the model. The summary reports how often your label disagrees with the repository's label. That gives
a rough noise ceiling: if humans disagree 15% of the time, ~85% accuracy is close to the limit. Ground truth in
the dataset is **never** changed from this audit or from model predictions.
"""),
             code(r"""
AUDIT_CSV = V2 / "label_audit_val_repo.csv"
if not AUDIT_CSV.exists():
    audit.label_audit_sample(df, n_per_class=50).to_csv(AUDIT_CSV, index=False)
    print("wrote", AUDIT_CSV, "— download it, fill annotator_label/ambiguous/notes, upload it back with the same name")
else:
    filled = pd.read_csv(AUDIT_CSV)
    print(json.dumps(audit.label_audit_summary(filled), indent=1))
"""),
             md(r"""
## 4 · Baselines on the V2 splits

TF-IDF + logistic regression is fast, strong and interpretable. Every neural model must beat it on `val_repo` and
`dev_unseen` to be worth its cost. `repo_balanced` gives each training repository equal total weight. It tests
whether the few largest repositories dominate.
"""),
             code(r"""
print("majority class:", majority_baseline(df, "type"))
run_tfidf_baseline(df, "type", RUNS, DATA_VERSION)
run_tfidf_baseline(df, "type", RUNS, DATA_VERSION, sample_weight_by_repo=True, name="tfidf_lr_type_repo_balanced")
run_tfidf_baseline(df, "priority", RUNS, DATA_VERSION, priority_scheme="4level")
run_tfidf_baseline(df, "priority", RUNS, DATA_VERSION, priority_scheme="2level")
display(results_table(RUNS, "type").round(3))
display(results_table(RUNS, "priority").round(3))
"""),
             md(r"""
## 5 · Model improvements

All experiments use the same V2 splits, the same input encoding, and select their best epoch on `val_repo`.

| name | question it answers |
|---|---|
| `e0_distilbert_full_ref` | V1 recipe re-run on V2 splits: the reference point for everything below |
| `e1_distilbert_frozen` | how good are *pretrained* features alone (linear probe, minutes)? |
| `e2_distilbert_partial_top2` | does updating only the top 2 layers generalise better than updating all 6? |
| `e3_distilbert_full_lowlr_reg` | does a smaller learning rate + stronger regularisation reduce overfitting? |
| `e4_distilbert_labelset_mask` | data fix: 7 repos have no question label, so stop penalising "question" there |

Run `e0` first, because every other result is read relative to it. Then run `e4`: the audit found 32% of
training issues come from repositories with no question label (docs/RESEARCH.md §3).
"""),
             code(r"""
#@title Choose experiments
RUN_E0 = True    #@param {type:"boolean"}
RUN_E1 = True    #@param {type:"boolean"}
RUN_E2 = False   #@param {type:"boolean"}
RUN_E3 = False   #@param {type:"boolean"}
RUN_E4 = True    #@param {type:"boolean"}

EXPERIMENTS = {
    "e0_distilbert_full_ref": TrainConfig("e0_distilbert_full_ref", lr=5e-5, epochs=4),
    "e1_distilbert_frozen": TrainConfig("e1_distilbert_frozen", trainable_layers=0),
    "e2_distilbert_partial_top2": TrainConfig("e2_distilbert_partial_top2", trainable_layers=2, lr=5e-5, epochs=4),
    "e3_distilbert_full_lowlr_reg": TrainConfig("e3_distilbert_full_lowlr_reg", lr=2e-5, epochs=3, weight_decay=0.05,
                                                label_smoothing=0.1, dropout=0.2),
    "e4_distilbert_labelset_mask": TrainConfig("e4_distilbert_labelset_mask", lr=5e-5, epochs=4, label_set_masking=True),
}
SELECTED = [n for n, flag in zip(EXPERIMENTS, [RUN_E0, RUN_E1, RUN_E2, RUN_E3, RUN_E4]) if flag]
print("selected:", SELECTED)
""", form=True),
             code(r"""
if SMOKE_TEST:   # tiny end-to-end run: training, checkpointing, evaluation, export and inference
    smoke = TrainConfig("smoke", epochs=1, max_train_examples=512, max_eval_examples=256, checkpoint_every=8)
    run_experiment(smoke, df, V2 / "smoke_runs", DATA_VERSION, force=True)
    from issuepilot.export import export_run
    from issuepilot.predict import IssuePilot
    b = export_run(V2 / "smoke_runs" / "smoke", V2 / "smoke_bundle", report)
    print(IssuePilot(b).predict("App crashes when I click save", "Traceback: KeyError 'name'"))
    print("✅ smoke test passed: untick SMOKE_TEST in section 1")
"""),
             code(r"""
for name in SELECTED:
    run_experiment(EXPERIMENTS[name], df, RUNS, DATA_VERSION, cache_dir=CACHE)
display(results_table(RUNS, "type").round(3))
"""),
             md(r"""
## 6 · Learned priority

* **A** `p1_distilbert_priority`: its own model, trained only on issues that have a priority label.
* **B** `p2_distilbert_type_priority`: one encoder, two heads. Every issue trains the type head, issues with a
  priority label also train the priority head, and missing labels are masked out of the loss (not guessed).

Both use plain cross-entropy and are evaluated on 4 levels. The table also reports *elevated recall*: of the
issues labelled high or critical, how many the model put in high or critical. If neither beats TF-IDF clearly
on `dev_unseen`, priority stays an *experimental suggestion*, never an applied label.
"""),
             code(r"""
#@title Choose priority experiments
RUN_P1 = True    #@param {type:"boolean"}
RUN_P2 = True    #@param {type:"boolean"}
RUN_P3_2LEVEL = False  #@param {type:"boolean"}
PRIORITY_EXPERIMENTS = {
    "p1_distilbert_priority": (RUN_P1, TrainConfig("p1_distilbert_priority", tasks=("priority",), lr=3e-5, epochs=4)),
    "p2_distilbert_type_priority": (RUN_P2, TrainConfig("p2_distilbert_type_priority", tasks=("type", "priority"),
                                                         lr=3e-5, epochs=4)),
    "p3_distilbert_priority_2level": (RUN_P3_2LEVEL, TrainConfig("p3_distilbert_priority_2level", tasks=("priority",),
                                                                  priority_scheme="2level", lr=3e-5, epochs=4)),
}
for name, (flag, cfg) in PRIORITY_EXPERIMENTS.items():
    if flag:
        run_experiment(cfg, df, RUNS, DATA_VERSION, cache_dir=CACHE)
display(results_table(RUNS, "priority").round(3))
""", form=True),
             md(r"""
## 7 · Calibration, abstention and choosing the model

For each run, the temperature *T* and per-class thresholds were fitted on `val_repo`. A threshold is the lowest
confidence at which that class still reaches the target precision (90% or 95%) on `val_repo`. A class that never
reaches it gets a threshold above 1, so it is never applied automatically. Below: what those *fixed*
thresholds achieve on `dev_unseen`, repositories the thresholds never saw.

**Choosing the model:** pick by `val_repo_f1` (the selection split), and report `dev_unseen_f1` alongside it.
"""),
             code(r"""
table = results_table(RUNS, "type")
neural = [r for r in table.index if (RUNS / r / "best_model.pt").exists()]   # exportable models
CHOSEN = table.loc[neural, "val_repo_f1"].idxmax()
best_tfidf = table.drop(index=neural)["val_repo_f1"].max()
print(f"chosen by val_repo macro-F1: {CHOSEN} ({table.loc[CHOSEN, 'val_repo_f1']:.3f}; best TF-IDF {best_tfidf:.3f})")
t = json.loads((RUNS / CHOSEN / "metrics.json").read_text())["tasks"]["type"]
print("temperature:", round(t["temperature"], 3), "| thresholds:", json.dumps(t["thresholds"], indent=1))
for split in ("val_repo", "dev_unseen"):
    s = t["splits"][split]
    print(f"\n{split}: macro-F1={s['macro_f1']:.3f}  ECE raw={s['ece_raw']:.3f} → calibrated={s['calibration']['ece']:.3f}")
    for key, sel in s["selective"].items():
        print(f"  {key}: coverage={sel['coverage']:.1%}  accuracy on accepted={sel['accuracy_accepted']}  per class:",
              {c: v for c, v in sel["per_class"].items()})
    print("  per repository:", {k: round(v, 3) for k, v in s["per_repo_macro_f1"].items()})
curve = pd.DataFrame(t["splits"]["dev_unseen"]["coverage_curve"])
plt.plot(curve.coverage, curve.accuracy, marker="o"); plt.xlabel("coverage (most confident fraction)")
plt.ylabel("accuracy"); plt.title(f"{CHOSEN}: dev_unseen"); plt.gca().invert_xaxis(); plt.show()
"""),
             code(r"""
#@title One-time final test (leave unticked until every decision above is made)
RUN_FINAL_TEST = False  #@param {type:"boolean"}
if RUN_FINAL_TEST:
    final = evaluate_final(RUNS / CHOSEN, df, i_am_done_tuning=True)
    print(json.dumps({t: {k: v for k, v in r.items() if k in ("n", "accuracy", "macro_f1", "selective")}
                      for t, r in final.items()}, indent=1, default=str))
""", form=True),
             md("## 8 · Export to ONNX and benchmark on CPU"),
             code(r"""
from issuepilot.export import export_run, benchmark, verify_backends
BUNDLE = export_run(RUNS / CHOSEN, EXPORTS / CHOSEN, report)          # working bundle: fp32 + int8, not a release
sample = df[(df.split_v2 == "dev_unseen") & (df.type_id >= 0)].sample(200, random_state=0)
issues = [{"title": t, "body": b, "repo": r} for t, b, r in zip(sample.title, sample.body, sample.repo)]
bench = benchmark(BUNDLE, issues, sample.type_id.to_numpy(), run_dir=RUNS / CHOSEN)
display(bench.round(3))
verification, _ = verify_backends(RUNS / CHOSEN, BUNDLE, issues, sample.type_id.to_numpy())
display(verification.T)
"""),
             md(r"""
**Deployment rule** (`export.DEPLOY_RULE`): a backend ships only if, against PyTorch on development issues, it
agrees on ≥99% of predictions, loses <0.5 accuracy points, makes the same apply/abstain decision on ≥99% of
issues under every threshold set, and its confidences differ by ≤0.001. Exactly one backend ships.
The release asset is built, verified and hashed in **`notebooks/release.ipynb`**, not here.
"""),
             md("## 9 · Inference on example issues"),
             code(r"""
from issuepilot.predict import IssuePilot
pilot = IssuePilot(BUNDLE)
examples = [
    ("App crashes with KeyError when saving a file", "Steps: open, edit, save.\nTraceback (most recent call last): KeyError: 'name'"),
    ("Add dark mode to the settings page", "It would be great to have a dark theme option."),
    ("How do I configure a proxy?", "I couldn't find this in the docs. Is there an environment variable?"),
    ("Weird behaviour after update", "Things look different now."),
]
for title, body in examples:
    r = pilot.predict(title, body)["type"]
    print(f"{title[:50]:52s} → {r['label'] or 'ABSTAIN':9s} (top={r['prediction']}, p={r['confidence']:.2f}, threshold={r['threshold']:.2f})")
"""),
             ]
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["accelerator"] = "GPU"
    nb.metadata["colab"] = {"provenance": [], "gpuType": "T4"}
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3"}
    nbf.write(nb, OUT)
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e3:.0f} kB, package hash {pkg_hash})")


if __name__ == "__main__":
    build()
