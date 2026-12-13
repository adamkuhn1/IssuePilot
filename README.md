# IssuePilot

**A GitHub Action that triages new issues as bug, feature request or question, with calibrated confidence,
and stays out of the way when it is unsure.** It runs a fine-tuned DistilBERT model on the Actions runner's
CPU with ONNX Runtime: no server, no GPU, no paid AI API, and the issue text never leaves GitHub.

Maintainers of busy repositories spend real time sorting incoming issues. Keyword rules break on the way
people actually write ("crash" in a feature request, "would be nice if it didn't throw"). IssuePilot learned
from 52,415 issues that maintainers of 27 open-source projects had already labelled. It was evaluated on
repositories it never trained on, and it reports how confident it is, so you choose how much to automate.

## What it does on an issue

Ten issues drawn **at random** (seed 0, not hand-picked) from repositories the model never saw, compared with
the label the project's maintainers applied:

| issue | maintainer | model | confidence | action (balanced / strict) |
|---|---|---|---|---|
| tokio#8073 "Is `tokio::time::Sleep` fused?" | question | question ✓ | 0.69 | suggest only |
| pydantic#11387 "Helper for simple annotation" | feature | feature ✓ | 0.74 | suggest only |
| Alamofire#3846 "Authenticator with Swift Concurrency" | question | question ✓ | 0.80 | label (balanced) |
| axios#6381 "not getting proper stack trace for firebase crashlytics" | question | bug ✗ | 0.84 | suggest only |
| tokio#8520 "UnixStream::shutdown lacks the NotConnected→Ok normalization" | feature | bug ✗ | 0.71 | suggest only |
| tauri#16477 "[bug] Windows: bundler keeps the main binary open…" | bug | bug ✓ | 0.55 | suggest only |
| tauri#13098 "tauri2 and next14 can not access webapi" | question | question ✓ | 0.86 | label (strict) |
| tauri#12922 "Is tauri mature enough to create Uber clone ?" | question | question ✓ | 0.72 | suggest only |
| spring-boot#52916 "Test slice TypeExcludeFilter reloads the .includes files…" | bug | bug ✓ | 0.68 | suggest only |
| Alamofire#3838 "The macOS deployment target … is set to …" | question | bug ✗ | 0.76 | suggest only |

7 of 10 correct; the two that cleared a labelling threshold were both right, and the three mistakes stayed
suggestions.

Default (`suggest`) mode writes a summary on the workflow run and changes nothing (format example):

```
### IssuePilot
- prediction: bug (calibrated confidence 0.93; clears balanced threshold: yes, strict threshold: no)
- suggest mode: no labels applied
```

With the opt-ins below it can instead add the label (`strict` / `balanced`) or post one suggestion comment.
It never removes a label, never overrides a category label a person (or an issue template) already set, and
never creates labels.

## Install (about five minutes)

1. Copy this into `.github/workflows/issuepilot.yml` in your repository:

   ```yaml
   name: IssuePilot
   on:
     issues:
       types: [opened]
   permissions:
     issues: read       # change to `write` if you opt in to labels or comments
     contents: read     # read the optional .github/issuepilot.yml
   jobs:
     triage:
       runs-on: ubuntu-latest
       timeout-minutes: 10
       steps:
         - uses: adamkuhn1/IssuePilot/action@fba54dbc5db3b7e08c1f482c23fe1f945719483d   # model-v2.0.0
           # with:
           #   mode: strict      # opt in: apply a label above the 95%-precision thresholds (balanced = 90%)
           #   comment: "true"   # opt in: post one suggestion comment when fairly confident
   ```

2. Open an issue. The prediction appears in **Actions → IssuePilot → the run's summary** (most of the run is
   installing `onnxruntime` and downloading the 245 MB model).

3. Optional: if your labels are not called `bug` / `enhancement` / `question`, add `.github/issuepilot.yml`:

   ```yaml
   labels:
     bug: "kind/bug"
     feature: "kind/feature"
     question: "kind/support"   # leave a class out to never label it
   skip_bots: true
   ```

| mode | what happens | use when |
|---|---|---|
| `suggest` (default) | prediction + confidence in the run summary; nothing changes | trying it out |
| `strict` | adds the label when confidence clears the threshold chosen for **95%** precision | you want few, reliable labels |
| `balanced` | same, with the **90%** precision thresholds: more labels, more mistakes | high issue volume |
| `comment: "true"` | posts one suggestion comment when no label is applied but confidence clears the 90% threshold | you want suggestions visible on the issue |

The precision figures are **targets set on development repositories, not guarantees** for yours. On 115
maintainer-labelled issues from 11 repositories the model never saw, `balanced` labelled 35.7% of issues and
39 of those 41 labels were right (95.1%); `strict` labelled 8.7%, all correct. Thresholds for `question` are the
least reliable (see [Limitations](#limitations)).

Security: the issue text is untrusted input. It is read by Python from the event file, never placed in a shell
command, and never echoed to the log. The model is a data-only bundle (ONNX graph + tokenizer + JSON), pinned by
SHA-256 in `action.yml` and checked before use; every Python dependency is pinned by hash; no downloaded code
runs; the workflow token is never sent to the model host.

## How it works

```mermaid
flowchart LR
  E[issue opened event] --> P[clean text<br/>title + body]
  P --> T[tokenize<br/>≤256 tokens]
  T --> M[DistilBERT<br/>ONNX Runtime, CPU]
  M --> C[softmax ÷ temperature<br/>calibrated confidence]
  C --> D{per-class<br/>threshold?}
  D -- suggest --> S[run summary]
  D -- strict / balanced, above --> L[add label]
  D -- below --> S
```

| step | code | detail |
|---|---|---|
| clean | `issuepilot/text.py` | strip templates' headings, checkboxes, HTML comments, URLs, `[BUG]` title markers; shorten long logs |
| tokenize | `issuepilot/predict.py` | `[CLS] title [SEP] body [SEP]`; a long body keeps its head and tail (error output is usually at the end) |
| model | `issuepilot/model.py` | DistilBERT, mean-pooled, one linear layer; fine-tuned with label-set masking |
| calibrate | `issuepilot/evaluate.py` | temperature scaling: confidence ≈ probability of being right |
| decide | `action/triage.py` | per-class thresholds; never overrides existing labels; idempotent on re-runs |

**Label-set masking** is the one modelling idea that mattered most. 32% of the training issues come from
repositories that do not use a `question` label at all, so plain training teaches the model "this is not a
question" from projects that could not have said otherwise. Masking computes the loss only over the classes an
issue's own repository uses. It raised macro-F1 by 2.5 points on both held-out development sets.

## Results

All numbers are macro-F1 over bug / feature / question on **repositories excluded from training**, from runs in
Google Colab (T4). Details and every experiment: [RESEARCH.md](RESEARCH.md).

| model | validation repos (3) | development repos (4) | final test repos (3, scored once) |
|---|---|---|---|
| TF-IDF + logistic regression | .643 | .659 | — |
| DistilBERT, full fine-tuning | .665 | .699 | — |
| **DistilBERT + label-set masking (shipped)** | **.690** | **.724** | **.710** (accuracy 76.5%, 5,399 issues) |

* **Calibration:** expected calibration error .130 → .015 after temperature scaling (validation repositories).
* **Training efficiency:** training only the top 2 of 6 layers cut trainable parameters from 66.4M to 14.2M and
  training time from 9.8 to 4.0 minutes, and *improved* development-repository F1 from .699 to .714.
* **Fresh repositories:** on 227 issues from 11 repositories never used in any version (tokio, pydantic, poetry,
  hugo, rubocop, axios, jest, Alamofire, tauri, spring-boot, nlohmann/json; 8 languages), macro-F1 **.721**
  (95% CI .66–.78) and accuracy **74.9%**, against .629 / 68.7% for TF-IDF + logistic regression on the same
  issues. On the 115 issues labelled by a maintainer (the ones the Action acts on) accuracy is **79.1%**, macro-F1
  .780.
* **CPU inference** (Colab CPU, one issue per call, 1 thread, 200 development issues):

  | backend | cold start | median latency | peak memory | size | result |
  |---|---|---|---|---|---|
  | PyTorch | 9.72 s | 366 ms | 1,003 MB | 266 MB | reference |
  | **ONNX FP32 (shipped)** | **1.85 s** | **298 ms** | **777 MB** | 266 MB | 100% same class and same label/abstain decision |
  | ONNX INT8 | 3.53 s | 242 ms | 541 MB | 67 MB | failed: 98.7% same class, 95.3% same decision |

  Before packaging, a release gate checks FP32 against PyTorch on 300 development issues spread across input
  lengths plus every exact length from 3 to 256 tokens: identical classes and decisions, confidence within
  0.0000013. INT8 failed the gate (confidence shifted by up to 0.14), so it is not shipped.
* **Priority prediction did not work**: three learned models (dedicated, multi-task, two-level) all scored below
  a logistic-regression baseline on unseen repositories, so it is not shipped (RESEARCH.md §6).

## Limitations

* **About one in four predictions is wrong** on new repositories (accuracy 74.9%, macro-F1 .72). That is why
  the default is suggest-only and labels are opt-in with abstention.
* **`question` is the weakest class** (F1 .59 on fresh repositories; half of questions are predicted as bug or
  feature). In `balanced` mode only 5 of 7 applied `question` labels were right. If that matters, leave
  `question` out of the label mapping so it is never applied.
* **The fresh evaluation is small**: 227 issues from 11 repositories (115 maintainer-labelled). The 95%
  confidence interval for macro-F1 is .66–.78, and per-language figures rest on 12–47 issues each (the 12 C++
  issues from nlohmann/json scored poorly).
* **Projects disagree about labels.** One project's "question" is another's "enhancement" (ray files RFCs as
  questions; Terraform labelled a crash an enhancement). The model cannot learn your conventions; the label
  mapping only renames.
* **Thresholds are targets, not guarantees.** They were fitted on 7 development repositories; per repository,
  balanced-mode precision there ranged from 82% to 96%.
* **Long issues are harder.** Inputs are cut to 256 tokens (59% of the fresh issues); truncated issues were 71.4%
  accurate against 79.8% for issues that fit.
* **Trained on 27 mostly large, English-language developer-tool repositories.** Non-English issues, small
  projects and non-software trackers are untested.
* **The final test repositories were held out from V2 training but had been used in V1's training.** The
  fresh-repository set above is the fully independent check.
* Live operation on GitHub is checked with the steps in [docs/LIVE_TEST.md](docs/LIVE_TEST.md), not in CI.

## Reproduce

```bash
python3.12 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
pytest -q                                   # ~1 min on CPU, synthetic data, includes the full Action path
python scripts/check_notebook.py            # executes both notebooks on a fake Drive (~20 min, CPU)
```

| notebook | what it does | runtime |
|---|---|---|
| `IssuePilot_V2.ipynb` | restores the V1 dataset from Google Drive, audit, baselines, experiments, final test | Colab T4 |
| `IssuePilot_Release.ipynb` | no training: thresholds on dev data, export + verification, release asset, CPU benchmark, real-world evaluation | Colab CPU |

Data lives in `MyDrive/IssuePilot/full/` (V1, read only) and `.../full/v2/` (V2 outputs). Completed experiments
are cached by name and an interrupted run resumes from its checkpoint. The real-world set is re-collected with
`GITHUB_TOKEN=$(gh auth token) python scripts/collect_realworld.py` (read-only API calls).

## Publishing a model release (maintainers)

The current model is release `model-v2.0.0` (asset `issuepilot-model.tar.gz`, SHA-256
`94214d68eadc45c6fbea09f53b87f630057f1a15bbe23cd75cbdcf4b6a0f712b`), pinned in `action/action.yml`. To publish a new one:

1. Run `IssuePilot_Release.ipynb`. It writes `issuepilot-model.tar.gz`, `issuepilot-model.tar.gz.sha256` and
   `release_report.md` to `MyDrive/IssuePilot/full/v2/release/`.
2. `gh release create <tag> issuepilot-model.tar.gz --title "IssuePilot model <tag>" --notes-file release_report.md`
3. `python scripts/set_model_release.py https://github.com/adamkuhn1/IssuePilot/releases/download/<tag>/issuepilot-model.tar.gz <sha256>`,
   then commit and push. Users pin the new commit's SHA in `uses:`.

## Testing on a real repository

See [docs/LIVE_TEST.md](docs/LIVE_TEST.md): a 15-minute checklist (suggest → strict → re-run → existing
label → hostile issue → broken model URL) with the expected result of each step.

## Layout

```
issuepilot/   text.py  repos.py  collect.py  dataset.py  audit.py           data
              model.py  train.py  baselines.py  evaluate.py                training + evaluation
              export.py  release.py  predict.py                            export, release checks, serving (no torch)
action/       action.yml  triage.py  requirements.txt  example-workflow.yml   the GitHub Action
scripts/      build_notebook_v2.py  build_notebook_release.py  check_notebook.py  collect_realworld.py  set_model_release.py
tests/        unit, training, export/release, Action and end-to-end tests
artifacts/realworld/   the real-world evaluation set and the manual-review sheet
archive/      V1 code and the V2 experiment plan, unchanged
```

[LEARNING_GUIDE.md](LEARNING_GUIDE.md) explains every component with code, plus interview questions.

## License

The source code is [MIT](LICENSE). The model weights and tokenizer are Apache-2.0 (derived from
`distilbert-base-uncased`), and the evaluation issues in `artifacts/realworld/` belong to their authors. See
[docs/LICENSING.md](docs/LICENSING.md).
