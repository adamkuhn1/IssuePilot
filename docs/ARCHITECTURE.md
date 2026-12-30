# Architecture

IssuePilot has two halves that share one preprocessing function:

* **Training and release** (Python package `issuepilot/`, run in Colab). Collect and clean issues, fine-tune
  DistilBERT, calibrate it, export it to ONNX, verify the export, and package a release asset.
* **Inference** (the composite GitHub Action in `action/`). Download the pinned asset, check it, predict, and
  apply the decision rules. It installs no PyTorch or `transformers`.

```mermaid
flowchart LR
  subgraph Colab["Colab (training / release)"]
    D[(52,415 issues<br/>27 repositories)] --> TR[fine-tune DistilBERT<br/>label-set masking]
    TR --> CAL[temperature T<br/>per-class thresholds]
    CAL --> EX[ONNX export]
    EX --> G{release gate:<br/>matches PyTorch?}
    G -- yes --> A[issuepilot-model.tar.gz<br/>+ SHA-256]
  end
  A -- GitHub release --> F
  subgraph Runner["GitHub Actions runner (CPU)"]
    EV[issue opened event] --> SK{bot, or already<br/>labelled?}
    SK -- yes --> OUT0[run summary: skipped,<br/>nothing downloaded]
    SK -- no --> F[download + verify SHA-256]
    F --> PR["clean → tokenize → ONNX →<br/>softmax(logits / T)"]
    PR --> DEC{decision rules}
    DEC --> OUT[run summary / label / one comment]
  end
```

## Components

| step | code | what it does |
|---|---|---|
| clean | `issuepilot/text.py` | Removes template headings, checkboxes, HTML comments, URLs and `[BUG]`-style title markers, and shortens long logs. |
| tokenize | `issuepilot/predict.py` (`build_input_ids`) | Builds `[CLS] title [SEP] body [SEP]`, at most 256 tokens. A long body keeps its head (70%) and tail (30%), because error output is usually at the end. Training and serving call this same function. |
| model | `issuepilot/model.py` | DistilBERT, mean-pooled over real tokens, then one linear layer over the three classes. |
| train | `issuepilot/train.py` | Cross-entropy with **label-set masking**: the softmax in the loss covers only the classes the issue's repository uses. At inference all three classes are scored. |
| calibrate | `issuepilot/evaluate.py` | One temperature `T` (1.78), fitted on validation repositories: `p = softmax(logits / T)`. |
| thresholds | `issuepilot/evaluate.py`, `issuepilot/release.py` | For each class, the lowest confidence at which accepted predictions reach 90% (`balanced`) or 95% (`strict`) precision, with at least 30 accepted. Fitted on 7 development repositories. |
| export + gate | `issuepilot/export.py` | Builds the ONNX graph, verifies it against PyTorch, packages it, and computes the SHA-256. |
| serve | `issuepilot/predict.py` | `IssuePilot(bundle).predict(title, body)` uses ONNX Runtime and `tokenizers` only. |
| act | `action/triage.py` | Event handling, decision rules and the GitHub REST calls. |

## Decision rules (`action/triage.py`)

1. Skip pull requests, and skip issues opened by bots unless `skip_bots: false`.
2. In `balanced`/`strict` mode, or when `comment` is on, **re-read the issue's current labels** from the API.
   Re-running a workflow replays the original event, whose label list may be out of date.
3. If any category label is already present (the configured mapping or the defaults), leave the issue
   unchanged. A human or issue-template label always wins. Rules 1 to 3 (`skip_reason`) need no prediction, so
   they run **before the model is downloaded**: a skipped issue costs no 245 MB download in any mode, and its
   run summary gives the reason instead of a prediction.
4. Download and verify the model, predict, and log the class, the calibrated confidence and which thresholds it
   clears. Then read the labels once more (rule 2) and apply rule 3 again, in case someone labelled the issue
   during the download.
5. Add the mapped label only if confidence clears that class's threshold for the chosen mode, and
   the label already exists in the repository. The Action never creates or removes labels.
6. Optional comment: when no label was added but the 90% threshold is cleared, post one comment. It carries a
   hidden `<!-- issuepilot -->` marker and is never posted twice.

The decision logic (`skip_reason`, `decide`) does no I/O, so every rule is unit-tested.

## Security model

| risk | mitigation |
|---|---|
| Script injection from issue text | The workflow never interpolates `${{ github.event.issue.* }}`. Python reads the event JSON file. |
| Log injection (`::set-output`, `::add-mask`) | Issue text is never written to the log. Error messages are escaped. |
| Tampered or replaced model | The URL and SHA-256 are pinned in `action.yml`, and a mismatch is fatal. Only three known regular files are extracted, with no paths or links, each checked against hashes in `config.json` and against a size cap. The bundle is data only (ONNX, JSON); nothing is unpickled or executed. |
| Supply chain | Third-party actions are pinned by commit SHA. Every pip package is pinned by version and hash (`--require-hashes --only-binary=:all:`). |
| Token exposure | The workflow `GITHUB_TOKEN` is sent only to the GitHub API, never to the model host. The default permissions are read-only. |
| Over-reach | `suggest` is the default. Labelling and commenting are explicit opt-ins that need `issues: write`. |

## Release gate (`export.verify_backends`, `export.make_release`)

Before anything is packaged, each ONNX file is compared with the PyTorch checkpoint on 300 development issues,
60 per length bucket (≤32, 33–64, 65–128, 129–255 and 256+ tokens). The check also covers every exact length
from 3 to 256 tokens and a padded batch. A backend passes only with:

* ≥99% identical predicted classes and less than 0.5 points of accuracy loss
* ≥99% identical label/abstain decisions under both threshold sets
* a maximum confidence difference of 0.001 or less

FP32 passed: 100% agreement and a maximum difference of 1.3e-6. INT8 failed: 95.3% decision agreement. Only the
passing backend is packaged. The asset holds `model.onnx`, `tokenizer.json` and `config.json` (temperature,
thresholds, label names, file hashes, verification results).

## Model bundle

`issuepilot-model.tar.gz` (245 MB), release `model-v2.0.0`, SHA-256
`94214d68eadc45c6fbea09f53b87f630057f1a15bbe23cd75cbdcf4b6a0f712b`. To pin a different bundle, set the
`model-url` and `model-sha256` inputs.
