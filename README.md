# IssuePilot

[![tests](https://github.com/adamkuhn1/IssuePilot/actions/workflows/tests.yml/badge.svg)](https://github.com/adamkuhn1/IssuePilot/actions/workflows/tests.yml)
[![model release](https://img.shields.io/github/v/release/adamkuhn1/IssuePilot?label=model)](https://github.com/adamkuhn1/IssuePilot/releases/tag/model-v2.0.0)
[![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

A GitHub Action that classifies new issues as **bug**, **feature request** or **question**. It reports a
calibrated confidence and leaves an issue alone when it is unsure. The model is a fine-tuned DistilBERT that runs
on the Actions runner's CPU through ONNX Runtime, so there is no server, no GPU and no paid API, and issue text
never leaves GitHub.

* **Generalises to new projects:** on 227 issues from 11 repositories it never saw, macro-F1 is 0.72 (74.9%
  accuracy), against 0.63 for a TF-IDF baseline.
* **Abstains instead of guessing:** it labels only above calibrated per-class thresholds. In `balanced` mode,
  89–95% of its labels were correct on two independent sets of new repositories. Labelling is opt-in; by default
  it only suggests.
* **Small to run:** a 15–25 s workflow job with nothing to host. The model is pinned by SHA-256, and issue text
  is treated as untrusted input.

![IssuePilot adding the enhancement label to a live issue in strict mode](docs/images/live-strict-label.png)
<sub>A live run in [the sandbox repository](https://github.com/adamkuhn1/issuepilot-sandbox/issues/9): the
calibrated confidence (0.92) cleared the strict threshold, so the Action added `enhancement`.</sub>

## Quick start

Add `.github/workflows/issuepilot.yml` to your repository:

```yaml
name: IssuePilot
on:
  issues:
    types: [opened]
permissions:
  issues: read       # set to `write` to opt in to labels or comments
  contents: read
jobs:
  triage:
    runs-on: ubuntu-latest
    timeout-minutes: 10
    steps:
      - uses: adamkuhn1/IssuePilot/action@cd05bb1fe48180a1da1a598c1e80ff4c24543466   # model-v2.0.0
        # with:
        #   mode: strict      # add a label when confidence clears the 95%-precision threshold
        #   comment: "true"   # post one suggestion comment when fairly confident
```

Open an issue. The prediction appears in the run summary (**Actions → IssuePilot → run**). By default nothing on
the issue changes.

| option | effect |
|---|---|
| `mode: suggest` (default) | Reports the prediction and confidence in the run summary. Changes nothing. |
| `mode: strict` | Adds the label when confidence clears the per-class threshold set for 95% precision. |
| `mode: balanced` | The same, with 90%-precision thresholds: more labels, more mistakes. |
| `comment: "true"` | Posts one suggestion comment when no label is added but the 90% threshold is cleared. |

The Action never removes a label, never overrides a category label a person already set, and never creates
labels. If your labels have other names, add [`.github/issuepilot.yml`](action/issuepilot.example.yml) to map
them. Precision thresholds are targets set on development data, not guarantees for your repository.

## Results

All results come from repositories excluded from training. Full methodology:
[docs/RESEARCH.md](docs/RESEARCH.md).

| evaluation | issues | macro-F1 | accuracy |
|---|---|---|---|
| 11 never-used repositories, 8 languages (TF-IDF baseline: 0.629 / 68.7%) | 227 | **0.721** (95% CI 0.66–0.78; by repository 0.63–0.81) | 74.9% |
| the 115 of those labelled by hand by a maintainer | 115 | 0.780 | 79.1% |
| final test: 3 held-out repositories, scored once | 5,399 | 0.710 | 76.5% |

**Selective labelling**: how often each mode adds a label (coverage), and how many of those labels match the
maintainers'. The sealed set is 8 further repositories, collected before V3 began and scored once:

| evaluation | `balanced`: labelled / correct | `strict`: labelled / correct |
|---|---|---|
| 115 maintainer-labelled issues, 11 repositories | 35.7% / 95.1% (39 of 41; 84–99%) | 8.7% / 100% (10 of 10; 72–100%) |
| 537 sealed issues, 8 repositories | 28.7% / 89.0% (137 of 154; 83–93%) | 4.3% / 87.0% (20 of 23; 68–95%) |

The ranges are 95% Wilson intervals. They are wide because the counts are small: 10 of 10 correct is still
consistent with a true precision of 72%. They also treat issues as independent, although issues from one
repository resemble each other, so the real uncertainty is larger.

The thresholds target 90% (`balanced`) and 95% (`strict`) precision on development data. The point estimates
were above target on the first set and below it on the sealed one, so treat them as targets, not guarantees.

**V3 (not shipped).** A RoBERTa-base model trained on 32 more repositories beat v2.0.0 on every classification
benchmark (development macro-F1 0.746 vs 0.708 over 3 seeds). It failed the pre-registered sealed-set promotion
rule: its macro-F1 gain was not significant (+0.025, 90% CI −0.007 to +0.057), and its `balanced` labels were
less precise (83.3%). v2.0.0 stays in production. Details: [RESEARCH.md §11](docs/RESEARCH.md#11-v3-a-larger-model-evaluated-and-not-promoted--colab).

**Compared with an LLM.** On the same 227 issues, Claude Opus 5.6 was more accurate than IssuePilot. Claude Haiku
5.5 also scored higher, but by an amount that could be chance. The prompt and analysis plan were written before the
first scored call:

| system | macro-F1 (95% interval by repository) | accuracy | difference from IssuePilot | cost per 1,000 issues |
|---|---|---|---|---|
| IssuePilot v2.0.0 | 0.721 (0.622–0.807) | 74.9% | | no per-call fee |
| Claude Haiku 5.5 | 0.762 (0.668–0.836) | 79.3% | +0.040 (−0.021 to +0.121) | $0.48 |
| Claude Opus 5.6 | 0.806 (0.715–0.879) | 82.8% | +0.085 (+0.021 to +0.168) | $18.41 |

Haiku's answers change between runs: an unscored repeat reached 0.796. On the 73 issues where IssuePilot is
confident enough to add a label in `balanced` mode, it got 69 right, Haiku 66 and Opus 70. Using IssuePilot there and
an LLM for the rest was about as accurate as the LLM alone, with 32% fewer calls. IssuePilot needs no API key and
sends issue text nowhere. Method, caveats and 15 disagreements: [docs/LLM_COMPARISON.md](docs/LLM_COMPARISON.md).

**CPU inference** (one issue per call, single thread, Colab CPU):

| backend | cold start | median latency | peak memory |
|---|---|---|---|
| PyTorch | 9.72 s | 366 ms | 1,003 MB |
| **ONNX FP32 (shipped)** | **1.85 s** | **298 ms** | **777 MB** |

Before packaging, the ONNX model must match PyTorch on 300 development issues and at every input length from 3
to 256 tokens: same class, same label-or-abstain decision, and confidence within 1.3e-6. INT8 quantisation was
4× smaller but changed 4.7% of decisions, so it was not shipped.

On GitHub-hosted runners the whole job took 15–25 s (median 20 s, 19 live runs). That includes 6–10 s to install
hash-locked dependencies and 5–11 s to download, verify and run the 245 MB model ([live test](docs/LIVE_TEST.md)).

## How it works

```mermaid
flowchart LR
  E[issue opened] --> P[clean title + body]
  P --> T[tokenize, ≤256 tokens]
  T --> M[DistilBERT, ONNX Runtime CPU]
  M --> C["softmax(logits / T)<br/>calibrated confidence"]
  C --> D{clears per-class<br/>threshold?}
  D -- yes, strict/balanced --> L[add label]
  D -- no, or suggest --> S[run summary]
```

The model was trained on the 18,036 issues with a type label among the 20,378 in the training split, from 17
repositories. Those come from a dataset of 52,415
issues across 27 repositories; the other 10 repositories were held out for validation and testing. Two choices
mattered most:

* **Label-set masking.** Many projects never use a `question` label, so during training the loss is computed
  only over the classes each issue's own repository uses. This added 2.5 macro-F1 points on held-out
  repositories.
* **Temperature scaling** makes confidence mean what it says. Expected calibration error fell from 0.130 to
  0.015 on the validation repositories the temperature was fitted on, and from 0.084 to 0.045 on four unseen
  development repositories. That is what makes the per-class abstention thresholds meaningful.

Components, safety rules and the release gate are described in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Limitations

* About one prediction in four is wrong on a new repository. That is why `suggest` is the default and
  labelling is opt-in.
* Label precision varies by repository. On the sealed set, `balanced` labels were 89.0% correct and `strict`
  labels 87.0% (only 23 labels, 95% interval 68–95%), below their 90% and 95% targets. Try `suggest` on your repository before
  turning on labelling.
* A large LLM is more accurate, if you can send it your issues: Claude Opus 5.6 got 82.8% right against 74.9%.
* `question` is the weakest class (F1 0.59 on fresh repositories). In `balanced` mode, 5 of 7 `question` labels
  were correct, too few to give a rate (95% interval 36–92%). To never apply it, leave `question` out of the label mapping.
* The fresh evaluation is small: 227 issues from 11 repositories. Per-language figures rest on 12–47 issues
  each.
* Inputs are cut to 256 tokens. Truncated issues were 71.4% accurate, against 79.8% for issues that fit.
* The model was trained on large, English-language developer-tool projects. Other kinds of tracker are
  untested.
* The final-test repositories were held out from this model but were used to train an earlier version (V1).
  The 11-repository set is the fully independent check.

## Documentation

| | |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | components, decision rules, security model, release gate |
| [docs/RESEARCH.md](docs/RESEARCH.md) | data, splits, every experiment, calibration, the fresh-repository and sealed evaluations, V3 and why it was not shipped |
| [docs/LLM_COMPARISON.md](docs/LLM_COMPARISON.md) | IssuePilot and two LLMs on the same 227 issues: accuracy, cost, speed, a hybrid, and 15 disagreements |
| [docs/LIVE_TEST.md](docs/LIVE_TEST.md) | live GitHub test: scenarios, run links, timings |
| [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) | setup, tests, reproducing results, notebooks, publishing a model release |
| [model-v2.0.0](https://github.com/adamkuhn1/IssuePilot/releases/tag/model-v2.0.0) | the release asset (245 MB, SHA-256 `94214d68…`) and its release report |

## Development

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                              # about a minute: synthetic data and a tiny test model
python scripts/evaluate_release.py     # downloads the published model and reproduces the fresh-repository results
```

`issuepilot/` holds the training and release pipeline, and `issuepilot/predict.py` is the inference code the
Action runs. `action/triage.py` is the Action itself. Retraining needs the original dataset (Google Drive) and
Colab. [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) covers the code layout, tests, notebooks and releases.

## License

The source code is [MIT](LICENSE). The model weights and tokenizer are Apache-2.0 (derived from
`distilbert-base-uncased`), and the evaluation issues in `artifacts/realworld/` belong to their authors. See
[docs/LICENSING.md](docs/LICENSING.md).
