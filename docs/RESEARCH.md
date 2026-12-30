# IssuePilot: research notes

The README covers using the tool. This document covers how the model was built and evaluated, every
experiment that was run, and what did not work.

Status key: ✅ executed in Google Colab and checked against the notebook output (`notebooks/training.ipynb` on a T4,
`notebooks/release.ipynb` on CPU) · 💻 executed locally on CPU.

**Code for these results.** Everything below was produced by the code and notebooks at commit
[`aa4dc49`](https://github.com/adamkuhn1/IssuePilot/tree/aa4dc49). Notebook section numbers (§) refer to that
version. The current repository keeps only what the shipped model needs: the training recipe of `e4`, the
release pipeline and the Action. The other experiments (frozen and partially frozen encoders, learned priority),
the data-audit module, the V1 code and the pre-registered V2 plan are at that commit.

## 1. Data

* **52,415 issues from 27 active open-source repositories** (2019–2026), collected with the GitHub REST API in
  V1 and restored from Drive in V2 (never re-collected). Dataset version `f4c62f64ed`.
* Each repository's own labels are mapped to shared classes by hand (`issuepilot/repos.py`,
  `docs/label_survey.md`): `bug`, `feature` (feature request / enhancement), `question`, plus priority levels
  where a repository has them. Issues carrying two classes are dropped; nothing is relabelled from model
  output or keywords.
* Cleaning (`issuepilot/text.py`): strip HTML comments, headings, checkboxes, `_No response_`, images and URLs;
  shorten long code blocks and `<details>`; remove type markers from titles (`[BUG]`, 🐛); replace the
  repository's own name with `[project]`; remove lines that recur in ≥5% of one repository's issues
  (template prose, found without labels). Bots, exact duplicates and near-duplicates are removed.
* Input: `[CLS] title [SEP] body [SEP]`, at most 256 tokens; the title keeps up to 48 tokens; a long body keeps
  its first 70% and last 30% of the budget (problem statement at the top, error output at the bottom).
  Training and serving share this one function (`predict.build_input_ids`); a test checks they produce
  identical token IDs.

## 2. Splits (V2)

V1 chose models on validation data drawn from its training repositories, which rewards memorising those
repositories: BERT won on V1's validation split and lost on unseen repositories. V2 splits by repository:

| split | repositories | issues | used for |
|---|---|---|---|
| train (+ val_iid, test_iid, test_temporal) | 17 others | 20,378 train, 18,036 with a type label | training; in-distribution checks |
| `val_repo` | kubernetes, aspnetcore, pandas | 6,471 | every decision: early stopping, model choice, temperature |
| `dev_unseen` | ray, terminal, terraform, ClickHouse | 7,806 | development benchmark (V1's unseen set, already inspected) |
| `test_final` | dart-lang/sdk, keycloak, zulip | 6,367 | scored **once**, after all choices, behind a code guard |

> **Caveat:** the three `test_final` repositories were held out from every V2 model, but they **were in V1's
> training data** (and V1's aggregate test scores). No decision in V2 was made from them, but they are not
> "never seen by the project". The real-world set (§8) is the fully fresh evaluation.

## 3. Data audit (💻 local replica, ✅ repeated in Colab section 3)

* **`question` is the weak class:** TF-IDF per-class F1 bug .83, feature .75, question .40.
* **32% of training issues come from repositories with no question label** (rust, flutter, angular, ansible,
  airflow, MetaMask). For those issues "not a question" is missing information, not evidence, yet plain
  cross-entropy treats it as evidence. → experiment e4.
* **The text reveals the repository**: 90% accuracy over 27 repositories from cleaned text; a repository-prior
  "model" reaches .435 macro-F1 in-distribution. In-distribution scores flatter every model.
* Repository-balanced sample weights changed nothing (.641 → .643 val_repo) and were dropped.
* No dominant template n-gram survived cleaning. 54% of bug reports exceed 256 tokens.

## 4. Issue-type experiments (✅ Colab, DistilBERT unless noted, chosen by `val_repo` macro-F1)

| run | change | val_repo | dev_unseen | trainable params | train time (T4) |
|---|---|---|---|---|---|
| TF-IDF + logistic regression | baseline | .643 | .659 | — | 4.6 min (CPU) |
| TF-IDF, repository-balanced | baseline variant | .636 | .650 | — | 3.9 min |
| e0 full fine-tuning | V1 recipe (lr 5e-5) | .665 | .699 | 66.37M | 9.8 min |
| e1 frozen encoder | linear probe only | .646 | .652 | 2.3K | 4.2 min |
| e2 partial fine-tuning | top 2 of 6 layers | .679 | .714 | 14.18M | 4.0 min |
| e3 lower LR + regularisation | lr 2e-5, wd .05, smoothing .1 | .681 | .712 | 66.37M | 6.5 min |
| **e4 label-set masking** | type loss only over the classes the issue's repository uses | **.690** | **.724** | 66.37M | 10.4 min |
| p2 shared type+priority | multi-task | .672 | .701 | 66.37M | 10.5 min |

* **Chosen: e4** (highest `val_repo`). It also has the highest `dev_unseen` score, which was not used to choose.
* **Label-set masking** (`train.masked_cross_entropy`): for an issue from a repository that never uses the
  `question` label, the softmax in the loss runs over bug and feature only, so the model is not taught "this is
  not a question" by a repository that could not have said so. Masking is a training-time change only; at
  inference the softmax runs over all three classes (a new repository's label set is unknown). Measured benefit
  over the same recipe without masking (e0): **+2.5 points on `val_repo`, +2.5 on `dev_unseen`**.
* **Partial fine-tuning** (e2) trained 4.7× fewer parameters in 40% of the time and scored higher than full
  fine-tuning (e0) on both development splits. It and e3 support the V1 diagnosis of overfitting to training
  repositories.
* Run-to-run noise is about ±1 point (V1 bootstrap CI half-width ≈ 1.1), so e2/e3/e4 differ from each other by
  about one noise width; all three clearly beat e0 and TF-IDF.

**Final test (✅, once, e4, 5,399 labelled issues):** accuracy **76.5%**, macro-F1 **.710**.

## 5. Calibration and abstention (✅)

Temperature scaling: one scalar T fitted on `val_repo` (T = 1.78 for e4). Expected calibration error on
`val_repo` .130 → .015; on `dev_unseen` .084 → .045.

Per-class thresholds: for each predicted class, the lowest confidence at which the accepted predictions reach
90% (balanced) or 95% (strict) precision with ≥30 accepted; a class that never gets there is never auto-applied.
V2 fitted them on `val_repo`:

| thresholds fitted on val_repo | coverage | precision of applied labels | per class (applied, precision) |
|---|---|---|---|
| 90%, on val_repo | 29.3% | 90.0% | bug 40 @ .90 · feature 1,453 @ .90 · question 162 @ .90 |
| 90%, on dev_unseen | 23.3% | 89.2% | bug 168 @ **.976** · feature 1,330 @ **.882** · question 220 @ .886 |
| 90%, on test_final | 34.2% | 84.6% | bug 128 @ .977 · feature 1,589 @ **.833** · question 127 @ .874 |
| 95%, on val_repo | 13.9% | 95.0% | feature only (bug and question never reach 95%) |
| 95%, on dev_unseen | 8.8% | 91.6% | feature only |
| 95%, on test_final | 14.2% | 92.3% | feature only |

Two findings: thresholds from 3 repositories do not transfer evenly (too strict for bug, too loose for
feature), and "strict" in V2 only ever labels features. **Release change (no retraining):** thresholds are
re-fitted on `val_repo` + `dev_unseen` pooled (7 repositories), fixed by a rule in
`notebooks/release.ipynb` §3 before the real-world evaluation (✅):

| shipped thresholds | bug | feature | question |
|---|---|---|---|
| balanced (90%) | .848 | .795 | .780 |
| strict (95%) | .899 | .904 | .849 |

| pooled thresholds, applied to | coverage | precision | bug | feature | question |
|---|---|---|---|---|---|
| balanced, val_repo | 34.1% | 88.7% | 378 @ .815 | 1,388 @ .905 | 156 @ .904 |
| balanced, dev_unseen | 32.8% | 91.1% | 952 @ .934 | 1,257 @ .895 | 207 @ .899 |
| strict, val_repo | 9.1% | 95.5% | 49 @ .878 | 442 @ .966 | 23 @ .913 |
| strict, dev_unseen | 7.3% | 94.8% | 220 @ .968 | 292 @ .928 | 23 @ 1.000 |

Every class can now be applied in strict mode, and balanced coverage rose from 23–29% to 33–34%. Variation
remains: per repository, balanced precision ranged from 81.6% (aspnetcore) to 95.5% (terraform), and bug labels on
val_repo were only 81.5% right. These are in-sample numbers (the thresholds were fitted on this data); §8 is the
out-of-sample check.

## 6. Priority: a negative result (✅)

Learned priority was tried three ways; none beat logistic regression on TF-IDF features:

| model | val_repo | dev_unseen | elevated recall (dev_unseen) |
|---|---|---|---|
| TF-IDF LR, 4 levels | .326 | **.341** | .438 |
| p1 DistilBERT, dedicated, 4 levels | .308 | .290 | .424 |
| p2 shared encoder (type + priority heads, masked) | .309 | .320 | .420 |
| TF-IDF LR, 2 levels (normal vs high/critical) | .621 | **.609** | .490 |
| p3 DistilBERT, 2 levels | .594 | .577 | .518 |

Priority depends on context the text does not contain (release schedules, who is affected, the project's own
scale), and repositories use the levels differently. Even the best model misses about half of high/critical
issues. **Priority is not shipped**: the release bundle contains the type head only.

## 7. Deployment backend (✅)

Release notebook §6: 200 `dev_unseen` issues, one issue per call, 1 CPU thread, a fresh process per backend,
Colab CPU runtime:

| backend | size | cold start | median latency | p95 latency | peak memory | accuracy | ECE | agreement with PyTorch |
|---|---|---|---|---|---|---|---|---|
| PyTorch | 265.5 MB | 9.72 s | 365.8 ms | 703.1 ms | 1,003 MB | 76.0% | .054 | — |
| **ONNX FP32** | 265.6 MB | **1.85 s** | **298.5 ms** | 660.3 ms | **777 MB** | 76.0% | .054 | 100% |
| ONNX INT8 | 66.7 MB | 3.53 s | 241.5 ms | 466.3 ms | 541 MB | 75.0% | .076 | 98.5% |

An earlier run in `notebooks/training.ipynb` (a different Colab machine) measured PyTorch 5.77 s / 214.8 ms, FP32
1.62 s / 219.6 ms and INT8 0.75 s / 160.3 ms; its peak-memory column was invalid (`ru_maxrss` of a process
started from the notebook kernel reported the kernel's 4.3 GB; fixed to read `/proc/self/status` VmHWM). The
ranking is stable across runs; absolute timings are not.

Release gate (`export.verify_backends`, `DEPLOY_RULE`), release notebook §5: 300 length-stratified `dev_unseen`
issues (60 per bucket: ≤32, 33–64, 65–128, 129–255, 256+ tokens), plus an exact-length sweep (3…256 tokens) and a
padded batch, compared with PyTorch:

| backend | same class | same decision (90% / 95%) | max confidence difference | accuracy (PyTorch 82.3%) | passes |
|---|---|---|---|---|---|
| **model.onnx (FP32)** | 100% | 100% / 100% | 0.0000013 | 82.3% | ✅ |
| model.int8.onnx | 98.7% | 95.3% / 95.3% | 0.136 | 83.0% | ❌ |

FP32 agreed in every length bucket (max difference ≤1.3e-6), so the export's tracing warnings are benign. INT8's
small accuracy *gain* on this sample is noise; the 4.7% of issues whose label/abstain decision changes is what
rules it out. The release asset (`issuepilot-model.tar.gz`, 245.0 MB, `config.json` + `model.onnx` +
`tokenizer.json`) has SHA-256 `94214d68eadc45c6fbea09f53b87f630057f1a15bbe23cd75cbdcf4b6a0f712b`.

## 8. Real-world evaluation (✅)

**Set:** issues from 11 repositories never used in V1 or V2: tokio (Rust), poetry and pydantic (Python),
nlohmann/json (C++), hugo (Go), rubocop (Ruby), axios and jest (JavaScript), Alamofire (Swift), tauri
(Rust/TypeScript), spring-boot (Java). `scripts/collect_realworld.py`, seed 20261213, created 2024-01 to 2026-11.

* Ground truth is each repository's own category label. 227 scored issues (bug 87, feature 90, question 50) and
  7 with two category labels kept apart as ambiguous.
* **Who labelled matters.** In a random sample, 65% of labels were applied by the issue author through an issue
  template at creation. The Action skips issues that already have a category label, so the issues it actually
  acts on look like the **maintainer-labelled** subset (115 issues), which is reported separately.
* Questions are rare in practice: several repositories route them to GitHub Discussions (nlohmann/json has none
  labelled since 2024; hugo and rubocop one each).
* Template skew (💻): new repositories have no learned boilerplate list, so the model sees their template prose.
  On the development repositories that prose is 0–4.4% of body characters after generic cleaning, so no
  template-fetching was added; the real-world numbers measure this deployment condition directly.

**Results** (release notebook §7, shipped bundle, thresholds fixed in §3):

| subset | n | accuracy | macro-F1 | balanced: coverage / precision (labels) | strict: coverage / precision (labels) |
|---|---|---|---|---|---|
| random sample | 173 | 71.1% | .688 | 28.3% / 95.9% (49) | 5.2% / 100% (9) |
| **maintainer-labelled** | 115 | **79.1%** | **.780** | 35.7% / 95.1% (41) | 8.7% / 100% (10) |
| all scored | 227 | 74.9% | .721 (95% CI .658–.779; by-repository bootstrap .626–.805) | 32.2% / 94.5% (73) | 6.2% / 100% (14) |

Precision of the applied labels, with 95% Wilson intervals (`evaluate.wilson_interval`):

| subset | balanced | strict |
|---|---|---|
| random sample | 47 of 49: 95.9% (86.3–98.9%) | 9 of 9: 100% (70.1–100%) |
| maintainer-labelled | 39 of 41: 95.1% (83.9–98.7%) | 10 of 10: 100% (72.2–100%) |
| all scored | 69 of 73: 94.5% (86.7–97.8%) | 14 of 14: 100% (78.5–100%) |

These intervals treat issues as independent. Issues from one repository are not, so the true uncertainty is
larger. No strict interval excludes the 87.0% later measured on the sealed set (§11).

Baseline on the same 227 issues: TF-IDF + logistic regression (refitted on V2 train, saved C) **.629** macro-F1,
68.7% accuracy.

| class | precision | recall | F1 | n | | predicted → | bug | feature | question |
|---|---|---|---|---|---|---|---|---|---|
| bug | .724 | .874 | .792 | 87 | | bug | 76 | 7 | 4 |
| feature | .810 | .756 | .782 | 90 | | feature | 14 | 68 | 8 |
| question | .684 | .520 | .591 | 50 | | question | 15 | 9 | 26 |

**Demonstration.** Ten issues drawn **at random** (seed 0, not hand-picked) from repositories the model never saw, compared with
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

* **Per mode and class (all 227):** balanced applied bug 13 (100% right; 95% Wilson interval 77–100%), feature
  53 (96.2%; 87–99%), question 7 (71.4%; 36–92%); strict applied 2 / 11 / 1, all right, too few per class to
  say more. Labels are applied mostly for features; balanced recall of bug
  is 15% and of question 10%.
* **Helpfulness on maintainer-labelled issues:** suggest mode shows a correct top prediction 79.1% of the time;
  balanced applies a correct label to 33.9%, a wrong one to 1.7% (2 issues) and leaves 64.3% alone; strict
  applies a correct label to 8.7% and never a wrong one.
* **Who labelled:** template-labelled issues scored lower (n 112, accuracy 70.5%, F1 .649) than
  maintainer-labelled ones. Author-chosen template labels are noisier ground truth.
* **Length:** truncated issues (256 tokens, n 133) 71.4% accuracy / .669 F1; shorter issues 70–86% by band.
  Stack traces (n 24) 83.3%; code blocks (n 146) 75.3%; short or empty bodies (n 13) 76.9%.
* **Language** (n 12–47 each, too few for conclusions): Rust/TypeScript 93.3%, Ruby 88.2%, Java 85.0%,
  JavaScript 79.5%, Go 76.2%, Python 70.2%, Rust 69.2%, Swift 53.3%, C++ 33.3% (nlohmann/json, 12 issues).
* **V2 thresholds instead** (context only, not used to choose): balanced 29.1% coverage / 93.9% precision,
  strict 11.0% / 100%, on the same predictions. Pooled thresholds trade some strict coverage for balanced
  coverage and bring bug and question into strict mode.
* **Ambiguous issues** (7, two category labels): the model agreed with one of the labels on all 7; one
  (tauri#14092, feature + question → question) cleared the balanced threshold.
* No independent human review of the labels was done, so human–maintainer agreement is not reported.

**Limitations of this evaluation:** 227 issues from 11 repositories is small; the confidence interval spans
about 12 F1 points, `question` rests on 50 issues, and per-language results on 12–47.

## 9. History (V1, ✅ Colab)

Same data, V1 splits (validation from training repositories): DistilBERT .738 macro-F1 on unseen repositories
(CI .726–.748), BERT-base .713, TF-IDF .693; ECE .068 → .033 with T = 1.21. V1 and V2 numbers are not directly
comparable: V2 trains on 20,378 instead of 28,467 issues. V1 code, notebook and documents: `archive/v1/` at
commit [`aa4dc49`](https://github.com/adamkuhn1/IssuePilot/tree/aa4dc49/archive/v1).

## 10. Live integration (✅ GitHub-hosted runners)

The published Action and model were tested on a public sandbox repository: classification in every mode,
labelling, abstention, preservation of human labels, idempotent re-runs, one-time comments, hostile input, and
failure on a wrong checksum, a missing model or missing permissions. A job took 15–25 s (median 20 s). Two
logging bugs were found and fixed. Run links and timings: [LIVE_TEST.md](LIVE_TEST.md).

## 11. V3: a larger model, evaluated and not promoted (✅ Colab)

V3 asked whether more data or a stronger encoder would beat v2.0.0 on repositories it never saw. Every rule below
was fixed before the first V3 model was trained; v2.0.0 was never modified during the work.

**Method.**

* **Selection data:** pooled `val_repo` + `dev_unseen` (7 repositories, never trained on). A change was kept only if
  its mean macro-F1 over **3 seeds** rose by ≥ max(0.015, 2 × the e4 seed s.d.) and neither split fell by more
  than 0.01. A larger model also had to beat the cheapest eligible recipe by the same rule.
* **Seed noise was measured, not assumed:** e4 was retrained with two more seeds (s.d. .004). The candidate is its
  pre-fixed seed-42 run, not its best seed.
* **Training supplement:** issues from 32 additional repositories (8 languages) chosen from a label survey of 85, with
  bot, duplicate and cross-split near-duplicate removal against every evaluation repository.
* **Sealed final set:** 8 further repositories, assigned at random and collected **before any V3 training**: 537
  scored issues (Chart.js, eslint, vault, helm, numpy, protobuf, pip, rust-analyzer). Its SHA-256 was recorded at
  collection and checked before scoring. It was scored exactly once per model, with every use logged.
* **Promotion rule (pre-registered):** the candidate replaces v2.0.0 only if it passed the development rule, its
  macro-F1 gain has a paired 90 % interval above 0 (repositories resampled), and in **both** balanced and strict
  mode it accepts ≥ 30 predictions with accepted accuracy ≥ 90 % / 95 %, not more than 0.02 below v2.0.0, and
  coverage not more than 0.02 below v2.0.0. It must also fit the Action's CPU budget. Accuracy and coverage are
  judged together, so a model cannot qualify by abstaining.
* **v2.0.0 as shipped:** on the sealed set it was scored with the published release asset itself, so its real
  thresholds and ONNX graph were used.

**Development results** (pooled development repositories; mean over seeds where 3 were run):

| recipe | seeds | macro-F1 | question F1 | coverage at 95 % | kept? |
|---|---|---|---|---|---|
| e4 (v2.0.0 recipe) | 3 | .708 ± .004 | .537 | 6.0 % | baseline |
| 512-token input | 1 | .706 | .547 | 1.3 % | no (−.002) |
| regularisation (lr, weight decay, smoothing, dropout) | 1 | .716 | .545 | 1.9 % | no (+.008) |
| top-2 layers trained only | 1 | .716 | .543 | 7.9 % | no (+.008) |
| e4 + supplement | 1 | .716 | .542 | 12.6 % | no (+.008) |
| **RoBERTa-base + supplement** | 3 | **.746 ± .004** | **.591** | 15.4 % | **yes** (+.038; val_repo +.028, dev_unseen +.046) |

The longer input, the regularisation and partial fine-tuning did not help, which closes the 512-token hypothesis
from V2. DeBERTa-v3-base was not run: its usual margin over RoBERTa is at or below the keep threshold, at about
1.7× the GPU time.

**Benchmarks that were reported but never used to choose** (candidate = RoBERTa-base + supplement, seed 42):

| benchmark | v2.0.0 | candidate |
|---|---|---|
| V2 final test, 3 repositories (n 5,399): macro-F1 / accuracy | .710 / 76.5 % | .767 / 81.1 % |
| NLBSE'24 test (n 1,500): macro-F1 / question F1 | .722 / .654 | .753 / .694 |
| NLBSE'24 without vscode, a training repository (n 1,200): macro-F1 | .716 | .757 |
| 11-repository real-world set (n 227): macro-F1, paired 90 % CI of the gain | .721 | .754 (gain −.020 … +.090) |
| same: balanced coverage / accepted accuracy | 32.2 % / 94.5 % | 48.5 % / 89.1 % |
| CPU latency, PyTorch, 2 threads: median / p95 | 223 / 535 ms | 428 / 1,181 ms |
| weights / parameters | 266 MB / 66M | 499 MB / 125M |

**Sealed evaluation** (537 scored issues, 8 repositories; paired, repositories resampled):

| criterion | required | v2.0.0 | RoBERTa | result |
|---|---|---|---|---|
| development keep rule | pass | — | +.038, 3 seeds | pass |
| macro-F1 gain, 90 % CI | lower bound > 0 | — | +.025 (−.007 … +.057) | **fail** |
| balanced: accepted predictions | ≥ 30 | 154 | 240 | pass |
| balanced: accepted accuracy | ≥ 90 %, ≥ v2 − 0.02 | 89.0 % | 83.3 % | **fail** (both) |
| balanced: coverage | ≥ v2 − 0.02 | 28.7 % | 44.7 % | pass |
| strict: accepted predictions | ≥ 30 | 23 | 56 | pass |
| strict: accepted accuracy | ≥ 95 %, ≥ v2 − 0.02 | 87.0 % | 92.9 % | **fail** (≥ 95 %) |
| strict: coverage | ≥ v2 − 0.02 | 4.3 % | 10.4 % | pass |

**Decision: v2.0.0 stays.** RoBERTa was better on every classification benchmark and labelled far more issues.
But its macro-F1 gain on the sealed set was not distinguishable from zero, and in balanced mode it bought
coverage with precision: 83.3 % of its labels were right, against 89.0 % for v2.0.0. Thresholds were not
re-fitted after the sealed scores were seen, and no other candidate was tried. Because the statistical rule
failed, no ONNX release was built; the CPU budget was therefore not reached.

**What the sealed set says about v2.0.0 itself.** Its thresholds were chosen on development repositories to give
90 % and 95 % precision. On the sealed repositories, its balanced labels were 89.0 % correct (137 of 154, 95 %
Wilson interval 83.0–93.0 %) and its strict labels 87.0 % (20 of 23, 67.9–95.5 %, fewer than the 30 needed for a
firm claim). Both point estimates are below target, although both intervals still include it. On the first fresh
set they were above it (94.5 % and 100 %). The precision targets therefore cannot be relied on for every new
repository. This is why `suggest` is the default and labelling is opt-in.

**Code and data.** The V3 tooling embeds the sealed issues, so it is kept in a private research branch. The
method, rules and results are recorded here. The training supplement is not redistributed.

## 12. Not done, on purpose

DeBERTa (see §11), LoRA, ensembles, hyper-parameter sweeps, re-collection, relabelling from model output, LLM
labels. Model development is closed. The clearest open problem is **precision transfer**: per-class thresholds
fitted on development repositories over-promise on some new ones (§11). Per-repository calibration from a
maintainer's first few labels would be the next thing to try, and `question` remains the weakest class.
