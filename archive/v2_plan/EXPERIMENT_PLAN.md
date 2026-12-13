# IssuePilot V2: experiment plan

Status key: ✅ executed (where) · ⏳ implemented and tested on synthetic data, **not yet run on the real data**.

## 1. What V1 established (executed in Colab, numbers checked against `IssuePilot_Research-3.ipynb`)

Type macro-F1 (bug / feature / question), dataset `f4c62f64ed` (52,415 issues, 27 repositories):

| model | val | test_iid | test_temporal | unseen repos |
|---|---|---|---|---|
| majority class | .210 | .210 | .236 | .231 |
| TF-IDF + LR | .754 | .782 | .762 | .693 |
| DistilBERT, full fine-tuning | .768 | .773 | .783 | **.738** |
| BERT-base, full fine-tuning | .776 | .775 | .779 | .713 |

Priority (4 levels), TF-IDF + LR: .524 test_iid → .360 unseen. 51% of unseen high-priority issues were missed.

What the V1 runs show:
* **Overfitting from epoch 2–3.** DistilBERT's validation loss was .486 → .478 → .556 → .713 while training loss
  kept falling (.666 → .129). BERT was the same.
* **Selection on in-distribution validation favours memorising seen repositories.** BERT won on `val` and lost
  on unseen repos. The validation split came from the training repositories, so it rewarded exactly that.
* **Errors are dominated by repository label semantics** (from reading the most confident errors). Ray uses
  `question` for RFCs and test reports. Angular files bug-template issues as `feature`. Terraform labels a
  crash report `enhancement`.
* **Sampling flattens class distributions** (e.g. vscode 636/638/628). Test metrics describe a balanced
  world, not a real issue stream.
* The "predictive n-grams" cell in V1 was never executed. Its output was stale. Section 3 of the V2 notebook
  runs it.

## 1b. Data audit and V2 baselines (✅ executed locally on CPU, 2026-12-12, on a local replica)

The local replica was re-collected with the archived V1 code. Its counts match the Colab run at every step
(60,528 raw → 52,415 final, identical drop counts). Its data-version hash differs (`d6174f0ff2`), so treat these
numbers as close to, not identical with, the Drive dataset. Notebook sections 3–4 reproduce them on the official
data. Full output: `artifacts/local_replica/results/analysis.md`.

* **V2 rebuilds V1 exactly**: same 52,415 rows, cleaned text, labels, splits and data version, from the same raw
  issues.
* **Question is the weak class.** TF-IDF per-class F1 on dev_unseen is bug .83, feature .75, **question .40**.
* **32.1% of training issues come from repositories that have no question label** (rust, flutter, angular,
  ansible, airflow, MetaMask). Four more training repositories use it for under 3% of issues (PowerToys,
  OpenSearch, streamlit, cockroach). Meanwhile the val_repo and dev_unseen repositories use it for 12–43%.
  The model learns "most issues are not questions" from repositories that could not label one. **→ e4 is
  justified** and is the chosen data improvement.
* **Repository-balanced weighting changes nothing** (val_repo .641 → .643, dev_unseen .657 → .657). Imbalance
  between repositories is not the problem, so it is dropped.
* **The text strongly reveals the repository**: 89.8% 27-way accuracy from cleaned text. A repository-prior-only
  "model" reaches .435 macro-F1 on test_iid. This explains why in-distribution scores flatter the models.
* **No dominant template n-gram survived cleaning.** The top features are generic ("add", "support", "how",
  "regression", "crash"), and only a few are repository-specific ("nightly" 89% rust, "st" 98% streamlit, "ts"
  53% TypeScript). The most common repeated "line" is the cleaner's own `... [N more lines]` marker for long
  code blocks. That marker is a genuine bug signal (long logs), not leakage.
* **Truncation is substantial**: 54% of bug issues exceed 256 tokens and 25% exceed 512. The head + tail
  strategy keeps the end of long logs. A 512-token run would be a later experiment.
* **TF-IDF on V2 splits (type)**: val_repo .641, dev_unseen .657. This is lower than V1's .693 because V2 trains
  on 20,378 instead of 28,467 issues (6 repositories moved to val_repo/test_final). V1 and V2 numbers are not
  directly comparable.
* **Thresholds transfer imperfectly.** Per-class 95%-precision thresholds fitted on val_repo accept 5.7% of
  val_repo issues at 95.0% accuracy, but on dev_unseen they accept 3.3% at 91.1%. Calibration differs between
  repositories, so the ~95% target on unseen repositories is not met by TF-IDF.
* **Priority (TF-IDF)**: 4-level dev_unseen .341 (elevated recall .44). 2-level normal-vs-elevated is .609 (elevated
  recall .49). Not reliable enough to apply automatically.

## 2. V2 split design (one change, versioned separately)

V1's data file and its `split` column are unchanged. V2 adds a derived `split_v2` column (data version
`f4c62f64ed-v2<hash>`):

| split_v2 | repositories | used for |
|---|---|---|
| train / val_iid / test_iid / test_temporal | the other 17, V1 assignment | training; in-distribution checks |
| **val_repo** | kubernetes, aspnetcore, pandas | early stopping, hyper-parameters, temperature, thresholds |
| **dev_unseen** | V1's unseen: ray, terminal, terraform, ClickHouse | development benchmark (already inspected) |
| **test_final** | dart-lang/sdk, keycloak, zulip | scored **once**, guarded by `i_am_done_tuning=True` |

Caveat: the `test_final` repositories were part of V1 training and of V1's aggregate test_iid scores. No
decision was ever made per repository on them, and V2 models never train on them.

## 3. Experiments (all DistilBERT, same splits, selection on val_repo)

| id | change from e0 | hypothesis | decision rule |
|---|---|---|---|
| baselines ✅ local | TF-IDF LR on V2 splits (+ repo-balanced weights) | gives the bar on the new splits | done: .641 val_repo / .657 dev_unseen; balancing no effect |
| **e0** ⏳ | V1 recipe (lr 5e-5, 4 epochs, full fine-tuning) | reference | — |
| e1 ⏳ | frozen encoder, linear probe | pretrained features alone generalise; cheap | keep if within 2 pts of e0 on dev_unseen |
| e2 ⏳ | top 2 of 6 layers trainable | fewer updated weights → less repo memorisation | adopt if ≥ e0 on val_repo |
| e3 ⏳ | lr 2e-5, 3 epochs, wd .05, label smoothing .1, dropout .2 | slower, regularised training overfits less | adopt if ≥ e0 on val_repo |
| e4 ⏳ | type loss only over classes the issue's repo uses | 32% of training issues come from repos with no question label, so their "not question" is missing data, not evidence | **justified by the audit (§1b)**; adopt if ≥ e0 on val_repo, mainly via question F1 |

The winner is chosen by `val_repo` macro-F1. `dev_unseen` is reported beside it and never used to choose.
Differences under ~1.5 points are within run-to-run noise (V1's bootstrap CI half-width was ~1.1 points) and are
reported as "no difference".

**Run first:** `e0` (the reference), then `e4` (the audit-backed fix), then `e1` (minutes) and `e3`.

## 4. Priority (learned only, from real priority labels)

| id | architecture |
|---|---|
| p1 ⏳ | A: a dedicated DistilBERT priority classifier (issues with priority labels only) |
| p2 ⏳ | B: shared encoder, type head + priority head; a missing priority label is masked out of the loss |
| p3 ⏳ (optional) | p1 with 2 levels: normal (low/medium) vs elevated (high/critical) |

Plain cross-entropy with mild class weights. All are evaluated on 4 levels (except p3) with macro-F1, per-class
P/R, elevated recall, mean level error and calibration, on val_repo and dev_unseen. Unless a model clearly
beats TF-IDF on dev_unseen, priority ships only as an experimental suggestion that is never applied as a label.

## 5. Confidence and abstention

For each run: temperature *T* is fitted on val_repo (NLL). Then, per class, the smallest threshold whose accepted
predictions reach 90% / 95% precision on val_repo (≥30 accepted), else "never auto-apply". Reported on
dev_unseen: coverage, accuracy on accepted, per-class precision, ECE before/after, and per-repository results.
V1 evidence (test_iid, in-distribution): a 0.90 global threshold gave 49.5% coverage at 94.8% accuracy. Whether
per-class val_repo thresholds hold up on *unseen* repositories is the open question.

## 6. Deployment

ONNX Runtime, int8 dynamic quantisation if its predictions agree with fp32 on ≥99% of a 200-issue sample and
accuracy drops by less than 0.5 points; fp32 ONNX otherwise. PyTorch is benchmarked for reference only.

## 7. Explicitly not done

RoBERTa/DeBERTa/LoRA, ensembles, hyper-parameter sweeps, re-collection, relabelling from model outputs or
keywords, and any change to V1 runs or files.
