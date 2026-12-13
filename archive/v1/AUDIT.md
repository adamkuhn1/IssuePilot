# Audit of the original project (`Kuhn_Adam_CPS535_Project-2.ipynb`)

The original notebook has 13 code cells. It fine-tunes a transformer to classify pandas
GitHub issues as Bug / Feature Request / Question and assigns priority with keyword rules.
Its reported result is **0.833 accuracy and 0.829 macro-F1 on 108 test issues**. This audit
explains why that number does not estimate real-world performance, and which parts are
worth keeping.

## 1. Dataset limitations

| Finding | Evidence in the notebook | Consequence |
|---|---|---|
| Single repository | Only `pandas-dev/pandas` is queried | No evidence about other projects. The target product (an installable GitHub App) runs on repositories it has never seen. |
| Very small | 539 issues after de-duplication (139 / 200 / 200) | A 108-issue test set gives a 95% CI of roughly ±7 accuracy points. Differences of a few points are noise. |
| Closed issues only, most recent pages | `state="closed"`, pages 1–10 | Selection bias toward issues that were resolved. Class mix depends on how fast each label accumulates. |
| Pull requests use up the page budget | The issues endpoint returns PRs and the loop skips them, but they count against `per_page=100` × 10 pages | Likely why "Bug" stopped at 139 while the other classes hit the 200 cap: pandas labels many PRs "Bug". |
| Unauthenticated, no retry, no caching | `requests.get` without a token, `raise_for_status()` | 60 requests/hour; a transient error kills the run and every run re-downloads everything. |
| Results not persisted | `project/…` is relative to a Colab VM | Lost on runtime reset. |

## 2. Label quality and class imbalance

* **Labels are noisy.** GitHub labels are applied by maintainers, sometimes late,
  sometimes wrongly. Herzig, Just & Zeller (ICSE 2013) found about a third of reports filed
  as bugs were not bugs. pandas "Usage Question" issues often describe behaviour the
  reporter thinks is a bug. Two of the three printed errors are exactly this ambiguity
  ("Actual: Question / Predicted: Bug").
* **Conflicting labels.** The notebook correctly drops issues with more than one target
  label (`issue_labels.intersection(labels) != {label}`). This is kept.
* **Imbalance** is mild (139 vs 200 vs 200) and partly an artefact of the caps. The class-
  weighted loss is reasonable, but the weights come from the training set *after* titles
  were duplicated as extra examples. This does not change the ratios, but it couples two
  unrelated design decisions.

## 3. Data leakage and shortcuts

* **Template leakage (the most important problem).** pandas has a separate issue template
  per type. `clean_text` removes markdown headings, HTML comments, code blocks and
  checkboxes, but other template text survives. The printed error example still contains
  `INSTALLED VERSIONS ------------------ commi…`, which is the bug template's
  `pd.show_versions()` block. A model can learn *which form the reporter used* rather than
  *what the issue says*. This inflates within-repo accuracy and does not transfer.
* **Removing code blocks removes real signal.** Tracebacks and reproduction snippets are
  legitimate evidence of a bug, available at creation time. Removing them is the wrong fix
  for template leakage. They should be kept (truncated), and the template scaffolding
  removed instead.
* **Title prefixes.** The `[BUG]`/`ENH`/`QST` prefix removal is correct and is kept and
  extended (bracketed and colon forms, emoji, conventional-commit style).
* **No near-duplicate handling.** Only exact `drop_duplicates(subset="text")` is used.
  Re-filed issues can sit in both train and test.
* **Train/test contamination through hyper-parameter search.** See §5.

## 4. Model architecture

* A DistilBERT/BERT encoder with mean pooling and a dropout + linear head is a sound
  baseline and is **kept**.
* `MAX_LEN = 128` with head-only truncation drops most of long bug reports. Errors and
  expected/actual behaviour are often at the end. Replaced with a reserved title budget
  plus head + tail truncation of the body (Sun et al., 2019), at 256 tokens by default.
* `forward(..., token_type_ids=None)` accepts but ignores segment ids. That is harmless
  for DistilBERT but inconsistent for BERT.
* **Priority is not learned.** `get_priority` is a keyword list ("crash" → High,
  "error" → Medium, Question → Low). It was never evaluated against ground truth. Its
  "reason" strings give a false impression of explainability.

## 5. Training methodology

| Issue | Detail |
|---|---|
| **No validation split** | 80/20 train/test only. Settings were changed while observing the test score (the commented-out `range(1,6)` → `range(1,11)` and `count == 100` → `200`), which makes the test set a validation set. |
| Over-training | 10 epochs, loss 49.3 → 0.06 (summed over batches), no early stopping, no learning-rate schedule or warmup, no gradient clipping. |
| Title duplication as augmentation | Each training issue is added twice: full text, and title alone. Test uses only the full text, so the train and test distributions differ. Not harmful by itself, but it is not evaluated. |
| No mixed precision, no gradient accumulation | Fine for 862 examples; does not scale. |
| Seeds | `random` and `torch` are seeded; NumPy and CUDA determinism are not. Batches are not length-grouped. |
| **Model/output mismatch** | The code sets `MODEL = "distilbert-base-uncased"`, but the saved cell output shows a `BertModel LOAD REPORT from: bert-base-uncased` and a 440 MB download (DistilBERT is ~265 MB). The reported metrics may come from BERT-base, not the model in the code. |

## 6. Evaluation weaknesses

* A single random 80/20 split within one repository: no temporal holdout, no unseen-
  repository test.
* No confidence intervals, so 0.83 vs 0.80 cannot be distinguished.
* "Before fine-tuning" means a random head on a pretrained encoder. This shows only that
  the head must be trained. It is not a baseline. There is no majority-class or TF-IDF
  baseline, so it is unknown whether the transformer is needed at all.
* Only three errors are shown, with no categorisation.
* The "manual review" threshold (max probability < 0.60) is applied to **uncalibrated**
  softmax outputs. Fine-tuned transformers are typically over-confident (Guo et al., 2017),
  so the threshold has no meaning as an error rate.
* The saved model (`state_dict` + encoder config) cannot be reloaded without the notebook's
  `IssueClassifier` class, and the label map and preprocessing are not stored.

## 7. Why classification performance may be insufficient (beyond the numbers)

1. **Construct ambiguity.** "Bug vs question" depends on intent, and the reporter often
   doesn't know. Label noise caps attainable accuracy, so near-duplicate label
   disagreement is measured in the new pipeline as an estimate of that ceiling.
2. **Distribution shift.** Vocabulary, templates and label conventions differ by project.
   In-distribution accuracy overstates what a new installation will see.
3. **Shortcut features.** Templates, title prefixes, and project-specific words are
   correlated with the label in-repo and absent or different elsewhere.
4. **Short effective context.** A 128-token head misses the most diagnostic part of long
   reports.

Model size alone does not address any of these. A bigger model fits shortcuts and noise
just as well.

## 8. Retain / replace / improve

| Component | Decision | Replacement / improvement |
|---|---|---|
| Three-class type taxonomy | **Retain** | Explicit out-of-scope handling (docs, chores, CI failures are dropped, not forced into a class). |
| Drop issues with conflicting labels | **Retain** | Generalised per repository; conflicts are counted in the data report. |
| Title prefix stripping | **Improve** | Broader patterns (brackets, colon, conventional-commit, emoji), switchable for ablation. |
| HTML-comment/heading/checkbox removal | **Improve** | Plus issue-form "_No response_", data-driven per-repo boilerplate lines, and project-name masking. |
| Code-block removal | **Replace** | Keep code/tracebacks, truncated to the first lines of each block. |
| Mean pooling + linear head | **Retain** | Also used for multi-task heads; CORAL ordinal head added. |
| Class-weighted cross-entropy | **Improve** | Inverse frequency^0.5 (configurable), computed per task on labelled rows only. |
| Unauthenticated `requests` loop | **Replace** | Authenticated client: rate-limit sleep, backoff, ETag cache, resumable cells, rename detection. |
| Single repo, closed issues | **Replace** | 27 repositories, 11 languages, open + closed, per-year sampling. |
| 80/20 split | **Replace** | train/val/test_iid + temporal holdout + unseen-repository holdout; de-duplicated before splitting. |
| 10 fixed epochs | **Replace** | Warmup + linear decay, early stopping on validation macro-F1, gradient clipping, AMP, accumulation. |
| Accuracy/F1 only | **Improve** | Per-class metrics, bootstrap and repo-cluster CIs, confusion matrices, ECE/reliability, risk–coverage, ordinal metrics. |
| Keyword priority | **Replace** | Supervised priority from maintainers' labels (independent and multi-task, multiclass vs ordinal), with documented label alignment. |
| 0.60 review threshold | **Replace** | Temperature-scaled probabilities; abstention threshold chosen on validation for a target accuracy. |
| `torch.save(state_dict)` | **Replace** | Self-contained bundle (weights, tokenizer, label maps, temperatures, thresholds, preprocessing), ONNX and INT8. |
