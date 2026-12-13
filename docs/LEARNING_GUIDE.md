# IssuePilot learning guide

This guide explains every idea IssuePilot uses, in the order data flows through it, with the actual code. Read it
top to bottom once, then use it as a reference. The interview questions at the end check that you can explain each
part without notes.

```
                         TRAINING (Colab GPU, issuepilot/)                     SERVING (CPU, no torch)
 GitHub API ─▶ collect.py ─▶ raw JSONL ─▶ dataset.py ─▶ parquet on Drive
                 (labels)      (Drive)     clean, dedup,      │
                                           map labels,        ├─▶ baselines.py  TF-IDF + LR
                                           split by repo      │
                                                              └─▶ train.py ─▶ model.py (DistilBERT + heads)
                                                                     │               │
                                                       evaluate.py ◀─┘               ▼
                                              (macro-F1, T, thresholds)       export.py ─▶ release asset (.tar.gz + sha256)
                                                                                 model.onnx (FP32, verified vs PyTorch)
                                                                                 tokenizer.json
                                                                                 config.json (T, thresholds)
                                                                                     │
                 GitHub "issue opened" ─▶ action/triage.py ─▶ predict.py ─▶ suggest / label / abstain
```

**The finished result in one paragraph** (numbers from the Colab runs; details in RESEARCH.md). The shipped
model is DistilBERT fine-tuned with label-set masking (`e4_distilbert_labelset_mask`), trained on 18,036
type-labelled issues from 17 repositories. On held-out repositories it scores macro-F1 .690 (validation, used
for every choice), .724 (development) and .710 on a final test scored once (76.5% accuracy, 5,399 issues), against
.643/.659 for TF-IDF + logistic regression. Temperature scaling cut validation calibration error from .130 to
.015. On 227 issues from 11 repositories never used in any version it scored macro-F1 .721 and 74.9% accuracy
(TF-IDF: .629 / 68.7%); on the 115 of them labelled by a maintainer, 79.1% accuracy, and `balanced` mode labelled
35.7% of those with 95.1% of labels right. It ships as ONNX FP32 because INT8 failed the release gate. Learned
priority never beat logistic regression and is not shipped. The Action was then tested live on GitHub-hosted runners
(21 scenarios, 15–25 s per job; [LIVE_TEST.md](LIVE_TEST.md)), which found and fixed two logging bugs.

---

## 1. The data and why the labels are hard

Each example is one GitHub issue: a **title**, a **body**, and the **labels** that maintainers applied. Labels are
repository-specific strings (`kind/bug`, `C-bug`, `Type: Bug`), so `repos.py` maps each repository's labels to
three shared types (bug / feature / question) and four priority levels (critical / high / medium / low).
`dataset.resolve()` turns an issue's label list into one class:

* two different type classes on one issue → **ambiguous, dropped** (1,001 issues in V1)
* several priority levels → keep the **highest** (escalation is common)
* no mapped label → **unknown** (`-1`), not "negative": the issue may simply never have been triaged

The labels are noisy by nature. Maintainers use them for workflow, not for us. In V1's most confident errors,
`ray` used `question` for RFCs and Angular filed issues written with the bug template as `feature`. Section 3 of
the notebook measures this, and the **manual label audit** estimates how often a careful human disagrees with the
repository's label. That disagreement rate is roughly the best accuracy any model can reach.

**Cleaning** (`text.py`) removes text that predicts the *repository* rather than the *issue*: HTML comments,
issue-template headings and checklists, lines that repeat in ≥5% of a repository's issues ("boilerplate"),
`[Bug]:` title prefixes, and the project's own name. It also shortens long code blocks and URLs. Without this,
a model learns "this template ⇒ bug", which works only on repositories with that template.

**De-duplication**: exact duplicates and near-duplicates (MinHash over word 3-grams, Jaccard ≥ 0.8) are removed,
so the same text cannot appear in both train and test.

## 2. Splits: what "unseen repository" means

A random split puts issues from the same repository in train and test, so a model can score well by memorising
repository habits. V2 therefore evaluates on **whole repositories** the model never trained on:

| split_v2 | role |
|---|---|
| train (17 repos) | gradient updates |
| **val_repo** (3 repos) | every decision: best epoch, hyper-parameters, temperature, thresholds |
| dev_unseen (4 repos) | V1's unseen set; inspected already, so a development benchmark |
| test_final (3 repos) | scored once, at the end (`evaluate_final(..., i_am_done_tuning=True)`) |

Why both a validation and a test set? Every time you look at a score and change something, information leaks
from that split into your choices. V1 selected on an in-distribution validation split. That favoured the model
that memorised seen repositories (BERT), and it then generalised worse to unseen repositories than DistilBERT.

## 3. Baseline: TF-IDF + logistic regression

`baselines.py`. **TF-IDF** turns text into a sparse vector: one dimension per word or character n-gram,
weighted by how often it appears in this issue (TF) and down-weighted if it appears in most issues (IDF).
**Logistic regression** learns one weight per feature per class:

```
score_c = w_c · x + b_c        P(c | x) = softmax(score)_c = exp(score_c) / Σ_k exp(score_k)
```

The baseline is fast (a minute on CPU), interpretable (you can read the top-weighted n-grams), and strong: 0.693
unseen macro-F1 in V1. A transformer has to beat it by more than noise to justify its cost. `C` (inverse
regularisation strength) is chosen on val_repo.

## 4. Tokenisation, input IDs and attention masks

A transformer reads **tokens**: sub-word pieces from a fixed vocabulary (`"crashes"` → `crash`, `##es`). Each
has an integer ID. IssuePilot builds `[CLS] title [SEP] body [SEP]`, at most 256 tokens:

```python
# issuepilot/predict.py: shared by training and serving, so both see identical input
def build_input_ids(title_ids, body_ids, tpl, max_length=256, title_max_tokens=48, head_fraction=0.7):
    title_ids = title_ids[:title_max_tokens]
    budget = max_length - len(tpl.prefix) - len(tpl.middle) - len(tpl.suffix) - len(title_ids)
    if len(body_ids) > budget:
        head = int(budget * head_fraction) if budget >= 16 else budget
        body_ids = body_ids[:head] + body_ids[len(body_ids) - (budget - head):]
    return tpl.prefix + title_ids + tpl.middle + body_ids + tpl.suffix
```

A long body keeps its head (the description) and its tail (often the error output or "expected vs actual").

Sequences in a batch have different lengths, so shorter ones are **padded**. The **attention mask** (1 = real
token, 0 = padding) tells the model to ignore padding, both inside attention and when pooling:

```python
# issuepilot/model.py
def pool(self, input_ids, attention_mask):
    hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
    mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * mask).sum(1) / mask.sum(1).clamp_min(1.0)  # mean over real tokens only
```

A test (`test_export_onnx_matches_torch_and_serving_matches_training`) checks that the serving path, which uses
the `tokenizers` library with no `transformers`, produces exactly the same IDs as training.

## 5. Encoders, contextual embeddings and classification heads

**DistilBERT** is a 6-layer transformer encoder (66M parameters), distilled from 12-layer BERT. Each layer uses
**self-attention**: every token's vector is updated as a weighted mix of all tokens' vectors. The weights come
from how well the token's *query* matches the other tokens' *keys*. After 6 layers each token has a
**contextual embedding** (768 numbers) that depends on the whole issue. "crash" next to "please add support for"
ends up in a different place than "crash" next to a stack trace.

IssuePilot averages the token vectors (mean pooling) into one 768-d issue vector, applies dropout, and then
applies a **head**: one linear layer per task.

```python
self.heads = nn.ModuleDict({f"{task}_task": nn.Linear(hidden, n) for task, n in num_classes.items()})
...
return {task: self.head(task)(pooled) for task in self.tasks}     # logits per task
```

The head's outputs are **logits**, unnormalised scores. Softmax turns them into probabilities.

## 6. Cross-entropy, backpropagation and training

**Cross-entropy** is the negative log-probability that the model gave the correct class: `-log P(y | x)`.
Confident and right ≈ 0, confident and wrong → large. IssuePilot's loss adds three things to the plain version:

```python
# issuepilot/train.py
labelled = y >= 0                                   # 1) unknown labels (-1) contribute nothing
logits, y = logits[labelled].float(), y[labelled]
log_p = F.log_softmax(logits.masked_fill(~allowed, -1e4), dim=-1)   # 2) optional label-set mask
loss = -log_p.gather(1, y[:, None]).squeeze(1)
w = class_weight[y]                                 # 3) rarer classes weigh more
return (w * loss).sum() / w.sum()
```

**Class weights** are `(N / count_c) ** 0.5`: a compromise between ignoring imbalance (power 0) and full
inverse frequency (power 1), which over-predicts rare classes.

**Backpropagation** computes, with the chain rule, how much each of the 66M weights contributed to the loss (its
gradient). **AdamW** then moves each weight a small step against its gradient, with per-weight adaptive step
sizes and **weight decay**, a pull towards zero that acts as regularisation. The **learning rate** schedule
warms up linearly over the first 6% of steps (large early updates would wreck the pretrained weights) and then
decays linearly to zero. Gradients are **clipped** to norm 1. On a GPU, **mixed precision** (fp16 autocast with a
gradient scaler) roughly halves time and memory.

## 7. Transfer learning, freezing and overfitting

**Transfer learning**: the encoder was pretrained on general English (predicting masked words), so it already
"knows" language. We only need to adapt it. How much of it to update is an experiment:

```python
# issuepilot/model.py: set_trainable_layers
None -> full fine-tuning: all 66M weights train                 (e0, e3)
0    -> frozen encoder: only the head trains ("linear probe")   (e1)
k    -> top k transformer layers + head train                   (e2: k = 2)
```

Lower layers hold general features (syntax, word meaning) and upper layers task-specific ones. Updating fewer
weights gives the model less capacity to memorise repository quirks. For the frozen case, IssuePilot computes
the pooled vectors once and fits scikit-learn logistic regression on them, then copies its weights into the
linear head. That gives the same model, trained in minutes, with C chosen on val_repo.

**Overfitting** means the model fits the training set's noise rather than the signal. Its sign is training loss
falling while validation loss rises, which V1 showed from epoch 2–3. Remedies used here:
* **early stopping**: keep the epoch with the best val_repo macro-F1, and stop after 2 epochs without improvement
* a smaller learning rate, more weight decay, more dropout, and **label smoothing**, which trains towards
  90%/5%/5% instead of 100%/0/0 and fits noisy labels better (e3)

## 8. Multi-task learning and label masking (priority)

Only ~35% of issues have a priority label, and most of those also have a type label. Architecture **B** (`p2`)
shares one encoder and adds two heads. Each batch's loss is `loss_type + loss_priority`, and each term ignores
issues without that label (`y = -1`). Nothing is guessed: an issue without a priority label teaches the type
head and the shared encoder, but not the priority head. Architecture **A** (`p1`) trains a separate model only on
issues with a priority label. Multi-task learning helps when the tasks share useful features and the data for one
task is scarce. It hurts when they compete for the encoder's capacity. That is why both are run.

**Label-set masking** (e4) applies the same idea to type. Seven repositories have no `question` label, so a rust
issue labelled `bug` was never a candidate for `question`. Penalising the model for P(question) on it teaches
"rust-style issues are never questions", a repository artefact. The mask removes `question` from that issue's
softmax during training only. Measured: e4 vs the same recipe without the mask (e0), +2.5 macro-F1 points on
both val_repo (.665 → .690) and dev_unseen (.699 → .724).

```python
# issuepilot/train.py: masked_cross_entropy (the mask is -1e4 on classes the repository never uses)
log_p = F.log_softmax(logits.masked_fill(~allowed, -1e4), dim=-1)
```

At inference there is no mask: a new repository's label set is unknown, so the softmax covers all three
classes. A common follow-up is "doesn't that create a train/serve mismatch?" Partly: the model never had to
separate question from bug on rust-style issues. The evaluation on unseen repositories is computed without the
mask, exactly as served, so the reported numbers include that effect.

**The priority result was negative**: a dedicated model (.290 dev_unseen macro-F1), the shared two-head model
(.320) and a two-level model (.577) all scored below TF-IDF + logistic regression (.341 and .609). Priority depends
on context that is not in the text, so it is not shipped. Saying this plainly is part of the result.

## 9. Metrics: macro-F1, ordinal error and repository-level uncertainty

* **Precision** of class c: of the issues we called c, the fraction that are c. **Recall**: of the issues that
  are c, the fraction we found. **F1** is their harmonic mean.
* **Macro-F1** averages F1 over classes equally, so the rare `question` class counts as much as `bug`. Accuracy
  would let a model that never predicts `question` look good.
* For priority, a mistake of one level (high → medium) is better than three (critical → low): we report the
  **mean level error** and **elevated recall**, the share of high/critical issues predicted as high/critical. A
  missed urgent issue is the costly error.
* **Bootstrap confidence intervals**: resample the test issues with replacement 1,000 times and take the 2.5th
  and 97.5th percentiles of the metric. Resampling *whole repositories* (`macro_f1_ci_by_repo`) gives wider,
  more honest intervals, because issues from one repository are not independent.

## 10. Calibration and abstention

A model is **calibrated** if, among predictions made with 80% confidence, about 80% are right. **ECE** (expected
calibration error) bins predictions by confidence and averages |accuracy − confidence|. Fine-tuned transformers
are usually over-confident.

**Temperature scaling** divides all logits by one number T, fitted on val_repo to minimise negative
log-likelihood. T > 1 softens the probabilities. The argmax, and therefore accuracy, does not change. In V1,
T = 1.21 cut unseen ECE from .068 to .033.

**Abstention**: the Action only applies a label when confidence ≥ a per-class threshold. The thresholds are
chosen on val_repo so that each class's accepted predictions reach the target precision:

```python
# issuepilot/evaluate.py: choose_thresholds
order = np.argsort(-conf[pred == c])                    # this class's predictions, most confident first
precision = np.cumsum(correct_c) / np.arange(1, len(correct_c) + 1)  # precision of the top-k, for every k
ok = np.flatnonzero((precision >= target_precision) & (np.arange(1, len(conf_c) + 1) >= min_accepted))
thresholds[c] = float(conf_c[ok.max()]) if len(ok) else 1.01   # 1.01 = never auto-apply this class
```

The trade-off is **coverage** (the share of issues labelled automatically) against **precision on what is
labelled**. Everything below the threshold is left for a human, which is the safe failure mode. Thresholds
fitted on val_repo are then *evaluated* on dev_unseen and, once, on test_final.

What happened: thresholds fitted for 90% precision on val_repo (3 repositories) gave bug labels that were 97.6%
right on dev_unseen but feature labels only 88.2% right. A threshold is a statistic estimated from a few hundred
examples of a few repositories, so it has variance like any estimate. The release therefore re-fits the
thresholds on val_repo + dev_unseen pooled (7 repositories), with the rule fixed in code before the fresh
real-world evaluation: more data for the estimate, still never the test data.

## 11. Training vs inference, export and quantisation

| | training | inference |
|---|---|---|
| where | Colab GPU | GitHub Actions CPU runner |
| libraries | torch, transformers, scikit-learn | onnxruntime, tokenizers, numpy |
| dropout | on | off |
| gradients | computed | none |
| batch | 32 padded issues | 1 issue |

**ONNX** is a framework-independent file format for the computation graph plus weights. `export.py` traces the
PyTorch model into `model.onnx`. ONNX Runtime then runs it without PyTorch or transformers: about 120 MB
installed instead of about 660 MB (measured on macOS), and usually faster on CPU. **Dynamic INT8 quantisation** stores weights as 8-bit integers instead of 32-bit
floats (~4× smaller) and quantises activations on the fly. It is usually faster on CPU at a small accuracy cost,
which `benchmark()` measures: agreement with fp32, accuracy, ECE, latency, cold start, memory and size.

Measured in the release notebook (Colab CPU, 200 issues, 1 thread, fresh process each): PyTorch 9.7 s cold start /
366 ms median / 1,003 MB peak memory; ONNX FP32 1.9 s / 298 ms / 777 MB; ONNX INT8 3.5 s / 242 ms / 541 MB and
67 MB instead of 266 MB on disk. INT8 agreed with PyTorch on 98.7% of predictions but on only 95.3% of
apply/abstain decisions, and its confidences moved by up to 0.14; FP32 matched on 100% of both, with confidences within 0.0000013.
**FP32 ships.** The lesson: for a thresholded system, check *decision* agreement, not just accuracy, because a
small confidence shift moves issues across a threshold. (Absolute timings vary between machines; the V2 notebook
measured 215–220 ms per issue on a different Colab CPU. Compare backends within one run.)

**Release gate** (`export.verify_backends`, `make_release`): before packaging, FP32 is compared with PyTorch on
length-stratified development issues, on an exact-length sweep (3…256 tokens) and on a padded batch. The export
printed "tracing" warnings, which mean a Python `if` was frozen into the graph, so the worry is that some input
length behaves differently. Same class, same decision, confidence within 0.001, or nothing is packaged. The
archive holds only `model.onnx`, `tokenizer.json` and `config.json`; its SHA-256 is computed from the finished file.

## 12. GitHub integration, authentication and safety

`action/action.yml` is a **composite GitHub Action**: steps that run inside the user's workflow on
`issues: opened`. Authentication uses the workflow's automatic `GITHUB_TOKEN`, scoped by the workflow's
`permissions:` block to `issues: write` (add labels/comments) and `contents: read` (read
`.github/issuepilot.yml`). No personal token, no app registration and no server are involved.

**Modes.** `suggest` (default) only writes the run summary; `strict` and `balanced` add a label above the 95% /
90% precision thresholds; `comment: "true"` posts one suggestion comment when no label is applied but the model
clears the 90% threshold. Automatic labelling is opt-in because about one prediction in four is wrong on new
repositories.

The rules, tested in `tests/test_action.py` and end to end (event → real HTTP calls) in `tests/test_end_to_end.py`:
* **Untrusted input.** Anyone can open an issue, so the title and body are attacker-controlled. The workflow
  never puts `${{ github.event.issue.* }}` into a shell command (classic script injection). Python reads the
  event JSON file instead. The issue text is never echoed to the log either, because a line starting with `::`
  is interpreted as a workflow command.
* **Trusted model.** The bundle is downloaded from a pinned URL, its SHA-256 is checked, only three known
  file names are extracted (no paths or links), and every file is checked against hashes in `config.json`. The
  bundle contains only data (ONNX graph, JSON). Nothing downloaded is executed or unpickled.
* **Pinned dependencies.** Third-party actions are pinned to full commit SHAs, and Python packages to exact
  versions.
* **Humans win.** If a category label is already present, the Action does nothing. Before applying, it re-reads
  the issue's *current* labels from the API, because re-running a workflow replays the original event, whose
  label list may be stale. It never removes labels and never creates labels that don't exist.
* **Idempotent.** A re-run sees its own label and stops; the comment carries a hidden marker and is posted once.

## 13. Real-world evaluation: what "ground truth" means

The last check uses 227 issues from 11 repositories the project never touched (tokio, pydantic, hugo,
spring-boot, …), sampled with a fixed seed before any prediction (`scripts/collect_realworld.py`). Ground truth is
the repository's own label, never a model's opinion. The collector also records **who applied the label**: in a
random sample, 65% were applied by the issue *author* through an issue template when the issue was opened. Those
issues already have a label, so the Action would skip them. The issues it actually acts on are the ones a
*maintainer* labelled by hand, so that subset (115 issues) is reported separately; evaluating only on the easy
subset would overstate usefulness. A 45-issue sheet (`manual_review.csv`) lets a human label issues blind, to
compare human–maintainer with model–maintainer agreement.

What it showed: macro-F1 .721 (95% CI .66–.78) over all 227, against .629 for TF-IDF on the same issues, and .780
on the maintainer-labelled subset. The template-labelled issues were *harder* (.649), not easier. `question` was
the weak class again (F1 .59, recall .52), and only 5 of 7 `question` labels applied in balanced mode were right,
well below the 90% target: a threshold fitted on a few hundred examples is an estimate, and the rarest class has
the noisiest one. With 11 repositories and 12–47 issues per language, per-language numbers are anecdotes, not
findings.

---

## Interview questions (answer each in 2–3 sentences)

1. Why does IssuePilot evaluate on whole held-out repositories instead of a random split of issues?
2. Why did V1's BERT beat DistilBERT on validation but lose on unseen repositories, and what did V2 change in response?
3. What are val_repo, dev_unseen and test_final, and why must you say that test_final's repositories were used in V1?
4. Why is macro-F1 the headline metric rather than accuracy?
5. What does the attention mask do, and where in IssuePilot's code does it matter besides the encoder?
6. What is a contextual embedding, and how does IssuePilot turn token embeddings into one issue vector?
7. Write the cross-entropy loss for one example. How does label-set masking change it, and why only during training?
8. Partial fine-tuning trained 14M instead of 66M parameters in 40% of the time and scored higher. Why is that plausible?
9. How do you recognise overfitting in training curves, and what did IssuePilot do about it?
10. Why are labels noisy in this dataset? Give two concrete examples.
11. What is template leakage, how does cleaning reduce it, and what is left over on a new repository?
12. What is temperature scaling, and why doesn't it change accuracy?
13. How are the per-class thresholds chosen, what does 1.01 mean, and why were they re-fitted on 7 repositories for release?
14. What is the trade-off between coverage and precision, and why is "suggest" the default mode?
15. Priority prediction failed. How do you know, and why is reporting it a strength rather than a weakness?
16. Why ONNX FP32 rather than INT8, given INT8 was 4× smaller and faster? Why check *decision* agreement?
17. The export printed tracing warnings. What do they mean and how did you verify they did not matter?
18. How does the test suite prove that serving sees exactly the same input as training?
19. Name three ways the GitHub Action defends against a malicious issue or a tampered model, and why it re-reads labels.
20. In the real-world set, why does it matter who applied the label, and which subset predicts what users will see?
