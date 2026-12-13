# Experiment plan

Experiments run in stages. Each stage answers one question, and the next stage uses its
answer. Every experiment is a named entry in `issuepilot/experiments.py` and runs only when
explicitly selected in the notebook (`run("name")`). Estimated T4 times come from
`describe()`. They are planning priors computed from assumed throughput, not measurements.
The real time is recorded in each run's `metrics.json`.

**Nothing in this document is a result.** Outcomes are recorded only after runs complete.

## Ground rules (apply to every comparison)

1. **Same data.** Every run in a comparison uses the same `data_version` (dataset content +
   cleaning + splits hash), stored in the run id.
2. **Same starting point.** Competing strategies start from the same Hugging Face checkpoint.
   The resolved commit hash is recorded in `metrics.json → resources.base_model_commit`.
3. **Model selection on `val` only.** Early stopping, baseline C, temperature, and
   abstention thresholds use validation data. The test splits are read only for reporting.
4. **Same budget unless documented.** max_length 256, ≤ 4 epochs with early stopping
   (patience 2), effective batch 32, seed 42. Intentional differences are listed in
   `experiments.DOCUMENTED_DIFFERENCES`: the frozen linear probe trains 30 epochs at 1e-3,
   LoRA uses lr 5e-4, and gradual unfreezing has its own schedule.
5. **Primary metric:** macro-F1, reported for `test_iid`, `test_temporal` and
   `test_unseen_repo` with 95% bootstrap CIs. For unseen-repo claims, use the repository-
   cluster bootstrap CI, because issues within a repository are correlated.
6. **A difference counts only if** it exceeds the seed-to-seed spread measured in stage 5
   *and* the CIs do not overlap substantially. Otherwise report "no detectable difference".
7. **Cost is part of the result.** Report trainable parameters, training minutes, peak GPU
   memory, and CPU inference latency next to every score.

## Stage 0 — Data and baselines (CPU, ~1 h once, mostly API waiting)

| Step | Question | Decision criterion |
|---|---|---|
| Collect + build dataset | Is there enough labelled data? | Target ≥ 10k type-labelled and ≥ 5k priority-labelled issues from ≥ 20 repos. If priority falls short, document it and run priority only as exploratory. **Do not synthesise labels.** |
| EDA + shortcut audit | Do raw texts leak the label? | If TF-IDF top features still contain template words or project names after cleaning, extend the cleaner before training any transformer. |
| `baseline_majority_*` | Floor and imbalance | — |
| `baseline_tfidf_lr_*`, `baseline_tfidf_svm_*` | How far does lexical matching go? | The bar every transformer must clear, especially on `test_unseen_repo`. |

## Stage 1 — Training strategies (DistilBERT, issue type; ≈ 65 min)

| Run | Hypothesis |
|---|---|
| `s1_distilbert_untrained_head_type` | ≈ chance. The pretrained encoder alone knows nothing of our labels. |
| `s1_distilbert_frozen_type` | Above majority. Whether it beats TF-IDF shows whether generic sentence features are enough. |
| `s1_distilbert_partial_type` | Within ~1 F1 of full fine-tuning at lower cost. |
| `s1_distilbert_full_type` | Best in-distribution F1. |
| `s1_distilbert_gradual_unfreeze_type` | ≈ full in-distribution, possibly better unseen-repo F1 (less catastrophic forgetting). |
| `s1_distilbert_lora_type` | Within 1–2 F1 of full with ~1% trainable parameters. |

**Decision:** pick the cheapest strategy within the seed spread of the best on
`test_unseen_repo`. This strategy, and full fine-tuning as reference, carry into stage 2.

## Stage 2 — Backbones (issue type; ≈ 3.5 h)

| Run | Hypothesis |
|---|---|
| `s2_bert_full_type`, `s2_roberta_full_type`, `s2_deberta_full_type` | Better pretraining (RoBERTa, DeBERTa-v3) helps unseen repos more than in-distribution. BERT ≈ DistilBERT. |
| `s2_roberta_lora_type`, `s2_deberta_lora_type` | LoRA closes most of the gap on larger backbones at a fraction of memory. |

**Decision:** choose the backbone for stage 3 by unseen-repo macro-F1 per CPU millisecond. A
backbone that is 1 point better but 3× slower is not automatically preferred for a CPU-hosted
app. DeBERTa-v3 full fine-tuning is the most expensive run in the plan (≈ 70 min, ~2.2 GB
checkpoints); run it last.

## Stage 3 — Learned priority (≈ 2.5–4 h depending on backbones)

| Run | Hypothesis |
|---|---|
| `s3_*_A_priority_multiclass` | Architecture A (priority-only model) beats majority and TF-IDF on macro-F1 and high-priority miss rate. |
| `s3_*_A_priority_coral` | The ordinal head lowers MAE and miss rate at similar macro-F1. |
| `s3_*_B_mtl_multiclass` | Architecture B (shared encoder) helps priority, because type supervision gives the encoder more data, without costing more than ~1 type-F1 point. |
| `s3_*_B_mtl_coral` | Both effects combine. |
| `s3_distilbert_B_mtl_coral_w05` | Down-weighting the noisier priority loss protects type performance. |
| `s3_distilbert_B_mtl_coral_3level` | Merging the rare `critical` into `high` improves stability and macro-F1. |

Additional metrics for priority: MAE in levels, quadratic-weighted kappa, high-priority miss
rate, under-prioritisation rate, and per-repo macro-F1.

**Decision criteria:**
* Use B over A if priority improves and type does not degrade beyond the seed spread. B also
  halves serving cost (one encoder pass).
* Prefer CORAL over multiclass if the miss rate or MAE improves at equal macro-F1, since the
  ordinal errors are the costly ones.
* **Stop condition:** if no priority model beats TF-IDF on `test_unseen_repo` with
  non-overlapping CIs, report priority as *repository-specific* and do not ship cross-repo
  priority predictions. Possible alternatives are per-repo calibration or fine-tuning on the
  installing repository's own labels.

## Stage 4 — Creation-time metadata (≈ 20 min)

| Run | Hypothesis |
|---|---|
| `s4_distilbert_B_mtl_coral_meta` | `author_association` (owner/member/contributor/first-timer) helps priority more than type. |

Only fields available when an issue is opened are allowed. Labels, assignees, milestone,
comments, reactions, and closing information are excluded by construction (`post_` prefix).
`author_association` is reported as of collection time and can drift, so a positive result
needs a caveat.

## Stage 5 — Robustness and ablations (≈ 1.5 h)

| Run | Question |
|---|---|
| `s5_distilbert_full_type_seed{1,2}` (+ the stage-1 seed-42 run) | Seed-to-seed spread, which sets the minimum meaningful difference for every claim above. |
| `s5_distilbert_full_type_len128`, `…_len512` | How much does context length matter? (cost ×0.5 / ×2) |
| Notebook §7.4 shortcut ablation (`…_NOSTRIP`) | Same issues and splits with template stripping and name masking **off**. A gain in-distribution but not on unseen repos is evidence of shortcut learning. |

Run seeds early if budget allows: they determine which earlier differences are real.

## Calibration and abstention (every run, automatic)

* Temperature scaling fitted on `val`. Report ECE before and after, and reliability diagrams.
* Risk–coverage curves and AURC, plus accuracy at 50/70/80/90% coverage.
* Abstention thresholds for target accuracies of 80/90/95%, chosen on `val` and evaluated
  on the test splits. For the app, the question is: *at 90% precision, what fraction of
  incoming issues can be auto-labelled?*

## Error analysis (for the top 2–3 runs)

Read the 20 most confident mistakes per split and assign each to one of: label noise /
genuinely ambiguous / missing context (e.g. screenshot-only) / model blind spot. Record the
counts. If label noise dominates, more model capacity will not help.

## Deployment readiness (after stages 2–3)

Export the chosen run. Benchmark PyTorch fp32, ONNX fp32, and ONNX INT8 on a 2-thread CPU.
Accept INT8 if label agreement with fp32 is ≥ 99% and macro-F1 drops by less than 0.5 points
on `test_iid`.

## Suggested Colab session plan (free tier, sessions of a few hours)

1. Session 1: smoke mode (≈ 10 min), then full mode §3–§6 (collection ≈ 40–60 min, once).
2. Session 2: stage 1 (≈ 65 min) + seeds from stage 5 (≈ 35 min).
3. Session 3: stage 2 RoBERTa runs + DeBERTa LoRA (≈ 2 h).
4. Session 4: stage 3 (≈ 2.5 h).
5. Session 5: DeBERTa full FT, stage 4, ablations, export, benchmark.

Every run checkpoints to Drive, so a disconnect costs at most `save_every_steps` steps.
