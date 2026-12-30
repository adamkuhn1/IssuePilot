# Analysis plan: IssuePilot and an LLM on the same 227 issues

Written 2026-12-29 15:33 EST, before any LLM call on a scored issue. Nothing below was changed after
that; anything added later is listed under "Changes after the plan" at the end.

## Question

On repositories IssuePilot never trained on, is it better or worse than asking a general LLM, and at what cost
and speed? The result is published whichever way it goes.

## Data

The 227 scored issues in `artifacts/realworld/realworld_issues.jsonl` (11 repositories; bug 87, feature 90,
question 50). Ground truth is the project's own label. The 7 issues with two category labels are not scored; five
of them are used as a pilot to check the plumbing and estimate cost.

## Systems

* **IssuePilot v2.0.0**: the published, checksum-pinned model, run again here on the same rows.
* **claude-haiku-5-5**: a small, cheap model.
* **claude-opus-5-6**: a strong model.

Both LLMs get the same prompt (`prompt.txt`), zero-shot, with effort `low`, no tools and a JSON schema that only
allows the three labels. They see the title and the full raw body. They do not see the repository name, URL,
labels, author, or who applied the label. IssuePilot gets the same two fields; it reads at most 256 tokens, which
is part of its design.

Calls go through the Claude Code CLI in print mode with every customisation off. The CLI adds about 1,000 tokens
of its own context to each call, which counts towards the reported cost.

## Rules

* One prompt, written once. No change to prompt, model, effort or input after the first scored call.
* The author of the prompt had seen the ten example issues listed in docs/RESEARCH.md section 8 with their labels,
  and no other scored issue text. No LLM output on a scored issue existed when the prompt was written.
* A call that fails (error, timeout, refusal, or no valid label) is tried at most twice more. If there is still no
  label, the issue counts as wrong. All attempts count towards cost, and first-attempt failures are reported.
* Each model's first complete run is the one that is scored. claude-haiku-5-5 is run a second time only to measure
  how often its answer changes; that run is not scored.
* Total spend is capped at $15 by the cost the CLI reports.

## Primary comparison

Macro-F1 of each LLM minus macro-F1 of IssuePilot on the 227 issues, with a 95% percentile interval from a paired
bootstrap that resamples whole repositories (10,000 resamples, seed 0). One system is called better only if that
interval excludes 0. With only 11 repositories the interval is approximate.

## Secondary

* Accuracy, precision, recall and F1 per class, and results per repository.
* Exact two-sided McNemar test on right/wrong pairs, Holm-corrected over the two LLMs. It treats issues as
  independent.
* The same comparison on the 115 issues whose label a maintainer applied by hand.
* **Hybrid:** use IssuePilot's label when its confidence clears the shipped `balanced` threshold, and the LLM's
  label otherwise. The `strict` threshold is a second variant. Thresholds are the shipped ones. Compared with
  IssuePilot alone and with the LLM alone.
* Accuracy of each LLM on the issues IssuePilot labels in `balanced` mode, and on those it leaves alone.
* Cost per 1,000 issues as reported by the CLI, and an estimate at list prices without the CLI's cache surcharge.
* Latency: the API duration the CLI reports, and separately the wall time, which includes starting the CLI.
  Four calls run at a time.

## Known problems, stated in advance

* **Training exposure.** These are public issues, most created before the LLMs' knowledge cutoffs (June 2026 for
  claude-haiku-5-5 and October 2026 for claude-opus-5-6, as the CLI states them). The LLMs may have seen the
  issues, their labels and their discussions. IssuePilot has not. Accuracy before and after each cutoff will be
  reported, but few issues are recent enough to settle it.
* **Noisy labels.** Many labels were set by the issue's author through a template. A system can be marked wrong
  for a reasonable answer. The number of issues where all three systems agree with each other and not with the
  label is reported as a rough sign of this.
* **One run, one prompt, one vendor.** A different prompt or model could do better or worse.

## Changes after the plan

Added after the main results were seen, so these are exploratory. They change nothing above, and both are
reported whatever they show.

* **Two extra claude-haiku-5-5 runs on different input.** The scored runs give the LLM the raw body, which still has
  issue-template headings such as "Feature Proposal". IssuePilot's cleaning removes those, and it reads at most 256
  tokens. The LLMs' lead turned out to be larger on issues labeled through a template, so part of it may come from
  that text. Run `cleaned`: the same prompt on IssuePilot's cleaned title and body, full length. Run
  `issuepilot-view`: the same prompt on exactly the tokens IssuePilot reads, turned back into text (lower case).
* **Results split by who applied the label** (template or author, and maintainer).
* **The scored runs were repeated because their files were lost.** The first runs (2026-12-29, about 15:35 to 15:40
  EST for the two scored ones) finished, and then a restart of the computer deleted every prediction file before
  anything was committed. Their numbers were: claude-haiku-5-5 macro-F1 0.795, 186 of 227 right; claude-opus-5-6
  macro-F1 0.806, 188 of 227 right. All runs were then made again with the same prompt, models, input and settings,
  and the results reported are those of the new run, whichever run scored higher. This was written before the new
  run started. The five-issue pilot was restored from a log.
