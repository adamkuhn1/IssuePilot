# IssuePilot and an LLM on the same issues

**The large LLM was more accurate. The small one was ahead by less, and its lead could be chance.** On 227 issues
from 11 repositories IssuePilot never trained on, Claude Opus 5.6 got 82.8% right, Claude Haiku 5.5 got 79.3% and
IssuePilot got 74.9%. On the third of issues IssuePilot was confident enough to label, it did about as well as
either. It has no per-call fee, sends no issue text to another company, and gives the same answer every time.

The prompt and the [analysis plan](../artifacts/llm_comparison/PLAN.md) were written before the first scored call.
The prompt, models, input and settings never changed. The runs had to be repeated after their files were lost, and
two exploratory runs were added; both are described below. Everything was committed together, so the Git history
cannot prove that order.

## Result

| system | macro-F1 | 95% interval | accuracy | bug F1 | feature F1 | question F1 |
|---|---|---|---|---|---|---|
| IssuePilot v2.0.0 | 0.721 | 0.622 to 0.807 | 74.9% (170) | 0.792 | 0.782 | 0.591 |
| Claude Haiku 5.5 | 0.762 | 0.668 to 0.836 | 79.3% (180) | 0.824 | 0.842 | 0.619 |
| Claude Opus 5.6 | 0.806 | 0.715 to 0.879 | 82.8% (188) | 0.847 | 0.875 | 0.697 |

| compared with IssuePilot | macro-F1 difference | 95% interval | only the LLM right | only IssuePilot right | McNemar p (Holm) |
|---|---|---|---|---|---|
| Claude Haiku 5.5 | +0.040 | −0.021 to +0.121 | 23 | 13 | 0.13 |
| Claude Opus 5.6 | +0.085 | +0.021 to +0.168 | 26 | 8 | 0.006 |

The rule set in advance was to call one system better only if the interval excludes zero. Opus passes. Haiku does
not. Intervals come from 10,000 paired bootstrap resamples of whole repositories. With 11 repositories they are
approximate. McNemar's test treats issues as independent, which they are not quite.

IssuePilot's row was recomputed from the published, checksum-pinned model on the same rows and matches
[RESEARCH.md](RESEARCH.md) section 8. Its interval differs slightly from the one there (0.626 to 0.805) because this
one uses 10,000 resamples instead of 1,000.

### Other runs of the same comparison

The plan scores each model's first complete run and uses a second Haiku run only to see how much its answers change.
The original first runs finished, but a computer restart deleted their files, so everything was run again and the
new first run is the one scored above. The other numbers are shown because they differ:

| run | macro-F1 | right of 227 | status |
|---|---|---|---|
| Haiku, run 1 | 0.762 | 180 | scored |
| Haiku, run 2 | 0.796 | 187 | repeat, not scored; +0.074 over IssuePilot (interval +0.009 to +0.163) |
| Haiku, lost run | 0.795 | 186 | reported before the files were lost; cannot be rechecked |
| Opus, run 1 | 0.806 | 188 | scored |
| Opus, lost run | 0.806 | 188 | reported before the files were lost; cannot be rechecked |

Haiku was ahead of IssuePilot each time, by 0.04 to 0.07. Its two saved runs disagree on 13 of 227 issues, with
no errors or retries in either, and that alone moved the score enough to change the verdict. One run of an LLM on a
few hundred issues is not a precise measurement.

## Cost and speed

| | IssuePilot | Claude Haiku 5.5 | Claude Opus 5.6 |
|---|---|---|---|
| cost per 1,000 issues, as the CLI reported it | no per-call fee | $0.48 | $18.41 |
| the same tokens at list price, without the CLI's cache surcharge | | $0.33 | $12.46 |
| time per issue, median (95th percentile) | 54 ms (109 ms) | 0.52 s (1.48 s) | 1.01 s (5.54 s) |
| failed calls | 0 | 0 of 227 | 0 of 227 |

* The LLM times are the API durations the CLI reports, with four calls running at once. Starting the CLI added about
  1.1 s per call, which a direct API call would not have.
* IssuePilot's time was measured on an Apple laptop with the model already loaded. On a Colab CPU the median was
  298 ms.
* In a real workflow the order can flip. IssuePilot's job also downloads a 245 MB model (5 to 11 s with
  verification and prediction, plus 6 to 10 s of installs). An Action that only calls an API would skip the download.
* Each call includes about 1,000 tokens that the CLI adds, so a direct API call should cost less than either figure.

## Where the difference is

IssuePilot labels an issue only when its confidence clears a threshold. Split by the shipped `balanced` threshold:

| | issues | IssuePilot right | Haiku right | Opus right |
|---|---|---|---|---|
| IssuePilot is confident and adds a label | 73 | 69 (94.5%) | 66 (90.4%) | 70 (95.9%) |
| IssuePilot abstains | 154 | 101 (65.6%) | 114 (74.0%) | 118 (76.6%) |

The LLMs' lead comes from the issues IssuePilot declines to label. (Haiku's unscored second run got 69 and 118.)

**Hybrid.** Use IssuePilot when it clears its threshold and the LLM otherwise:

| | accuracy | macro-F1 | LLM calls |
|---|---|---|---|
| Haiku alone | 79.3% (180) | 0.762 | 227 |
| IssuePilot `balanced`, then Haiku | 80.6% (183) | 0.775 | 154 (32% fewer) |
| IssuePilot `strict`, then Haiku | 79.3% (180) | 0.762 | 213 (6% fewer) |
| Opus alone | 82.8% (188) | 0.806 | 227 |
| IssuePilot `balanced`, then Opus | 82.4% (187) | 0.800 | 154 (32% fewer) |
| IssuePilot `strict`, then Opus | 82.8% (188) | 0.806 | 213 (6% fewer) |

No hybrid differs clearly from its LLM alone: three more right with Haiku and one fewer with Opus are both within
chance. What the hybrid buys is a third fewer calls and a third fewer issues sent to another service. Against
IssuePilot alone, the `balanced` hybrid with Opus is ahead (+0.079, interval +0.011 to +0.166); with Haiku the interval
just includes zero (+0.054, −0.005 to +0.131).

## Reasons to be careful

**The hand-labeled subset does not settle it.** On the 115 issues whose label a maintainer applied, IssuePilot got 91
right, Haiku 93 and Opus 97. Both intervals include zero there, Opus's too (−0.015 to +0.153).

**The systems did not read the same text.** The LLMs got the raw body, including template headings such as "Feature
Proposal" that IssuePilot's cleaning removes, and IssuePilot reads at most 256 tokens. Two exploratory runs, added
after the main results were seen, gave Haiku IssuePilot's input instead:

| Haiku's input (exploratory) | macro-F1 | right of 227 |
|---|---|---|
| raw title and body (the scored run) | 0.762 | 180 |
| IssuePilot's cleaned text, full length | 0.750 | 177 |
| exactly the tokens IssuePilot reads | 0.767 | 180 |

These differences are no larger than the change between two identical runs, so there is no sign that the extra text
helped Haiku. The same check was not run for Opus.

**The LLMs may have seen these issues.** They are public, and most were created before the LLMs' knowledge cutoffs,
as the CLI states them. Issues created after the cutoff do not show the LLMs falling back:

| | created before the cutoff | created after the cutoff |
|---|---|---|
| Haiku (cutoff June 2026) | 131 of 173 (75.7%); IssuePilot 128 | 49 of 54 (90.7%); IssuePilot 42 |
| Opus (cutoff October 2026) | 171 of 210 (81.4%); IssuePilot 154 | 17 of 17; IssuePilot 16 |

That is evidence against memorization explaining the result. It is not proof, because the later groups are small and
contain different issues.

**The labels are noisy.** They are whatever each project ended up with. On 25 issues all three systems gave the same
answer and the label said something else. tokio#7756 follows the feature-request template and is labeled a question.
Some of these are model errors and some are debatable labels. No one has reviewed them independently.

**One prompt, one vendor.** The prompt was written once and not tuned. Another prompt or model could do better or
worse.

## Fifteen disagreements worth reading

Chosen by hand because they show something, so they are not a sample. "Label" is the project's own.

| issue | label | IssuePilot | Haiku | Opus | what it shows |
|---|---|---|---|---|---|
| [tauri#12408](https://github.com/tauri-apps/tauri/issues/12408) "[feat] How to use the custom capability…" | feature | question (0.82) | question | feature | Confident and wrong. The title is phrased as a question, and cleaning had removed "[feat]". |
| [rubocop#13310](https://github.com/rubocop/rubocop/issues/13310) "How does a user inspect which ruby version…" | feature | question (0.82) | feature | feature | Confident and wrong for the same reason: the title asks, the body proposes. |
| [spring-boot#52320](https://github.com/spring-projects/spring-boot/issues/52320) "…connects to the database on startup… with no way to…" | bug | feature (0.80) | feature | feature | "No way to do X" can be a missing feature or a defect. The maintainers chose defect. |
| [pydantic#10668](https://github.com/pydantic/pydantic/issues/10668) "Allow customizing `loc` for model validators" | question | feature (0.87) | feature | feature | All three agree, and the label looks like the odd one out. |
| [tokio#7756](https://github.com/tokio-rs/tokio/issues/7756) "Make `tokio::io::Stdin` implement lines methods…" | question | feature (0.77) | feature | feature | Written on the feature-request template, labeled a question. |
| [poetry#9091](https://github.com/python-poetry/poetry/issues/9091) "Please stop the bot spam" | question | feature (0.64) | feature | feature | A complaint. None of the three classes fits well. |
| [axios#6254](https://github.com/axios/axios/issues/6254) "Return type of axios instance method is incorrect" | feature | bug (0.59) | bug | bug | Filed as a bug, labeled an enhancement by a maintainer. |
| [jest#15537](https://github.com/jestjs/jest/issues/15537) "[Feature]: Deprecated dependencies in jest" | feature | bug (0.58) | feature | feature | The LLMs could read "[Feature]". IssuePilot's cleaning strips it. |
| [jest#15717](https://github.com/jestjs/jest/issues/15717) "[Please read the message below]" | question | feature (0.45) | question | question | An unfilled template with no content. IssuePilot's confidence is low, which is the right behavior. |
| [json#5712](https://github.com/nlohmann/json/issues/5712) "…duplicated position/EOF/UTF-8 encoding code and stale comments…" | feature | bug (0.54) | feature | feature | A cleanup list: nothing is broken for users and nothing new is added. The project files these as improvements. |
| [hugo#14442](https://github.com/gohugoio/hugo/issues/14442) "Make imaging.quality comments consistent…" | bug | feature (0.76) | bug | bug | Worded as a request, but it is a documentation error. |
| [rubocop#14156](https://github.com/rubocop/rubocop/issues/14156) "Improve … and … interaction" | feature | feature (0.88) | bug | bug | IssuePilot is right and confident. The body describes two rules fighting each other, which also reads like a defect. |
| [pydantic#12232](https://github.com/pydantic/pydantic/issues/12232) "Tell Pydantic to not generate JSON schema with $ref $defs" | feature | feature (0.74) | question | question | IssuePilot is right. The LLMs read a usage question. |
| [tauri#13435](https://github.com/tauri-apps/tauri/issues/13435) "tauri android dev is OK, But tauri android build… Not work" | question | question (0.76) | bug | bug | IssuePilot is right. "Not work" sounds like a bug, but the author is asking for help. |
| [json#5256](https://github.com/nlohmann/json/issues/5256) "Int and uint compare equal but hashes do not" | bug | feature (0.42) | feature | bug | The behavior is documented but breaks a C++ rule. Only Opus called it a bug. |

## How it was run

* **Prompt:** [`prompt.txt`](../artifacts/llm_comparison/prompt.txt), zero-shot, the same for both models, effort `low`, with a JSON
  schema that allows only the three labels.
* **Input:** the title and raw body. The LLMs did not get the repository name, URL, labels, author or label source.
* **Isolation:** Claude Code CLI 2.1.358 in print mode, with no tools, settings, hooks, MCP servers or CLAUDE.md, in an
  empty directory. Issue text is untrusted, so it was wrapped in a tag the text cannot close, and the only possible
  output was one of three words.
* **Saved:** every prediction, with cost, tokens and timing, in
  [`artifacts/llm_comparison/`](../artifacts/llm_comparison/).

```bash
python scripts/compare_llm.py report        # recompute every number on this page, no LLM calls
python scripts/compare_llm.py issuepilot    # re-run the published IssuePilot model
```
