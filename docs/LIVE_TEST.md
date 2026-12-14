# Live GitHub test

**Verified on 13 December 2026** in the public repository
[adamkuhn1/issuepilot-sandbox](https://github.com/adamkuhn1/issuepilot-sandbox). Each run used the published
Action, the published model release `model-v2.0.0` (SHA-256 `94214d68…`) and GitHub-hosted `ubuntu-latest`
runners. Every result below was read from the run log and the issue's labels and comments through `gh`.

The test issues were written for the test, not sampled. This checks that the integration behaves correctly;
it does not measure accuracy (see [RESEARCH.md §8](RESEARCH.md) for that). Two inputs (#9, #17) were picked
because the model is confident on them, so that the labelling path would run.

## Results

Commits under test: [`744d78c`](https://github.com/adamkuhn1/IssuePilot/tree/744d78c2d4d3a0e2629a73d5e90752b667aa0918)
(runs 1–14), [`0a73934`](https://github.com/adamkuhn1/IssuePilot/tree/0a7393498fff5219f72190fc66e1fa6c08547d7a)
(15–19) and [`180c538`](https://github.com/adamkuhn1/IssuePilot/tree/180c5386a740da0248e5029397c0ad1d20ef8925)
(20–21).

| # | scenario | mode | issue | logged result | outcome | run |
|---|---|---|---|---|---|---|
| 1 | bug with a Python traceback | suggest | [#1](https://github.com/adamkuhn1/issuepilot-sandbox/issues/1) | bug, 0.87; no labels applied | ✅ unchanged | [run](https://github.com/adamkuhn1/issuepilot-sandbox/actions/runs/49173685293) |
| 2 | feature request | suggest | [#2](https://github.com/adamkuhn1/issuepilot-sandbox/issues/2) | feature, 0.87 | ✅ unchanged | [run](https://github.com/adamkuhn1/issuepilot-sandbox/actions/runs/49173684665) |
| 3 | how-to question | suggest | [#3](https://github.com/adamkuhn1/issuepilot-sandbox/issues/3) | question, 0.84 | ✅ unchanged | [run](https://github.com/adamkuhn1/issuepilot-sandbox/actions/runs/49173684323) |
| 4 | vague ("Things look different now.") | suggest | [#4](https://github.com/adamkuhn1/issuepilot-sandbox/issues/4) | bug, 0.77; clears no threshold | ✅ unchanged | [run](https://github.com/adamkuhn1/issuepilot-sandbox/actions/runs/49173686900) |
| 5 | empty body | suggest | [#5](https://github.com/adamkuhn1/issuepilot-sandbox/issues/5) | question, 0.42; clears no threshold | ✅ unchanged | [run](https://github.com/adamkuhn1/issuepilot-sandbox/actions/runs/49173688155) |
| 6 | bug report | balanced | [#6](https://github.com/adamkuhn1/issuepilot-sandbox/issues/6) | bug, 0.87; applied `bug` | ✅ labelled | [run](https://github.com/adamkuhn1/issuepilot-sandbox/actions/runs/49173856641) |
| 7 | question | balanced | [#7](https://github.com/adamkuhn1/issuepilot-sandbox/issues/7) | question, 0.84; applied `question` | ✅ labelled | [run](https://github.com/adamkuhn1/issuepilot-sandbox/actions/runs/49173858706) |
| 8 | opened with a `question` label by a person; the model says feature (0.88) | balanced | [#8](https://github.com/adamkuhn1/issuepilot-sandbox/issues/8) | left unchanged: already labelled | ✅ human label kept | [run](https://github.com/adamkuhn1/issuepilot-sandbox/actions/runs/49173860477) |
| 9 | re-run of run 6 | balanced | #6 | left unchanged: already labelled `bug` | ✅ no duplicate | run 6, attempt 2 |
| 10 | maintainer replaced `question` with `enhancement`, then run 7 re-run (stale event) | balanced | #7 | left unchanged: already labelled `enhancement` | ✅ correction kept | run 7, attempt 2 |
| 11 | confident feature request | strict + comment | [#9](https://github.com/adamkuhn1/issuepilot-sandbox/issues/9) | feature, 0.92; applied `enhancement` | ✅ labelled | [run](https://github.com/adamkuhn1/issuepilot-sandbox/actions/runs/49174064748) |
| 12 | Java NullPointerException regression | strict + comment | [#10](https://github.com/adamkuhn1/issuepilot-sandbox/issues/10) | bug, 0.76; abstained; below the 90% threshold, so no comment | ✅ abstained silently | [run](https://github.com/adamkuhn1/issuepilot-sandbox/actions/runs/49174065792) |
| 13 | feature request, moderately confident | strict + comment | [#11](https://github.com/adamkuhn1/issuepilot-sandbox/issues/11) | feature, 0.85; abstained; one suggestion comment | ✅ one comment | [run](https://github.com/adamkuhn1/issuepilot-sandbox/actions/runs/49174067614) |
| 14 | two re-runs of run 13 | strict + comment | #11 | comment already present | ✅ still one comment | run 13, attempts 2–3 |
| 15 | hostile title and body (`::set-output`, `::add-mask::`, `::error::`, `$(…)`, `${{ secrets.GITHUB_TOKEN }}`, the comment marker, HTML) | strict + comment | [#12](https://github.com/adamkuhn1/issuepilot-sandbox/issues/12) | feature, 0.62; abstained | ✅ no issue text or workflow command in the log | [run](https://github.com/adamkuhn1/issuepilot-sandbox/actions/runs/49174069309) |
| 16 | comment posted, then re-run | strict + comment | [#13](https://github.com/adamkuhn1/issuepilot-sandbox/issues/13) | "posted a one-time suggestion comment", then "already present; not posted again" | ✅ one comment | [run](https://github.com/adamkuhn1/issuepilot-sandbox/actions/runs/49175043140) |
| 17 | wrong `model-sha256` | suggest | [#14](https://github.com/adamkuhn1/issuepilot-sandbox/issues/14) | `sha256 mismatch … refusing to run it` | ✅ failed safely, issue unchanged | [run](https://github.com/adamkuhn1/issuepilot-sandbox/actions/runs/49175181951) |
| 18 | `model-url` that does not exist | suggest | [#15](https://github.com/adamkuhn1/issuepilot-sandbox/issues/15) | `could not download the model (HTTP 404)` | ✅ failed clearly | [run](https://github.com/adamkuhn1/issuepilot-sandbox/actions/runs/49175183912) |
| 19 | `issues: read` with `mode: strict` | strict | [#16](https://github.com/adamkuhn1/issuepilot-sandbox/issues/16) | HTTP 403 with the `permissions: issues: write` hint | ✅ failed clearly, no label | [run](https://github.com/adamkuhn1/issuepilot-sandbox/actions/runs/49175185461) |
| 20 | confident feature request, after the fix below | strict + comment | [#17](https://github.com/adamkuhn1/issuepilot-sandbox/issues/17) | "adding 'enhancement'", then "applied 'enhancement'" | ✅ labelled | [run](https://github.com/adamkuhn1/issuepilot-sandbox/actions/runs/49175767916) |
| 21 | `issues: read`, after the fix below | strict | [#18](https://github.com/adamkuhn1/issuepilot-sandbox/issues/18) | "adding 'enhancement'", then HTTP 403; no false "applied" | ✅ | [run](https://github.com/adamkuhn1/issuepilot-sandbox/actions/runs/49175768597) |

**Re-run on 14 December 2026** after the repository cleanup, at [`760145c`](https://github.com/adamkuhn1/IssuePilot/tree/760145c5b5b43c9695a981cc924e1ac290142ff3),
the commit the README pins. Issues #19–#22 reuse the exact text of earlier test issues, so their confidences can
be compared with the runs above.

| # | scenario | mode | issue | logged result | outcome | run |
|---|---|---|---|---|---|---|
| 22 | text of #17 | strict + comment | [#19](https://github.com/adamkuhn1/issuepilot-sandbox/issues/19) | feature, 0.91; applied `enhancement` | ✅ labelled | [run](https://github.com/adamkuhn1/issuepilot-sandbox/actions/runs/49406489485) |
| 23 | text of #11 | strict + comment | [#20](https://github.com/adamkuhn1/issuepilot-sandbox/issues/20) | feature, 0.85 (as in run 13); abstained; one suggestion comment | ✅ one comment | [run](https://github.com/adamkuhn1/issuepilot-sandbox/actions/runs/49406494481) |
| 24 | re-run of run 23 | strict + comment | #20 | "already present; not posted again" | ✅ still one comment | run 23, attempt 2 |
| 25 | text of #12 (hostile input) | strict + comment | [#21](https://github.com/adamkuhn1/issuepilot-sandbox/issues/21) | feature, 0.62 (as in run 15); abstained | ✅ no issue text or workflow command in the log | [run](https://github.com/adamkuhn1/issuepilot-sandbox/actions/runs/49406497869) |
| 26 | text of #1 | strict + comment | [#22](https://github.com/adamkuhn1/issuepilot-sandbox/issues/22) | bug, 0.87 (as in run 1); abstained; one suggestion comment | ✅ one comment | [run](https://github.com/adamkuhn1/issuepilot-sandbox/actions/runs/49406501526) |
| 27 | wrong `model-sha256` | strict | [#23](https://github.com/adamkuhn1/issuepilot-sandbox/issues/23) | `sha256 mismatch … refusing to run it` | ✅ failed safely, issue unchanged | [run](https://github.com/adamkuhn1/issuepilot-sandbox/actions/runs/49407197494) |

Successful jobs took 15–26 s.

![Suggestion comment posted on a live issue](images/live-suggestion-comment.png)

## Timing (19 successful job attempts)

| | min | median | max |
|---|---|---|---|
| whole job | 15 s | 20 s | 25 s |
| install hash-locked dependencies | 6.4 s | 7.9 s | 10.2 s |
| download 245 MB model, verify SHA-256, load, predict, call the API | 4.6 s | 6.4 s | 11.4 s |

## Bugs found and fixed

1. **False "applied" in the log** (run 19). With `issues: read`, the log said `strict mode: applied
   'enhancement'` before the API returned 403, although no label was added. Since `180c538`, "applied" is
   logged only after the write succeeds, and a regression test covers it. Verified live in runs 20–21.
2. **Misleading comment log** (run 14). A re-run printed "posting a one-time suggestion comment" followed by
   "already present". Since `0a73934`, the log says "posted" only when a comment was actually created. Verified
   live in run 16.

## Not verified live

* **Bot-authored issues** (`skip_bots`). Issues opened with the workflow token do not trigger workflows, so
  this needs a GitHub App or a second account. It is covered by unit tests.
* **Custom label mapping** (`.github/issuepilot.yml`). It is covered by the simulated end-to-end test
  (`tests/test_end_to_end.py`), not run live.
* **Known cosmetic warning.** ONNX Runtime prints one `GetPciBusId` warning on GitHub's runners, because its
  hardware discovery does not recognise the VM's PCI path. It does not affect results.

## Repeating the test

Create a throwaway public repository. New repositories already have the `bug`, `enhancement` and `question`
labels. Add the workflow from the README, then open issues like those above with `gh issue create`. Change
`mode`, `comment` and `permissions` between rounds, and use **Re-run all jobs** to check idempotency.
