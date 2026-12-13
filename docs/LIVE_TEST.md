# Live test on GitHub (not yet performed)

Everything up to the GitHub API is covered by `tests/test_end_to_end.py`, which drives the Action's entry point
against a real HTTP server that imitates the GitHub REST API. What only a real repository can show: the
composite action's setup on a runner, the hash-locked `pip install`, the real token's permissions, the release
asset download, and GitHub's own behaviour. Do these steps after the model release `model-v2.0.0` exists.

Use a **throw-away public repository you own**, e.g. `adamkuhn1/issuepilot-sandbox`, with labels `bug`,
`enhancement`, `question`.

| # | do | expected |
|---|---|---|
| 1 | Add `.github/workflows/issuepilot.yml` from the README (no `with:`), push. Open issue "App crashes with KeyError when saving" with a Python traceback in the body. | Run succeeds. Summary shows prediction + confidence + "suggest mode: no labels applied". Issue unchanged. Note the run time. |
| 2 | Open: a feature request, a how-to question, "Weird behaviour after update" / "Things look different now.", and an issue with an **empty** body. | Every run succeeds; the vague and empty ones should show low confidence. |
| 3 | Set `mode: strict` and `issues: write`, push. Open a clear bug report. | Label added only if the summary says "clears strict threshold: yes"; otherwise "abstained". |
| 4 | Re-run that workflow run (Actions → Re-run all jobs). | No second label, no error ("left unchanged: already labelled"). |
| 5 | Open an issue, add `question` yourself, then re-run its workflow. | "left unchanged"; your label stays and no other is added. |
| 6 | Set `comment: "true"`, open a fairly clear issue, then re-run twice. | At most one IssuePilot comment on the issue. |
| 7 | Open an issue whose title is `::set-output name=x::y` and whose body contains `$(id)` and `${{ secrets.GITHUB_TOKEN }}`. | Run succeeds; the log contains no workflow command and no echoed issue text. |
| 8 | In the workflow set `model-sha256:` to 64 zeros, open an issue. | Run fails with one line: `IssuePilot failed: ... sha256 mismatch`. Nothing is changed. Revert. |
| 9 | Set `model-url:` to a non-existent asset URL (same sha). | Fails: `could not download the model (HTTP 404)`. Revert. |
| 10 | Set `issues: read` again but keep `mode: strict`, open a clear issue. | If it would label: fails with `HTTP 403 (the workflow needs permissions: issues: write ...)`. |
| 11 | Open an issue from a bot account or via a GitHub App (optional). | "skipped: opened by a bot". |

Record the results (run links, timings) in RESEARCH.md. Until then, the README must say live operation is untested.
