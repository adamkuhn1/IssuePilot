# Label survey (2026-12-12)

Before choosing repositories I queried the live GitHub API for ~35 candidate repositories:
the label list with descriptions (`GET /repos/{o}/{r}/labels`), plus the number of issues per
label (`GET /search/issues?q=repo:{o}/{r} is:issue label:"..."` → `total_count`). These are
all-time counts across open and closed issues, as of the survey date. They show how much data
*exists*. Collection is capped per (repo, label, year), so the dataset uses a subset.

## Issue counts per label

| Repository | Type labels (count) | Priority labels (count) | Decision |
|---|---|---|---|
| kubernetes/kubernetes | kind/bug 16,000 · kind/feature 6,456 · kind/support 2,917 | critical-urgent 2,241 · important-soon 4,958 · important-longterm 970 · backlog 4,905 | type + priority |
| rust-lang/rust | C-bug 21,734 · C-feature-request 1,699 · C-enhancement 5,099 | P-critical 257 · P-high 1,530 · P-medium 1,833 · P-low 1,105 | type + priority |
| cockroachdb/cockroach | C-bug 23,696 · C-enhancement 13,739 · C-question 274 | P-0 163 · P-1 1,204 · P-2 3,547 · P-3 3,338 | type + priority |
| dart-lang/sdk | type-bug 8,626 · type-enhancement 9,553 · type-question 644 | P0 471 · P1 4,205 · P2 6,606 · P3 4,587 · P4 783 | type + priority |
| flutter/flutter | c: crash 5,635 · c: regression 2,907 · c: new feature 7,917 · c: proposal 6,699 | P0 2,924 · P1 5,175 · P2 19,579 · P3 8,363 | type (no question) + priority |
| ray-project/ray | bug 11,658 · enhancement 4,658 · question 1,335 | P0 2,399 · P1 4,702 · P2 3,626 · P3 1,025 | **unseen-repo holdout** |
| keycloak/keycloak | kind/bug 10,886 · kind/enhancement 4,654 · kind/feature 838 | blocker 382 · important 2,416 · normal 1,490 · low 744 (+ severity/*) | type + priority |
| microsoft/terminal | Issue-Bug 5,243 · Issue-Feature 2,665 · Issue-Question 1,134 | Priority-0 102 · 1: 486 · 2: 630 · 3: 861 (+ Severity-Crash 397) | **unseen-repo holdout** |
| microsoft/PowerToys | Issue-Bug 20,676 · Issue-Feature 101 · Issue-Question 12 (features use Idea-*) | Priority-0 368 · 1: 569 · 2: 377 · 3: 285 | type + priority |
| apache/airflow | kind:bug 8,926 · kind:feature 3,574 | critical 100 · high 361 · medium 340 · low 150 | type + priority |
| streamlit/streamlit | type:bug 3,116 · type:enhancement 2,526 · type:question 35 | P0 7 · P1 71 · P2 338 · P3 577 · P4 130 | type + priority |
| angular/angular | type: bug/fix 4,421 · feature 3,222 | P0 1 · P1 19 · P2 274 · P3 1,458 · P4 893 · P5 188 | type + priority (impact-defined scale) |
| ansible/ansible | bug 20,904 · feature 5,562 | P1 244 · P2 1,030 · P3 1,236 | type + priority (3 levels) |
| dotnet/aspnetcore | bug 3,177 · enhancement 3,274 · question 3,078 | Priority:0 133 · 1: 302 · 2: 190 · 3: 83 (+ severity-*) | type + priority |
| dotnet/runtime | bug 6,436 · enhancement 3,568 · question 3,242 | Priority:0 34 · 1: 157 · 2: 331 · 3: 230 | type + priority |
| microsoft/vscode | bug 47,919 · feature-request 29,405 · *question 6,752 | — | type |
| microsoft/TypeScript | Bug 11,707 · Suggestion 6,542 · Question 3,372 | — | type |
| pandas-dev/pandas | Bug 9,487 · Enhancement 3,819 · Usage Question 1,732 | — | type (original project) |
| scikit-learn/scikit-learn | Bug 2,466 · New Feature 1,255 · Enhancement 743 · Question 121 | High/Low Priority only | type |
| hashicorp/terraform | bug 10,191 · enhancement 5,312 · question 1,800 | — | **unseen-repo holdout** |
| ziglang/zig | bug 7,107 · enhancement 1,839 · question 425 | — | type |
| ClickHouse/ClickHouse | bug 5,930 · enhancement 298 · question 5,927 | — | **unseen-repo holdout** |
| denoland/deno | bug 3,683 · suggestion 1,133 · question 203 | — | type |
| dotnet/roslyn | Bug 13,748 · Feature Request 4,119 · Question 1,069 | Priority:0–3: 44 total | type |
| zulip/zulip | bug 2,873 · new feature 463 · question 659 | critical 209 · high 1,946 · **medium 1 · low 13** | type; priority **excluded** (one-sided) |
| MetaMask/metamask-extension | type-bug 7,224 · type-enhancement 1,341 | Priority-* 9 total; Sev1 674 · Sev2 3,202 · Sev3 1,033 | type; severity stored |
| opensearch-project/OpenSearch | bug 3,597 · enhancement 2,964 · question 28 | Priority-* 78 total | type |

## Rejected candidates

| Repository | Reason |
|---|---|
| facebook/react, containers/podman | Renamed (`react/react`, `podman-container-tools/podman`). The REST API follows the redirect, but the search API returns HTTP 422. The collector now detects renames and raises an error instead of silently returning 0 issues. |
| mattermost/mattermost | Labels exist but are almost unused (kind/bug 18; priority 0). |
| getsentry/sentry | Type labels almost unused (< 20). |
| pytorch/pytorch | Only a one-sided "high priority" label; no consistent type label. |
| elastic/kibana, elastic/elasticsearch | Mix of impact/priority/feature-area labels; left for future work. |

## Label descriptions used to align priority scales

| Repository | Description excerpts |
|---|---|
| flutter | P0 "Critical issues such as a build break or regression", P1 "High-priority issues at the top of the work list", P2 "Important issues not at the top of the work list", P3 "Issues that are less important" |
| angular | P0 "outage, breakage, or major function to be unusable, with no known workarounds" … P5 "acknowledges the request but does not plan to address it" |
| dart-lang/sdk | P0 "A serious issue requiring immediate resolution" … P3 "A lower priority bug or feature request" |
| ansible | P1 "Immediate Attention Required; Release Immediately After Fixed", P2 "Issue Blocks Release", P3 "Approved, No Time Limitation" |
| cockroach | P-0..P-3 = fix SLA of 2 weeks / 1 month / 3 months / none |
| streamlit | P0 "requires immediate attention and patch", P1 "fix and patch within one week", P2 "Medium-high … within two weeks", P3 "worth fixing without urgency", P4 "not worth fixing without additional user signals" |
| ray | P0 "should be fixed in short order", P1 "within a few weeks", P2 "Important issue, but not time-critical", P3 "moderate in impact or severity" |
| keycloak | blocker "Highest Priority. Has a deadline and it blocks other tasks", important "Must be worked on very soon" |
| kubernetes | critical-urgent "Highest priority. Must be actively worked on … right now", awaiting-more-evidence "Lowest priority" |
| PowerToys | Priority-0 "release-blocking/recall-class", 1 "high", 2 "medium", 3 "low" (all described as bug priorities) |
