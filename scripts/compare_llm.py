"""Compare IssuePilot with an LLM on the 227 fresh-repository issues.

The plan and the prompt were fixed before the first scored call: artifacts/llm_comparison/PLAN.md and prompt.txt.

    python scripts/compare_llm.py report                # recompute every number from the saved predictions (free)
    python scripts/compare_llm.py issuepilot            # re-run the published IssuePilot model on the same rows (free)
    python scripts/compare_llm.py run --model claude-haiku-5-5 --run 1      # calls the LLM: costs money

`run` uses the Claude Code CLI in print mode with the login already on this machine. Issue text is untrusted, so
the call gets no tools, settings, hooks, MCP servers or CLAUDE.md, runs in an empty directory, and may only answer
with one of the three labels.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "action"), str(ROOT / "scripts")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import binomtest  # noqa: E402
from sklearn.metrics import precision_recall_fscore_support  # noqa: E402

from issuepilot import release  # noqa: E402
from issuepilot.evaluate import wilson_interval  # noqa: E402
from issuepilot.repos import TYPE_CLASSES  # noqa: E402
from issuepilot.text import prepare_issue  # noqa: E402

ISSUES = ROOT / "artifacts" / "realworld" / "realworld_issues.jsonl"
OUT = ROOT / "artifacts" / "llm_comparison"
# USD per million tokens (input, output), list prices in December 2026. Knowledge cutoffs as the CLI states them.
PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-opus-5-6": (4.00, 20.00)}
CUTOFFS = {"claude-haiku-5-5": "2026-07-01", "claude-opus-5-6": "2026-11-01"}
SCHEMA = {"type": "object", "properties": {"label": {"type": "string", "enum": list(TYPE_CLASSES)}},
          "required": ["label"], "additionalProperties": False}
VIEWS = ("cleaned", "issuepilot-view")      # exploratory inputs, see "Changes after the plan" in PLAN.md
EFFORT, ATTEMPTS, MAX_CALL_USD, TIMEOUT_S = "low", 3, 0.50, 240


# ------------------------------------------------------------------------------------- calls
def user_message(title: str, body: str) -> str:
    """Title and body only. The tag depends on the text, so an issue cannot close it early."""
    tag = "issue_" + hashlib.sha256(f"{title}\0{body}".encode()).hexdigest()[:12]
    return f"Classify the GitHub issue between the <{tag}> tags.\n\n<{tag}>\nTitle: {title}\n\n{body}\n</{tag}>"


def parse_reply(returncode: int, stdout: str) -> dict:
    """One CLI reply as a small record. Only these fields are saved: the raw reply has session ids."""
    try:
        d = json.loads(stdout)
    except ValueError:
        return {"label": None, "error": f"exit code {returncode}, no JSON", "cost_usd": 0.0}
    usage, label = d.get("usage") or {}, (d.get("structured_output") or {}).get("label")
    ok = returncode == 0 and not d.get("is_error") and label in TYPE_CLASSES
    return {"label": label if ok else None,
            "error": None if ok else f"{d.get('subtype')} / {d.get('stop_reason')} / {d.get('api_error_status')}",
            "cost_usd": float(d.get("total_cost_usd") or 0.0), "api_ms": d.get("duration_api_ms"),
            "input_tokens": sum(usage.get(k) or 0 for k in
                                ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")),
            "output_tokens": usage.get("output_tokens"), "models": sorted(d.get("modelUsage") or {})}


def call_cli(model: str, title: str, body: str, cwd: str) -> dict:
    message = user_message(title, body)
    if re.search(r'(^|\s)@"?(~|/|\.\.)', message):     # the CLI may read "@path" as "attach this file"
        return {"label": None, "error": "refused: the text contains a file mention", "cost_usd": 0.0}
    cmd = ["claude", "-p", "--model", model, "--effort", EFFORT, "--system-prompt", (OUT / "prompt.txt").read_text().strip(),
           "--json-schema", json.dumps(SCHEMA), "--output-format", "json", "--tools", "", "--strict-mcp-config",
           "--setting-sources", "", "--safe-mode", "--disable-slash-commands", "--no-session-persistence",
           "--max-budget-usd", str(MAX_CALL_USD)]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE", "ANTHROPIC"))}
    start = time.time()
    try:
        p = subprocess.run(cmd, input=message, capture_output=True, text=True, env=env, cwd=cwd, timeout=TIMEOUT_S)
        reply = parse_reply(p.returncode, p.stdout)
    except subprocess.TimeoutExpired:                  # cost unknown: assume the most a call may spend
        reply = {"label": None, "error": "timeout", "cost_usd": MAX_CALL_USD}
    return {**reply, "wall_ms": round(1000 * (time.time() - start))}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def spent() -> float:
    return sum(a["cost_usd"] for f in OUT.glob("claude-*.jsonl") for r in read_jsonl(f) for a in r["attempts"])


@contextmanager
def published_model(bundle: Path | None, **kwargs):
    """The released IssuePilot model, downloaded and checksum-verified unless an extracted bundle is given."""
    from evaluate_release import pinned_release

    import triage
    from issuepilot.predict import IssuePilot
    with tempfile.TemporaryDirectory() as tmp:
        yield IssuePilot(bundle or triage.fetch_bundle(*pinned_release(), Path(tmp)), **kwargs)


def as_issuepilot_sees_it(pilot, title: str, body: str, repo: str, view: str) -> tuple[str, str]:
    if view == "cleaned":
        return prepare_issue(title, body, repo, set(), pilot.cleaning)
    text = pilot.tok.decode(pilot.encode(title, body, repo), skip_special_tokens=False)
    t, b = text.removeprefix("[CLS]").removesuffix("[SEP]").split("[SEP]", 1)
    return t.strip(), b.strip()


def run(model: str, run_id: str, workers: int, cap: float, pilot: bool, view: str | None, bundle: Path | None) -> None:
    issues = pd.DataFrame(read_jsonl(ISSUES))
    issues = issues[issues.ambiguous].head(5) if pilot else issues[~issues.ambiguous]
    issues["body"] = issues.body.fillna("")
    if view:
        with published_model(bundle, session=False) as p:
            texts = [as_issuepilot_sees_it(p, i.title, i.body, i.repo, view) for i in issues.itertuples(index=False)]
        issues["title"], issues["body"] = [t for t, _ in texts], [b for _, b in texts]
    path = OUT / f"{model}.{view or ('pilot' if pilot else 'run' + run_id)}.jsonl"
    done, lock, state = {r["uid"] for r in read_jsonl(path)}, threading.Lock(), {"usd": spent()}

    def one(issue) -> None:
        attempts = []
        while len(attempts) < ATTEMPTS and not (attempts and attempts[-1]["label"]):
            with lock:
                if state["usd"] + workers * MAX_CALL_USD > cap:
                    if not attempts:
                        return                          # leave the issue undone rather than pass the cap
                    break
            attempts.append(call_cli(model, issue.title, issue.body, cwd))
            with lock:
                state["usd"] += attempts[-1]["cost_usd"]
        with lock, path.open("a") as f:
            f.write(json.dumps({"uid": issue.uid, "label": attempts[-1]["label"], "attempts": attempts}) + "\n")

    with tempfile.TemporaryDirectory() as cwd, ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, [i for i in issues.itertuples(index=False) if i.uid not in done]))
    rows = read_jsonl(path)
    print(f"{path.name}: {len(rows)} of {len(issues)} done, {sum(r['label'] is None for r in rows)} without a label, "
          f"${sum(a['cost_usd'] for r in rows for a in r['attempts']):.4f} for this file, ${spent():.4f} in total")


def run_issuepilot(bundle: Path | None) -> None:
    issues = release.load_realworld(ISSUES)
    with published_model(bundle) as pilot:
        frame = release.realworld_predictions(pilot, issues)
        scored, ms = frame[~frame.ambiguous], []
        for r in scored.itertuples(index=False):        # timed one issue at a time, as the Action runs it
            start = time.perf_counter()
            pilot.predict(r.title, r.body if isinstance(r.body, str) else "", r.repo)
            ms.append(1000 * (time.perf_counter() - start))
    cols = {"uid": "uid", "prediction": "label", "confidence": "confidence", "meets_precision_90": "balanced",
            "meets_precision_95": "strict"}
    out = scored[list(cols)].rename(columns=cols).assign(confidence=scored.confidence.round(4), ms=np.round(ms, 1))
    (OUT / "issuepilot.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out.to_dict("records")))
    print(f"issuepilot.jsonl: {len(out)} issues, median {np.median(ms):.0f} ms")


# ---------------------------------------------------------------------------------- analysis
def scores(y: np.ndarray, p: np.ndarray) -> dict:
    """y and p are class numbers; p = -1 means "no label" and counts as wrong. Macro-F1 averages over the
    classes that occur in y or p, as issuepilot.evaluate.macro_f1 does."""
    present = sorted((set(y.tolist()) | set(p.tolist())) - {-1})
    pr, rc, f1, n = precision_recall_fscore_support(y, p, labels=present, average=None, zero_division=0)
    return {"n": len(y), "correct": int((y == p).sum()), "accuracy": float((y == p).mean()), "macro_f1": float(f1.mean()),
            "per_class": {TYPE_CLASSES[c]: {"precision": float(pr[i]), "recall": float(rc[i]), "f1": float(f1[i]),
                                            "n": int(n[i])} for i, c in enumerate(present)}}


def fast_macro_f1(y: np.ndarray, p: np.ndarray) -> float:
    vals = []
    for c in range(len(TYPE_CLASSES)):
        both, either = ((y == c) & (p == c)).sum(), (y == c).sum() + (p == c).sum()
        if either:
            vals.append(2 * both / either)
    return float(np.mean(vals))


def bootstrap(y: np.ndarray, preds: dict[str, np.ndarray], repos: np.ndarray, n_boot: int, seed: int = 0) -> dict:
    """Resample whole repositories; every system is scored on the same resample, so differences are paired."""
    rng, members = np.random.default_rng(seed), [np.flatnonzero(repos == r) for r in np.unique(repos)]
    out = {k: np.empty((n_boot, 2)) for k in preds}
    for b in range(n_boot):
        i = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
        for k, p in preds.items():
            out[k][b] = fast_macro_f1(y[i], p[i]), (y[i] == p[i]).mean()
    return out


def interval(values: np.ndarray) -> list[float]:
    return [round(float(v), 4) for v in np.percentile(values, [2.5, 97.5])]


def mcnemar(y: np.ndarray, a: np.ndarray, b: np.ndarray) -> dict:
    """Exact two-sided McNemar test: of the issues only one system gets right, is the split even?"""
    only_a, only_b = int(((a == y) & (b != y)).sum()), int(((a != y) & (b == y)).sum())
    n = only_a + only_b
    return {"only_first_right": only_a, "only_second_right": only_b, "p": float(binomtest(only_a, n).pvalue) if n else 1.0}


def hybrid(small: np.ndarray, confident: np.ndarray, llm: np.ndarray) -> np.ndarray:
    return np.where(confident, small, llm)


def codes(rows: list[dict], uids: pd.Series) -> np.ndarray:
    label = {r["uid"]: r["label"] for r in rows}
    return np.array([TYPE_CLASSES.index(label[u]) if label[u] else -1 for u in uids])


def usage(rows: list[dict], model: str) -> dict:
    calls = [a for r in rows for a in r["attempts"]]
    good = [r["attempts"][-1] for r in rows if r["label"]]
    price_in, price_out = PRICES[model]
    listed = sum((a.get("input_tokens") or 0) * price_in + (a.get("output_tokens") or 0) * price_out for a in calls) / 1e6
    q = lambda k: [round(float(v) / 1000, 2) for v in np.percentile([a[k] for a in good], [50, 95])]  # noqa: E731
    return {"cost_usd": round(sum(a["cost_usd"] for a in calls), 4),
            "cost_per_1000_usd": round(1000 * sum(a["cost_usd"] for a in calls) / len(rows), 3),
            "cost_per_1000_list_price_usd": round(1000 * listed / len(rows), 3),
            "mean_input_tokens": round(float(np.mean([a["input_tokens"] for a in good]))),
            "mean_output_tokens": round(float(np.mean([a["output_tokens"] for a in good]))),
            "api_seconds_median_p95": q("api_ms"), "wall_seconds_median_p95": q("wall_ms"),
            "calls": len(calls), "failed_first_attempts": sum(r["attempts"][0]["label"] is None for r in rows),
            "issues_without_label": sum(r["label"] is None for r in rows),
            "models_used": sorted({m for a in calls for m in a.get("models") or []})}


def report(n_boot: int = 10_000) -> dict:
    issues = pd.DataFrame(read_jsonl(ISSUES))
    issues = issues[~issues.ambiguous].reset_index(drop=True)
    y, repos = issues.label.map(TYPE_CLASSES.index).to_numpy(), issues.repo.to_numpy()
    small_rows = {r["uid"]: r for r in read_jsonl(OUT / "issuepilot.jsonl")}
    small = codes(list(small_rows.values()), issues.uid)
    flags = {m: np.array([small_rows[u][m] for u in issues.uid]) for m in ("balanced", "strict")}
    runs = {m: read_jsonl(OUT / f"{m}.run1.jsonl") for m in PRICES}
    runs = {m: r for m, r in runs.items() if {x["uid"] for x in r} == set(issues.uid)}
    preds = {"issuepilot": small, **{m: codes(r, issues.uid) for m, r in runs.items()}}
    for m in runs:
        preds |= {f"hybrid-{mode}+{m}": hybrid(small, f, preds[m]) for mode, f in flags.items()}
    views = {f"{m}@{v}": read_jsonl(OUT / f"{m}.{v}.jsonl") for m in runs for v in VIEWS}
    views = {k: r for k, r in views.items() if {x["uid"] for x in r} == set(issues.uid)}
    preds |= {k: codes(r, issues.uid) for k, r in views.items()}
    repeats = {f"{m}#run2": read_jsonl(OUT / f"{m}.run2.jsonl") for m in runs}
    repeats = {k: r for k, r in repeats.items() if {x["uid"] for x in r} == set(issues.uid)}
    preds |= {k: codes(r, issues.uid) for k, r in repeats.items()}
    hand = issues.in_maintainer_sample.to_numpy()
    boot, boot_hand = bootstrap(y, preds, repos, n_boot), bootstrap(y[hand], {k: p[hand] for k, p in preds.items()}, repos[hand], n_boot)

    def compare(a: str, b: str) -> dict:
        """a minus b."""
        out = {}
        for name, mask, bs in (("all", np.ones(len(y), bool), boot), ("maintainer_labelled", hand, boot_hand)):
            sa, sb, d = scores(y[mask], preds[a][mask]), scores(y[mask], preds[b][mask]), bs[a] - bs[b]
            out[name] = {"macro_f1_difference": round(sa["macro_f1"] - sb["macro_f1"], 4), "macro_f1_ci": interval(d[:, 0]),
                         "accuracy_difference": round(sa["accuracy"] - sb["accuracy"], 4), "accuracy_ci": interval(d[:, 1]),
                         "mcnemar": mcnemar(y[mask], preds[a][mask], preds[b][mask])}
        return out

    result = {"systems": {k: {**scores(y, p), "macro_f1_ci": interval(boot[k][:, 0]), "accuracy_ci": interval(boot[k][:, 1]),
                              "maintainer_labelled": scores(y[hand], p[hand]),
                              "per_repo_correct": {r: f"{int((y == p)[repos == r].sum())}/{int((repos == r).sum())}"
                                                   for r in sorted(set(repos))}} for k, p in preds.items()},
              "vs_issuepilot": {k: compare(k, "issuepilot") for k in preds if k != "issuepilot"},
              "hybrid_vs_llm_alone": {k: compare(k, k.split("+")[1]) for k in preds if k.startswith("hybrid")},
              "usage": {m: usage(r, m) for m, r in runs.items()},
              "issuepilot_ms_median_p95": [round(float(v), 1) for v in
                                           np.percentile([r["ms"] for r in small_rows.values()], [50, 95])]}
    ps = sorted((result["vs_issuepilot"][m]["all"]["mcnemar"]["p"], m) for m in runs)
    worst = 0.0
    for i, (p, m) in enumerate(ps):                    # Holm correction over the LLMs
        worst = max(worst, min(1.0, p * (len(ps) - i)))
        result["vs_issuepilot"][m]["all"]["mcnemar"]["p_holm"] = worst

    def right(p: np.ndarray, mask: np.ndarray) -> dict:
        k, n = int((p == y)[mask].sum()), int(mask.sum())
        return {"correct": k, "n": n, "accuracy": round(k / n, 4) if n else None,
                "wilson": [round(v, 4) for v in wilson_interval(k, n)]}
    result["where_issuepilot_is_confident"] = {
        mode: {side: {k: right(preds[k], mask) for k in ("issuepilot", *runs)} for side, mask in (("labels", f), ("abstains", ~f))}
        for mode, f in flags.items()}
    source = np.where(issues.label_source == "maintainer", "maintainer", "template_or_author")
    result["by_who_applied_the_label"] = {s: {k: right(preds[k], source == s) for k in ("issuepilot", *runs, *views)}
                                          for s in sorted(set(source))}
    result["exploratory_inputs"] = {k: {**result["systems"].pop(k), "vs_issuepilot": result["vs_issuepilot"].pop(k)["all"],
                                        "vs_raw_text": compare(k, k.split("@")[0])["all"]} for k in views}
    created = issues.created_at.str[:10].to_numpy()
    result["training_exposure"] = {m: {side: {k: right(preds[k], mask) for k in ("issuepilot", m)} for side, mask in
                                       (("created_before_cutoff", created < CUTOFFS[m]), ("created_after_cutoff", created >= CUTOFFS[m]))}
                                   for m in runs}
    if len(runs) == len(PRICES):
        same = np.all([preds[m] == small for m in runs], axis=0)
        result["all_three_agree"] = {"with_the_label": int((same & (small == y)).sum()),
                                     "against_the_label": int((same & (small != y)).sum())}
        result["all_three_wrong"] = int(np.all([preds[k] != y for k in ("issuepilot", *runs)], axis=0).sum())
    for k in repeats:                                  # never scored: shown beside run 1 to expose run-to-run change
        m, systems, versus = k.split("#")[0], result["systems"].pop(k), result["vs_issuepilot"].pop(k)["all"]
        result.setdefault("second_run", {})[m] = {
            **systems, "same_answer_as_run_1": int((preds[k] == preds[m]).sum()), "vs_issuepilot": versus,
            "where_issuepilot_labels": right(preds[k], flags["balanced"]),
            "where_issuepilot_abstains": right(preds[k], ~flags["balanced"])}
    return result


def print_report(r: dict) -> None:
    table = pd.DataFrame({k: {"accuracy": s["accuracy"], "macro_f1": s["macro_f1"], "macro_f1_ci": s["macro_f1_ci"],
                              **{f"f1_{c}": v["f1"] for c, v in s["per_class"].items()},
                              "maintainer_macro_f1": s["maintainer_labelled"]["macro_f1"]} for k, s in r["systems"].items()}).T
    print(table.to_string(float_format=lambda v: f"{v:.3f}"))
    for k, c in r["vs_issuepilot"].items():
        a = c["all"]
        print(f"\n{k} minus issuepilot: macro-F1 {a['macro_f1_difference']:+.3f} {a['macro_f1_ci']}, McNemar {a['mcnemar']}")
    print("\n" + json.dumps(r["usage"], indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True, choices=sorted(PRICES))
    r.add_argument("--run", default="1")
    r.add_argument("--pilot", action="store_true", help="five of the seven unscored, ambiguous issues")
    r.add_argument("--view", choices=VIEWS, help="exploratory: IssuePilot's cleaned text, or exactly the tokens it reads")
    r.add_argument("--bundle", type=Path, help="with --view: an already extracted and verified bundle directory")
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--cap", type=float, default=15.0, help="stop before the total of all saved calls passes this many USD")
    i = sub.add_parser("issuepilot")
    i.add_argument("--bundle", type=Path, help="an already extracted and verified bundle directory")
    sub.add_parser("report")
    args = ap.parse_args()
    if args.cmd == "run":
        run(args.model, args.run, args.workers, args.cap, args.pilot, args.view, args.bundle)
    elif args.cmd == "issuepilot":
        run_issuepilot(args.bundle)
    else:
        result = report()
        (OUT / "results.json").write_text(json.dumps(result, indent=1) + "\n")
        print_report(result)


if __name__ == "__main__":
    main()
