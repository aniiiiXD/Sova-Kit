"""Fledge: try candidate models on a category's Talon tests and compare them with the bar.

Each candidate gets every test case's conversation, its next action is scored
against the recorded one (`bench.score_action`), and one line per case is
appended to `cases.jsonl` as soon as it is known. That file is the resume point:
a run that stops (a missing key, a closed laptop) picks up where it left off, and
a case that failed with a provider error is tried again.

When every candidate is done, `results.json` holds one row per candidate: the
category score and the low end of its 95% range, tokens and cost per case, cost
against what the recorded model spent on the same cases, and whether the row
meets the user's bar. A reference candidate (the model you use now, re-run on the
same tests) sets the ceiling: every other row gets its gap to the reference, and
the reference itself is never picked. A row that
passes is evidence a route may later be accepted on; nothing here routes.

Live candidates are refused unless `remote` is set, and keys come only from the
environment: they reach the adapter and nothing else.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import random
import statistics

from switchit import bar as bar_rules
from switchit import bench
from switchit import providers
from switchit._run_utils import utc_now_iso
from switchit.contracts import ContractError, require, version
from switchit.storage import atomic_write_json

TRIAL_VERSION = 1
LIVE_KINDS = ("openai", "anthropic", "bedrock", "sagemaker", "endpoint")
SELF_KEYED = ("mock", "bedrock", "sagemaker", "endpoint")  # adapters that read their own credentials
DEFAULT_MOCK_MODE = "mirror"
TEXT_LIMIT = 600
ERROR_LIMIT = 300
CASES_FILE = "cases.jsonl"
RESULTS_FILE = "results.json"
BOOTSTRAP_ROUNDS = 1000
_KEY_ENVS = {
    "openai": ("SWITCHIT_OPENAI_API_KEY", "OPENAI_API_KEY"),
    "anthropic": ("SWITCHIT_ANTHROPIC_API_KEY", "ANTHROPIC_API_KEY"),
}


# ---------------------------------------------------------------------------
# Candidates
# ---------------------------------------------------------------------------


def _mock_candidate(spec: str, mode: str) -> dict:
    mode = mode or DEFAULT_MOCK_MODE
    require(mode in providers.MockAdapter.MODES,
            f"candidate {spec!r}: unknown mock mode {mode!r}; expected one of {', '.join(providers.MockAdapter.MODES)}")
    model = f"mock-{mode}"
    return {"id": spec, "provider": "mock", "model": model, "config": {"mock_mode": mode, "model": model}}


def _preset_candidate(spec: str, kind: str, model: str) -> dict:
    model = model or providers.PROVIDER_PRESETS[kind]["default_model"]
    require(model, f"candidate {spec!r}: the {kind} preset has no default model; write it as {kind}:MODEL")
    return {"id": spec, "provider": kind, "model": model, "config": {"model": model, "preset": kind}}


def parse_candidate(spec: str) -> dict:
    """Read `KIND` or `KIND:MODEL` (split at the first colon) into id, provider, model and adapter config.

    Only names are read here: no adapter is built and no key is looked up, so a bad spec
    fails before anything is contacted."""
    require(isinstance(spec, str) and spec.strip(), "a candidate must be a non-empty string such as mock:mirror")
    spec = spec.strip()
    kind, _, model = spec.partition(":")
    if kind == "mock":
        return _mock_candidate(spec, model)
    if kind == "endpoint":
        require(model, f"candidate {spec!r}: name a registered endpoint, written endpoint:NAME")
        from switchit import endpoints
        endpoints.check_name(model)
        return {"id": spec, "provider": kind, "model": model, "config": {"model": model}}
    if kind in LIVE_KINDS:
        require(model, f"candidate {spec!r}: {kind} needs a model, written {kind}:MODEL")
        return {"id": spec, "provider": kind, "model": model, "config": {"model": model}}
    if kind in providers.PROVIDER_PRESETS:
        return _preset_candidate(spec, kind, model)
    known = ["mock"] + list(LIVE_KINDS) + sorted(providers.PROVIDER_PRESETS)
    raise ContractError(f"candidate {spec!r}: unknown kind {kind!r}; known: {', '.join(known)}")


def _env_key(kind: str):
    """The API key for a kind, from the environment only; None when unset or not needed."""
    if kind in providers.PROVIDER_PRESETS:
        return providers.read_preset_key(kind)
    for name in _KEY_ENVS.get(kind, ()):
        if os.environ.get(name):
            return os.environ[name]
    return None


def build_candidate(spec: str, remote: bool = False, timeout: int = None, base_url: str = None,
                    reference: bool = False, state_dir=None) -> dict:
    """A runnable candidate: the parsed spec plus its adapter and a key-free description of it.

    A live kind without `remote` raises `providers.RemoteDisabledError` before any adapter exists. The key
    is passed to the adapter only; the returned `spec` is `providers.adapter_spec`, which holds none.
    `endpoint:NAME` is looked up in `state_dir`'s endpoints.json (default: the state folder the API call was given); its
    address comes from there, so `base_url` does not apply to it."""
    parsed = parse_candidate(spec)
    kind = parsed["provider"]
    if kind != "mock" and not remote:
        raise providers.RemoteDisabledError(
            f"Refusing to contact the live '{kind}' provider for candidate {parsed['id']!r}. "
            "Trying a live model sends your test conversations to it: pass remote=True "
            "(with the provider's key in the environment) to allow that. Offline: a mock candidate.")
    config = dict(parsed["config"])
    if timeout is not None:
        config["timeout"] = timeout
    if base_url and kind not in ("mock", "endpoint"):
        config["base_url"] = base_url
    secret = {}
    if kind == "endpoint" and state_dir is not None:
        secret["state_dir"] = state_dir
    if kind not in SELF_KEYED:
        secret["api_key"] = _env_key(kind)
    if kind in providers.PROVIDER_PRESETS and not providers.PROVIDER_PRESETS[kind]["key_envs"]:
        secret["api_key_required"] = False
    adapter = providers.build_adapter(kind, {**config, **secret}, remote=remote)
    name = f"{parsed['id']} (reference)" if reference else parsed["id"]
    spec_out = providers.adapter_spec(kind, config)
    if kind == "endpoint":  # what the duel measures: the record as it is now (address, model, key name)
        spec_out["fingerprint"] = adapter.endpoint_fingerprint
    return {"id": name, "provider": kind, "model": parsed["model"], "adapter": adapter,
            "spec": spec_out, "reference": reference}


def trial_dir(state_dir, category: str) -> Path:
    return Path(state_dir) / "trials" / bench.category_slug(category)


# ---------------------------------------------------------------------------
# One case
# ---------------------------------------------------------------------------


def _dumps(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def _estimate(chars: int) -> int:
    return max(1, (chars + 3) // 4)


def _request_chars(request: dict) -> int:
    """Characters of the request's message contents plus the JSON of their tool calls."""
    total = 0
    for message in request.get("messages") or []:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        total += len(content) if isinstance(content, str) else len(_dumps(content)) if content else 0
        if message.get("tool_calls"):
            total += len(_dumps(message["tool_calls"]))
    return total


def _result_chars(result: dict) -> int:
    text = result.get("text") if isinstance(result.get("text"), str) else ""
    calls = result.get("tool_calls") or []
    return len(text) + (len(_dumps(calls)) if calls else 0)


def _count(value):
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _tokens(request: dict, result: dict) -> dict:
    """The adapter's token counts where it gave them, estimates from characters where it did not."""
    usage = result.get("usage") if isinstance(result.get("usage"), dict) else {}
    given_in, given_out = _count(usage.get("input_tokens")), _count(usage.get("output_tokens"))
    recorded = given_in is not None and given_out is not None and usage.get("basis") == "recorded"
    return {
        "input_tokens": given_in if given_in is not None else _estimate(_request_chars(request)),
        "output_tokens": given_out if given_out is not None else _estimate(_result_chars(result)),
        "usage_basis": "recorded" if recorded else "estimated",
    }


def _actual(result: dict) -> dict:
    text = result.get("text") if isinstance(result.get("text"), str) else ""
    calls = [{"name": call.get("name"), "arguments": call.get("arguments")}
             for call in result.get("tool_calls") or [] if isinstance(call, dict)]
    return {"text": text[:TEXT_LIMIT], "tool_calls": calls}


def _run_case(tests: dict, candidate: dict, case: dict) -> dict:
    """Replay one case on one candidate and score it; an exception from the adapter is not caught."""
    request = bench.request_of(tests, case)
    result = candidate["adapter"].replay(request, {"case_id": case["case_id"], "historical": case["expected"]})
    if not isinstance(result, dict):
        result = {"error": "adapter returned no result"}
    scored = bench.score_action(case["expected"], result)
    error = result.get("error")
    latency = result.get("latency_ms")
    return {
        "trial_version": TRIAL_VERSION,
        "tests_digest": tests["digest"],
        "candidate": candidate["id"],
        "case_id": case["case_id"],
        "kind": scored["kind"],
        "score": scored["score"],
        "outcome": scored["outcome"],
        "same_action": scored["same_action"],
        "error": str(error)[:ERROR_LIMIT] if error else None,
        **_tokens(request, result),
        "latency_ms": latency if isinstance(latency, (int, float)) and not isinstance(latency, bool) else None,
        "actual": _actual(result),
    }


# ---------------------------------------------------------------------------
# Resume
# ---------------------------------------------------------------------------


def _usable_line(line, digest: str) -> bool:
    return (isinstance(line, dict) and line.get("tests_digest") == digest
            and isinstance(line.get("candidate"), str) and isinstance(line.get("case_id"), str)
            and isinstance(line.get("score"), (int, float)) and isinstance(line.get("outcome"), str)
            and line.get("kind") in ("tool", "text"))


def _read_lines(path: Path, digest: str) -> dict:
    """Earlier lines for this exact test, by (candidate, case_id); the newest line wins."""
    done = {}
    if not path.is_file():
        return done
    with path.open(encoding="utf-8") as stream:
        for raw in stream:
            try:
                line = json.loads(raw)
            except ValueError:
                continue
            if _usable_line(line, digest):
                done[(line["candidate"], line["case_id"])] = line
    return done


def _check_inputs(tests: dict, candidates: list) -> None:
    require(isinstance(tests, dict) and isinstance(tests.get("cases"), list),
            "tests must be a Talon test document with a cases list")
    require(isinstance(tests.get("digest"), str) and tests["digest"], "tests have no digest; make the tests again (api.make_tests)")
    ids = [candidate.get("id") for candidate in candidates]
    require(all(isinstance(name, str) and name for name in ids), "every candidate needs an id")
    require(len(ids) == len(set(ids)), "each candidate may be given only once")
    require(sum(1 for candidate in candidates if candidate.get("reference")) <= 1,
            "only one reference may be given")


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


def _mean(values: list, places: int):
    return round(sum(values) / len(values), places) if values else None


def _recorded_cost(case: dict, prices) -> float | None:
    usage = case.get("recorded_usage")
    if not isinstance(usage, dict):
        return None
    price = bar_rules.price_for(case.get("recorded_model"), prices)
    return bar_rules.cost_usd(usage.get("input_tokens"), usage.get("output_tokens"), price)


def _recorded(cases: list, prices) -> dict:
    """What the recorded model used on these cases: which models, and their mean cost where it is known."""
    models = {}
    for case in cases:
        name = case.get("recorded_model") or "unknown"
        models[name] = models.get(name, 0) + 1
    costs = [cost for cost in (_recorded_cost(case, prices) for case in cases) if cost is not None]
    return {"models": models, "cost_usd": _mean(costs, 6), "priced_cases": len(costs)}


def _median(values: list):
    if not values:
        return None
    middle = statistics.median(values)
    return int(middle) if float(middle).is_integer() else round(middle, 1)


def _usage_basis(lines: list):
    if not lines:
        return None
    return "recorded" if all(line.get("usage_basis") == "recorded" for line in lines) else "estimated"


def _costs(candidate: dict, cases: list, lines: list, prices) -> dict:
    """Mean dollars per non-error case, and its ratio to the recorded model's cost on the same cases."""
    price = bar_rules.price_for(candidate.get("model"), prices)
    recorded = {case["case_id"]: _recorded_cost(case, prices) for case in cases}
    costs, mine, theirs = [], 0.0, 0.0
    paired = 0
    for line in lines:
        cost = bar_rules.cost_usd(line.get("input_tokens"), line.get("output_tokens"), price)
        if cost is None:
            continue
        costs.append(cost)
        if recorded.get(line["case_id"]) is not None:
            mine, theirs, paired = mine + cost, theirs + recorded[line["case_id"]], paired + 1
    return {"cost_usd": _mean(costs, 6),
            "cost_ratio": round(mine / theirs, 4) if paired and theirs > 0 else None}


def _bootstrap(values: list, seed: str) -> list:
    """Sorted means of BOOTSTRAP_ROUNDS resamples of `values`, seeded so a rerun gives the same range."""
    if not values:
        return []
    pick = random.Random(seed).choices
    return sorted(sum(pick(values, k=len(values))) / len(values) for _ in range(BOOTSTRAP_ROUNDS))


def _low(means: list):
    return round(means[int(0.025 * (len(means) - 1))], 4) if means else None


def _high(means: list):
    return round(means[int(0.975 * (len(means) - 1))], 4) if means else None


def _scores(candidate: dict, cases: list, done: dict) -> dict:
    """Case id to score for the candidate's finished, non-error cases."""
    scores = {}
    for case in cases:
        line = done.get((candidate["id"], case["case_id"]))
        if line is not None and line["outcome"] != "error":
            scores[case["case_id"]] = line["score"]
    return scores


def _gap(mine: dict, reference: dict, seed: str) -> dict:
    """How far below the reference this scores on the cases both finished: the mean and the high end."""
    shared = sorted(set(mine) & set(reference))
    if not shared:
        return {"gap": None, "gap_high": None}
    differences = [reference[case] - mine[case] for case in shared]
    return {"gap": _mean(differences, 4), "gap_high": _high(_bootstrap(differences, seed))}


def _row(candidate: dict, cases: list, done: dict, rule, prices, reference=None, digest="") -> dict:
    """One candidate's row: the bench summary, tokens, cost, completeness and the bar's verdict."""
    lines = [done[(candidate["id"], case["case_id"])] for case in cases
             if (candidate["id"], case["case_id"]) in done]
    clean = [line for line in lines if line["outcome"] != "error"]
    complete = len(clean) == len(cases)
    row = {"candidate": candidate["id"], "provider": candidate.get("provider"), "model": candidate.get("model"),
           **bench.summarize(lines),
           "input_tokens": sum(line.get("input_tokens") or 0 for line in clean),
           "output_tokens": sum(line.get("output_tokens") or 0 for line in clean),
           "usage_basis": _usage_basis(clean),
           **_costs(candidate, cases, clean, prices),
           "median_latency_ms": _median([line["latency_ms"] for line in clean
                                         if isinstance(line.get("latency_ms"), (int, float))]),
           "complete": complete, "passed": None, "reasons": []}
    if (candidate.get("spec") or {}).get("fingerprint"):
        row["endpoint_fingerprint"] = candidate["spec"]["fingerprint"]
    mine = _scores(candidate, cases, done)
    row["score_low"] = _low(_bootstrap(list(mine.values()), f"{digest}:{candidate['id']}"))
    if candidate.get("reference"):
        row.update({"reference": True, "gap": None, "gap_high": None})
        if rule is not None:
            row.update({"passed": False, "reasons": ["reference"]})
        return row
    if reference is not None:
        row.update(_gap(mine, _scores(reference, cases, done), f"{digest}:{candidate['id']}:gap"))
    else:
        row.update({"gap": None, "gap_high": None})
    if rule is not None:
        judged = bar_rules.judge(rule, row)
        row["passed"] = judged["passed"] and complete
        row["reasons"] = list(judged["reasons"]) + ([] if complete else ["incomplete"])
    return row


def _results(tests: dict, candidates: list, cases: list, done: dict, rule, prices, tests_file, now) -> dict:
    reference = next((candidate for candidate in candidates if candidate.get("reference")), None)
    rows = [_row(candidate, cases, done, rule, prices, reference, tests["digest"]) for candidate in candidates]
    category = tests.get("category")
    return {
        "trial_version": TRIAL_VERSION,
        "category": category,
        "slug": tests.get("slug") or bench.category_slug(category),
        "tests": {"file": str(Path(tests_file).resolve()) if tests_file else None,
                  "digest": tests["digest"], "cases": len(cases)},
        "bar": rule,
        "prices_given": bool(prices),
        "recorded": _recorded(cases, prices),
        "reference": reference["id"] if reference is not None else None,
        "candidates": rows,
        "pick": bar_rules.pick(rule, rows) if rule is not None else None,
        "finished_at": now or utc_now_iso(),
    }


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------


def run_trial(tests: dict, candidates: list, out_dir, rule: dict = None, prices: dict = None,
              resume: bool = True, max_cases: int = None, progress=None, tests_file=None,
              now: str = None) -> dict:
    """Run every candidate on the tests, one flushed line per case, then write and return results.json.

    With `resume`, lines already in cases.jsonl for this digest and candidate are reused and only
    error lines are run again; without it the file is removed first. An exception from an adapter
    stops the run with every finished case kept on disk."""
    _check_inputs(tests, candidates)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lines_path = out_dir / CASES_FILE
    if not resume and lines_path.exists():
        lines_path.unlink()
    cases = tests["cases"] if max_cases is None else tests["cases"][:max(0, max_cases)]
    done = _read_lines(lines_path, tests["digest"])
    with lines_path.open("a", encoding="utf-8") as stream:
        for candidate in candidates:
            for position, case in enumerate(cases, 1):
                key = (candidate["id"], case["case_id"])
                if key not in done or done[key]["outcome"] == "error":
                    done[key] = _run_case(tests, candidate, case)
                    stream.write(json.dumps(done[key], ensure_ascii=False) + "\n")
                    stream.flush()
                if progress is not None:
                    progress(candidate["id"], position, len(cases))
    results = _results(tests, candidates, cases, done, rule, prices, tests_file, now)
    from switchit import kumite  # imported late: kumite builds on this module
    kumite.attach_near(results, out_dir, rule)  # rows carry the clan's kumite numbers, if it has any
    atomic_write_json(out_dir / RESULTS_FILE, results)
    return results


def load_results(path) -> dict:
    """A results file, refused when it is missing, not JSON, or of another trial version."""
    path = Path(path)
    require(path.is_file(), f"no duel results at {path}. Compare models first (api.compare_models)")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise ContractError(f"{path}: not JSON ({error})") from None
    version(document, "trial_version", TRIAL_VERSION)
    require(isinstance(document.get("candidates"), list), f"{path}: results need a candidates list")
    return document


# ---------------------------------------------------------------------------
# Table
# ---------------------------------------------------------------------------


def _number(value, places: int) -> str:
    return "-" if value is None else f"{value:.{places}f}"


def _verdict(row: dict) -> str:
    if row.get("reference"):
        return "sensei (the ceiling)"
    if row.get("passed") is None:
        return "-"
    return "pass" if row["passed"] else f"fail ({', '.join(row.get('reasons') or [])})"


def _closing_line(results: dict) -> str:
    if results.get("bar") is None:
        return "pick: none (no bar given for this category)"
    if results.get("pick"):
        return f"pick: {results['pick']}"
    return "pick: none (no candidate passed the bar)"


def format_table(results: dict) -> list:
    """Printable lines: a header, one line per candidate, and a last line naming the pick."""
    rows = results.get("candidates") or []
    width = max([len("candidate")] + [len(str(row.get("candidate"))) for row in rows])
    header = (f"{'candidate':<{width}}  {'cases':>5}  {'score':>6}  {'low':>6}  {'gap':>6}  {'same':>6}  "
              f"{'tool':>6}  {'text':>6}  {'$/case':>10}  {'ratio':>6}  bar")
    lines = [header]
    for row in rows:
        lines.append(
            f"{str(row.get('candidate')):<{width}}  {row.get('cases', 0):>5}  {_number(row.get('score'), 4):>6}  "
            f"{_number(row.get('score_low'), 4):>6}  {_number(row.get('gap'), 4):>6}  "
            f"{_number(row.get('same_action_rate'), 4):>6}  "
            f"{_number(row.get('tool_score'), 4):>6}  {_number(row.get('text_score'), 4):>6}  "
            f"{_number(row.get('cost_usd'), 6):>10}  {_number(row.get('cost_ratio'), 4):>6}  {_verdict(row)}")
    lines.append(_closing_line(results))
    return lines
