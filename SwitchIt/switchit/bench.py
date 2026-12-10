"""Talon: fixed tests cut from the user's own recorded work, and how an answer is scored.

A test case is a decision point: the conversation so far, and what the recorded
model did next (a reply, or tool calls). A candidate model gets the same
conversation and its next action is scored against the recorded one. Nothing is
executed and no tool is ever run, so a case is cheap to replay and safe to share
between candidates.

Each Roost category of the holdout gets one test file. Cases are chosen per
category, spread over its trajectories, and are the same for the same seed. The
file carries a digest so trial results can be tied to this exact test.

The score is lexical (token overlap of texts and arguments): good for ranking
candidates on the same test, not a judge of correctness.
"""

from __future__ import annotations

from collections import Counter
import copy
import json
from pathlib import Path
import re

from switchit.contracts import ContractError, fingerprint, require, version
from switchit.profiling import infer_tool_schema
from switchit.storage import atomic_write_json

BENCH_VERSION = 1
NAME_WEIGHT = 0.5
TEXT_BASE = 0.5
MAX_TOKENS = 2000
DEFAULT_MAX_CASES = 60
DEFAULT_MAX_CONTEXT_CHARS = 200_000
UNCATEGORISED = "uncategorised"
SKIP_REASONS = ("context_too_long", "no_user_request", "empty_action")
_TOKEN = re.compile(r"[a-z0-9_]+|[^\sa-z0-9_]")
_SHAPE_SAMPLES = {"b": False, "n": 0, "s": "", "a": [], "o": {}, "u": None}


def category_slug(name: str) -> str:
    """A file-safe name for a category; the fingerprint keeps similar names apart."""
    base = re.sub(r"[^a-z0-9]+", "-", str(name).lower()).strip("-")[:40].strip("-") or "category"
    return f"{base}-{fingerprint(name)[:6]}"


def _case_id(trajectory_id, step_index) -> str:
    return "c" + fingerprint([trajectory_id, step_index])[:12]


def _dumps(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def _arguments(value) -> dict:
    """Tool-call arguments as a dict: JSON text is parsed, anything else is kept under `_raw`."""
    if isinstance(value, dict):
        return value
    if value is None or (isinstance(value, str) and not value.strip()):
        return {}
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except ValueError:
            return {"_raw": value}
        return parsed if isinstance(parsed, dict) else {"_raw": value}
    return {"_raw": _dumps(value)}


def _calls(step: dict) -> list:
    return [call for call in step.get("tool_calls") or [] if isinstance(call, dict)]


def _text(step: dict) -> str:
    text = step.get("text")
    return text if isinstance(text, str) else ""


# ---------------------------------------------------------------------------
# Decision points and their context
# ---------------------------------------------------------------------------


class _Context:
    """The conversation before a decision point, kept so every tool call has exactly one result.

    Calls without an id get `bench_<n>`; a result answers its own open call, or
    the oldest open one; a result with nothing open becomes a user message.
    Calls still open are left out of a snapshot, as live providers reject them."""

    def __init__(self):
        self.messages = []
        self.open = []  # [call_id, call, args_chars], oldest first
        self.seen_ids = set()
        self.generated = 0
        self.chars = 0

    def add_text(self, role: str, text: str) -> None:
        if text:
            self.messages.append({"role": role, "content": text})
            self.chars += len(text)

    def add_action(self, run: list) -> None:
        text = _joined(run)
        calls = []
        for step in run:
            for raw in _calls(step):
                call = {"id": self._new_id(raw.get("id")), "name": str(raw.get("name") or ""),
                        "arguments": _arguments(raw.get("arguments"))}
                size = len(_dumps(call["arguments"]))
                self.open.append([call["id"], call, size])
                self.chars += size
                calls.append(call)
        if not text and not calls:
            return
        message = {"role": "assistant", "content": text}
        if calls:
            message["tool_calls"] = calls
        self.messages.append(message)
        self.chars += len(text)

    def add_result(self, step: dict) -> None:
        text = _text(step)
        if not self.open:
            self.add_text("user", "[tool result] " + text)
            return
        wanted = step.get("tool_call_id")
        position = next((i for i, entry in enumerate(self.open) if wanted and entry[0] == str(wanted)), 0)
        call_id, call, _ = self.open.pop(position)
        self.messages.append({"role": "tool", "tool_call_id": call_id, "name": call["name"], "content": text})
        self.chars += len(text)

    def _new_id(self, raw_id) -> str:
        call_id = str(raw_id) if raw_id else ""
        while not call_id or call_id in self.seen_ids:
            call_id = f"bench_{self.generated}"
            self.generated += 1
        self.seen_ids.add(call_id)
        return call_id

    def context_chars(self) -> int:
        return self.chars - sum(entry[2] for entry in self.open)

    def snapshot(self) -> list:
        unanswered = {id(entry[1]) for entry in self.open}
        result = []
        for message in self.messages:
            if "tool_calls" in message and unanswered:
                message = dict(message)
                calls = [call for call in message.pop("tool_calls") if id(call) not in unanswered]
                if calls:
                    message["tool_calls"] = calls
                elif not message["content"]:
                    continue
            result.append(message)
        return copy.deepcopy(result)


def _joined(run: list) -> str:
    return "\n".join(_text(step) for step in run if _text(step).strip())


def _actions(trajectory: dict):
    """Each action of a trajectory, with the context before it.

    Yields (step_index, run, seen_user, context); the context is the live
    builder, so read it before asking for the next action."""
    steps = trajectory.get("steps") or []
    context = _Context()
    seen_user = False
    run, start = [], None
    for index, step in enumerate(list(steps) + [None]):
        if step is not None and (not isinstance(step, dict) or step.get("synthetic") or step.get("error")):
            continue
        if step is not None and step.get("role") == "assistant":
            if not run:
                start = index
            run.append(step)
            continue
        if run:
            yield start, run, seen_user, context
            context.add_action(run)
            run = []
        if step is None:
            break
        role = step.get("role")
        if role == "user":
            seen_user = True
            context.add_text("user", _text(step))
        elif role == "system":
            context.add_text("system", _text(step))
        elif role == "tool":
            context.add_result(step)


def _expected(run: list) -> dict:
    calls = [{"name": str(raw.get("name") or ""), "arguments": _arguments(raw.get("arguments"))}
             for step in run for raw in _calls(step)]
    return {"kind": "tool" if calls else "text", "text": _joined(run), "tool_calls": calls}


def _skip_reason(run: list, seen_user: bool):
    if not seen_user:
        return "no_user_request"
    if not _joined(run) and not any(_calls(step) for step in run):
        return "empty_action"
    return None


def decision_points(trajectory: dict, max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS) -> dict:
    """The decision points of one trajectory, and how many actions were skipped and why."""
    points, skipped = [], dict.fromkeys(SKIP_REASONS, 0)
    for step_index, run, seen_user, context in _actions(trajectory):
        reason = _skip_reason(run, seen_user)
        chars = context.context_chars()
        if reason is None and chars > max_context_chars:
            reason = "context_too_long"
        if reason:
            skipped[reason] += 1
            continue
        points.append({"step_index": step_index, "kind": _expected(run)["kind"], "context_chars": chars})
    return {"points": points, "skipped": skipped}


def _recorded_model(trajectory: dict, run: list):
    for step in run:
        if step.get("model"):
            return step["model"]
    models = trajectory.get("models") or []
    return models[0] if models else None


def _recorded_usage(run: list):
    used = [step["usage"] for step in run if isinstance(step.get("usage"), dict)]
    if not used:
        return None
    return {side: sum(usage.get(side) or 0 for usage in used) for side in ("input_tokens", "output_tokens")}


def _cases_at(trajectory: dict, step_indexes) -> list:
    """Cases at the given step indexes, built in one pass over the trajectory."""
    wanted = set(step_indexes)
    cases = []
    for step_index, run, seen_user, context in _actions(trajectory):
        if step_index not in wanted or _skip_reason(run, seen_user):
            continue
        cases.append({
            "case_id": _case_id(trajectory.get("trajectory_id"), step_index),
            "trajectory_id": trajectory.get("trajectory_id"),
            "step_index": step_index,
            "recorded_model": _recorded_model(trajectory, run),
            "recorded_usage": _recorded_usage(run),
            "messages": context.snapshot(),
            "expected": _expected(run),
        })
    return cases


def build_case(trajectory: dict, step_index: int) -> dict:
    """One case of the test file; the context length limit is not applied here."""
    cases = _cases_at(trajectory, [step_index])
    require(cases, f"step {step_index} of {trajectory.get('trajectory_id')!r} is not a decision point")
    return cases[0]


# ---------------------------------------------------------------------------
# Choosing cases and writing tests
# ---------------------------------------------------------------------------


def _check_row(row, where: str) -> None:
    require(isinstance(row, dict), f"{where}: a trajectory must be an object")
    require(isinstance(row.get("trajectory_id"), str) and row["trajectory_id"],
            f"{where}: trajectory without a trajectory_id")
    require(isinstance(row.get("steps"), list), f"{where}: trajectory {row['trajectory_id']!r} has no steps list")


def _category_of(row: dict, categories):
    if categories is not None and row["trajectory_id"] in categories:
        return categories[row["trajectory_id"]]
    return row.get("category")


def _shape(arguments: dict) -> tuple:
    """An argument dict reduced to its keys and JSON types, all a tool schema is inferred from."""
    def tag(value):
        if isinstance(value, bool):
            return "b"
        if isinstance(value, (int, float)):
            return "n"
        return {str: "s", list: "a", dict: "o"}.get(type(value), "u")
    return tuple(sorted((str(key), tag(value)) for key, value in arguments.items()))


def _survey(rows, max_context_chars: int, categories, only) -> dict:
    """Pass one: per category, each trajectory's decision points, the skips, and tool shapes."""
    surveys, seen, named = {}, set(), set()
    for number, row in enumerate(rows, 1):
        _check_row(row, f"trajectory {number}")
        trajectory_id = row["trajectory_id"]
        require(trajectory_id not in seen, f"holdout has trajectory {trajectory_id!r} twice")
        seen.add(trajectory_id)
        name = _category_of(row, categories)
        if not isinstance(name, str) or not name or name == UNCATEGORISED:
            continue
        named.add(name)
        if only is not None and name not in only:
            continue
        survey = surveys.setdefault(name, {"points": {}, "skipped": dict.fromkeys(SKIP_REASONS, 0), "tools": {}})
        found = decision_points(row, max_context_chars)
        survey["points"][trajectory_id] = [point["step_index"] for point in found["points"]]
        for reason, count in found["skipped"].items():
            survey["skipped"][reason] += count
        for step in row["steps"]:
            if isinstance(step, dict) and step.get("role") == "assistant":
                for raw in _calls(step):
                    shapes = survey["tools"].setdefault(str(raw.get("name") or ""), Counter())
                    shapes[_shape(_arguments(raw.get("arguments")))] += 1
    require(named, "holdout has no categories; build trajectories with job_types=True")
    missing = sorted(set(only or ()) - named)
    require(not missing, f"no holdout trajectories in categories: {', '.join(missing)}")
    return surveys


def _choose(points: dict, max_cases: int, seed: str) -> dict:
    """Round-robin over trajectories in seeded order; returns {trajectory_id: sorted step indexes}."""
    order = sorted(points, key=lambda tid: (fingerprint([seed, tid]), tid))
    queues = {tid: sorted(points[tid], key=lambda step: fingerprint([seed, tid, step])) for tid in order}
    chosen = {tid: [] for tid in order}
    taken, depth = 0, 0
    while taken < max_cases and any(len(queue) > depth for queue in queues.values()):
        for tid in order:
            if taken < max_cases and len(queues[tid]) > depth:
                chosen[tid].append(queues[tid][depth])
                taken += 1
        depth += 1
    return {tid: sorted(steps) for tid, steps in chosen.items() if steps}


def _tools(shapes_by_name: dict) -> list:
    tools = []
    for name in sorted(shapes_by_name):
        shapes = shapes_by_name[name]
        observations = [{key: copy.copy(_SHAPE_SAMPLES[tag]) for key, tag in shape}
                        for shape, count in sorted(shapes.items()) for _ in range(count)]
        parameters = infer_tool_schema(observations)
        parameters.pop("inferred_from", None)
        tools.append({"name": name, "description": "", "observed": sum(shapes.values()), "parameters": parameters})
    return tools


def _document(name: str, survey: dict, cases: list, seed: str) -> dict:
    tools = _tools(survey["tools"])
    cases = sorted(cases, key=lambda case: (case["trajectory_id"], case["step_index"]))
    return {
        "bench_version": BENCH_VERSION,
        "category": name,
        "slug": category_slug(name),
        "seed": seed,
        "source": {"trajectories": len(survey["points"]),
                   "decision_points": sum(len(steps) for steps in survey["points"].values()),
                   "skipped": dict(survey["skipped"])},
        "tools": tools,
        "cases": cases,
        "digest": fingerprint({"tools": tools, "cases": cases}),
    }


def _build(read_rows, max_cases: int, seed: str, max_context_chars: int, categories, only) -> dict:
    """Choose on a first read of the rows, then build only the chosen cases on a second read."""
    require(isinstance(max_cases, int) and not isinstance(max_cases, bool) and max_cases >= 0,
            "max_cases must be a whole number, 0 or more")
    only = set(only) if only is not None else None
    surveys = _survey(read_rows(), max_context_chars, categories, only)
    chosen = {}
    for survey in surveys.values():
        chosen.update(_choose(survey["points"], max_cases, seed))
    cases = {name: [] for name in surveys}
    for row in read_rows():
        steps = chosen.get(row.get("trajectory_id")) if isinstance(row, dict) else None
        if steps:
            cases[_category_of(row, categories)].extend(_cases_at(row, steps))
    return {name: _document(name, surveys[name], cases[name], seed) for name in sorted(surveys)}


def build_tests(trajectories: list, max_cases: int = DEFAULT_MAX_CASES, seed: str = "switchit",
                max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS, categories: dict = None,
                only=None) -> dict:
    """One test document per category, from trajectories held in memory."""
    return _build(lambda: iter(trajectories), max_cases, seed, max_context_chars, categories, only)


def _read_jsonl(path: Path):
    with open(path, encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except ValueError as error:
                raise ContractError(f"{path}:{number}: not JSON ({error})") from None


def _index_entry(document: dict) -> dict:
    kinds = Counter(case["expected"]["kind"] for case in document["cases"])
    return {"slug": document["slug"], "file": document["slug"] + ".json", "cases": len(document["cases"]),
            "tool_cases": kinds["tool"], "text_cases": kinds["text"], "digest": document["digest"]}


def _kept_entries(out_dir: Path, seed: str, max_cases: int, rebuilt) -> dict:
    """Index entries of categories not rebuilt now, kept when the old index used the same settings."""
    try:
        previous = load_index(out_dir)
    except ContractError:
        return {}
    if previous.get("seed") != seed or previous.get("max_cases") != max_cases:
        return {}
    return {name: entry for name, entry in (previous.get("categories") or {}).items()
            if name not in rebuilt and (out_dir / str(entry.get("file"))).is_file()}


def build_from_file(holdout_path, out_dir, max_cases: int = DEFAULT_MAX_CASES, seed: str = "switchit",
                    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS, categories: dict = None,
                    only=None) -> dict:
    """Build the tests from a holdout JSONL, write them and index.json, and return the index.

    The file is read twice (choose, then build) so only chosen cases are held.
    With `only`, other categories already in the index stay listed when it was
    built with the same seed and max_cases."""
    holdout_path, out_dir = Path(holdout_path), Path(out_dir)
    require(holdout_path.is_file(), f"holdout file not found: {holdout_path}")
    documents = _build(lambda: _read_jsonl(holdout_path), max_cases, seed, max_context_chars, categories, only)
    entries = _kept_entries(out_dir, seed, max_cases, documents) if only is not None else {}
    for name, document in documents.items():
        atomic_write_json(tests_path(out_dir, name), document)
        entries[name] = _index_entry(document)
    index = {"bench_version": BENCH_VERSION, "seed": seed, "max_cases": max_cases,
             "categories": {name: entries[name] for name in sorted(entries)}}
    atomic_write_json(out_dir / "index.json", index)
    return index


def tests_path(bench_dir, category: str) -> Path:
    return Path(bench_dir) / (category_slug(category) + ".json")


def _read_json(path: Path, missing: str):
    require(path.is_file(), missing)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise ContractError(f"{path}: not JSON ({error})") from None


def load_tests(path) -> dict:
    """A test file, refused when its version is unknown or it changed since it was built."""
    path = Path(path)
    document = _read_json(path, f"no shuriken drills at {path}. Make the tests first (api.make_tests)")
    version(document, "bench_version", BENCH_VERSION)
    require(isinstance(document.get("tools"), list) and isinstance(document.get("cases"), list),
            f"{path}: test file needs tools and cases lists")
    require(document.get("digest") == fingerprint({"tools": document["tools"], "cases": document["cases"]}),
            f"{path}: test file changed since it was built (digest does not match); make the tests again (api.make_tests)")
    return document


def load_index(bench_dir) -> dict:
    path = Path(bench_dir) / "index.json"
    document = _read_json(path, f"no shuriken drills in {Path(bench_dir)}. Make the tests first (api.make_tests)")
    version(document, "bench_version", BENCH_VERSION)
    require(isinstance(document.get("categories"), dict), f"{path}: index needs a categories object")
    return document


def request_of(tests: dict, case: dict) -> dict:
    """The canonical request an adapter replays for one case."""
    return {"messages": case["messages"], "tools": tests["tools"]}


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def _tokens(text) -> list:
    return _TOKEN.findall((text if isinstance(text, str) else "").lower())[:MAX_TOKENS]


def text_similarity(a: str, b: str) -> float:
    """Token F1 of two texts, 0 to 1; the same either way round."""
    left, right = _tokens(a), _tokens(b)
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    overlap = sum((Counter(left) & Counter(right)).values())
    if not overlap:
        return 0.0
    precision, recall = overlap / len(right), overlap / len(left)
    return 2 * precision * recall / (precision + recall)


def value_sim(x, y) -> float:
    """Similarity of one argument value: texts by tokens, structures by their JSON."""
    if isinstance(x, str) and isinstance(y, str):
        return text_similarity(x, y)
    left, right = json.dumps(x, sort_keys=True, default=str), json.dumps(y, sort_keys=True, default=str)
    if left == right:
        return 1.0
    if isinstance(x, (list, dict)) or isinstance(y, (list, dict)):
        return text_similarity(left, right)
    return 0.0


def args_sim(expected: dict, actual: dict) -> float:
    """Mean value similarity over the union of keys; a key on one side only counts 0."""
    keys = set(expected) | set(actual)
    if not keys:
        return 1.0
    return sum(value_sim(expected[k], actual[k]) if k in expected and k in actual else 0.0
               for k in keys) / len(keys)


def _tool_name(name) -> str:
    name = str(name or "").lower()
    return name[len("functions."):] if name.startswith("functions.") else name


def call_score(expected: dict, actual: dict) -> float:
    """One call against another: half for the same tool, half for how close its arguments are."""
    if _tool_name(expected.get("name")) != _tool_name(actual.get("name")):
        return 0.0
    return NAME_WEIGHT + (1 - NAME_WEIGHT) * args_sim(_arguments(expected.get("arguments")),
                                                     _arguments(actual.get("arguments")))


def _tool_score(expected_calls: list, actual_calls: list) -> float:
    """Greedy matching in expected order; extra or missing calls dilute the score."""
    unmatched = list(range(len(actual_calls)))
    total = 0.0
    for call in expected_calls:
        best, best_score = None, 0.0
        for position in unmatched:
            score = call_score(call, actual_calls[position])
            if score > best_score:
                best, best_score = position, score
        if best is not None:
            unmatched.remove(best)
            total += best_score
    return total / max(len(expected_calls), len(actual_calls))


def _result(score: float, outcome: str, kind: str) -> dict:
    return {"score": round(score, 4), "outcome": outcome, "kind": kind, "same_action": outcome in ("matched", "partial")}


def _scored(score: float, kind: str) -> dict:
    score = round(score, 4)
    return _result(score, "matched" if score == 1.0 else "partial", kind)


def score_action(expected: dict, actual: dict) -> dict:
    """Score an adapter result against the recorded action (spec table: error, kind, then content)."""
    kind = "tool" if expected.get("kind") == "tool" else "text"
    actual_calls = [call for call in actual.get("tool_calls") or [] if isinstance(call, dict)]
    if actual.get("error"):
        return _result(0.0, "error", kind)
    if kind == "tool":
        if not actual_calls:
            return _result(0.0, "no_tool_call", kind)
        score = _tool_score([c for c in expected.get("tool_calls") or [] if isinstance(c, dict)], actual_calls)
        return _scored(score, kind) if score > 0 else _result(0.0, "wrong_tool", kind)
    if actual_calls:
        return _result(0.0, "unexpected_tool_call", kind)
    text = actual.get("text") if isinstance(actual.get("text"), str) else ""
    if not text.strip():
        return _result(0.0, "empty", kind)
    return _scored(TEXT_BASE + (1 - TEXT_BASE) * text_similarity(expected.get("text") or "", text), kind)


def _mean(values: list):
    return round(sum(values) / len(values), 4) if values else None


def summarize(scored: list) -> dict:
    """A category's score from its scored cases: overall, per kind, and how often the action kind matched."""
    tool = [entry["score"] for entry in scored if entry["kind"] == "tool"]
    text = [entry["score"] for entry in scored if entry["kind"] != "tool"]
    return {
        "cases": len(scored),
        "errors": sum(entry["outcome"] == "error" for entry in scored),
        "score": _mean([entry["score"] for entry in scored]) or 0.0,
        "tool_cases": len(tool),
        "tool_score": _mean(tool),
        "text_cases": len(text),
        "text_score": _mean(text),
        "same_action_rate": _mean([1.0 if entry["same_action"] else 0.0 for entry in scored]),
    }
