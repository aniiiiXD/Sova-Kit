"""Kumite: a student runs a whole sealed kata, from the opening request to its final reply.

Shuriken grades one next step with the recorded conversation fed in (teacher-forced). Kumite asks
the harder question: left to drive, does the student finish the task? It gets the kata's opening
messages and the clan's tools, and then its own conversation:

- a tool call that matches a recorded call (same tool, similar arguments by `bench.call_score`) gets
  that call's recorded result; any other call gets NO_RESULT and counts as off-script. Nothing is
  ever executed.
- after a text reply, the next recorded user message is fed in; with none left, that reply is final.
- a run stops on its final reply, at the turn cap (2x the recorded steps by default) or on a provider
  error (which is run again on resume).

Each finished rollout is one line of `rollouts.jsonl` (steps, tool calls, matched and off-script,
tokens, turns, stop reason), so a run resumes where it stopped. Rollouts are graded by a Shinpan
judge (`shinpan.py`) into `verdicts.jsonl`, and a new judge grades the stored rollouts without
running them again (`--rejudge`). The sensei runs the same kata, as in a duel, for the gap.

`results.json` has one row per student: task success rate and the low end of its 95% range, the
gap to the sensei, off-script rate and dollars per kata. When the duel results for the same clan
exist, their rows carry these numbers (`attach`), so a belt with `min_success` or
`max_success_gap` is checked again by `katana promote`.
"""

from __future__ import annotations

from collections import Counter
import contextlib
import copy
import json
from pathlib import Path
import sys

from switchit import bar as bar_rules
from switchit import bench, redaction, shinpan, trial, verifier
from switchit._run_utils import utc_now_iso
from switchit.contracts import ContractError, fingerprint, require, version
from switchit.storage import atomic_write_json

KUMITE_VERSION = 1
ROLLOUTS_FILE = "rollouts.jsonl"
RESULTS_FILE = "results.json"
NO_RESULT = "[no recorded result for this call]"
EMPTY_RESULT = "[the recorded call returned nothing]"
MATCH_SCORE = 0.75  # the same tool and arguments at least half alike
TURN_FACTOR = 2
MIN_TURNS = 2
DEFAULT_MAX_KATA = 20
TEXT_LIMIT = 1500
ARGS_LIMIT = 4000
ERROR_LIMIT = 300
STOPS = ("final_reply", "turn_cap", "provider_error")
SKIPS = ("no_user_request", "no_action")
DUEL_FIELDS = ("success_rate", "success_low", "success_gap", "success_gap_high", "off_script_rate",
               "judge", "judge_calibrated", "verifier_calibrated", "decided_by")


def kumite_dir(state_dir, category: str) -> Path:
    return Path(state_dir) / "kumite" / bench.category_slug(category)


# ---------------------------------------------------------------------------
# Kata: the recorded script a student plays against
# ---------------------------------------------------------------------------


def _pair(raw: dict) -> dict:
    return {"id": str(raw.get("id") or ""), "name": str(raw.get("name") or ""),
            "arguments": bench._arguments(raw.get("arguments")), "result": None}


def script(kata: dict) -> dict:
    """What a kata recorded: the opening messages, later user messages, each recorded action, and
    every recorded tool call with its result. Synthetic and error steps are left out, as in Shuriken."""
    steps = [step for step in kata.get("steps") or []
             if isinstance(step, dict) and not step.get("synthetic") and not step.get("error")]
    opening, later, actions, pairs, open_calls, run = [], [], [], [], [], []
    for step in steps + [None]:
        if step is not None and step.get("role") == "assistant":
            run.append(step)
            continue
        if run:
            actions.append(bench._expected(run))
            for raw in (call for item in run for call in bench._calls(item)):
                open_calls.append(len(pairs))
                pairs.append(_pair(raw))
            run = []
        if step is None:
            break
        role, text = step.get("role"), bench._text(step)
        if role == "tool":
            if open_calls:
                wanted = str(step.get("tool_call_id") or "")
                position = next((i for i, index in enumerate(open_calls) if wanted and pairs[index]["id"] == wanted), 0)
                pairs[open_calls.pop(position)]["result"] = text
            elif not actions:
                opening.append({"role": "user", "content": "[tool result] " + text})
        elif role in ("user", "system") and text:
            if not actions:
                opening.append({"role": role, "content": text})
            elif role == "user":
                later.append(text)
    keys, key_of = [], {}
    for pair in pairs:
        identity = fingerprint([bench._tool_name(pair["name"]), pair["arguments"]])
        if identity not in key_of:
            key_of[identity] = len(keys)
            keys.append({"index": len(keys), "name": pair["name"], "arguments": _stored_args(pair["arguments"])})
        pair["key"] = key_of[identity]
    request = "\n\n".join(message["content"] for message in opening if message["role"] == "user")
    final = next((action["text"] for action in reversed(actions) if action["text"].strip()), "")
    return {"opening": opening, "later_users": later, "actions": actions, "pairs": pairs,
            "task": {"request": request[:TEXT_LIMIT], "recorded_final": final[:TEXT_LIMIT],
                     "key_actions": keys, "recorded_steps": len(actions)}}


def _skip_reason(found: dict):
    if not any(message["role"] == "user" for message in found["opening"]):
        return "no_user_request"
    if not found["actions"]:
        return "no_action"
    return None


def _stored_args(arguments: dict) -> dict:
    text = json.dumps(arguments, sort_keys=True, ensure_ascii=False, default=str)
    return arguments if len(text) <= ARGS_LIMIT else {"_raw": text[:ARGS_LIMIT]}


def max_turns_for(found: dict, factor: int = TURN_FACTOR) -> int:
    return max(MIN_TURNS, factor * len(found["actions"]))


def _entry(kata: dict, category: str, tools: list, factor: int):
    found = script(kata)
    reason = _skip_reason(found)
    if reason:
        return None, reason
    turns = max_turns_for(found, factor)
    return {"kata_id": kata["trajectory_id"], "category": category, "script": found, "max_turns": turns,
            "digest": fingerprint({"script": found, "tools": tools, "max_turns": turns}),
            "workspace": verifier.workspace_of(kata)}, None


def build_dojo(rows, categories: dict = None, only=None, max_kata: int = DEFAULT_MAX_KATA,
               seed: str = "switchit", turn_factor: int = TURN_FACTOR) -> dict:
    """Kata per clan from holdout rows (an iterable, or a callable giving a fresh iterable to read twice).

    Returns {category: {"category", "tools", "kata": [...], "skipped": {...}}}. Tools are inferred
    from every recorded call in the clan, as Shuriken does; up to `max_kata` usable kata are chosen
    per clan in a seeded order, so the same seed gives the same kata."""
    read = rows if callable(rows) else (lambda kept=list(rows): iter(kept))
    require(max_kata is None or (isinstance(max_kata, int) and max_kata >= 1), "max_kata must be 1 or more")
    only = set(only) if only else None
    shapes, order = {}, {}
    for number, row in enumerate(read(), 1):
        bench._check_row(row, f"kata {number}")
        name = bench._category_of(row, categories)
        if not isinstance(name, str) or not name or name == bench.UNCATEGORISED or (only and name not in only):
            continue
        order.setdefault(name, []).append(row["trajectory_id"])
        tools = shapes.setdefault(name, {})
        for step in row["steps"]:
            if isinstance(step, dict) and step.get("role") == "assistant":
                for raw in bench._calls(step):
                    found = tools.setdefault(str(raw.get("name") or ""), Counter())
                    found[bench._shape(bench._arguments(raw.get("arguments")))] += 1
    missing = sorted((only or set()) - set(order))
    require(not missing, f"no sealed kata in clans: {', '.join(missing)}")
    require(order, "no kata in any clan; run 'trajectories' (with clans) first")
    tools = {name: bench._tools(shapes[name]) for name in order}
    ranked = {name: sorted(ids, key=lambda tid: (fingerprint([seed, tid]), tid)) for name, ids in order.items()}
    entries = {name: {} for name in order}
    skipped = {name: dict.fromkeys(SKIPS, 0) for name in order}
    for row in read():
        name = bench._category_of(row, categories)
        if name not in entries:
            continue
        entry, reason = _entry(row, name, tools[name], turn_factor)
        if reason:
            skipped[name][reason] += 1
        else:
            entries[name][row["trajectory_id"]] = entry
    dojo = {}
    for name in sorted(order):
        chosen = [entries[name][tid] for tid in ranked[name] if tid in entries[name]]
        dojo[name] = {"category": name, "tools": tools[name], "skipped": skipped[name],
                      "kata": chosen[:max_kata] if max_kata else chosen}
    return dojo


def dojo_from_file(holdout_path, categories: dict = None, only=None, max_kata: int = DEFAULT_MAX_KATA,
                   seed: str = "switchit") -> dict:
    holdout_path = Path(holdout_path)
    require(holdout_path.is_file(), f"holdout file not found: {holdout_path}")
    return build_dojo(lambda: bench._read_jsonl(holdout_path), categories, only, max_kata, seed)


# ---------------------------------------------------------------------------
# One rollout
# ---------------------------------------------------------------------------


def _match(pairs: list, used: set, name: str, arguments: dict):
    """The recorded call this one matches: the closest unused one, else the closest used one (a repeat)."""
    actual = {"name": name, "arguments": arguments}
    best = {}
    for index, pair in enumerate(pairs):
        score = bench.call_score(pair, actual)
        if score >= MATCH_SCORE:
            slot = "used" if index in used else "fresh"
            if slot not in best or score > best[slot][0]:
                best[slot] = (score, index)
    chosen = best.get("fresh") or best.get("used")
    return chosen[1] if chosen else None


def _rollout_id(student: str, entry: dict, steps: list, stop: str, mode: str = "replay") -> str:
    parts = [student, entry["kata_id"], entry["digest"], steps, stop] + ([mode] if mode != "replay" else [])
    return "r" + fingerprint(parts)[:12]


def _kept(text: str) -> str:
    """A student's text as stored in a rollout: redacted as import redacts, then cut to TEXT_LIMIT."""
    return redaction.redact_literal(text, limit=None)[:TEXT_LIMIT]


def run_kata(candidate: dict, entry: dict, tools: list, executor=None, transcript=None) -> dict:
    """Play one kata through to its end on one candidate; an exception from the adapter is not caught.

    The adapter gets the conversation so far and, as an offline hint only mock adapters read, the
    recorded action at the same turn. With an `executor` (a Verifier sandbox: `executor(name,
    arguments) -> {content, ok, kind, blocked}`) each tool call gets what the executor returns instead
    of the recorded result (the sandbox redacts it first); `matched` is still worked out against the
    recording. A `transcript` list receives the whole conversation at the end, redacted. The stored
    step texts and final reply are redacted too; the rollout's tool-call arguments are kept exactly,
    since `verify rollout` runs them again."""
    found = entry["script"]
    pairs, actions = found["pairs"], found["actions"]
    messages, later = copy.deepcopy(found["opening"]), list(found["later_users"])
    used, reached, steps, bases = set(), set(), [], []
    tokens = {"input_tokens": 0, "output_tokens": 0}
    stop, error, final, made = "turn_cap", None, None, 0
    for turn in range(entry["max_turns"]):
        hint = actions[turn] if turn < len(actions) else {"kind": "text", "text": "", "tool_calls": []}
        request = {"messages": copy.deepcopy(messages), "tools": tools}
        result = candidate["adapter"].replay(request, {"case_id": f"{entry['kata_id']}:{turn}", "historical": hint})
        if not isinstance(result, dict):
            result = {"error": "adapter returned no result"}
        counted = trial._tokens(request, result)
        tokens["input_tokens"] += counted["input_tokens"]
        tokens["output_tokens"] += counted["output_tokens"]
        bases.append(counted["usage_basis"])
        if result.get("error"):
            stop, error = "provider_error", str(result["error"])[:ERROR_LIMIT]
            steps.append({"turn": turn, "error": error})
            break
        text = result.get("text") if isinstance(result.get("text"), str) else ""
        calls = [call for call in result.get("tool_calls") or [] if isinstance(call, dict)]
        step = {"turn": turn, "text": _kept(text), "tool_calls": []}
        steps.append(step)
        if calls:
            sent, answers = [], []
            for call in calls:
                name, arguments = str(call.get("name") or ""), bench._arguments(call.get("arguments"))
                call_id, made = f"kumite_{made}", made + 1
                index = _match(pairs, used, name, arguments)
                if index is None:
                    content = NO_RESULT
                else:
                    used.add(index)
                    reached.add(pairs[index]["key"])
                    content = pairs[index]["result"] if pairs[index]["result"] else EMPTY_RESULT
                record = {"name": name, "arguments": _stored_args(arguments), "matched": index}
                if executor is not None:
                    outcome = executor(name, arguments)
                    outcome = outcome if isinstance(outcome, dict) else {}
                    content = str(outcome.get("content") or EMPTY_RESULT)
                    record["executed"] = outcome.get("kind")
                    if outcome.get("blocked"):
                        record["blocked"] = True
                sent.append({"id": call_id, "name": name, "arguments": arguments})
                answers.append({"role": "tool", "tool_call_id": call_id, "name": name, "content": content})
                step["tool_calls"].append(record)
            messages.append({"role": "assistant", "content": text, "tool_calls": sent})
            messages.extend(answers)
            continue
        messages.append({"role": "assistant", "content": text})
        if later:
            step["user_fed"] = True
            messages.append({"role": "user", "content": later.pop(0)})
            continue
        stop, final = "final_reply", text
        break
    if transcript is not None:
        transcript.extend(redaction.redact_literal_value(messages, limit=None))
    calls = [call for step in steps for call in step.get("tool_calls") or []]
    mode = "replay" if executor is None else "sandbox"
    return {
        "kumite_version": KUMITE_VERSION,
        "rollout_id": _rollout_id(candidate["id"], entry, steps, stop, mode),
        "kata_id": entry["kata_id"], "kata_digest": entry["digest"], "category": entry["category"],
        "student": candidate["id"], "provider": candidate.get("provider"), "model": candidate.get("model"),
        "reference": bool(candidate.get("reference")),
        "task": found["task"], "max_turns": entry["max_turns"],
        "turns": len(steps), "stop": stop, "error": error, "final_reply": _kept(final) if final is not None else None,
        "tool_calls": len(calls), "matched": sum(call["matched"] is not None for call in calls),
        "off_script": sum(call["matched"] is None for call in calls), "reached": sorted(reached),
        **tokens, "usage_basis": "recorded" if bases and all(b == "recorded" for b in bases) else "estimated",
        "verifier": mode, "steps": steps,
    }


def _sandboxed(candidate: dict, entry: dict, tools: list, options: dict):
    """(rollout, verifier result) for one kata in a sandbox; a kata that cannot be rebuilt, or whose
    sandbox cannot be made (a failed clone or checkout), is played from the recording as before and its
    result says why, with no verdict."""

    def from_recording(error: str):
        rollout = run_kata(candidate, entry, tools)
        rollout["verifier"] = "sandbox"
        return rollout, verifier.not_verified(rollout, entry, error)

    status = verifier.rebuild_status(entry, check_local=True, infer=options.get("infer"))
    if not status["rebuildable"]:
        return from_recording(f"replay-only: {status['reason']}")
    with contextlib.ExitStack() as stack:
        try:
            box = stack.enter_context(verifier.open_sandbox(entry, options, status))
        except ContractError as error:
            return from_recording(str(error))
        rollout = run_kata(candidate, entry, tools, executor=box)
        return rollout, box.finish(rollout, entry)


# ---------------------------------------------------------------------------
# Resume
# ---------------------------------------------------------------------------


def _usable(line) -> bool:
    return (isinstance(line, dict) and line.get("kumite_version") == KUMITE_VERSION
            and isinstance(line.get("rollout_id"), str) and isinstance(line.get("student"), str)
            and isinstance(line.get("kata_id"), str) and line.get("stop") in STOPS)


def read_rollouts(path) -> list:
    """Every readable rollout line of a rollouts file, oldest first."""
    path = Path(path)
    if not path.is_file():
        return []
    found = []
    with path.open(encoding="utf-8") as stream:
        for raw in stream:
            try:
                line = json.loads(raw)
            except ValueError:
                continue
            if _usable(line):
                found.append(line)
    return found


def _latest(lines: list, digests: dict) -> dict:
    """The newest rollout per (student, kata) for kata whose digest is unchanged."""
    done = {}
    for line in lines:
        if digests.get(line["kata_id"]) == line.get("kata_digest"):
            done[(line["student"], line["kata_id"])] = line
    return done


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


def _mean(values: list, places: int):
    return round(sum(values) / len(values), places) if values else None


def _won(verdict) -> float:
    return 1.0 if verdict and verdict.get("success") is True and not verdict.get("error") else 0.0


def _row(candidate: dict, kata: list, done: dict, verdicts: dict, judge_id: str, calibrated: bool,
         prices, seed: str, reference=None, verifier_calibrated: bool = False) -> dict:
    rollouts = [done[(candidate["id"], entry["kata_id"])] for entry in kata if (candidate["id"], entry["kata_id"]) in done]
    finished = [rollout for rollout in rollouts if rollout["stop"] != "provider_error"]
    judged = {rollout["kata_id"]: verdicts.get(rollout["rollout_id"]) for rollout in finished}
    wins = {kata_id: _won(verdict) for kata_id, verdict in judged.items()}
    judge_errors = sum(1 for verdict in judged.values() if verdict is None or verdict.get("error"))
    verified = sum(1 for verdict in judged.values() if verdict and verdict.get("verified"))
    calls = sum(rollout["tool_calls"] for rollout in finished)
    price = bar_rules.price_for(candidate.get("model"), prices)
    costs = [cost for cost in (bar_rules.cost_usd(r["input_tokens"], r["output_tokens"], price) for r in finished)
             if cost is not None]
    row = {"candidate": candidate["id"], "provider": candidate.get("provider"), "model": candidate.get("model"),
           "reference": bool(candidate.get("reference")), "kata": len(kata), "finished": len(finished),
           "errors": len(rollouts) - len(finished) + (len(kata) - len(rollouts)), "judge_errors": judge_errors,
           "complete": len(finished) == len(kata) and not judge_errors,
           "success_rate": _mean(list(wins.values()), 4),
           "success_low": trial._low(trial._bootstrap(list(wins.values()), f"{seed}:{candidate['id']}")),
           "score": _mean([(verdict or {}).get("score") or 0.0 for verdict in judged.values()], 4),
           "success_gap": None, "success_gap_high": None,
           "off_script_rate": round(sum(r["off_script"] for r in finished) / calls, 4) if calls else None,
           "tool_calls": calls, "mean_turns": _mean([rollout["turns"] for rollout in finished], 2),
           "stops": {stop: sum(rollout["stop"] == stop for rollout in rollouts) for stop in STOPS},
           "input_tokens": sum(rollout["input_tokens"] for rollout in finished),
           "output_tokens": sum(rollout["output_tokens"] for rollout in finished),
           "usage_basis": trial._usage_basis(finished), "cost_usd": _mean(costs, 6),
           "judge": judge_id, "judge_calibrated": bool(calibrated),
           "verifier_calibrated": bool(verifier_calibrated),
           "decided_by": {"judge": len(judged) - verified, "verifier": verified},
           "passed": None, "reasons": []}
    if reference is not None:
        shared = sorted(set(wins) & set(reference))
        differences = [reference[kata_id] - wins[kata_id] for kata_id in shared]
        row["success_gap"] = _mean(differences, 4)
        row["success_gap_high"] = trial._high(trial._bootstrap(differences, f"{seed}:{candidate['id']}:gap"))
    row["_wins"] = wins
    return row


def _verdict_on(rule, row: dict) -> None:
    if rule is None or all(rule.get(name) is None for name in bar_rules.SUCCESS_FIELDS):
        return
    if row["reference"]:
        row.update({"passed": False, "reasons": ["reference"]})
        return
    reasons = bar_rules.success_reasons(rule, row) + ([] if row["complete"] else ["incomplete"])
    row.update({"passed": not reasons, "reasons": reasons})


def _results(dojo: dict, candidates: list, done: dict, verdicts: dict, judge_id: str, calibrated: bool,
             rule, prices, now, verifier_calibrated: bool = False) -> dict:
    kata = dojo["kata"]
    digest = fingerprint(sorted(entry["digest"] for entry in kata))
    sensei = next((candidate for candidate in candidates if candidate.get("reference")), None)
    sensei_wins = None
    if sensei is not None:
        sensei_row = _row(sensei, kata, done, verdicts, judge_id, calibrated, prices, digest,
                          verifier_calibrated=verifier_calibrated)
        sensei_wins = sensei_row["_wins"]
    rows = []
    for candidate in candidates:
        row = _row(candidate, kata, done, verdicts, judge_id, calibrated, prices, digest,
                   None if candidate.get("reference") else sensei_wins, verifier_calibrated)
        row.pop("_wins")
        _verdict_on(rule, row)
        rows.append(row)
    return {"kumite_version": KUMITE_VERSION, "category": dojo["category"],
            "slug": bench.category_slug(dojo["category"]), "kata": len(kata), "kata_digest": digest,
            "skipped": dojo.get("skipped") or {}, "judge": judge_id, "judge_calibrated": bool(calibrated),
            "verifier": verifier.CALIBRATION_ID, "verifier_calibrated": bool(verifier_calibrated),
            "bar": {name: rule.get(name) for name in bar_rules.SUCCESS_FIELDS} if rule else None,
            "prices_given": bool(prices), "reference": sensei["id"] if sensei else None,
            "students": rows, "finished_at": now or utc_now_iso()}


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------


def _check(dojo: dict, candidates: list) -> None:
    require(isinstance(dojo, dict) and isinstance(dojo.get("kata"), list) and isinstance(dojo.get("tools"), list),
            "a dojo needs kata and tools lists")
    ids = [candidate.get("id") for candidate in candidates]
    require(ids and all(isinstance(name, str) and name for name in ids), "every student needs an id")
    require(len(ids) == len(set(ids)), "each student may be given only once")
    require(sum(1 for candidate in candidates if candidate.get("reference")) <= 1, "only one sensei may be given")


def run_kumite(dojo: dict, candidates: list, out_dir, judge=None, rule: dict = None, prices: dict = None,
               resume: bool = True, calibrated: bool = False, rejudge: bool = False, progress=None,
               now: str = None, verifier_options: dict = None, verifier_calibrated: bool = False) -> dict:
    """Run every candidate through every kata of one clan, judge the rollouts, write results.json.

    With `resume`, finished rollouts in rollouts.jsonl for unchanged kata are kept and provider-error
    ones run again, as are ones played in another verifier mode; without it the rollouts file is
    removed first (verdicts stay, keyed by rollout). With `rejudge` no student is contacted: only
    stored rollouts are judged, and missing kata count as errors. With `verifier_options` each kata
    runs in a Verifier sandbox (`verifier.open_sandbox`) and its result is appended to verified.jsonl.
    A non-null verifier `passed` stands in for the judge's verdict (`shinpan.apply_verified`); each row
    counts the verdicts each source decided (`decided_by`) and carries `verifier_calibrated` beside
    `judge_calibrated`, so a belt checks whichever decided. An exception from an adapter stops the run
    with every finished rollout kept."""
    _check(dojo, candidates)
    judge = judge or shinpan.RuleJudge()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rollouts_path = out_dir / ROLLOUTS_FILE
    if not resume and not rejudge and rollouts_path.exists():
        rollouts_path.unlink()
    kata = dojo["kata"]
    mode = "sandbox" if verifier_options else "replay"
    done = _latest(read_rollouts(rollouts_path), {entry["kata_id"]: entry["digest"] for entry in kata})
    if not rejudge:
        with rollouts_path.open("a", encoding="utf-8") as stream:
            for candidate in candidates:
                for position, entry in enumerate(kata, 1):
                    key = (candidate["id"], entry["kata_id"])
                    if (key not in done or done[key]["stop"] == "provider_error"
                            or done[key].get("verifier", "replay") != mode):
                        result = None
                        if verifier_options:
                            done[key], result = _sandboxed(candidate, entry, dojo["tools"], verifier_options)
                        else:
                            done[key] = run_kata(candidate, entry, dojo["tools"])
                        stream.write(json.dumps(done[key], ensure_ascii=False) + "\n")
                        stream.flush()
                        if result is not None:
                            verifier.append_verified(out_dir / verifier.VERIFIED_FILE, result)
                    if progress is not None:
                        progress(candidate["id"], position, len(kata))
    names = {candidate["id"] for candidate in candidates}
    finished = [rollout for key, rollout in sorted(done.items())
                if key[0] in names and rollout["stop"] != "provider_error"]
    verdicts = shinpan.judge_rollouts(judge, finished, out_dir / shinpan.VERDICTS_FILE)
    verdicts = shinpan.apply_verified(verdicts, verifier.load_verified(out_dir / verifier.VERIFIED_FILE))
    results = _results(dojo, candidates, done, verdicts, judge.id, calibrated, rule, prices, now,
                       verifier_calibrated)
    atomic_write_json(out_dir / RESULTS_FILE, results)
    return results


def load_results(path) -> dict:
    path = Path(path)
    require(path.is_file(), f"no kumite results at {path}. Run 'kumite' first")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise ContractError(f"{path}: not JSON ({error})") from None
    version(document, "kumite_version", KUMITE_VERSION)
    require(isinstance(document.get("students"), list), f"{path}: kumite results need a students list")
    return document


# ---------------------------------------------------------------------------
# Duel rows carry the kumite numbers
# ---------------------------------------------------------------------------


def attach(duel: dict, kumite: dict, rule) -> dict:
    """Copy each student's kumite numbers onto its duel row and judge the row again under `rule`
    (the rule the duel used), then pick again. Rows with no kumite row are left as they were."""
    by_id = {row.get("candidate"): row for row in kumite.get("students") or [] if isinstance(row, dict)}
    wants = rule is not None and any(rule.get(name) is not None for name in bar_rules.SUCCESS_FIELDS)
    changed = False
    for row in duel.get("candidates") or []:
        found = by_id.get(row.get("candidate"))
        if found is None:
            continue
        changed = True
        row.update({name: found.get(name) for name in DUEL_FIELDS})
        row["kumite"] = {"kata": found.get("kata"), "complete": found.get("complete"),
                         "kata_digest": kumite.get("kata_digest"), "cost_usd": found.get("cost_usd"),
                         "finished_at": kumite.get("finished_at")}
        if rule is None or row.get("reference"):
            continue
        reasons = list(bar_rules.judge(rule, row)["reasons"]) + ([] if row.get("complete") else ["incomplete"])
        if wants and not found.get("complete"):
            reasons.append("kumite_incomplete")
        row.update({"passed": not reasons, "reasons": reasons})
    if changed and rule is not None:
        duel["pick"] = bar_rules.pick(rule, duel.get("candidates") or [])
    return duel


def attach_near(duel: dict, trial_out_dir, rule) -> dict:
    """`attach` the kumite results of the same clan to a duel being written in <state>/trials/<slug>."""
    trial_out_dir = Path(trial_out_dir)
    if trial_out_dir.parent.name != "trials":
        return duel
    path = trial_out_dir.parent.parent / "kumite" / trial_out_dir.name / RESULTS_FILE
    if not path.is_file():
        return duel
    try:
        found = load_results(path)
    except ContractError:
        return duel
    if found.get("category") != duel.get("category"):
        return duel
    return attach(duel, found, rule)


def push_to_duel(state_dir, category: str, kumite: dict):
    """`attach` new kumite results to the clan's duel results, if a duel was run; returns its path."""
    path = trial.trial_dir(state_dir, category) / trial.RESULTS_FILE
    if not path.is_file():
        return None
    duel = trial.load_results(path)
    if duel.get("category") != category:
        return None
    atomic_write_json(path, attach(duel, kumite, duel.get("bar")))
    return path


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


def format_table(results: dict) -> list:
    """Printable lines: a header, one line per student, and the judge used."""
    rows = results.get("students") or []
    width = max([len("student")] + [len(str(row.get("candidate"))) for row in rows])
    lines = [f"{'student':<{width}}  {'kata':>4}  {'success':>7}  {'low':>6}  {'gap':>6}  {'off-script':>10}"
             f"  {'turns':>5}  {'$/kata':>10}  belt"]
    for row in rows:
        lines.append(
            f"{str(row.get('candidate')):<{width}}  {row.get('finished', 0):>4}  "
            f"{_number(row.get('success_rate'), 4):>7}  {_number(row.get('success_low'), 4):>6}  "
            f"{_number(row.get('success_gap'), 4):>6}  {_number(row.get('off_script_rate'), 4):>10}  "
            f"{_number(row.get('mean_turns'), 1):>5}  {_number(row.get('cost_usd'), 6):>10}  {_verdict(row)}")
    state = "calibrated" if results.get("judge_calibrated") else "NOT calibrated: run 'shinpan calibrate'"
    lines.append(f"judge: {results.get('judge')} ({state})")
    verified = sum((row.get("decided_by") or {}).get("verifier") or 0 for row in rows)
    if verified:
        state = ("calibrated" if results.get("verifier_calibrated")
                 else "NOT calibrated: run 'shinpan calibrate --source verifier'")
        lines.append(f"verifier: decided {verified} verdict(s) ({state})")
    return lines


# ---------------------------------------------------------------------------
# Commands: sova kumite, sova shinpan calibrate, and belt --min-success
# ---------------------------------------------------------------------------


def _state(args) -> Path:
    from switchit.data_paths import workspace_dir
    return workspace_dir() if getattr(args, "state_dir", None) is None else Path(args.state_dir)


def _progress(candidate_id, done, total) -> None:
    if sys.stderr.isatty():
        sys.stderr.write(f"\r  {candidate_id}: {done}/{total}" + ("\n" if done == total else ""))
        sys.stderr.flush()


def _stored_candidate(spec: str, reference: bool = False) -> dict:
    """A student known only by its spec, to judge stored rollouts without building an adapter."""
    parsed = trial.parse_candidate(spec)
    name = f"{parsed['id']} (reference)" if reference else parsed["id"]
    return {"id": name, "provider": parsed["provider"], "model": parsed["model"], "reference": reference}


def _candidates(args) -> list:
    if args.rejudge:
        made = [_stored_candidate(spec) for spec in args.student]
        sensei = _stored_candidate(args.sensei, reference=True) if args.sensei else None
    else:
        made = [trial.build_candidate(spec, remote=args.remote, timeout=args.timeout, base_url=args.base_url)
                for spec in args.student]
        sensei = (trial.build_candidate(args.sensei, remote=args.remote, timeout=args.timeout,
                                        base_url=args.base_url, reference=True) if args.sensei else None)
    return ([sensei] if sensei else []) + made


def cmd_kumite(args) -> int:
    """Kumite: students (and the sensei) run whole sealed kata; Shinpan judges whether each finished."""
    from switchit import roost
    state = _state(args)
    holdout = Path(args.holdout) if args.holdout else state / "trajectories" / "holdout.jsonl"
    if not holdout.is_file():
        sys.exit(f"No holdout at {holdout}. Run 'trajectories' first.")
    taxonomy = roost.load(state / "taxonomy.json")
    names = roost.categories(taxonomy) if taxonomy and taxonomy.get("groups") else None
    dojo = dojo_from_file(holdout, names, args.clan, args.max_kata, args.seed)
    judge = shinpan.build_judge(args.judge, remote=args.remote, timeout=args.timeout)
    calibrated = shinpan.is_calibrated(state, judge.id)
    verifier_calibrated = shinpan.is_calibrated(state, verifier.CALIBRATION_ID)
    belt = bar_rules.load(state / "bar.json")
    prices = bar_rules.load_prices(args.prices) if args.prices else None
    candidates = _candidates(args)
    options = verifier.options_from(args) if getattr(args, "verifier", "replay") == "sandbox" else None
    if options and verifier.runner_for(options) is None:
        print("No docker image (--image) and no --allow-host: shell commands are refused in the sandbox.")
    for name, clan in dojo.items():
        rule = bar_rules.resolve(belt, name) if belt is not None else None
        out_dir = kumite_dir(state, name)
        results = run_kumite(clan, candidates, out_dir, judge, rule=rule, prices=prices, resume=not args.fresh,
                             calibrated=calibrated, rejudge=args.rejudge, progress=_progress,
                             verifier_options=options, verifier_calibrated=verifier_calibrated)
        print(f"\nKumite: {name}  ({results['kata']} kata, results in {out_dir / RESULTS_FILE})")
        for line in format_table(results):
            print("  " + line)
        if options:
            found = verifier.load_verified(out_dir / verifier.VERIFIED_FILE)
            ids = {line["rollout_id"] for line in read_rollouts(out_dir / ROLLOUTS_FILE)
                   if line.get("verifier") == "sandbox"}
            print("  verifier: " + verifier.format_tally(verifier.tally(r for i, r in found.items() if i in ids)))
        pushed = push_to_duel(state, name, results)
        if pushed:
            print(f"  The duel rows in {pushed} now carry these numbers for 'katana promote'.")
    if not args.sensei:
        print("\nNo --sensei given: a belt with max_success_gap fails every student until the sensei runs the same kata.")
    return 0


def cmd_shinpan_calibrate(args) -> int:
    """Compare a judge's verdicts (or, with --source verifier, the Verifier's) on stored rollouts with your
    yes/no labels, and record whether it is calibrated. Same rule for both: MIN_LABELS labels, false-pass
    at most MAX_FALSE_PASS. The Verifier is measured on the labelled rollouts it decided; the rest were
    left to the judge and are reported as not found."""
    state = _state(args)
    labels = shinpan.read_labels(args.labels)
    source = getattr(args, "source", "judge")
    if source == "verifier" and args.judge != shinpan.RULES_JUDGE:
        sys.exit("--judge is for --source judge; the Verifier is calibrated on its own verified.jsonl.")
    folders = ([kumite_dir(state, name) for name in args.clan] if args.clan
               else sorted(path for path in (state / "kumite").glob("*") if path.is_dir()))
    verdicts = {}
    if source == "verifier":
        judge_id = verifier.CALIBRATION_ID
        for folder in folders:
            found = verifier.load_verified(folder / verifier.VERIFIED_FILE)
            verdicts.update(shinpan.verifier_verdicts({k: v for k, v in found.items() if k in labels}, judge_id))
    else:
        judge = shinpan.build_judge(args.judge, remote=args.remote, timeout=args.timeout)
        judge_id = judge.id
        for folder in folders:
            rollouts = {line["rollout_id"]: line for line in read_rollouts(folder / ROLLOUTS_FILE)
                        if line["rollout_id"] in labels}
            verdicts.update(shinpan.judge_rollouts(judge, list(rollouts.values()), folder / shinpan.VERDICTS_FILE))
    report = shinpan.calibrate(judge_id, verdicts, labels)
    shinpan.save_calibration(state, report)
    for line in shinpan.format_calibration(report):
        print(line)
    if source == "verifier" and report["unmatched"]:
        print(f"  {report['unmatched']} labelled rollout(s) were not decided by the Verifier (left to the judge).")
    print(f"  Recorded in {shinpan.calibration_path(state)}. Run 'kumite' again (stored rollouts are reused) "
          "to carry it into the results.")
    return 0


def _extend_belt(subparsers) -> None:
    """Add --min-success and --max-success-gap to `belt --approve` without touching its own code."""
    belt = subparsers.choices.get("belt")
    if belt is None:
        return
    belt.add_argument("--min-success", type=float, default=None,
                      help="With --approve: lowest kumite task success rate (its 95%% low end), 0 to 1")
    belt.add_argument("--max-success-gap", type=float, default=None,
                      help="With --approve: how far below the sensei's kumite success rate a student may be, 0 to 1")
    original = belt.get_default("func")

    def run(args) -> int:
        fields = {name: getattr(args, name, None) for name in bar_rules.SUCCESS_FIELDS}
        fields = {name: value for name, value in fields.items() if value is not None}
        if fields and not args.approve:
            sys.exit("--min-success and --max-success-gap are set with --approve CLAN.")
        for name, value in fields.items():
            require(0 <= value <= 1, f"--{name.replace('_', '-')} must be from 0 to 1")
        code = original(args)
        if fields:
            path = _state(args) / "bar.json"
            belt_doc = bar_rules.load(path)
            bar_rules.set_rule(belt_doc, args.approve, reviewed=True, **fields)
            bar_rules.save(belt_doc, path)
            print("  kumite: " + "  ".join(f"{name} {value}" for name, value in fields.items())
                  + " (needs a calibrated Shinpan judge, and a calibrated Verifier where it decides)")
        return code

    belt.set_defaults(func=run)


def register(subparsers, add_state_args) -> None:
    """Add `kumite` and `shinpan calibrate` to the CLI, and the kumite fields to `belt --approve`."""
    sub = subparsers.add_parser("kumite", help="Kumite: students run whole sealed kata; Shinpan judges if they finished")
    add_state_args(sub)
    sub.add_argument("--student", "--candidate", dest="student", action="append", required=True, metavar="SPEC",
                     help="A cheaper model: KIND or KIND:MODEL, e.g. mock:mirror, fireworks:MODEL; repeatable")
    sub.add_argument("--sensei", "--reference", dest="sensei", metavar="SPEC", default=None,
                     help="The model you use now, run on the same kata for the success gap")
    sub.add_argument("--clan", "--category", dest="clan", action="append", metavar="NAME",
                     help="Only this clan; repeatable (default: every clan with sealed kata)")
    sub.add_argument("--judge", default=shinpan.RULES_JUDGE, metavar="rules|SPEC",
                     help="Shinpan judge: rules (offline, default) or a model, e.g. fireworks:MODEL (needs --remote)")
    sub.add_argument("--prices", metavar="FILE",
                     help='JSON prices, {"model": {"input": 3.0, "output": 15.0}} in dollars per million tokens')
    sub.add_argument("--remote", action="store_true",
                     help="EXPLICIT opt-in to send kata conversations to live models; keys come from the environment")
    sub.add_argument("--max-kata", type=int, default=DEFAULT_MAX_KATA,
                     help="Most kata per clan (default: %(default)s)")
    sub.add_argument("--rejudge", action="store_true",
                     help="Judge the stored rollouts again (e.g. with a new --judge); no student is contacted")
    sub.add_argument("--fresh", action="store_true", help="Start over instead of resuming earlier rollouts")
    sub.add_argument("--holdout", default=None, help="Holdout JSONL (default: <state-dir>/trajectories/holdout.jsonl)")
    sub.add_argument("--seed", default="switchit", help="Changes which kata are chosen (default: %(default)s)")
    sub.add_argument("--timeout", type=int, default=None, help="HTTP timeout seconds for live models")
    sub.add_argument("--base-url", default=None, help="Override the live students' endpoint")
    sub.add_argument("--verifier", choices=verifier.MODES, default="replay",
                     help="replay: answer tool calls from the recording (default); sandbox: run them for real in "
                          "a temp copy of the kata's repo and check the recorded tests (see 'verify')")
    verifier.add_sandbox_args(sub)
    sub.set_defaults(func=cmd_kumite)

    shinpan_parser = subparsers.add_parser("shinpan", help="Shinpan: the kumite judge; calibrate it against your labels")
    actions = shinpan_parser.add_subparsers(dest="shinpan_command", required=True)
    sub = actions.add_parser("calibrate", help="Agreement, false-pass and false-fail of a judge (or the Verifier) "
                                               "against your yes/no labels")
    add_state_args(sub)
    sub.add_argument("--labels", required=True, metavar="FILE",
                     help='JSONL, one {"rollout_id": "r...", "label": "yes"|"no"} per line')
    sub.add_argument("--source", choices=("judge", "verifier"), default="judge",
                     help="What to calibrate: the judge given by --judge (default), or the Verifier's verdicts in "
                          "verified.jsonl, measured on the labelled rollouts it decided")
    sub.add_argument("--judge", default=shinpan.RULES_JUDGE, metavar="rules|SPEC",
                     help="The judge to calibrate (default: %(default)s)")
    sub.add_argument("--clan", "--category", dest="clan", action="append", metavar="NAME",
                     help="Only rollouts of this clan; repeatable")
    sub.add_argument("--remote", action="store_true", help="EXPLICIT opt-in for a live judge model")
    sub.add_argument("--timeout", type=int, default=None, help="HTTP timeout seconds for a live judge")
    sub.set_defaults(func=cmd_shinpan_calibrate)
    _extend_belt(subparsers)
