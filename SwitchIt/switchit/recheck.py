"""Live re-check: is a promoted student still good enough on the calls it answers for real?

A route earns its place on drills from your sealed kata. Once Perch `--strike` sends a clan's calls to
the student, its real answers are in Perch's trace files and each routing choice is in the route log.
This module samples those routed calls and asks the sensei each request twice (no hint from the
recording). The student's stored answer is scored against the first sensei answer with the drills'
scoring (`bench.score_action`), and so is the second sensei answer: that is the baseline, how well the
sensei agrees with itself on the same request. A fresh answer is never a recorded action, so the
belt's `min_score` (set for drill scores against recorded actions) is not the yardstick here. The
verdict is relative, as a duel's gap is: per call, the gap is the sensei's self-agreement minus the
student's agreement, and the high end of the mean gap's 95% range must not pass the belt's `max_gap`
(the belt default when the belt sets none). A student that agrees with the sensei as well as the
sensei agrees with itself has a gap of about zero and is kept, whatever the absolute scores are.

With a model judge (`--judge`), whole tasks the student answered from start to text reply are also
judged by Shinpan. Those tasks have no recorded run to compare with, and `shinpan calibrate` measured
the judge on prompts that had one, so the verdicts are kept under a separate judge id
(`.../no-reference`) and count toward the verdict only once that id has its own calibration entry
(and the belt sets `min_success`, at least MIN_TASKS tasks got a verdict and the judge's own errors
stayed rare). Until then they are advisory. A judge error is never a failed task.

Nothing changes unless asked: `--apply` demotes the route only on `below_belt`, never on too few
calls, and the history line keeps the evidence. The report holds counts, scores and ids, never
message text.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from switchit import bar as bar_rules
from switchit import bench, routelog, router, shinpan, trial
from switchit._run_utils import utc_now_iso
from switchit.contracts import ContractError, fingerprint, require
from switchit.storage import atomic_write_json

RECHECK_VERSION = 1
DEFAULT_SAMPLE = 30
DEFAULT_DAYS = 7
MIN_CALLS = 20
MIN_TASKS = 20  # whole tasks with a verdict (judge errors not included) before the success rate can count
MAX_JUDGE_ERROR_RATE = 0.2  # above this share of judge errors the whole-task part is not counted
WORST_OUTPUT_TOKENS = 4096  # the most a single answer is assumed to cost, for the spend cap
VERDICTS = ("too_few_calls", "below_belt", "ok")
NO_REFERENCE = "/no-reference"  # suffix of the judge id for tasks with no recorded run
FALLBACK_PREFIX = "hosted endpoint failed"
LIVE_MATCH = "live"  # a live tool call really ran and got its real result; Shinpan reads this as on-script


def recheck_dir(state_dir, clan: str) -> Path:
    return Path(state_dir) / "recheck" / bench.category_slug(clan)


def _time(value):
    if not isinstance(value, str) or not value:
        return None
    try:
        return routelog._parse_time(value)
    except ContractError:
        return None


def _after(value, since) -> bool:
    moment = _time(value)
    return moment is not None and (since is None or moment >= since)


# ---------------------------------------------------------------------------
# What Perch kept: route log lines joined to trace records
# ---------------------------------------------------------------------------


def read_records(trace_dir, days: int = DEFAULT_DAYS):
    """Perch's trace records for the last `days` UTC days, oldest file first; unreadable lines skipped."""
    for name in routelog._days(None, days):
        path = Path(trace_dir) / f"{name}.jsonl"
        if not path.is_file():
            continue
        with open(path, encoding="utf-8", errors="replace") as stream:
            for raw in stream:
                try:
                    record = json.loads(raw)
                except ValueError:
                    continue
                if isinstance(record, dict):
                    yield record


def _glide(record: dict) -> dict:
    glide = ((record.get("context") or {}).get("proxy") or {}).get("glide")
    return glide if isinstance(glide, dict) else {}


def is_student_call(record: dict, clan: str, model: str) -> bool:
    """A call Perch sent to the route's student: live, routed, this clan, this model."""
    glide = _glide(record)
    return (glide.get("mode") == "live" and glide.get("reason") == "route" and glide.get("category") == clan
            and glide.get("chosen_model") == model)


def _trace_key(value) -> str | None:
    return value[:routelog.MAX_TEXT] if isinstance(value, str) and value else None


def _order(record: dict):
    index = record.get("call_index")
    return (str(record.get("timestamp") or ""), index if isinstance(index, int) else 0)


def join(lines, records, clan: str, model: str, since=None) -> dict:
    """Pair each routed route-log line with the trace record of the same call.

    Lines and records are matched per trace in time order. A line with no record is `uncaptured`; a
    hosted route that fell back (its error line) and a record that holds an error are `errors` and are
    not scored. Returns the scorable student calls and the counts."""
    routed, fallbacks = {}, {}
    for line in lines:
        if line.get("mode") != "live" or line.get("category") != clan or not _after(line.get("time"), since):
            continue
        key = _trace_key(line.get("trace_id"))
        if line.get("reason") == "route" and line.get("chosen_model") == model:
            routed.setdefault(key, []).append(line)
        elif line.get("reason") == "error" and str(line.get("detail") or "").startswith(FALLBACK_PREFIX):
            fallbacks[key] = fallbacks.get(key, 0) + 1
    by_trace = {}
    for record in records:
        if is_student_call(record, clan, model) and _after(record.get("timestamp"), since):
            by_trace.setdefault(_trace_key(record.get("trace_id")), []).append(record)
    counts = {"routed_lines": sum(len(found) for found in routed.values()), "fallbacks": 0, "captured": 0,
              "uncaptured": 0, "errors": 0, "unlogged": 0}
    calls = []
    for key, found in routed.items():
        fell_back = min(fallbacks.get(key, 0), len(found))
        counts["fallbacks"] += fell_back
        counts["errors"] += fell_back
        expected = len(found) - fell_back
        kept = sorted(by_trace.get(key, []), key=_order) if key is not None else []
        matched = kept[:expected]
        counts["captured"] += len(matched)
        counts["uncaptured"] += expected - len(matched)
        for record in matched:
            if record.get("error") or (record.get("response") or {}).get("error"):
                counts["errors"] += 1
            else:
                calls.append(record)
    counts["unlogged"] = sum(len(kept) for kept in by_trace.values()) - counts["captured"]
    counts["eligible"] = len(calls)
    return {"calls": calls, "counts": counts}


def _call_id(record: dict) -> str:
    return str(record.get("call_id") or "")


def sample(calls: list, size: int, seed: str) -> list:
    """The same `size` calls for the same seed: ordered by fingerprint([seed, call_id])."""
    require(isinstance(size, int) and not isinstance(size, bool) and size >= 1, "--sample must be 1 or more")
    ranked = sorted(calls, key=lambda record: (fingerprint([seed, _call_id(record)]), _order(record)))
    return ranked[:size]


# ---------------------------------------------------------------------------
# Spend
# ---------------------------------------------------------------------------


class Spend:
    """Dollars spent on live calls against a cap; a mock costs nothing."""

    def __init__(self, cap_usd=None, prices=None):
        self.cap, self.prices = cap_usd, prices or {}
        self.usd, self.calls, self.bases, self.stopped = 0.0, 0, [], False

    @staticmethod
    def live(candidate: dict) -> bool:
        return candidate.get("provider") != "mock"

    def price(self, candidate: dict):
        return bar_rules.price_for(candidate.get("model"), self.prices)

    def refuse_unpriced(self, candidate: dict, role: str) -> None:
        """A live model is refused before the first call without a price or a cap."""
        if not self.live(candidate):
            return
        require(self.cap is not None, f"the {role} {candidate.get('id')!r} is a live model: set --max-usd "
                                      "so its calls stop at a cap")
        require(self.price(candidate) is not None, f"no price for the {role} model {candidate.get('model')!r}: "
                                                   "add it to --prices so its spend can be capped")

    def room(self, candidate: dict, request: dict) -> bool:
        """False, and stopped, when this call's worst case would take the spend over the cap."""
        if not self.live(candidate):
            return True
        tokens_in = trial._estimate(trial._request_chars(request))
        worst = bar_rules.cost_usd(tokens_in, WORST_OUTPUT_TOKENS, self.price(candidate)) or 0.0
        if self.usd + worst > self.cap:
            self.stopped = True
            return False
        return True

    def add(self, candidate: dict, request: dict, result: dict) -> None:
        self.calls += 1
        tokens = trial._tokens(request, result if isinstance(result, dict) else {})
        self.bases.append(tokens["usage_basis"])
        if self.live(candidate):
            self.usd += bar_rules.cost_usd(tokens["input_tokens"], tokens["output_tokens"], self.price(candidate)) or 0.0

    def summary(self) -> dict:
        basis = None
        if self.bases:
            basis = "recorded" if all(name == "recorded" for name in self.bases) else "estimated"
        return {"usd": round(self.usd, 6), "cap_usd": self.cap, "calls": self.calls, "basis": basis,
                "stopped_at_cap": self.stopped}


# ---------------------------------------------------------------------------
# Scoring one call
# ---------------------------------------------------------------------------


def _expected(result: dict) -> dict:
    calls = [{"name": call.get("name"), "arguments": call.get("arguments")}
             for call in result.get("tool_calls") or [] if isinstance(call, dict)]
    text = result.get("text") if isinstance(result.get("text"), str) else ""
    return {"kind": "tool" if calls else "text", "text": text, "tool_calls": calls}


def _request(record: dict) -> dict:
    request = record.get("request") or {}
    return {"messages": list(request.get("messages") or []), "tools": list(request.get("tools") or [])}


def _ask(sensei: dict, request: dict, case_id: str, spend: Spend):
    """One sensei answer, or None when the spend cap leaves no room for it."""
    if not spend.room(sensei, request):
        return None
    result = sensei["adapter"].replay(request, {"case_id": case_id})
    if not isinstance(result, dict):
        result = {"error": "adapter returned no result"}
    spend.add(sensei, request, result)
    return result


def score_call(sensei: dict, record: dict, spend: Spend) -> dict | None:
    """Ask the sensei the stored request twice; score the student's stored answer against the first
    answer (`score`), and the second answer against the first (`sensei_score`, the baseline).

    Returns None when the spend cap leaves no room for the first call; a second call the cap stops is
    `not_run` and is not scored."""
    request = _request(record)
    entry = {"call_id": _call_id(record), "trace_id": record.get("trace_id")}
    first = _ask(sensei, request, f"recheck:{_call_id(record)}", spend)
    if first is None:
        return None
    second = None if first.get("error") else _ask(sensei, request, f"recheck:{_call_id(record)}:again", spend)
    if first.get("error") or (second is not None and second.get("error")):
        return {**entry, "score": None, "sensei_score": None, "outcome": "sensei_error"}
    if second is None:
        return {**entry, "score": None, "sensei_score": None, "outcome": "not_run"}
    student = record.get("response") or {}
    scored = bench.score_action(_expected(first), {"text": student.get("text"),
                                                  "tool_calls": student.get("tool_calls") or []})
    baseline = bench.score_action(_expected(first), {"text": second.get("text"),
                                                    "tool_calls": second.get("tool_calls") or []})
    return {**entry, "score": scored["score"], "sensei_score": baseline["score"], "outcome": scored["outcome"]}


def _range(values: list, seed: str) -> dict:
    means = trial._bootstrap(values, seed)
    mean = round(sum(values) / len(values), 4) if values else None
    return {"mean": mean, "low": trial._low(means), "high": trial._high(means)}


def max_gap_of(rule: dict) -> tuple:
    """(max_gap, where it came from): the belt's own, else the belt default."""
    if rule.get("max_gap") is not None:
        return rule["max_gap"], "belt"
    return bar_rules.DEFAULTS["max_gap"], "default"


# ---------------------------------------------------------------------------
# Whole tasks, with a model judge
# ---------------------------------------------------------------------------


def _first_user(record: dict) -> str:
    for message in (record.get("request") or {}).get("messages") or []:
        if isinstance(message, dict) and message.get("role") == "user":
            content = message.get("content")
            return content if isinstance(content, str) else ""
    return ""


def whole_tasks(picked: list, records: list, clan: str, model: str) -> list:
    """Rollout-shaped tasks for the sampled traces the student answered entirely, ending in a text reply."""
    by_trace = {}
    for record in records:
        key = _trace_key(record.get("trace_id"))
        if key is not None:
            by_trace.setdefault(key, []).append(record)
    tasks, seen = [], set()
    for chosen in picked:
        key = _trace_key(chosen.get("trace_id"))
        if key is None or key in seen:
            continue
        seen.add(key)
        calls = sorted(by_trace.get(key, []), key=_order)
        if not calls or not all(is_student_call(call, clan, model) and not call.get("error") for call in calls):
            continue
        last = calls[-1].get("response") or {}
        if last.get("tool_calls") or not str(last.get("text") or "").strip():
            continue
        steps = []
        for turn, call in enumerate(calls):
            answer = call.get("response") or {}
            steps.append({"turn": turn, "text": answer.get("text") or "",
                          "tool_calls": [{"name": item.get("name"), "arguments": item.get("arguments"),
                                          "matched": LIVE_MATCH}
                                         for item in answer.get("tool_calls") or [] if isinstance(item, dict)]})
        tasks.append({"rollout_id": "r" + fingerprint(["recheck", key, [_call_id(c) for c in calls]])[:12],
                      "trace_id": key,
                      "task": {"request": _first_user(calls[0]), "key_actions": [], "recorded_final": None},
                      "steps": steps, "stop": "final_reply", "turns": len(steps), "final_reply": last.get("text")})
    return tasks


class _Metered:
    """An adapter wrapper that keeps the last request and result, so a judge's calls can be costed."""

    def __init__(self, adapter):
        self.adapter, self.request, self.result = adapter, None, None

    def replay(self, request, case=None):
        self.request = request
        self.result = self.adapter.replay(request, case)
        return self.result


def judge_id_of(candidate: dict) -> str:
    """The id whole-task verdicts are kept under: the model judge's id plus NO_REFERENCE, so a calibration
    measured on Kumite prompts (which had a recorded run) does not count for these."""
    return f"llm:{candidate['provider']}:{candidate['model']}/r{shinpan.RUBRIC_VERSION}{NO_REFERENCE}"


def _judge_of(candidate: dict) -> shinpan.LLMJudge:
    return shinpan.LLMJudge(_Metered(candidate["adapter"]), judge_id_of(candidate),
                            remote=candidate["provider"] != "mock")


def judge_tasks(judge: shinpan.LLMJudge, candidate: dict, tasks: list, spend: Spend, seed: str) -> dict:
    verdicts = []
    for task in tasks:
        request = {"messages": [{"role": "system", "content": shinpan.RUBRIC},
                                {"role": "user", "content": shinpan.judge_prompt(task)}], "tools": []}
        if not spend.room(candidate, request):
            break
        verdict = judge.judge(task)
        spend.add(candidate, request, judge.adapter.result or {})
        verdicts.append({"trace_id": task["trace_id"], "success": verdict["success"], "score": verdict["score"],
                         "error": bool(verdict.get("error"))})
    # A judge error (provider error, malformed verdict, tool call) says nothing about the student: left out.
    won = [1.0 if verdict["success"] else 0.0 for verdict in verdicts if not verdict["error"]]
    spread = _range(won, f"{seed}:success")
    return {"judge": judge.id, "tasks": len(tasks), "judged": len(verdicts),
            "errors": sum(verdict["error"] for verdict in verdicts), "scored": len(won),
            "success_rate": spread["mean"], "success_low": spread["low"], "verdicts": verdicts}


def not_counted(whole: dict):
    """Why the whole-task part does not count toward the verdict, or None when it counts."""
    if not whole.get("calibrated"):
        return "not_calibrated"
    if whole.get("min_success") is None:
        return "no_min_success"
    judged, errors = whole.get("judged") or 0, whole.get("errors") or 0
    if judged and errors / judged > MAX_JUDGE_ERROR_RATE:
        return "too_many_judge_errors"
    if (whole.get("scored") or 0) < MIN_TASKS or whole.get("success_low") is None:
        return "too_few_tasks"
    return None


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


def _candidate(spec_or_candidate, remote: bool, timeout, role: str) -> dict:
    if isinstance(spec_or_candidate, dict):
        require(spec_or_candidate.get("adapter") is not None, f"the {role} has no adapter")
        return spec_or_candidate
    return trial.build_candidate(spec_or_candidate, remote=remote, timeout=timeout)


def _judge_candidate(judge, remote: bool, timeout):
    if judge is None:
        return None
    if isinstance(judge, str):
        require(judge.strip() != shinpan.RULES_JUDGE,
                "the rules judge needs a recorded script, which live calls do not have; "
                "give a model judge, e.g. --judge fireworks:MODEL")
    return _candidate(judge, remote, timeout, "judge")


def _stamp(now: str) -> str:
    moment = _time(now) or datetime.now(timezone.utc)
    return moment.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def _verdict(scored: int, gap_high, max_gap, whole: dict | None) -> tuple:
    if scored < MIN_CALLS:
        return "too_few_calls", []
    reasons = []
    if gap_high is None or round(gap_high, 4) > max_gap:
        reasons.append("gap_above_belt")
    if whole and whole.get("counted") and not_counted(whole) is None \
            and whole["success_low"] < whole["min_success"]:
        reasons.append("success_below_belt")
    return ("below_belt" if reasons else "ok"), reasons


def run(state_dir, clan: str, sensei, sample_size: int = DEFAULT_SAMPLE, days: int = DEFAULT_DAYS,
        traces=None, judge=None, remote: bool = False, max_usd=None, prices: dict = None,
        seed: str = "switchit", apply: bool = False, timeout: int = None, now: str = None) -> dict:
    """Re-check a clan's live route; write and return the report. See the module docstring.

    `sensei` and `judge` are specs (`KIND:MODEL`) or ready candidates with an adapter. Every refusal
    comes before the first model call."""
    state_dir = Path(state_dir)
    routes_path = state_dir / "routes.json"
    route = router.load_routes(routes_path)["routes"].get(clan)
    require(isinstance(route, dict) and route.get("model"),
            f"there is no route for {clan!r} to re-check; promote one with 'katana promote'")
    belt = bar_rules.load(state_dir / "bar.json")
    require(belt is not None, f"no belt at {state_dir / 'bar.json'}; a route is re-checked against its belt")
    rule = bar_rules.resolve(belt, clan)
    require(max_usd is None or (isinstance(max_usd, (int, float)) and max_usd >= 0), "--max-usd must be 0 or more")
    spend = Spend(max_usd, prices)
    sensei = _candidate(sensei, remote, timeout, "sensei")
    spend.refuse_unpriced(sensei, "sensei")
    judge_candidate = _judge_candidate(judge, remote, timeout)
    if judge_candidate is not None:
        spend.refuse_unpriced(judge_candidate, "judge")
    if traces is None:
        from switchit.proxy import default_out_dir
        traces = default_out_dir()
    since = _time(route.get("accepted_at"))
    model = route["model"]
    lines = list(routelog.read(routelog.default_dir(state_dir), days=days))
    records = list(read_records(traces, days))
    joined = join(lines, records, clan, model, since)
    picked = sample(joined["calls"], sample_size, seed) if joined["calls"] else []
    calls = []
    for record in picked:
        entry = score_call(sensei, record, spend)
        calls.append(entry if entry is not None else
                     {"call_id": _call_id(record), "trace_id": record.get("trace_id"), "score": None,
                      "outcome": "not_run"})
    paired = [entry for entry in calls if entry["score"] is not None]
    scores = [entry["score"] for entry in paired]
    slug = bench.category_slug(clan)
    spread = _range(scores, f"{seed}:{slug}")
    baseline = _range([entry["sensei_score"] for entry in paired], f"{seed}:{slug}:sensei")
    gap = _range([round(entry["sensei_score"] - entry["score"], 6) for entry in paired], f"{seed}:{slug}:gap")
    max_gap, max_gap_from = max_gap_of(rule)
    whole = None
    if judge_candidate is not None:
        judged = judge_tasks(_judge_of(judge_candidate), judge_candidate,
                             whole_tasks(picked, records, clan, model), spend, f"{seed}:{slug}")
        calibrated = shinpan.is_calibrated(state_dir, judged["judge"])
        min_success = rule.get("min_success")
        whole = {**judged, "calibrated": calibrated, "min_success": min_success, "min_tasks": MIN_TASKS,
                 "max_error_rate": MAX_JUDGE_ERROR_RATE}
        whole["not_counted"] = not_counted(whole)
        whole["counted"] = whole["not_counted"] is None
    verdict, reasons = _verdict(len(scores), gap["high"], max_gap, whole)
    counts = {**joined["counts"], "sampled": len(picked), "scored": len(scores),
              "sensei_errors": sum(entry["outcome"] == "sensei_error" for entry in calls),
              "not_run": sum(entry["outcome"] == "not_run" for entry in calls)}
    time = now or utc_now_iso()
    report = {
        "recheck_version": RECHECK_VERSION, "clan": clan, "slug": slug, "at": time,
        "route": {key: route.get(key) for key in ("model", "provider", "candidate", "accepted_at")},
        "window": {"days": days, "since": route.get("accepted_at")}, "seed": seed,
        "sensei": {"id": sensei.get("id"), "provider": sensei.get("provider"), "model": sensei.get("model")},
        "counts": counts, "score": spread, "sensei_agreement": baseline, "gap": gap, "min_calls": MIN_CALLS,
        "belt": {"max_gap": max_gap, "max_gap_from": max_gap_from, "min_success": rule.get("min_success"),
                 "reviewed": rule["reviewed"]},
        "verdict": verdict, "reasons": reasons, "whole_task": whole,
        "calls": calls, "spend": spend.summary(), "applied": None,
    }
    path = recheck_dir(state_dir, clan) / f"{_stamp(time)}.json"
    report["report"] = str(path)
    atomic_write_json(path, report)
    if apply and verdict == "below_belt":
        report["applied"] = demote(routes_path, clan, route, report)
        atomic_write_json(path, report)
    return report


def demote(routes_path, clan: str, route: dict, report: dict) -> dict:
    """Roll the route back with the re-check as evidence; refuse if it changed while re-checking."""
    current = router.load_routes(routes_path)["routes"].get(clan) or {}
    require(current.get("model") == route.get("model") and current.get("accepted_at") == route.get("accepted_at"),
            f"the route for {clan!r} changed while it was re-checked; run the re-check again")
    evidence = {"report": report["report"], "gap_high": report["gap"]["high"],
                "max_gap": report["belt"]["max_gap"], "cases": report["counts"]["scored"]}
    restored = router.rollback(routes_path, clan, now=report["at"], evidence=evidence, action="demote")
    kept = None if restored is None else {key: restored.get(key) for key in ("model", "provider", "candidate")}
    return {"action": "demote", "removed": route.get("model"), "restored": kept}


# ---------------------------------------------------------------------------
# Command: sova katana recheck
# ---------------------------------------------------------------------------


def _number(value) -> str:
    return "-" if value is None else f"{value:.4f}"


_NOT_COUNTED = {
    "not_calibrated": "advisory: this judge id (no recorded run to compare with) has no calibration entry",
    "no_min_success": "calibrated, but the belt sets no min_success: not counted",
    "too_many_judge_errors": f"more than {MAX_JUDGE_ERROR_RATE:.0%} judge errors: not counted",
    "too_few_tasks": f"too few tasks with a verdict (under {MIN_TASKS}; raise --sample): not counted",
}


def format_report(report: dict) -> list:
    counts, score = report["counts"], report["score"]
    lines = [f"Re-check: {report['clan']} -> {report['route']['model']}  (sensei {report['sensei']['id']})",
             f"  routed calls {counts['routed_lines']}, captured {counts['captured']}, uncaptured "
             f"{counts['uncaptured']}, errors {counts['errors']}; sampled {counts['sampled']}, scored "
             f"{counts['scored']}",
             f"  student agrees with the sensei {_number(score['mean'])}; the sensei with itself "
             f"{_number(report['sensei_agreement']['mean'])}",
             f"  gap {_number(report['gap']['mean'])} (95% high {_number(report['gap']['high'])}), belt max_gap "
             f"{report['belt']['max_gap']}" + (" (belt default)" if report["belt"]["max_gap_from"] == "default" else "")]
    if counts["sensei_errors"] or counts["not_run"]:
        lines.append(f"  sensei errors {counts['sensei_errors']}, not run (spend cap) {counts['not_run']}")
    whole = report.get("whole_task")
    if whole is not None:
        lines.append(f"  whole tasks judged {whole['judged']} of {whole['tasks']} ({whole['errors']} judge errors, "
                     f"left out): success {_number(whole['success_rate'])} (low {_number(whole['success_low'])}), "
                     f"{_NOT_COUNTED.get(whole.get('not_counted'), 'counts toward the verdict')}")
    spend = report["spend"]
    lines.append(f"  spend ${spend['usd']:.6f} on {spend['calls']} calls" +
                 (f" (cap ${spend['cap_usd']})" if spend["cap_usd"] is not None else ""))
    lines.append(f"  verdict: {report['verdict']}" + (f" ({', '.join(report['reasons'])})" if report["reasons"] else ""))
    lines.append(f"  report: {report['report']}")
    return lines


def cmd_recheck(args) -> int:
    from switchit.data_paths import workspace_dir
    state = workspace_dir() if getattr(args, "state_dir", None) is None else Path(args.state_dir)
    prices = bar_rules.load_prices(args.prices) if args.prices else None
    report = run(state, args.clan, args.sensei, sample_size=args.sample, days=args.days, traces=args.traces,
                 judge=args.judge, remote=args.remote, max_usd=args.max_usd, prices=prices, seed=args.seed,
                 apply=args.apply, timeout=args.timeout)
    for line in format_report(report):
        print(line)
    if report["verdict"] == "too_few_calls":
        print(f"  Fewer than {MIN_CALLS} calls were scored, so nothing is judged and nothing is demoted.")
    if report["verdict"] != "below_belt":
        return 0
    print(f"WARNING: {args.clan} is below its belt on live calls: it agrees with the sensei less than the "
          "sensei agrees with itself, by more than the belt's max_gap.", file=sys.stderr)
    applied = report["applied"]
    if applied is None:
        print("  Nothing changed. Demote with: sova katana recheck ... --apply (or sova katana demote)")
    elif applied["restored"] is None:
        print(f"  Demoted: {args.clan} has no route now; its calls keep the model the client asks for.")
    else:
        print(f"  Demoted: {args.clan} is back on {applied['restored']['model']} "
              f"(student {applied['restored']['candidate']}).")
    return 1


def register(subparsers, add_state_args) -> None:
    """Add `recheck` under `katana` (and so under its aliases, which share the parser)."""
    parent = subparsers.choices["katana"]
    actions = next(action for action in parent._actions if isinstance(action, argparse._SubParsersAction))
    sub = actions.add_parser("recheck", help="Re-check a promoted student on the calls it answered live; "
                                             "demote with --apply if it fell below the belt")
    add_state_args(sub)
    sub.add_argument("--clan", "--category", dest="clan", required=True, help="The clan (category) to re-check")
    sub.add_argument("--sensei", required=True, metavar="SPEC",
                     help="The model you use now, asked the same requests again: KIND:MODEL (live needs --remote)")
    sub.add_argument("--sample", type=int, default=DEFAULT_SAMPLE, help="Routed calls to score (default: %(default)s)")
    sub.add_argument("--days", type=int, default=DEFAULT_DAYS, help="Days of logs to read (default: %(default)s)")
    sub.add_argument("--traces", default=None, metavar="DIR",
                     help="Perch's trace folder (default: Perch's own, Sova-Kit-data/traces/proxy)")
    sub.add_argument("--judge", default=None, metavar="SPEC",
                     help="Also judge whole tasks with a Shinpan model judge, e.g. fireworks:MODEL. Advisory: counts "
                          f"toward the verdict only when its {NO_REFERENCE} judge id has its own calibration entry, "
                          f"the belt sets min_success, at least {MIN_TASKS} tasks got a verdict and judge errors "
                          "stayed rare")
    sub.add_argument("--remote", action="store_true",
                     help="EXPLICIT opt-in to send stored requests to live models; keys come from the environment")
    sub.add_argument("--max-usd", type=float, default=None, help="Stop before live calls would spend more than this")
    sub.add_argument("--prices", metavar="FILE",
                     help='JSON prices, {"model": {"input": 3.0, "output": 15.0}} in dollars per million tokens')
    sub.add_argument("--seed", default="switchit", help="Changes which calls are sampled (default: %(default)s)")
    sub.add_argument("--timeout", type=int, default=None, help="HTTP timeout seconds for live models")
    sub.add_argument("--apply", action="store_true",
                     help="Demote the route when it is below the belt (never on too few calls)")
    sub.set_defaults(func=cmd_recheck)
