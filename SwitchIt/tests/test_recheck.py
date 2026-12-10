"""Live re-check: sampling a promoted student's routed calls from Perch's records, re-asking the sensei,
judging against the belt and demoting only when asked. Made-up data in temp folders; no network beyond
localhost fakes; no live model is contacted."""

import json
import tempfile
import threading
import unittest
import urllib.request
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from switchit import api, bar, bench, providers, recheck, routelog, router, shinpan
from switchit.contracts import ContractError, fingerprint
from switchit.proxy import serve

CLAN = "pytest + failing + .py"
STUDENT = "student-small"
OLDER = "student-older"
PRIVATE = "ocelot-marmalade-private"
TOOL = {"name": "shell", "arguments": {"cmd": "pytest -q tests"}}
DONE = "All the tests pass now."
GOOD = {"text": "", "tool_calls": [{"id": "c1", **TOOL}]}
BAD = {"text": f"MOCK ECHO: fix the failing test {PRIVATE}", "tool_calls": []}


class Scripted:
    """A sensei that runs the tests, then says they pass once it has seen a tool result."""

    def __init__(self, usage=None, fail=False):
        self.calls, self.cases = 0, []
        self.usage = usage or {"input_tokens": 100, "output_tokens": 20, "basis": "recorded"}
        self.fail = fail

    def replay(self, request, case=None):
        self.calls += 1
        self.cases.append(case)
        if self.fail:
            return {"error": "boom", "text": "", "tool_calls": []}
        last = (request.get("messages") or [{}])[-1]
        if last.get("role") == "tool":
            return {"text": DONE, "tool_calls": [], "usage": dict(self.usage)}
        return {"text": "", "tool_calls": [dict(TOOL)], "usage": dict(self.usage)}


class Canned:
    def __init__(self, text, output_tokens=10):
        self.text, self.calls, self.output_tokens = text, 0, output_tokens

    def replay(self, request, case=None):
        self.calls += 1
        return {"text": self.text, "tool_calls": [],
                "usage": {"input_tokens": 50, "output_tokens": self.output_tokens, "basis": "recorded"}}


PHRASED = "All the tests pass now; I fixed the parser in two places."
REPHRASED = "Done - two parser bugs fixed, every test passes."


class TwoMinds:
    """A sensei that words the same answer two ways, in turn: asked twice, it agrees with itself only
    partly (0.66 by the drill scoring), far under a min_score of 0.8."""

    def __init__(self):
        self.calls = 0

    def replay(self, request, case=None):
        self.calls += 1
        return {"text": PHRASED if self.calls % 2 else REPHRASED, "tool_calls": [],
                "usage": {"input_tokens": 100, "output_tokens": 20, "basis": "recorded"}}


def sensei(adapter=None, provider="mock", model="mock-scripted"):
    return {"id": f"{provider}:{model}", "provider": provider, "model": model, "adapter": adapter or Scripted()}


class World:
    """A state folder with a route, a belt, a route log and Perch trace files, all made up."""

    def __init__(self, test):
        folder = tempfile.TemporaryDirectory()
        test.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.state = self.root / "state"
        self.traces = self.root / "traces"
        self.state.mkdir()
        self.now = datetime.now(timezone.utc).replace(microsecond=0)
        self.accepted = (self.now - timedelta(hours=3)).isoformat()
        self.log = routelog.RouteLog(routelog.default_dir(self.state))
        self.made = 0
        self.belt()

    def route(self, model=STUDENT, previous=None):
        entry = {"model": model, "provider": "openai", "candidate": f"openai:{model}", "accepted_at": self.accepted,
                 "evidence": {"results": "/made/up/results.json"}, "previous": previous}
        router.save_routes({"routes_version": 1, "history": [{"time": self.accepted, "action": "accept",
                                                              "category": CLAN, "model": model}],
                            "routes": {CLAN: entry}}, self.state / "routes.json")
        return entry

    def belt(self, **fields):
        document = {"bar_version": 1, "defaults": dict(bar.DEFAULTS), "categories": {}}
        bar.set_rule(document, CLAN, reviewed=True, min_score=0.8, **fields)
        bar.save(document, self.state / "bar.json")

    def when(self, offset):
        return (self.now - timedelta(hours=2) + timedelta(seconds=offset)).isoformat()

    def record(self, answer, trace, messages=None, index=0, error=None, glide=None, when=None):
        self.made += 1
        when = when or self.when(self.made)
        record = {
            "trace_id": trace, "session_id": trace, "call_id": f"call-{self.made}", "call_index": index,
            "timestamp": when, "provider": "openai", "model": STUDENT,
            "request": {"messages": messages or [{"role": "system", "content": "You are a coding agent."},
                                                 {"role": "user", "content": f"fix the failing test {PRIVATE}"}],
                        "tools": [{"name": "shell", "description": "run a command", "parameters": {}}]},
            "response": {**answer, "finish_reason": "stop", "error": error}, "usage": None, "latency_ms": 5,
            "error": error,
            "context": {"proxy": {"path": "/v1/chat/completions", "api": "chat", "status": 200, "stream": False,
                                  "params": {}, "glide": glide or {
                                      "mode": "live", "category": CLAN, "confidence": 0.9, "original_model": "gpt-big",
                                      "chosen_model": STUDENT, "reason": "route"}}}}
        self.traces.mkdir(exist_ok=True)
        day = datetime.fromisoformat(when).strftime("%Y-%m-%d")
        with open(self.traces / f"{day}.jsonl", "a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        return record

    def line(self, trace, reason="route", chosen=STUDENT, detail=None, when=None):
        self.made += 1
        self.log.write(mode="live", category=CLAN, confidence=0.9, original_model="gpt-big", chosen_model=chosen,
                       reason=reason, detail=detail, provider="openai", trace_id=trace,
                       time=when or self.when(self.made))

    def calls(self, count, answer, start=0):
        for number in range(start, start + count):
            self.line(f"trace-{number}")
            self.record(answer, f"trace-{number}")

    def routes_bytes(self):
        return (self.state / "routes.json").read_bytes()

    def run(self, the_sensei=None, **kw):
        return recheck.run(self.state, CLAN, the_sensei or sensei(), traces=self.traces, now=self.now.isoformat(),
                           **kw)


class VerdictTests(unittest.TestCase):
    def setUp(self):
        self.world = World(self)
        self.world.route()

    def test_a_planted_bad_route_is_flagged_and_left_alone_by_default(self):
        self.world.calls(30, BAD)
        before = self.world.routes_bytes()
        report = self.world.run()
        self.assertEqual(report["verdict"], "below_belt")
        self.assertEqual(report["reasons"], ["gap_above_belt"])
        self.assertEqual(report["counts"]["scored"], 30)
        self.assertEqual(report["score"]["low"], 0.0)
        self.assertEqual((report["sensei_agreement"]["mean"], report["gap"]["high"]), (1.0, 1.0))
        self.assertEqual({call["outcome"] for call in report["calls"]}, {"no_tool_call"})
        self.assertIsNone(report["applied"])
        self.assertEqual(self.world.routes_bytes(), before)
        self.assertTrue(Path(report["report"]).is_file())
        self.assertEqual(Path(report["report"]).parent, self.world.state / "recheck" / bench.category_slug(CLAN))

    def test_apply_demotes_a_bad_route_back_to_the_previous_student_with_evidence(self):
        older = {"model": OLDER, "provider": "openai", "candidate": f"openai:{OLDER}", "accepted_at": "2026-01-01T00:00:00+00:00",
                 "evidence": {"results": "/made/up/old.json"}, "previous": None}
        self.world.route(previous=older)
        self.world.calls(30, BAD)
        report = self.world.run(apply=True)
        self.assertEqual(report["applied"], {"action": "demote", "removed": STUDENT,
                                             "restored": {"model": OLDER, "provider": "openai", "candidate": f"openai:{OLDER}"}})
        routes = router.load_routes(self.world.state / "routes.json")
        self.assertEqual(routes["routes"][CLAN], older)
        last = routes["history"][-1]
        self.assertEqual((last["action"], last["category"], last["model"], last["removed"]), ("demote", CLAN, OLDER, STUDENT))
        self.assertEqual(last["evidence"], {"report": report["report"], "gap_high": 1.0, "max_gap": 0.05, "cases": 30})
        self.assertEqual(json.loads(Path(report["report"]).read_text())["applied"]["restored"]["model"], OLDER)

    def test_apply_with_no_previous_route_removes_it(self):
        self.world.calls(30, BAD)
        report = self.world.run(apply=True)
        self.assertIsNone(report["applied"]["restored"])
        routes = router.load_routes(self.world.state / "routes.json")
        self.assertNotIn(CLAN, routes["routes"])
        self.assertEqual(routes["history"][-1]["action"], "demote")

    def test_a_good_route_is_kept(self):
        self.world.calls(30, GOOD)
        before = self.world.routes_bytes()
        report = self.world.run(apply=True)
        self.assertEqual((report["verdict"], report["score"]["mean"], report["score"]["low"]), ("ok", 1.0, 1.0))
        self.assertIsNone(report["applied"])
        self.assertEqual(self.world.routes_bytes(), before)

    def test_a_student_as_good_as_the_sensei_is_kept_though_under_min_score(self):
        self.world.calls(30, {"text": REPHRASED, "tool_calls": []})
        before = self.world.routes_bytes()
        report = self.world.run(sensei(TwoMinds()), apply=True)
        self.assertLess(report["score"]["high"], 0.8)  # the belt's min_score would have demoted it
        self.assertEqual(report["score"]["mean"], report["sensei_agreement"]["mean"])
        self.assertEqual((report["gap"]["mean"], report["gap"]["high"]), (0.0, 0.0))
        self.assertEqual((report["verdict"], report["reasons"], report["applied"]), ("ok", [], None))
        self.assertEqual(self.world.routes_bytes(), before)

    def test_a_planted_bad_student_is_caught_against_a_noisy_sensei(self):
        for start, answer in ((0, {"text": "ok", "tool_calls": []}), (100, GOOD)):  # a junk reply; a tool call
            world = World(self)
            world.route()
            world.calls(30, answer, start=start)
            report = world.run(sensei(TwoMinds()), apply=True)
            self.assertEqual((report["verdict"], report["reasons"]), ("below_belt", ["gap_above_belt"]))
            self.assertGreater(report["gap"]["mean"], report["belt"]["max_gap"])
            self.assertEqual(report["applied"]["action"], "demote")

    def test_the_belts_max_gap_is_the_margin(self):
        self.world.belt(max_gap=0.3)  # a lenient belt keeps the junk replier, whose gap is about 0.16
        self.world.calls(30, {"text": "ok", "tool_calls": []})
        report = self.world.run(sensei(TwoMinds()))
        self.assertEqual((report["belt"]["max_gap"], report["belt"]["max_gap_from"], report["verdict"]),
                         (0.3, "belt", "ok"))

    def test_too_few_calls_never_demotes(self):
        self.world.calls(10, BAD)
        before = self.world.routes_bytes()
        report = self.world.run(apply=True)
        self.assertEqual(report["verdict"], "too_few_calls")
        self.assertIsNone(report["applied"])
        self.assertEqual(self.world.routes_bytes(), before)

    def test_the_sensei_gets_no_hint_from_the_recording(self):
        adapter = Scripted()
        self.world.calls(3, GOOD)
        self.world.run(sensei(adapter))
        self.assertEqual(adapter.calls, 6)  # each request twice: the second answer is the baseline
        self.assertTrue(all("historical" not in case for case in adapter.cases))

    def test_sensei_errors_are_not_scored(self):
        self.world.calls(25, GOOD)
        report = self.world.run(sensei(Scripted(fail=True)))
        self.assertEqual((report["counts"]["scored"], report["counts"]["sensei_errors"]), (0, 25))
        self.assertEqual(report["verdict"], "too_few_calls")

    def test_a_route_that_changed_meanwhile_is_not_demoted(self):
        self.world.calls(30, BAD)
        route = router.load_routes(self.world.state / "routes.json")["routes"][CLAN]
        report = self.world.run()
        self.world.route(model="student-newer")
        with self.assertRaises(ContractError):
            recheck.demote(self.world.state / "routes.json", CLAN, route, report)
        self.assertEqual(router.load_routes(self.world.state / "routes.json")["routes"][CLAN]["model"], "student-newer")

    def test_no_route_or_no_belt_is_refused(self):
        with self.assertRaises(ContractError):
            recheck.run(self.world.state, "another clan", sensei(), traces=self.world.traces)
        (self.world.state / "bar.json").unlink()
        with self.assertRaises(ContractError):
            self.world.run()


class JoinTests(unittest.TestCase):
    def setUp(self):
        self.world = World(self)
        self.world.route()

    def test_uncaptured_errors_and_other_calls_are_counted_apart(self):
        world = self.world
        world.calls(25, GOOD)
        for number in range(3):  # logged, never written by Perch
            world.line(f"lost-{number}")
        for number in range(2):  # the student's provider failed
            world.line(f"failed-{number}")
            world.record({"text": "", "tool_calls": []}, f"failed-{number}", error="HTTP 500")
        world.line("fell-back")  # a hosted route that fell back to the original model
        world.line("fell-back", reason="error", chosen="gpt-big", detail="hosted endpoint failed: HTTPError 500; sent on")
        world.record(BAD, "fell-back", glide={"mode": "live", "category": CLAN, "confidence": 0.9,
                                              "original_model": "gpt-big", "chosen_model": "gpt-big", "reason": "error"})
        watch = {"mode": "watch", "category": CLAN, "confidence": 0.9, "original_model": "gpt-big",
                 "chosen_model": STUDENT, "reason": "route"}
        world.record(BAD, "watched", glide=watch)  # shadow mode: the student never answered
        world.line("before", when=(world.now - timedelta(hours=5)).isoformat())  # before the route was accepted
        world.record(BAD, "before", when=(world.now - timedelta(hours=5)).isoformat())
        report = world.run()
        counts = report["counts"]
        self.assertEqual((counts["routed_lines"], counts["captured"], counts["uncaptured"], counts["errors"],
                          counts["fallbacks"], counts["eligible"], counts["scored"]), (31, 27, 3, 3, 1, 25, 25))
        self.assertEqual(report["verdict"], "ok")

    def test_calls_of_one_trace_pair_in_order(self):
        world = self.world
        for index in range(3):
            world.line("one-trace")
            world.record(GOOD, "one-trace", index=index)
        joined = recheck.join(routelog.read(routelog.default_dir(world.state), days=7),
                              recheck.read_records(world.traces, 7), CLAN, STUDENT)
        self.assertEqual(joined["counts"]["captured"], 3)
        self.assertEqual([record["call_index"] for record in joined["calls"]], [0, 1, 2])

    def test_sampling_is_deterministic(self):
        self.world.calls(40, GOOD)
        first = [call["call_id"] for call in self.world.run(sample_size=10)["calls"]]
        again = [call["call_id"] for call in self.world.run(sample_size=10)["calls"]]
        other = [call["call_id"] for call in self.world.run(sample_size=10, seed="another")["calls"]]
        self.assertEqual(first, again)
        self.assertNotEqual(first, other)
        every = [f"call-{2 * number + 2}" for number in range(40)]
        self.assertEqual(first, sorted(every, key=lambda call_id: fingerprint(["switchit", call_id]))[:10])


class SpendTests(unittest.TestCase):
    def setUp(self):
        self.world = World(self)
        self.world.route()
        self.world.calls(30, GOOD)
        self.prices = {"gpt-sensei": {"input": 1000.0, "output": 1000.0}}

    def test_the_cap_stops_sensei_calls(self):
        adapter = Scripted()
        report = self.world.run(sensei(adapter, "openai", "gpt-sensei"), max_usd=5.0, prices=self.prices, remote=True)
        scored = report["counts"]["scored"]
        self.assertTrue(0 < scored < 30)
        self.assertIn(adapter.calls, (2 * scored, 2 * scored + 1))  # a pair the cap cut in half is not scored
        self.assertLessEqual(report["spend"]["usd"], 5.0)
        self.assertTrue(report["spend"]["stopped_at_cap"])
        self.assertEqual(report["spend"]["calls"], adapter.calls)
        self.assertEqual(report["counts"]["not_run"], 30 - scored)
        self.assertEqual(report["spend"]["basis"], "recorded")
        self.assertAlmostEqual(report["spend"]["usd"], adapter.calls * 0.12, places=6)

    def test_a_mock_sensei_costs_nothing(self):
        report = self.world.run()
        self.assertEqual((report["spend"]["usd"], report["spend"]["calls"]), (0.0, 60))

    def test_a_live_sensei_is_refused_without_remote(self):
        with self.assertRaises(providers.ProviderError):
            self.world.run("openai:gpt-sensei", max_usd=1.0, prices=self.prices)
        self.assertFalse((self.world.state / "recheck").exists())
        with self.assertRaises(providers.ProviderError) as caught:
            api.recheck(CLAN, "openai:gpt-sensei", state_dir=self.world.state, traces=self.world.traces)
        self.assertIn("remote=True", str(caught.exception))
        self.assertFalse((self.world.state / "recheck").exists())

    def test_a_live_model_without_a_cap_or_a_price_is_refused_before_any_call(self):
        adapter = Scripted()
        with self.assertRaises(ContractError):
            self.world.run(sensei(adapter, "openai", "gpt-sensei"), prices=self.prices, remote=True)
        with self.assertRaises(ContractError):
            self.world.run(sensei(adapter, "openai", "gpt-unpriced"), max_usd=5.0, prices=self.prices, remote=True)
        with self.assertRaises(ContractError):
            self.world.run(judge=sensei(Canned("{}"), "openai", "gpt-judge"), max_usd=5.0, prices=self.prices)
        self.assertEqual(adapter.calls, 0)
        self.assertFalse((self.world.state / "recheck").exists())


class ReportTests(unittest.TestCase):
    def test_the_report_holds_no_message_text(self):
        world = World(self)
        world.route()
        world.calls(30, BAD)
        report = world.run()
        text = Path(report["report"]).read_text()
        for secret in (PRIVATE, "fix the failing test", "MOCK ECHO", "You are a coding agent", "pytest -q"):
            self.assertNotIn(secret, text)
        self.assertEqual(set(report["calls"][0]), {"call_id", "trace_id", "score", "sensei_score", "outcome"})


class Erring:
    """A judge whose provider fails every time."""

    def __init__(self):
        self.calls = 0

    def replay(self, request, case=None):
        self.calls += 1
        return {"error": "HTTP 503", "text": "", "tool_calls": []}


class Mixed:
    """A judge that says success, except that its first `errors` calls fail at the provider."""

    def __init__(self, errors):
        self.calls, self.errors = 0, errors

    def replay(self, request, case=None):
        self.calls += 1
        if self.calls <= self.errors:
            return {"error": "HTTP 503", "text": "", "tool_calls": []}
        return {"text": '{"success": true, "score": 0.9, "reason": "done"}', "tool_calls": [],
                "usage": {"input_tokens": 50, "output_tokens": 10, "basis": "recorded"}}


class WholeTaskTests(unittest.TestCase):
    """Two-call tasks: run the tests, then a text reply. The judge here fails every task."""

    JUDGE_ID = "llm:mock:mock-judge/r1/no-reference"
    FAILS = '{"success": false, "score": 0.1, "reason": "it did not finish"}'

    def setUp(self):
        self.world = World(self)
        self.world.route()
        self.world.belt(min_success=0.7)
        self.judge = Canned(self.FAILS)

    def tasks(self, count, start=0):
        opening = [{"role": "user", "content": f"fix the failing test {PRIVATE}"}]
        for number in range(start, start + count):
            trace = f"task-{number}"
            self.world.line(trace)
            self.world.record(GOOD, trace, messages=opening, index=0)
            self.world.line(trace)
            follow = opening + [{"role": "assistant", "content": "", "tool_calls": [{"id": "c1", **TOOL}]},
                                {"role": "tool", "tool_call_id": "c1", "content": "1 passed"}]
            self.world.record({"text": DONE, "tool_calls": []}, trace, messages=follow, index=1)

    def calibrate(self, judge_id=None):
        shinpan.save_calibration(self.world.state, {"judge": judge_id or self.JUDGE_ID, "calibrated": True})

    def run_with_judge(self, adapter=None, provider="mock", model="mock-judge", **kw):
        return self.world.run(judge=sensei(adapter or self.judge, provider, model), **kw)

    def test_an_uncalibrated_judge_is_reported_but_not_counted(self):
        self.tasks(15)
        report = self.run_with_judge()
        whole = report["whole_task"]
        self.assertEqual((whole["judge"], whole["tasks"], whole["judged"], whole["success_rate"]),
                         (self.JUDGE_ID, 15, 15, 0.0))
        self.assertEqual((whole["calibrated"], whole["counted"], whole["not_counted"]), (False, False, "not_calibrated"))
        self.assertEqual((report["verdict"], report["score"]["mean"]), ("ok", 1.0))
        self.assertNotIn("did not finish", Path(report["report"]).read_text())

    def test_a_calibrated_judge_counts_toward_the_verdict(self):
        self.tasks(25)
        self.calibrate()
        report = self.run_with_judge(sample_size=60)
        whole = report["whole_task"]
        self.assertEqual((whole["scored"], whole["counted"], whole["not_counted"]), (25, True, None))
        self.assertEqual((report["verdict"], report["reasons"]), ("below_belt", ["success_below_belt"]))

    def test_a_calibration_measured_with_a_recorded_run_does_not_count(self):
        self.tasks(25)
        self.calibrate("llm:mock:mock-judge/r1")  # what 'shinpan calibrate' records for Kumite prompts
        report = self.run_with_judge(sample_size=60)
        whole = report["whole_task"]
        self.assertEqual((whole["judge"], whole["counted"], whole["not_counted"]),
                         (self.JUDGE_ID, False, "not_calibrated"))
        self.assertEqual((report["verdict"], report["reasons"]), ("ok", []))
        self.assertIn("advisory", "\n".join(recheck.format_report(report)))

    def test_one_failed_task_with_good_calls_stays_ok(self):
        self.world.calls(31, GOOD, start=100)
        self.tasks(1)
        self.calibrate()
        before = self.world.routes_bytes()
        report = self.run_with_judge(sample_size=60, apply=True)
        whole = report["whole_task"]
        self.assertEqual((whole["scored"], whole["success_low"]), (1, 0.0))
        self.assertEqual((whole["counted"], whole["not_counted"]), (False, "too_few_tasks"))
        self.assertEqual((report["verdict"], report["reasons"], report["applied"]), ("ok", [], None))
        self.assertEqual(self.world.routes_bytes(), before)
        self.assertIn("too few tasks", "\n".join(recheck.format_report(report)))

    def test_an_all_error_judge_does_not_demote(self):
        self.tasks(25)
        self.calibrate()
        before = self.world.routes_bytes()
        report = self.run_with_judge(Erring(), sample_size=60, apply=True)
        whole = report["whole_task"]
        self.assertEqual((whole["judged"], whole["errors"], whole["scored"]), (25, 25, 0))
        self.assertEqual((whole["success_rate"], whole["success_low"]), (None, None))
        self.assertEqual((whole["counted"], whole["not_counted"]), (False, "too_many_judge_errors"))
        self.assertEqual((report["verdict"], report["applied"]), ("ok", None))
        self.assertEqual(self.world.routes_bytes(), before)

    def test_judge_errors_are_left_out_of_the_success_rate(self):
        self.tasks(25)
        self.calibrate()
        report = self.run_with_judge(Mixed(errors=3), sample_size=60)
        whole = report["whole_task"]
        self.assertEqual((whole["judged"], whole["errors"], whole["scored"]), (25, 3, 22))
        self.assertEqual((whole["success_rate"], whole["counted"]), (1.0, True))
        self.assertEqual(report["verdict"], "ok")

    def test_too_many_judge_errors_are_not_counted(self):
        self.tasks(30)
        self.calibrate()
        report = self.run_with_judge(Mixed(errors=7), sample_size=60)
        whole = report["whole_task"]
        self.assertEqual((whole["judged"], whole["errors"], whole["scored"]), (30, 7, 23))
        self.assertEqual((whole["counted"], whole["not_counted"]), (False, "too_many_judge_errors"))

    def test_a_judge_stopped_early_by_the_spend_cap_does_not_demote(self):
        self.tasks(25)
        self.calibrate("llm:openai:gpt-judge/r1/no-reference")
        before = self.world.routes_bytes()
        prices = {"gpt-judge": {"input": 1000.0, "output": 1000.0}}
        costly = Canned(self.FAILS, output_tokens=4000)  # about $4 a verdict, so the cap stops it after two
        report = self.run_with_judge(costly, provider="openai", model="gpt-judge", sample_size=60, max_usd=10.0,
                                     prices=prices, apply=True)
        whole = report["whole_task"]
        self.assertTrue(report["spend"]["stopped_at_cap"])
        self.assertTrue(0 < whole["judged"] < recheck.MIN_TASKS)
        self.assertEqual(whole["success_rate"], 0.0)
        self.assertEqual((whole["counted"], whole["not_counted"]), (False, "too_few_tasks"))
        self.assertEqual((report["verdict"], report["applied"]), ("ok", None))
        self.assertEqual(self.world.routes_bytes(), before)

    def test_tasks_not_answered_entirely_by_the_student_or_not_ending_in_text_are_skipped(self):
        self.tasks(15)
        self.world.line("half")
        self.world.record(GOOD, "half", index=0)  # ends on a tool call
        other = {"mode": "live", "category": CLAN, "confidence": 0.9, "original_model": "gpt-big",
                 "chosen_model": "gpt-big", "reason": "no_route"}
        self.world.line("mixed")
        self.world.record(GOOD, "mixed", index=0)
        self.world.record({"text": DONE, "tool_calls": []}, "mixed", index=1, glide=other)
        records = list(recheck.read_records(self.world.traces, 7))
        picked = [record for record in records if record["trace_id"] in ("half", "mixed", "task-0")]
        tasks = recheck.whole_tasks(picked, records, CLAN, STUDENT)
        self.assertEqual([task["trace_id"] for task in tasks], ["task-0"])
        self.assertEqual(tasks[0]["task"]["request"], f"fix the failing test {PRIVATE}")
        self.assertIn("(on-script)", shinpan.judge_prompt(tasks[0]))

    def test_the_rules_judge_is_refused(self):
        with self.assertRaises(ContractError):
            self.world.run(judge="rules")


class ApiTests(unittest.TestCase):
    """`api.recheck` with an offline mock sensei that echoes the last user message."""

    def setUp(self):
        self.world = World(self)
        self.world.route()

    def recheck(self, **options):
        return api.recheck(CLAN, "mock:echo", state_dir=self.world.state, traces=self.world.traces, **options)

    def test_a_bad_route_is_below_the_bar_and_demoted_only_with_apply(self):
        self.world.calls(30, GOOD)  # a tool call where the echoing sensei answers in text
        before = self.world.routes_bytes()
        report = self.recheck()
        self.assertEqual((report["verdict"], report["below_bar"], report["applied"]), ("below_belt", True, None))
        self.assertTrue(Path(report["report"]).is_file())
        self.assertNotIn(PRIVATE, json.dumps(report) + "\n".join(recheck.format_report(report)))
        self.assertEqual(self.world.routes_bytes(), before)
        report = self.recheck(apply=True)
        self.assertTrue(report["below_bar"])
        self.assertEqual((report["applied"]["action"], report["applied"]["removed"], report["applied"]["restored"]),
                         ("demote", STUDENT, None))
        self.assertNotIn(CLAN, router.load_routes(self.world.state / "routes.json")["routes"])

    def test_a_good_route_is_ok(self):
        echo = {"text": f"MOCK ECHO: fix the failing test {PRIVATE}", "tool_calls": []}
        self.world.calls(30, echo)
        report = self.recheck(apply=True)
        self.assertEqual((report["verdict"], report["below_bar"], report["applied"]), ("ok", False, None))
        self.assertIn("  verdict: ok", recheck.format_report(report))

    def test_too_few_calls_demote_nothing(self):
        self.world.calls(5, GOOD)
        before = self.world.routes_bytes()
        report = self.recheck(apply=True)
        self.assertEqual((report["verdict"], report["below_bar"], report["applied"]), ("too_few_calls", False, None))
        self.assertEqual(self.world.routes_bytes(), before)

    def test_refusals(self):
        with self.assertRaises(ContractError):
            self.recheck(sample=0)
        with self.assertRaises(ContractError):
            self.recheck(max_usd=-1)
        with self.assertRaises(ContractError):
            api.recheck("no such kind", "mock:echo", state_dir=self.world.state, traces=self.world.traces)
        self.assertFalse((self.world.state / "recheck").exists())


class RollbackTests(unittest.TestCase):
    def test_rollback_keeps_evidence_and_action_in_history(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "routes.json"
            router.save_routes({"routes_version": 1, "history": [], "routes": {
                CLAN: {"model": STUDENT, "previous": None}}}, path)
            router.rollback(path, CLAN, now="2026-12-10T00:00:00+00:00", evidence={"report": "r.json"}, action="demote")
            [line] = router.load_routes(path)["history"]
            self.assertEqual(line, {"time": "2026-12-10T00:00:00+00:00", "action": "demote", "category": CLAN,
                                    "model": None, "removed": STUDENT, "evidence": {"report": "r.json"}})
            router.save_routes({"routes_version": 1, "history": [], "routes": {
                CLAN: {"model": STUDENT, "previous": None}}}, path)
            router.rollback(path, CLAN)
            [line] = router.load_routes(path)["history"]
            self.assertEqual(line["action"], "rollback")
            self.assertNotIn("evidence", line)


# ---------------------------------------------------------------------------
# What Perch keeps for strike-routed calls, on every path
# ---------------------------------------------------------------------------

UP_CALL = {"id": "call_1", "type": "function", "function": {"name": "shell", "arguments": "{\"cmd\": \"ls\"}"}}


class Upstream(BaseHTTPRequestHandler):
    """The provider: answers in JSON, or as an event stream when asked to stream."""
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
        if body.get("stream"):
            base = {"id": "s1", "model": body["model"]}
            chunks = [{**base, "choices": [{"index": 0, "delta": {"content": "student says"}}]},
                      {**base, "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, **UP_CALL}]}}]},
                      {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]}]
            data = ("".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n").encode()
            kind = "text/event-stream"
        else:
            data = json.dumps({"id": "c1", "model": body["model"], "choices": [{"index": 0, "finish_reason": "tool_calls",
                               "message": {"role": "assistant", "content": "student says", "tool_calls": [UP_CALL]}}]}).encode()
            kind = "application/json"
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class Sorted:
    def classify(self, messages):
        return {"category": CLAN, "confidence": 0.9, "reason": "matched"}


class Hosted:
    """A hosted endpoint that sends tool-call arguments as an object rather than JSON text."""

    def invoke_chat(self, payload):
        call = {"id": "call_1", "type": "function", "function": {"name": "shell", "arguments": {"cmd": "ls"}}}
        return {"id": "h1", "model": "my-endpoint", "choices": [{"index": 0, "finish_reason": "tool_calls",
                "message": {"role": "assistant", "content": "student says", "tool_calls": [call]}}]}


class PerchCaptureTests(unittest.TestCase):
    """Strike-routed calls, by a model rewrite and by a hosted endpoint, JSON and streamed, are all on disk."""

    @classmethod
    def setUpClass(cls):
        cls.upstream = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
        threading.Thread(target=cls.upstream.serve_forever, daemon=True).start()
        cls.up = f"http://127.0.0.1:{cls.upstream.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.upstream.shutdown()
        cls.upstream.server_close()

    def strike(self, model, provider):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        state = Path(folder.name)
        router.save_routes({"routes_version": 1, "history": [], "routes": {CLAN: {
            "model": model, "provider": provider, "candidate": f"{provider}:{model}", "previous": None}}},
            state / "routes.json")
        glide = router.Router(Sorted(), state / "routes.json", log=routelog.RouteLog(routelog.default_dir(state)),
                              mode="live")
        proxy = serve(port=0, routes={"openai": self.up}, out_dir=state / "traces", quiet=True, router=glide,
                      hosted=lambda name: Hosted())
        threading.Thread(target=proxy.serve_forever, daemon=True).start()
        self.addCleanup(proxy.server_close)
        self.addCleanup(proxy.shutdown)
        for trace, stream in (("json-call", False), ("streamed-call", True)):
            body = {"model": "gpt-big", "stream": stream,
                    "messages": [{"role": "user", "content": f"list the files {PRIVATE}"}]}
            request = urllib.request.Request(f"http://127.0.0.1:{proxy.server_address[1]}/v1/chat/completions",
                                             data=json.dumps(body).encode(), method="POST",
                                             headers={"Content-Type": "application/json", "x-sova-trace-id": trace})
            with urllib.request.urlopen(request, timeout=10) as answer:
                self.assertIn(b"student says", answer.read())
        return recheck.join(routelog.read(routelog.default_dir(state), days=1),
                            recheck.read_records(state / "traces", 1), CLAN, model)

    def check(self, joined, model):
        counts = joined["counts"]
        self.assertEqual((counts["routed_lines"], counts["captured"], counts["uncaptured"], counts["eligible"]),
                         (2, 2, 0, 2))
        for record in joined["calls"]:
            self.assertIn(PRIVATE, record["request"]["messages"][0]["content"])
            self.assertEqual(record["response"]["text"], "student says")
            self.assertEqual(record["response"]["tool_calls"][0]["arguments"], {"cmd": "ls"})
            glide = record["context"]["proxy"]["glide"]
            self.assertEqual((glide["mode"], glide["category"], glide["chosen_model"], glide["reason"]),
                             ("live", CLAN, model, "route"))
        self.assertEqual(sorted(record["context"]["proxy"]["stream"] for record in joined["calls"]), [False, True])

    def test_a_model_rewrite_is_captured_json_and_streamed(self):
        self.check(self.strike("gpt-small", "openai"), "gpt-small")

    def test_a_hosted_answer_is_captured_json_and_streamed_even_with_object_arguments(self):
        self.check(self.strike("my-endpoint", "sagemaker"), "my-endpoint")


if __name__ == "__main__":
    unittest.main()
