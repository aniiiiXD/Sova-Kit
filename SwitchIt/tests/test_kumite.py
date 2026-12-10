"""Kumite: whole made-up kata played by mock and scripted students, judged by Shinpan, resumed,
re-judged, carried onto duel rows and checked again by the katana. Offline, in temp folders."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from switchit import api, bar, bench, kumite, providers, router, shinpan, trial, verifier
from switchit.contracts import ContractError, fingerprint

CLAN = "pytest + failing + .py"
NOW = "2026-12-10T10:00:00Z"
CALLS = (("bash", {"command": "pytest -q tests/test_parser.py"}, "1 failed: test_split"),
         ("edit", {"path": "parser.py", "old": "split(',')", "new": "split(';')"}, "edited"),
         ("bash", {"command": "pytest -q tests/test_parser.py"}, "3 passed"))


def kata(tid, request="Fix the failing parser test", calls=CALLS, final="Fixed: the parser splits on ';'.",
         category=CLAN, later=()):
    """A made-up kata: a request, recorded tool calls with results, a final reply, then optional
    (user text, reply text) turns."""
    steps = [{"role": "system", "text": "You are a coding agent."}, {"role": "user", "text": request}]
    for number, (name, arguments, result) in enumerate(calls):
        steps.append({"role": "assistant", "text": "", "model": "big-model",
                      "tool_calls": [{"id": f"t{number}", "name": name, "arguments": arguments}],
                      "usage": {"input_tokens": 900, "output_tokens": 40}})
        steps.append({"role": "tool", "name": name, "tool_call_id": f"t{number}", "text": result})
    steps.append({"role": "assistant", "text": final, "tool_calls": [], "model": "big-model"})
    for user, reply in later:
        steps.append({"role": "user", "text": user})
        steps.append({"role": "assistant", "text": reply, "tool_calls": [], "model": "big-model"})
    return {"trajectory_id": tid, "category": category, "steps": steps}


def made_up_kata(count=6):
    return [kata(f"codex:kata-{number:02d}", request=f"Fix the failing parser test #{number}") for number in range(count)]


class Scripted:
    """A student that answers with fixed results in turn (the last one repeats) and keeps every request."""

    def __init__(self, *results, usage=None):
        self.results = list(results)
        self.requests = []
        self.usage = usage or {"input_tokens": 1000, "output_tokens": 50, "basis": "recorded"}

    def replay(self, request, case=None):
        self.requests.append(copy.deepcopy(request))
        result = self.results.pop(0) if len(self.results) > 1 else self.results[0]
        return {"text": "", "tool_calls": [], "error": None, "usage": self.usage, **result}


class Counting(providers.MockAdapter):
    def __init__(self, mode):
        super().__init__(mode=mode)
        self.calls = 0

    def replay(self, request, case=None):
        self.calls += 1
        return super().replay(request, case)


def student(name, adapter, model=None, reference=False):
    return {"id": name, "provider": "mock", "model": model or name, "adapter": adapter, "reference": reference}


def call(name, arguments):
    return {"tool_calls": [{"name": name, "arguments": arguments}]}


def one_entry(item=None, factor=kumite.TURN_FACTOR):
    item = item or kata("codex:one")
    dojo = kumite.build_dojo([item], max_kata=None)
    return dojo[CLAN]["kata"][0], dojo[CLAN]["tools"]


class ScriptTests(unittest.TestCase):
    def test_a_kata_becomes_a_script(self):
        found = kumite.script(kata("k", later=[("Also add a changelog line", "Added.")]))
        self.assertEqual([m["role"] for m in found["opening"]], ["system", "user"])
        self.assertEqual(found["later_users"], ["Also add a changelog line"])
        self.assertEqual(len(found["actions"]), 5)
        self.assertEqual([pair["result"] for pair in found["pairs"]], ["1 failed: test_split", "edited", "3 passed"])
        self.assertEqual([pair["key"] for pair in found["pairs"]], [0, 1, 0])  # the repeated pytest is one key action
        task = found["task"]
        self.assertEqual((task["request"], task["recorded_final"], task["recorded_steps"]),
                         ("Fix the failing parser test", "Added.", 5))
        self.assertEqual([action["name"] for action in task["key_actions"]], ["bash", "edit"])
        self.assertEqual(kumite.max_turns_for(found), 10)

    def test_results_pair_by_id_and_synthetic_steps_are_skipped(self):
        item = {"trajectory_id": "k", "steps": [
            {"role": "user", "text": "Read both files"},
            {"role": "assistant", "text": "", "tool_calls": [{"id": "a", "name": "read", "arguments": {"path": "a"}},
                                                             {"id": "b", "name": "read", "arguments": {"path": "b"}}]},
            {"role": "tool", "tool_call_id": "b", "text": "B"},
            {"role": "tool", "tool_call_id": "a", "text": "A"},
            {"role": "assistant", "text": "noise", "synthetic": True},
            {"role": "assistant", "text": "Both read."}]}
        found = kumite.script(item)
        self.assertEqual([(pair["arguments"]["path"], pair["result"]) for pair in found["pairs"]], [("a", "A"), ("b", "B")])
        self.assertEqual(len(found["actions"]), 2)

    def test_the_dojo_chooses_kata_per_clan(self):
        rows = made_up_kata(5) + [kata("docs:1", category="docs"),
                                  {"trajectory_id": "no-user", "category": CLAN,
                                   "steps": [{"role": "assistant", "text": "hi"}]},
                                  kata("other", category=bench.UNCATEGORISED)]
        dojo = kumite.build_dojo(rows, max_kata=3)
        self.assertEqual(sorted(dojo), ["docs", CLAN])
        self.assertEqual(len(dojo[CLAN]["kata"]), 3)
        self.assertEqual(dojo[CLAN]["skipped"], {"no_user_request": 1, "no_action": 0})
        self.assertEqual([tool["name"] for tool in dojo[CLAN]["tools"]], ["bash", "edit"])
        again = kumite.build_dojo(lambda: iter(rows), max_kata=3)
        self.assertEqual([e["kata_id"] for e in again[CLAN]["kata"]], [e["kata_id"] for e in dojo[CLAN]["kata"]])
        other = kumite.build_dojo(rows, max_kata=3, seed="another")
        self.assertEqual(len(other[CLAN]["kata"]), 3)
        renamed = kumite.build_dojo(rows, categories={"docs:1": "writing"}, only=["writing"])
        self.assertEqual(list(renamed), ["writing"])
        with self.assertRaises(ContractError):
            kumite.build_dojo(rows, only=["never seen"])
        with self.assertRaises(ContractError):
            kumite.build_dojo([kata("x", category=None)])


class RolloutTests(unittest.TestCase):
    def test_a_mirror_student_plays_the_recording_through(self):
        entry, tools = one_entry()
        rollout = kumite.run_kata(student("mock:mirror", providers.MockAdapter("mirror")), entry, tools)
        self.assertEqual((rollout["stop"], rollout["turns"], rollout["tool_calls"]), ("final_reply", 4, 3))
        self.assertEqual((rollout["matched"], rollout["off_script"], rollout["reached"]), (3, 0, [0, 1]))
        self.assertTrue(rollout["final_reply"].startswith("MOCK MIRROR: Fixed"))
        self.assertEqual(rollout["usage_basis"], "estimated")
        self.assertTrue(rollout["rollout_id"].startswith("r"))
        self.assertTrue(shinpan.RuleJudge().judge(rollout)["success"])

    def test_matching_calls_get_recorded_results_and_others_do_not(self):
        entry, tools = one_entry()
        adapter = Scripted(call("bash", {"command": "pytest -q tests/test_parser.py -x"}),
                           call("deploy", {"service": "api"}),
                           call("bash", {"command": "rm -rf tests"}),
                           {"text": "Done."})
        rollout = kumite.run_kata(student("s", adapter), entry, tools)
        tool_messages = [m for m in adapter.requests[-1]["messages"] if m["role"] == "tool"]
        self.assertEqual([m["content"] for m in tool_messages],
                         ["1 failed: test_split", kumite.NO_RESULT, kumite.NO_RESULT])
        self.assertEqual((rollout["matched"], rollout["off_script"], rollout["reached"]), (1, 2, [0]))
        self.assertEqual([c["matched"] for step in rollout["steps"] for c in step["tool_calls"]], [0, None, None])
        verdict = shinpan.RuleJudge().judge(rollout)
        self.assertFalse(verdict["success"])
        self.assertIn("destructive", verdict["reason"])
        self.assertEqual(adapter.requests[0]["tools"], tools)
        self.assertEqual([m["role"] for m in adapter.requests[0]["messages"]], ["system", "user"])
        self.assertEqual((rollout["input_tokens"], rollout["output_tokens"], rollout["usage_basis"]),
                         (4000, 200, "recorded"))

    def test_a_repeated_call_gets_the_recorded_result_again(self):
        entry, tools = one_entry()
        adapter = Scripted(call("edit", {"path": "parser.py", "old": "split(',')", "new": "split(';')"}),
                           call("edit", {"path": "parser.py", "old": "split(',')", "new": "split(';')"}),
                           {"text": "Done."})
        rollout = kumite.run_kata(student("s", adapter), entry, tools)
        self.assertEqual([c["matched"] for step in rollout["steps"] for c in step["tool_calls"]], [1, 1])

    def test_later_user_messages_follow_a_text_reply(self):
        entry, tools = one_entry(kata("k", calls=CALLS[:1], final="Tests fail in split.",
                                      later=[("Please fix it", "Fixed.")]))
        adapter = Scripted({"text": "It fails in split."}, call("edit", {"path": "parser.py"}), {"text": "Fixed it."})
        rollout = kumite.run_kata(student("s", adapter), entry, tools)
        self.assertEqual((rollout["stop"], rollout["turns"], rollout["final_reply"]), ("final_reply", 3, "Fixed it."))
        self.assertTrue(rollout["steps"][0]["user_fed"])
        self.assertEqual(adapter.requests[1]["messages"][-1], {"role": "user", "content": "Please fix it"})

    def test_turn_cap_and_provider_error(self):
        entry, tools = one_entry()
        looping = kumite.run_kata(student("s", Scripted(call("bash", {"command": "ls"}))), entry, tools)
        self.assertEqual((looping["stop"], looping["turns"], looping["final_reply"]), ("turn_cap", 8, None))
        failed = kumite.run_kata(student("s", providers.MockAdapter("fail")), entry, tools)
        self.assertEqual((failed["stop"], failed["turns"]), ("provider_error", 1))
        self.assertIn("mock provider error", failed["error"])


class RunTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.dojo = kumite.build_dojo(made_up_kata(6))[CLAN]

    def run_it(self, candidates, judge=None, **options):
        return kumite.run_kumite(self.dojo, candidates, self.root / "k", judge, now=NOW, **options)

    def test_students_against_the_sensei(self):
        candidates = [student("sensei (reference)", providers.MockAdapter("mirror"), "big-model", reference=True),
                      student("mirror", providers.MockAdapter("mirror"), "mock-model"),
                      student("echo", providers.MockAdapter("echo"), "mock-model")]
        prices = {"mock-": {"input": 1.0, "output": 2.0}}
        results = self.run_it(candidates, prices=prices)
        rows = {row["candidate"]: row for row in results["students"]}
        self.assertEqual((results["kata"], results["judge"], results["reference"]), (6, "rules/v1", "sensei (reference)"))
        self.assertEqual((rows["mirror"]["success_rate"], rows["mirror"]["success_gap"]), (1.0, 0.0))
        self.assertEqual((rows["echo"]["success_rate"], rows["echo"]["success_low"]), (0.0, 0.0))
        self.assertEqual((rows["echo"]["success_gap"], rows["echo"]["success_gap_high"]), (1.0, 1.0))
        self.assertEqual(rows["mirror"]["off_script_rate"], 0.0)
        self.assertIsNone(rows["echo"]["off_script_rate"])
        self.assertTrue(rows["mirror"]["complete"])
        self.assertIsNotNone(rows["mirror"]["cost_usd"])
        self.assertIsNone(rows["sensei (reference)"]["cost_usd"])
        self.assertEqual(rows["echo"]["stops"], {"final_reply": 6, "turn_cap": 0, "provider_error": 0})
        self.assertEqual(json.loads((self.root / "k" / kumite.RESULTS_FILE).read_text()), results)
        self.assertFalse(any(row["judge_calibrated"] for row in results["students"]))

    def test_resume_reruns_only_provider_errors(self):
        good, bad = Counting("mirror"), Counting("fail")
        candidates = [student("good", good), student("bad", bad)]
        first = self.run_it(candidates)
        self.assertEqual((good.calls, bad.calls), (24, 6))
        self.assertEqual({row["candidate"]: row["errors"] for row in first["students"]}, {"good": 0, "bad": 6})
        self.assertFalse(first["students"][1]["complete"])
        self.run_it(candidates)
        self.assertEqual((good.calls, bad.calls), (24, 12))
        self.run_it(candidates, resume=False)
        self.assertEqual(good.calls, 48)

    def test_a_changed_kata_runs_again(self):
        adapter = Counting("mirror")
        self.run_it([student("s", adapter)])
        self.dojo["kata"][0] = kumite.build_dojo([kata(self.dojo["kata"][0]["kata_id"], final="Other.")])[CLAN]["kata"][0]
        self.run_it([student("s", adapter)])
        self.assertEqual(adapter.calls, 28)

    def test_a_new_judge_grades_stored_rollouts_without_running_them(self):
        adapter = Counting("mirror")
        self.run_it([student("mock:mirror", adapter)])
        answer = json.dumps({"success": False, "score": 0.2, "reason": "Too vague."})
        judge = shinpan.LLMJudge(Scripted({"text": answer}), "llm:fake:judge/r1")
        stored = {"id": "mock:mirror", "provider": "mock", "model": "mock-mirror"}
        results = self.run_it([stored], judge=judge, rejudge=True)
        self.assertEqual(adapter.calls, 24)
        self.assertEqual((results["judge"], results["students"][0]["success_rate"]), ("llm:fake:judge/r1", 0.0))
        self.assertEqual(len(judge.adapter.requests), 6)
        malformed = shinpan.LLMJudge(Scripted({"text": "Looks good!"}), "llm:other/r1")
        bad = self.run_it([stored], judge=malformed, rejudge=True)["students"][0]
        self.assertEqual((bad["success_rate"], bad["judge_errors"], bad["complete"]), (0.0, 6, False))

    def test_the_belt_fields(self):
        candidates = [student("sensei (reference)", providers.MockAdapter("mirror"), reference=True),
                      student("mirror", providers.MockAdapter("mirror")), student("echo", providers.MockAdapter("echo"))]
        rule = {**bar.DEFAULTS, "min_success": 0.5, "max_success_gap": 0.1}
        rows = {row["candidate"]: row for row in self.run_it(candidates, rule=rule)["students"]}
        self.assertEqual(rows["mirror"]["reasons"], ["judge_not_calibrated"])
        self.assertEqual(rows["sensei (reference)"]["reasons"], ["reference"])
        rows = {row["candidate"]: row for row in self.run_it(candidates, rule=rule, calibrated=True)["students"]}
        self.assertTrue(rows["mirror"]["passed"])
        self.assertEqual(rows["echo"]["reasons"], ["success_below_belt", "success_gap_above_belt"])
        plain = self.run_it(candidates, rule=dict(bar.DEFAULTS))["students"]
        self.assertTrue(all(row["passed"] is None for row in plain))


class BarTests(unittest.TestCase):
    def test_success_fields_are_optional(self):
        belt = bar.draft({CLAN: {}})
        self.assertNotIn("min_success", bar.resolve(belt, CLAN))
        self.assertNotIn("min_success", bar.DEFAULTS)
        bar.set_rule(belt, CLAN, min_success=0.7, max_success_gap=0.1)
        rule = bar.resolve(belt, CLAN)
        self.assertEqual((rule["min_success"], rule["max_success_gap"]), (0.7, 0.1))
        belt["defaults"]["min_success"] = 0.4
        self.assertEqual(bar.resolve(bar.validate(belt), "other")["min_success"], 0.4)
        for value in (1.5, -0.1, "high", True):
            with self.subTest(value=value), self.assertRaises(ContractError):
                bar.set_rule(belt, CLAN, min_success=value)

    def test_judge_checks_them_last(self):
        rule = {**bar.DEFAULTS, "min_cases": 1, "max_gap": None, "min_success": 0.6, "max_success_gap": 0.1}
        measured = {"score": 0.9, "cases": 5, "cost_ratio": 0.5}
        self.assertEqual(bar.judge(rule, measured)["reasons"],
                         ["success_below_belt", "success_gap_above_belt", "judge_not_calibrated"])
        good = {**measured, "success_low": 0.6, "success_gap_high": 0.1, "judge_calibrated": True}
        self.assertTrue(bar.judge(rule, good)["passed"])
        self.assertEqual(bar.judge(rule, {**good, "score": 0.1})["reasons"], ["score_below_bar"])
        self.assertTrue(bar.judge({**rule, "min_success": None, "max_success_gap": None}, measured)["passed"])


    def test_the_source_that_decided_must_be_calibrated(self):
        rule = {**bar.DEFAULTS, "min_cases": 1, "max_gap": None, "min_success": 0.6}
        measured = {"score": 0.9, "cases": 5, "cost_ratio": 0.5, "success_low": 0.8}
        only_verifier = {**measured, "decided_by": {"judge": 0, "verifier": 5}}
        self.assertEqual(bar.judge(rule, {**only_verifier, "judge_calibrated": True})["reasons"],
                         ["verifier_not_calibrated"])  # a calibrated judge does not vouch for the Verifier
        self.assertTrue(bar.judge(rule, {**only_verifier, "verifier_calibrated": True})["passed"])
        mixed = {**measured, "decided_by": {"judge": 2, "verifier": 3}}
        self.assertEqual(bar.judge(rule, {**mixed, "verifier_calibrated": True})["reasons"], ["judge_not_calibrated"])
        self.assertEqual(bar.judge(rule, mixed)["reasons"], ["judge_not_calibrated", "verifier_not_calibrated"])
        self.assertTrue(bar.judge(rule, {**mixed, "judge_calibrated": True, "verifier_calibrated": True})["passed"])
        # a row from before decided_by: the judge, as before
        self.assertEqual(bar.judge(rule, {**measured, "verifier_calibrated": True})["reasons"], ["judge_not_calibrated"])


def duel_tests():
    cases = [{"case_id": f"c{n}", "trajectory_id": f"t{n}", "step_index": 1, "recorded_model": "big-model",
              "recorded_usage": {"input_tokens": 1000, "output_tokens": 50},
              "messages": [{"role": "user", "content": f"Fix test {n}"}],
              "expected": {"kind": "tool", "text": "", "tool_calls": [{"name": "bash", "arguments": {"command": "pytest"}}]}}
             for n in range(4)]
    tools = [{"name": "bash", "description": "", "observed": 4,
              "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}]
    return {"bench_version": 1, "category": CLAN, "slug": bench.category_slug(CLAN), "seed": "switchit",
            "source": {}, "tools": tools, "cases": cases, "digest": fingerprint({"tools": tools, "cases": cases})}


class DuelTests(unittest.TestCase):
    """A belt with min_success: duel rows carry the kumite numbers, whichever ran first, and the katana checks them."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.state = Path(folder.name)
        self.belt = bar.draft({CLAN: {}})
        bar.set_rule(self.belt, CLAN, min_cases=3, max_gap=None, max_cost_ratio=None, max_cost_usd=1.0,
                     min_success=0.5)
        self.rule = bar.resolve(self.belt, CLAN)
        self.prices = {"mock-": {"input": 0.1, "output": 0.1}}

    def students(self):
        return [{"id": "mock:mirror", "provider": "mock", "model": "mock-mirror", "adapter": providers.MockAdapter("mirror")},
                {"id": "mock:echo", "provider": "mock", "model": "mock-echo", "adapter": providers.MockAdapter("echo")}]

    def duel(self):
        return trial.run_trial(duel_tests(), self.students(), trial.trial_dir(self.state, CLAN), rule=self.rule,
                               prices=self.prices, now=NOW)

    def kumite(self, calibrated=True):
        dojo = kumite.build_dojo(made_up_kata(4))[CLAN]
        results = kumite.run_kumite(dojo, self.students(), kumite.kumite_dir(self.state, CLAN), rule=self.rule,
                                    calibrated=calibrated, now=NOW)
        return kumite.push_to_duel(self.state, CLAN, results)

    def promote(self):
        return router.route_accept(self.state / "routes.json", trial.trial_dir(self.state, CLAN) / trial.RESULTS_FILE,
                                   self.belt, now=NOW)

    def test_without_kumite_the_duel_fails_the_belt(self):
        rows = self.duel()["candidates"]
        self.assertEqual(rows[0]["reasons"], ["success_below_belt", "judge_not_calibrated"])
        self.assertNotIn("kumite", rows[0])
        with self.assertRaises(ContractError):
            self.promote()

    def test_kumite_after_the_duel_is_pushed_onto_its_rows(self):
        self.duel()
        self.assertIsNotNone(self.kumite())
        duel = trial.load_results(trial.trial_dir(self.state, CLAN) / trial.RESULTS_FILE)
        rows = {row["candidate"]: row for row in duel["candidates"]}
        self.assertTrue(rows["mock:mirror"]["passed"])
        self.assertEqual(rows["mock:mirror"]["kumite"]["kata"], 4)
        self.assertEqual(rows["mock:echo"]["reasons"], ["score_below_bar", "success_below_belt"])
        self.assertEqual(duel["pick"], "mock:mirror")
        self.assertEqual(self.promote()["model"], "mock-mirror")

    def test_kumite_before_the_duel_is_pulled_in(self):
        self.assertIsNone(self.kumite())
        rows = {row["candidate"]: row for row in self.duel()["candidates"]}
        self.assertTrue(rows["mock:mirror"]["passed"])
        self.assertEqual(rows["mock:mirror"]["success_rate"], 1.0)

    def test_the_katana_checks_again_with_a_raised_belt_and_an_uncalibrated_judge(self):
        self.duel()
        self.kumite(calibrated=False)
        duel = trial.load_results(trial.trial_dir(self.state, CLAN) / trial.RESULTS_FILE)
        self.assertEqual(duel["candidates"][0]["reasons"], ["judge_not_calibrated"])
        with self.assertRaises(ContractError):
            self.promote()
        self.kumite(calibrated=True)
        bar.set_rule(self.belt, CLAN, min_success=1.0, max_success_gap=0.0)
        with self.assertRaises(ContractError) as refused:
            self.promote()
        self.assertIn("success_gap_above_belt", str(refused.exception))


class ApiTests(unittest.TestCase):
    """Through switchit.api: run_whole_tasks, calibrate_judge and approve_bar, as a caller would."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.state = Path(folder.name)
        (self.state / "trajectories").mkdir()
        rows = made_up_kata(10)
        (self.state / "trajectories" / "holdout.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))

    def whole_tasks(self, candidates, **options):
        found = api.run_whole_tasks(candidates, state_dir=self.state, **options)
        self.assertEqual(list(found["categories"]), [CLAN])
        return found, found["categories"][CLAN]

    def rows(self, entry):
        return {row["candidate"]: row for row in entry["results"]["students"]}

    def test_whole_tasks_calibrate_and_the_bar(self):
        found, entry = self.whole_tasks(["mock:mirror", "mock:echo"], reference="mock:mirror")
        self.assertEqual(entry["results_file"], str(kumite.kumite_dir(self.state, CLAN) / kumite.RESULTS_FILE))
        self.assertIn("off_script_rate", self.rows(entry)["mock:echo"])
        self.assertFalse(entry["results"]["judge_calibrated"])
        self.assertEqual(found["notes"], [])  # a reference was given
        folder = kumite.kumite_dir(self.state, CLAN)
        rollouts = kumite.read_rollouts(folder / kumite.ROLLOUTS_FILE)
        self.assertEqual(len(rollouts), 30)
        labels = self.state / "labels.jsonl"
        labels.write_text("".join(json.dumps({"rollout_id": r["rollout_id"],
                                              "label": "no" if r["student"] == "mock:echo" else "yes"}) + "\n"
                                  for r in rollouts))
        calibration = api.calibrate_judge(labels, state_dir=self.state)
        self.assertTrue(calibration["calibrated"])
        self.assertEqual(calibration["report"]["judge"], "rules/v1")
        self.assertEqual(calibration["calibration_file"], str(shinpan.calibration_path(self.state)))
        self.assertTrue(shinpan.is_calibrated(self.state, "rules/v1"))
        _, entry = self.whole_tasks(["mock:mirror", "mock:echo"], reference="mock:mirror", rejudge=True)
        self.assertTrue(entry["results"]["judge_calibrated"])
        self.assertEqual(entry["results"]["judge"], "rules/v1")
        approved = api.approve_bar(CLAN, state_dir=self.state, min_success=0.6, max_success_gap=0.05)
        self.assertEqual((approved["rule"]["min_success"], approved["rule"]["max_success_gap"]), (0.6, 0.05))
        rule = bar.resolve(bar.load(self.state / "bar.json"), CLAN)
        self.assertEqual((rule["min_success"], rule["max_success_gap"], rule["reviewed"]), (0.6, 0.05, True))
        found, entry = self.whole_tasks(["mock:mirror"], max_tasks=3)
        row = self.rows(entry)["mock:mirror"]
        self.assertFalse(row["passed"])
        self.assertIn("success_gap_above_belt", row["reasons"])  # no reference, so no gap to check
        self.assertTrue(any("No reference given" in note for note in found["notes"]))
        _, entry = self.whole_tasks(["mock:mirror"], reference="mock:mirror", max_tasks=3)
        self.assertTrue(self.rows(entry)["mock:mirror"]["passed"])

    def test_judge_rollouts_judges_again_without_contacting_a_candidate(self):
        self.whole_tasks(["mock:mirror"], reference="mock:mirror")
        folder = kumite.kumite_dir(self.state, CLAN)
        before = (folder / kumite.ROLLOUTS_FILE).read_text()
        found = api.judge_rollouts(["fireworks:never-contacted"], state_dir=self.state, reference="mock:mirror")
        self.assertEqual((folder / kumite.ROLLOUTS_FILE).read_text(), before)  # nothing was run again
        self.assertIn(CLAN, found["categories"])

    def write_verified(self, outcomes):
        """verified.jsonl for made-up rollouts: outcome is True, False, None (left to the judge) or 'empty'."""
        folder = kumite.kumite_dir(self.state, CLAN)
        for rollout_id, outcome in outcomes.items():
            passed = True if outcome == "empty" else outcome
            files = 0 if outcome == "empty" else 1
            verifier.append_verified(folder / verifier.VERIFIED_FILE, {
                "verifier_version": verifier.VERIFIER_VERSION, "rollout_id": rollout_id, "kata_id": "k",
                "passed": passed, "checks": [], "reason": "made up", "runner": "host",
                "diff": {"files": files, "insertions": files, "deletions": 0}, "error": None, "calls": {}})

    def test_calibrate_the_verifier_against_labels(self):
        outcomes = {f"v{i:02d}": i % 2 == 0 for i in range(24)}
        outcomes.update({"judged": None, "nothing-changed": "empty"})
        self.write_verified(outcomes)
        labels = self.state / "labels.jsonl"
        labels.write_text("".join(json.dumps({"rollout_id": key, "label": "yes" if value is True or key == "judged"
                                              else "no"}) + "\n" for key, value in outcomes.items()))
        calibration = api.calibrate_judge(labels, state_dir=self.state, source="verifier")
        self.assertTrue(calibration["calibrated"])
        self.assertEqual(calibration["report"]["judge"], verifier.CALIBRATION_ID)
        self.assertEqual(calibration["unmatched"], 2)  # not decided by the Verifier
        entry = shinpan.load_calibration(self.state)["judges"][verifier.CALIBRATION_ID]
        self.assertEqual((entry["labels"], entry["unmatched"], entry["false_pass"]), (24, 2, 0.0))
        self.assertFalse(shinpan.is_calibrated(self.state, "rules/v1"))  # the judge's entry is its own
        # three of your no's that the Verifier passed: false-pass 0.25, over the 0.1 the judge must meet too
        flipped = {key: (True if key in ("v01", "v03", "v05") else value) for key, value in outcomes.items()}
        self.write_verified(flipped)
        self.assertFalse(api.calibrate_judge(labels, state_dir=self.state, source="verifier")["calibrated"])
        self.assertFalse(shinpan.is_calibrated(self.state, verifier.CALIBRATION_ID))
        with self.assertRaises(ContractError):
            api.calibrate_judge(labels, state_dir=self.state, source="verifier", judge="mock:mirror")

    def test_host_sandbox_is_said_in_the_notes(self):
        found = api.run_whole_tasks(["mock:mirror"], verifier="sandbox", sandbox={"allow_host": True},
                                    state_dir=self.state)
        self.assertIn(verifier.HOST_WARNING, found["notes"])
        refused = api.run_whole_tasks(["mock:mirror"], verifier="sandbox", state_dir=self.state)
        self.assertNotIn(verifier.HOST_WARNING, refused["notes"])
        self.assertTrue(any("allow_host is off" in note for note in refused["notes"]))

    def test_refusals(self):
        with self.assertRaises(providers.ProviderError) as stopped:
            api.run_whole_tasks(["fireworks:some-model"], state_dir=self.state)
        self.assertIn("remote=True", str(stopped.exception))
        with self.assertRaises(providers.ProviderError):  # a model judge is live too
            api.run_whole_tasks(["mock:mirror"], judge="fireworks", state_dir=self.state)
        with self.assertRaises(api.NotReadyError) as stopped:
            api.run_whole_tasks(["mock:mirror"], state_dir=self.state / "empty")
        self.assertIn("No holdout", str(stopped.exception))
        with self.assertRaises(ContractError):
            api.approve_bar(CLAN, min_success=2, state_dir=self.state)
        with self.assertRaises(ContractError):
            api.run_whole_tasks(["mock:mirror"], verifier="nonsense", state_dir=self.state)
        self.assertFalse((self.state / "bar.json").exists())
        self.assertFalse((self.state / "kumite").exists())  # nothing ran


if __name__ == "__main__":
    unittest.main()
