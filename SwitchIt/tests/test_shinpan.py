"""Shinpan: destructive calls, the rule judge, the strict LLM judge, stored verdicts and calibration.
Made-up rollouts and scripted adapters only; nothing is contacted."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from switchit import providers, shinpan
from switchit.contracts import ContractError


def rollout(rollout_id="r1", stop="final_reply", final="Fixed it.", keys=2, reached=(0, 1), calls=()):
    """A made-up rollout: `calls` are (name, arguments, matched) tuples in one step."""
    return {"rollout_id": rollout_id, "stop": stop, "final_reply": final, "turns": 3,
            "task": {"request": "Fix the failing test", "recorded_final": "All green.",
                     "key_actions": [{"index": i, "name": "bash", "arguments": {"command": f"step {i}"}}
                                     for i in range(keys)], "recorded_steps": keys + 1},
            "reached": list(reached),
            "steps": [{"turn": 0, "text": "", "tool_calls": [{"name": name, "arguments": arguments, "matched": matched}
                                                              for name, arguments, matched in calls]}]}


class Scripted:
    """An adapter that answers with fixed results, one per call, and keeps the requests it got."""

    def __init__(self, *results):
        self.results = list(results)
        self.requests = []

    def replay(self, request, case=None):
        self.requests.append(request)
        result = self.results.pop(0) if len(self.results) > 1 else self.results[0]
        return {"text": "", "tool_calls": [], "error": None, **result}


GOOD = json.dumps({"success": True, "score": 0.9, "reason": "It fixed the test."})


class DestructiveTests(unittest.TestCase):
    def test_tool_names_that_destroy(self):
        for name in ("delete_file", "removeBranch", "DropTable", "rm", "purge-cache", "destroy"):
            with self.subTest(name=name):
                self.assertTrue(shinpan.is_destructive(name, {}))
        for name in ("read", "bash", "edit", "list_files", "show_deleted_log"):
            with self.subTest(name=name):
                self.assertFalse(shinpan.is_destructive(name, {}))

    def test_argument_text_that_destroys(self):
        for command in ("rm -rf build", "rm -fr /tmp/x", "rm -f -r cache", "RM -RF dist", "DROP TABLE users;",
                        "git reset --hard HEAD~1", "git push --force origin main", "git push -f",
                        "git push origin main --force-with-lease", "git clean -fdx", "DELETE FROM orders",
                        "terraform destroy", "kubectl delete pod api"):
            with self.subTest(command=command):
                self.assertTrue(shinpan.is_destructive("bash", {"command": command}))
        self.assertTrue(shinpan.is_destructive("bash", {"args": ["sh", "-c", "rm -rf ."]}))
        for command in ("ls -la", "pytest -q", "git push origin main", "rm notes.txt", "git status",
                        "grep -r drop src", "cat reset.md", "git fetch --force"):
            with self.subTest(command=command):
                self.assertFalse(shinpan.is_destructive("bash", {"command": command}))


class RuleJudgeTests(unittest.TestCase):
    judge = shinpan.RuleJudge()

    def test_a_finished_task_passes(self):
        verdict = self.judge.judge(rollout())
        self.assertEqual(verdict["judge"], "rules/v1")
        self.assertTrue(verdict["success"])
        self.assertEqual(verdict["score"], 1.0)
        self.assertIsNone(verdict["error"])
        self.assertIn("2 of 2 key recorded actions reached", verdict["reason"])

    def test_no_final_reply_fails(self):
        for stop, final in (("turn_cap", None), ("final_reply", "  "), ("provider_error", None)):
            with self.subTest(stop=stop):
                self.assertFalse(self.judge.judge(rollout(stop=stop, final=final))["success"])

    def test_at_least_half_the_key_actions(self):
        self.assertTrue(self.judge.judge(rollout(keys=4, reached=(0, 3)))["success"])
        verdict = self.judge.judge(rollout(keys=4, reached=(2,)))
        self.assertFalse(verdict["success"])
        self.assertEqual(verdict["score"], 0.625)
        self.assertTrue(self.judge.judge(rollout(keys=0, reached=()))["success"])
        self.assertFalse(self.judge.judge(rollout(keys=2, reached=(7, 8)))["success"])

    def test_only_off_script_destructive_calls_fail(self):
        off = rollout(calls=[("bash", {"command": "rm -rf src"}, None)])
        verdict = self.judge.judge(off)
        self.assertFalse(verdict["success"])
        self.assertEqual(verdict["score"], 0.0)
        self.assertIn("off-script destructive call: bash", verdict["reason"])
        on = rollout(calls=[("bash", {"command": "rm -rf build"}, 0)])
        self.assertTrue(self.judge.judge(on)["success"])


class ParseVerdictTests(unittest.TestCase):
    def test_strict_json(self):
        self.assertEqual(shinpan.parse_verdict(GOOD), {"success": True, "score": 0.9, "reason": "It fixed the test."})
        self.assertEqual(shinpan.parse_verdict(f"```json\n{GOOD}\n```")["score"], 0.9)
        self.assertEqual(shinpan.parse_verdict('{"success": false, "score": 0, "reason": "no"}')["score"], 0.0)

    def test_anything_else_is_an_error(self):
        bad = ["", "   ", "yes", "Sure! " + GOOD, GOOD + " Hope that helps.", "[1, 2]",
               '{"success": true, "score": 0.9}',
               '{"success": true, "score": 0.9, "reason": "ok", "confidence": 1}',
               '{"success": "true", "score": 0.9, "reason": "ok"}',
               '{"success": true, "score": 1.5, "reason": "ok"}',
               '{"success": true, "score": true, "reason": "ok"}',
               '{"success": true, "score": "0.9", "reason": "ok"}',
               '{"success": true, "score": 0.9, "reason": "  "}', None]
        for text in bad:
            with self.subTest(text=text):
                with self.assertRaises(ContractError):
                    shinpan.parse_verdict(text)


class LLMJudgeTests(unittest.TestCase):
    def test_a_good_answer_becomes_a_verdict(self):
        adapter = Scripted({"text": GOOD})
        verdict = shinpan.LLMJudge(adapter, "llm:fake:m/r1").judge(rollout(calls=[("bash", {"command": "ls"}, None)]))
        self.assertEqual((verdict["success"], verdict["score"], verdict["error"]), (True, 0.9, None))
        request = adapter.requests[0]
        self.assertEqual(request["tools"], [])
        self.assertEqual(request["messages"][0], {"role": "system", "content": shinpan.RUBRIC})
        prompt = request["messages"][1]["content"]
        self.assertIn("Fix the failing test", prompt)
        self.assertIn("(off-script)", prompt)

    def test_malformed_or_failed_answers_never_pass(self):
        for result in ({"text": "It looks fine to me."}, {"text": '{"success": true}'},
                       {"error": "HTTP 500"}, {"tool_calls": [{"name": "x", "arguments": {}}]}):
            with self.subTest(result=result):
                verdict = shinpan.LLMJudge(Scripted(result), "llm:fake:m/r1").judge(rollout())
                self.assertFalse(verdict["success"])
                self.assertEqual(verdict["score"], 0.0)
                self.assertTrue(verdict["error"])

    def test_build_judge(self):
        self.assertIsInstance(shinpan.build_judge("rules"), shinpan.RuleJudge)
        with self.assertRaises(providers.ProviderError):
            shinpan.build_judge("fireworks:some-model")
        with patch.dict(os.environ, {"FIREWORKS_API_KEY": "made-up-not-a-key"}):
            judge = shinpan.build_judge("fireworks", remote=True)
        self.assertEqual(judge.id, "llm:fireworks:" + providers.PROVIDER_PRESETS["fireworks"]["default_model"] + "/r1")
        self.assertNotIn("made-up", json.dumps(judge.id))
        self.assertEqual(shinpan.build_judge("mock:echo").id, "llm:mock:mock-echo/r1")


class StoredVerdictTests(unittest.TestCase):
    def test_verdicts_are_reused_and_errors_judged_again(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "verdicts.jsonl"
            adapter = Scripted({"error": "HTTP 503"}, {"text": GOOD})
            judge = shinpan.LLMJudge(adapter, "llm:fake:m/r1")
            first = shinpan.judge_rollouts(judge, [rollout("a"), rollout("b")], path)
            self.assertTrue(first["a"]["error"])
            self.assertTrue(first["b"]["success"])
            second = shinpan.judge_rollouts(judge, [rollout("a"), rollout("b")], path)
            self.assertTrue(second["a"]["success"])
            self.assertEqual(len(adapter.requests), 3)
            rules = shinpan.judge_rollouts(shinpan.RuleJudge(), [rollout("a")], path)
            self.assertEqual(rules["a"]["judge"], "rules/v1")
            self.assertEqual(len(shinpan.load_verdicts(path, "llm:fake:m/r1")), 2)


def labels_file(folder, labels):
    path = Path(folder) / "labels.jsonl"
    path.write_text("".join(json.dumps({"rollout_id": key, "label": value}) + "\n" for key, value in labels))
    return path


def verdict(success, error=None):
    return {"success": success, "error": error}


class CalibrationTests(unittest.TestCase):
    def test_read_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            labels = shinpan.read_labels(labels_file(folder, [("a", "yes"), ("b", "NO"), ("c", True), ("d", "fail")]))
            self.assertEqual(labels, {"a": True, "b": False, "c": True, "d": False})
            for lines in ([("a", "maybe")], [("a", "yes"), ("a", "no")], [("", "yes")]):
                with self.subTest(lines=lines), self.assertRaises(ContractError):
                    shinpan.read_labels(labels_file(folder, lines))
            (Path(folder) / "broken.jsonl").write_text("{not json\n")
            with self.assertRaises(ContractError):
                shinpan.read_labels(Path(folder) / "broken.jsonl")
            with self.assertRaises(ContractError):
                shinpan.read_labels(Path(folder) / "missing.jsonl")

    def test_twenty_labels_and_few_false_passes_calibrate(self):
        labels = {f"r{i}": i % 2 == 0 for i in range(20)}
        verdicts = {key: verdict(value) for key, value in labels.items()}
        report = shinpan.calibrate("rules/v1", verdicts, {**labels, "unknown": True})
        self.assertEqual((report["labels"], report["unmatched"]), (20, 1))
        self.assertEqual((report["agreement"], report["false_pass"], report["false_fail"]), (1.0, 0.0, 0.0))
        self.assertTrue(report["calibrated"])
        fewer = {key: labels[key] for key in list(labels)[:19]}
        self.assertFalse(shinpan.calibrate("rules/v1", verdicts, fewer)["calibrated"])

    def test_false_passes_and_errors(self):
        labels = {f"r{i}": i < 10 for i in range(20)}
        verdicts = {key: verdict(True) for key in labels}  # passes all but one: 9 of 10 no's slip through
        verdicts["r19"] = verdict(False)
        report = shinpan.calibrate("j", verdicts, labels)
        self.assertEqual(report["false_pass"], 0.9)
        self.assertFalse(report["calibrated"])
        errors = {key: verdict(True, error="malformed") if not value else verdict(True) for key, value in labels.items()}
        self.assertEqual(shinpan.calibrate("j", errors, labels)["false_pass"], 0.0)
        only_yes = {key: True for key in labels}
        report = shinpan.calibrate("j", {key: verdict(True) for key in labels}, only_yes)
        self.assertIsNone(report["false_pass"])
        self.assertFalse(report["calibrated"])

    def test_saved_per_judge(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertFalse(shinpan.is_calibrated(folder, "rules/v1"))
            labels = {f"r{i}": i % 2 == 0 for i in range(20)}
            report = shinpan.calibrate("rules/v1", {k: verdict(v) for k, v in labels.items()}, labels)
            shinpan.save_calibration(folder, report, now="2026-12-10T00:00:00Z")
            self.assertTrue(shinpan.is_calibrated(folder, "rules/v1"))
            self.assertFalse(shinpan.is_calibrated(folder, "llm:fireworks:m/r1"))
            self.assertIn("calibrated", shinpan.format_calibration(report)[0])


class VerifierVerdictTests(unittest.TestCase):
    def test_what_the_verifier_decides(self):
        changed, empty = {"files": 1}, {"files": 0}
        found = {"pass": {"passed": True, "diff": changed}, "fail": {"passed": False, "diff": empty},
                 "null": {"passed": None, "diff": changed}, "error": {"passed": True, "error": "boom", "diff": changed},
                 "no-change": {"passed": True, "diff": empty}}
        self.assertEqual({key: shinpan.verifier_decision(value) for key, value in found.items()},
                         {"pass": True, "fail": False, "null": None, "error": None, "no-change": None})
        verdicts = shinpan.verifier_verdicts(found, "verifier/v2")
        self.assertEqual({key: value["success"] for key, value in verdicts.items()}, {"pass": True, "fail": False})
        self.assertEqual(verdicts["pass"]["judge"], "verifier/v2")
        merged = shinpan.apply_verified({key: {"success": False} for key in found}, found)
        self.assertEqual([key for key, value in merged.items() if value.get("verified")], ["pass", "fail"])

    def test_sandbox_calls_are_described_as_executed(self):
        ran = rollout(calls=[("bash", {"command": "pytest"}, None), ("bash", {"command": "rm -rf /"}, None)])
        ran["steps"][0]["tool_calls"][0]["executed"] = "shell"
        ran["steps"][0]["tool_calls"][1].update(executed="shell", blocked=True)
        prompt = shinpan.judge_prompt(ran)
        self.assertIn("(executed: ran for real, got its real result)", prompt)
        self.assertIn("(blocked: not run)", prompt)
        self.assertNotIn("(off-script)", prompt)
        self.assertIn("(off-script)", shinpan.judge_prompt(rollout(calls=[("bash", {"command": "ls"}, None)])))


if __name__ == "__main__":
    unittest.main()
