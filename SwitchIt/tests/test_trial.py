"""Fledge: candidates, running, resume, cost and the results table, on made-up tests in temp folders."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from switchit import bar, bench, providers, trial
from switchit.contracts import ContractError, fingerprint

NOW = "2026-12-09T10:00:00Z"
FAKE_KEY = "sk-made-up-not-a-real-key-0000"
CATEGORY = "pytest + failing + .py"
ROW_KEYS = ("candidate", "provider", "model", "cases", "errors", "score", "tool_cases", "tool_score",
            "text_cases", "text_score", "same_action_rate", "input_tokens", "output_tokens", "usage_basis",
            "cost_usd", "cost_ratio", "median_latency_ms", "complete", "passed", "reasons",
            "score_low", "gap", "gap_high")
SUMMARY_KEYS = ("cases", "errors", "score", "tool_cases", "tool_score", "text_cases", "text_score",
                "same_action_rate")
PRICES = {"small-model": {"input": 1.0, "output": 2.0}, "big-model": {"input": 3.0, "output": 15.0}}
CHEAP = {**PRICES, "mock-": {"input": 0.1, "output": 0.1}}


def tool_case(case_id, user, name, arguments, model="big-model", usage=None):
    return {"case_id": case_id, "trajectory_id": f"made-up:{case_id}", "step_index": 1,
            "recorded_model": model, "recorded_usage": usage,
            "messages": [{"role": "user", "content": user}],
            "expected": {"kind": "tool", "text": "", "tool_calls": [{"name": name, "arguments": arguments}]}}


def text_case(case_id, user, text, model="big-model", usage=None):
    return {"case_id": case_id, "trajectory_id": f"made-up:{case_id}", "step_index": 3,
            "recorded_model": model, "recorded_usage": usage,
            "messages": [{"role": "user", "content": user}],
            "expected": {"kind": "text", "text": text, "tool_calls": []}}


def made_up_tests(cases=None):
    tools = [{"name": "bash", "description": "", "observed": 2,
              "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}},
             {"name": "read", "description": "", "observed": 1,
              "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}]
    if cases is None:
        cases = [
            tool_case("c1", "Fix the failing pytest suite", "bash", {"command": "pytest -q"},
                      usage={"input_tokens": 1000, "output_tokens": 50}),
            tool_case("c2", "Open the helper module", "read", {"path": "a.py"},
                      usage={"input_tokens": 2000, "output_tokens": 30}),
            tool_case("c3", "List the files here", "bash", {"command": "ls"}),
            text_case("c4", "Is it fixed?", "Done.", usage={"input_tokens": 500, "output_tokens": 20}),
            text_case("c5", "Summarise the change", "All tests pass now.", model=None,
                      usage={"input_tokens": 400, "output_tokens": 10}),
        ]
    return {"bench_version": 1, "category": CATEGORY, "slug": bench.category_slug(CATEGORY), "seed": "switchit",
            "source": {"trajectories": 5, "decision_points": len(cases), "skipped": {}},
            "tools": tools, "cases": cases, "digest": fingerprint({"tools": tools, "cases": cases})}


def rule(**changes):
    """A rule for five made-up cases: few cases, a dollar cap, and no reference unless a test sets max_gap."""
    return {**bar.DEFAULTS, "category": CATEGORY, "reviewed": False, "min_cases": 3, "max_gap": None,
            "max_cost_ratio": None, "max_cost_usd": 1.0, **changes}


def mock(candidate_id, mode, model=None):
    return {"id": candidate_id, "provider": "mock", "model": model or f"mock-{mode}",
            "adapter": providers.MockAdapter(mode=mode)}


class FakeAdapter:
    """Mirrors the recorded action with fixed recorded usage; counts calls; can fail or raise on demand."""

    def __init__(self, usage=None, fail=(), raise_after=None, text=None):
        self.calls = 0
        self.usage = usage if usage is not None else {"input_tokens": 1000, "output_tokens": 100,
                                                      "basis": "recorded"}
        self.fail = set(fail)
        self.raise_after = raise_after
        self.text = text

    def replay(self, request, case):
        if self.raise_after is not None and self.calls >= self.raise_after:
            raise providers.ProviderError("made-up provider stopped")
        self.calls += 1
        if case["case_id"] in self.fail:
            return {"text": "", "tool_calls": [], "error": "made-up upstream error", "latency_ms": 3,
                    "usage": {}, "model": "small-model"}
        historical = case["historical"]
        text = self.text if self.text is not None else historical.get("text") or ""
        return {"text": text, "tool_calls": [dict(call) for call in historical.get("tool_calls") or []],
                "error": None, "latency_ms": 5, "usage": dict(self.usage), "model": "small-model"}


def fake(candidate_id="fake:small", model="small-model", **kwargs):
    return {"id": candidate_id, "provider": "fake", "model": model, "adapter": FakeAdapter(**kwargs)}


def read_lines(out_dir):
    return [json.loads(raw) for raw in (Path(out_dir) / "cases.jsonl").read_text(encoding="utf-8").splitlines()]


class TrialCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.out = Path(self._tmp.name) / "trials" / "cat"

    def tearDown(self):
        self._tmp.cleanup()

    def run_trial(self, tests=None, candidates=None, **kwargs):
        kwargs.setdefault("now", NOW)
        if kwargs.get("rule") is not None:
            kwargs.setdefault("prices", CHEAP)
        return trial.run_trial(tests or made_up_tests(), candidates or [mock("mock:mirror", "mirror")],
                               self.out, **kwargs)


class RunTests(TrialCase):
    def test_mirror_scores_high_and_echo_low(self):
        results = self.run_trial(candidates=[mock("mock:mirror", "mirror"), mock("mock:echo", "echo")])
        mirror, echo = results["candidates"]
        self.assertEqual(mirror["tool_score"], 1.0)
        self.assertEqual(mirror["tool_cases"], 3)
        self.assertEqual(mirror["text_cases"], 2)
        self.assertEqual(echo["tool_score"], 0.0)
        self.assertGreater(mirror["score"], echo["score"])
        self.assertEqual(mirror["same_action_rate"], 1.0)

    def test_results_have_every_key_and_match_the_case_lines(self):
        tests_file = Path(self._tmp.name) / "bench" / "t.json"
        results = self.run_trial(candidates=[mock("mock:mirror", "mirror"), mock("mock:echo", "echo")],
                                 tests_file=tests_file)
        self.assertEqual(list(results), ["trial_version", "category", "slug", "tests", "bar", "prices_given",
                                         "recorded", "reference", "candidates", "pick", "finished_at"])
        self.assertEqual(results["tests"], {"file": str(tests_file.resolve()),
                                            "digest": made_up_tests()["digest"], "cases": 5})
        self.assertEqual(results["finished_at"], NOW)
        self.assertEqual(results["slug"], bench.category_slug(CATEGORY))
        self.assertEqual(results["recorded"]["models"], {"big-model": 4, "unknown": 1})
        lines = read_lines(self.out)
        self.assertEqual(len(lines), 10)
        for row in results["candidates"]:
            self.assertEqual(list(row), list(ROW_KEYS))
            mine = [line for line in lines if line["candidate"] == row["candidate"]]
            expected = bench.summarize(mine)
            self.assertEqual({key: row[key] for key in SUMMARY_KEYS}, expected)
        self.assertEqual(json.loads((self.out / "results.json").read_text(encoding="utf-8")), results)

    def test_case_line_keys(self):
        self.run_trial()
        line = read_lines(self.out)[0]
        self.assertEqual(list(line), ["trial_version", "tests_digest", "candidate", "case_id", "kind", "score",
                                      "outcome", "same_action", "error", "input_tokens", "output_tokens",
                                      "usage_basis", "latency_ms", "actual"])
        self.assertEqual(line["actual"], {"text": "MOCK MIRROR: ",
                                          "tool_calls": [{"name": "bash", "arguments": {"command": "pytest -q"}}]})
        self.assertEqual((line["score"], line["outcome"], line["error"]), (1.0, "matched", None))

    def test_long_text_and_error_are_cut(self):
        class Long:
            def replay(self, request, case):
                return {"text": "x" * 2000, "tool_calls": [], "error": "e" * 1000, "usage": {}}
        self.run_trial(candidates=[{"id": "long", "adapter": Long()}])
        line = read_lines(self.out)[0]
        self.assertEqual(len(line["actual"]["text"]), 600)
        self.assertEqual(len(line["error"]), 300)

    def test_error_result_is_scored_and_makes_the_candidate_incomplete(self):
        results = self.run_trial(candidates=[fake(fail={"c2"})], rule=rule(min_score=0.1))
        row = results["candidates"][0]
        self.assertEqual(row["errors"], 1)
        self.assertFalse(row["complete"])
        self.assertFalse(row["passed"])
        self.assertEqual(row["reasons"], ["incomplete"])
        self.assertIsNone(results["pick"])
        error_line = [line for line in read_lines(self.out) if line["case_id"] == "c2"][0]
        self.assertEqual((error_line["score"], error_line["outcome"]), (0.0, "error"))
        self.assertEqual(error_line["error"], "made-up upstream error")

    def test_max_cases_limits_the_run_and_progress_is_called_per_case(self):
        seen = []
        candidate = fake()
        results = self.run_trial(candidates=[candidate], max_cases=2,
                                 progress=lambda *args: seen.append(args))
        self.assertEqual(candidate["adapter"].calls, 2)
        self.assertEqual(results["tests"]["cases"], 2)
        self.assertEqual(results["candidates"][0]["cases"], 2)
        self.assertEqual(seen, [("fake:small", 1, 2), ("fake:small", 2, 2)])

    def test_duplicate_candidates_are_refused(self):
        with self.assertRaises(ContractError):
            self.run_trial(candidates=[fake(), fake()])


class BarTests(TrialCase):
    def test_good_candidate_passes_and_is_picked_bad_one_fails(self):
        results = self.run_trial(candidates=[mock("mock:mirror", "mirror"), mock("mock:echo", "echo")],
                                 rule=rule(min_score=0.8))
        mirror, echo = results["candidates"]
        self.assertTrue(mirror["passed"])
        self.assertEqual(mirror["reasons"], [])
        self.assertFalse(echo["passed"])
        self.assertIn("score_below_bar", echo["reasons"])
        self.assertEqual(results["pick"], "mock:mirror")
        self.assertEqual(results["bar"], rule(min_score=0.8))

    def test_without_a_rule_bar_passed_and_pick_are_null(self):
        results = self.run_trial()
        row = results["candidates"][0]
        self.assertIsNone(results["bar"])
        self.assertIsNone(results["pick"])
        self.assertIsNone(row["passed"])
        self.assertEqual(row["reasons"], [])

    def test_too_few_cases_fails(self):
        results = self.run_trial(rule=rule(min_score=0.1, min_cases=6))
        row = results["candidates"][0]
        self.assertFalse(row["passed"])
        self.assertEqual(row["reasons"], ["too_few_cases"])


class ReferenceTests(TrialCase):
    """The model you use now, re-run on the same tests, is the ceiling a candidate must come close to."""

    def reference(self, mode="mirror"):
        return {**mock("ref:now", mode), "reference": True}

    def test_reference_row_is_the_ceiling_and_never_picked(self):
        results = self.run_trial(candidates=[self.reference(), mock("mock:mirror", "mirror")],
                                 rule=rule(max_gap=0.05))
        ref, mirror = results["candidates"]
        self.assertEqual(results["reference"], "ref:now")
        self.assertTrue(ref["reference"])
        self.assertEqual((ref["passed"], ref["reasons"]), (False, ["reference"]))
        self.assertEqual((mirror["gap"], mirror["gap_high"]), (0.0, 0.0))
        self.assertTrue(mirror["passed"])
        self.assertEqual(results["pick"], "mock:mirror")
        self.assertIn("reference (the ceiling)", trial.format_table(results)[1])

    def test_a_candidate_far_below_the_reference_fails_on_the_gap(self):
        results = self.run_trial(candidates=[self.reference(), mock("mock:echo", "echo")],
                                 rule=rule(min_score=0.0, max_gap=0.05))
        echo = results["candidates"][1]
        self.assertGreater(echo["gap"], 0.05)
        self.assertGreaterEqual(echo["gap_high"], echo["gap"])
        self.assertEqual(echo["reasons"], ["gap_above_bar"])
        self.assertIsNone(results["pick"])

    def test_without_a_reference_a_gap_rule_fails_every_candidate(self):
        results = self.run_trial(rule=rule(max_gap=0.05))
        self.assertEqual(results["candidates"][0]["reasons"], ["no_reference"])
        self.assertIsNone(results["reference"])

    def test_the_low_end_is_below_the_mean_and_repeatable(self):
        one = self.run_trial(candidates=[mock("mock:mirror", "mirror"), mock("mock:echo", "echo")])
        again = self.run_trial(candidates=[mock("mock:mirror", "mirror"), mock("mock:echo", "echo")])
        for row in one["candidates"]:
            self.assertLessEqual(row["score_low"], row["score"])
        self.assertEqual([row["score_low"] for row in one["candidates"]],
                         [row["score_low"] for row in again["candidates"]])

    def test_only_one_reference(self):
        with self.assertRaises(ContractError):
            self.run_trial(candidates=[self.reference(), {**mock("ref:two", "mirror"), "reference": True}])


class CostTests(TrialCase):
    def test_hand_computed_costs(self):
        results = self.run_trial(candidates=[fake()], prices=PRICES)
        row = results["candidates"][0]
        # each case: 1000 in at $1/M + 100 out at $2/M = 0.0012
        self.assertEqual(row["cost_usd"], 0.0012)
        # recorded: c1 0.00375, c2 0.00645, c4 0.0018; c3 has no usage, c5 no model
        self.assertEqual(results["recorded"], {"models": {"big-model": 4, "unknown": 1},
                                               "cost_usd": 0.004, "priced_cases": 3})
        # same three cases: 3 * 0.0012 / 0.012
        self.assertEqual(row["cost_ratio"], 0.3)
        self.assertTrue(results["prices_given"])
        self.assertEqual((row["input_tokens"], row["output_tokens"]), (5000, 500))

    def test_without_prices_costs_are_null(self):
        results = self.run_trial(candidates=[fake()])
        row = results["candidates"][0]
        self.assertIsNone(row["cost_usd"])
        self.assertIsNone(row["cost_ratio"])
        self.assertFalse(results["prices_given"])
        self.assertEqual(results["recorded"]["cost_usd"], None)
        self.assertEqual(results["recorded"]["priced_cases"], 0)

    def test_ratio_limit_without_prices_fails_with_cost_ratio_unknown(self):
        results = self.run_trial(candidates=[fake()], rule=rule(min_score=0.1, max_cost_ratio=1.0, max_cost_usd=None),
                                 prices=None)
        self.assertEqual(results["candidates"][0]["reasons"], ["cost_ratio_unknown"])
        self.assertIsNone(results["pick"])

    def test_pick_prefers_the_cheaper_passing_candidate(self):
        prices = {**PRICES, "dear-model": {"input": 10.0, "output": 30.0}}
        results = self.run_trial(candidates=[fake("fake:dear", model="dear-model"), fake("fake:small")],
                                 prices=prices, rule=rule(min_score=0.8, max_cost_ratio=5.0))
        dear, small = results["candidates"]
        self.assertTrue(dear["passed"] and small["passed"])
        self.assertLess(small["cost_usd"], dear["cost_usd"])
        self.assertEqual(results["pick"], "fake:small")

    def test_error_cases_are_left_out_of_cost(self):
        results = self.run_trial(candidates=[fake(fail={"c1"})], prices=PRICES)
        row = results["candidates"][0]
        self.assertEqual(row["cost_usd"], 0.0012)
        # c2 and c4 only: 2 * 0.0012 / (0.00645 + 0.0018)
        self.assertEqual(row["cost_ratio"], round(0.0024 / 0.00825, 4))


class TokenTests(TrialCase):
    def test_estimates_when_the_adapter_gives_no_counts(self):
        cases = [text_case("t1", "x" * 40, "Done.")]
        results = self.run_trial(tests=made_up_tests(cases), candidates=[fake(usage={}, text="abcdefgh")])
        line = read_lines(self.out)[0]
        self.assertEqual(line["input_tokens"], 10)
        self.assertEqual(line["output_tokens"], 2)
        self.assertEqual(line["usage_basis"], "estimated")
        self.assertEqual(results["candidates"][0]["usage_basis"], "estimated")

    def test_tool_call_json_counts_toward_estimates(self):
        cases = [tool_case("t1", "y" * 8, "bash", {"command": "ls"})]
        self.run_trial(tests=made_up_tests(cases), candidates=[fake(usage={})])
        line = read_lines(self.out)[0]
        call_json = json.dumps([{"name": "bash", "arguments": {"command": "ls"}}], sort_keys=True)
        self.assertEqual(line["input_tokens"], 2)
        self.assertEqual(line["output_tokens"], max(1, (len(call_json) + 3) // 4))

    def test_given_output_tokens_are_kept_and_input_estimated(self):
        cases = [text_case("t1", "x" * 40, "Done.")]
        self.run_trial(tests=made_up_tests(cases), candidates=[mock("mock:mirror", "mirror")])
        line = read_lines(self.out)[0]
        self.assertEqual(line["input_tokens"], 10)
        self.assertEqual(line["output_tokens"], 3)  # MockAdapter: 3 words * 1.3, estimated
        self.assertEqual(line["usage_basis"], "estimated")

    def test_recorded_usage_is_marked_recorded(self):
        results = self.run_trial(candidates=[fake()])
        self.assertTrue(all(line["usage_basis"] == "recorded" for line in read_lines(self.out)))
        self.assertEqual(results["candidates"][0]["usage_basis"], "recorded")

    def test_recorded_basis_needs_both_counts(self):
        self.run_trial(candidates=[fake(usage={"input_tokens": 10, "basis": "recorded"})])
        self.assertTrue(all(line["usage_basis"] == "estimated" for line in read_lines(self.out)))


class ResumeTests(TrialCase):
    def test_second_run_makes_no_calls_and_gives_the_same_results(self):
        first = self.run_trial(candidates=[fake()], prices=PRICES)
        again = fake()
        second = self.run_trial(candidates=[again], prices=PRICES)
        self.assertEqual(again["adapter"].calls, 0)
        self.assertEqual(first, second)
        self.assertEqual(len(read_lines(self.out)), 5)

    def test_interrupted_run_keeps_its_lines_and_the_next_runs_the_rest(self):
        with self.assertRaises(providers.ProviderError):
            self.run_trial(candidates=[fake(raise_after=2)])
        self.assertEqual(len(read_lines(self.out)), 2)
        self.assertFalse((self.out / "results.json").exists())
        rest = fake()
        results = self.run_trial(candidates=[rest])
        self.assertEqual(rest["adapter"].calls, 3)
        self.assertTrue(results["candidates"][0]["complete"])
        self.assertEqual(len(read_lines(self.out)), 5)

    def test_error_lines_run_again(self):
        self.run_trial(candidates=[fake(fail={"c2"})])
        healed = fake()
        results = self.run_trial(candidates=[healed], rule=rule(min_score=0.8))
        self.assertEqual(healed["adapter"].calls, 1)
        row = results["candidates"][0]
        self.assertTrue(row["complete"])
        self.assertTrue(row["passed"])
        self.assertEqual(row["errors"], 0)

    def test_garbage_and_other_digest_lines_are_ignored(self):
        self.out.mkdir(parents=True)
        other = {"trial_version": 1, "tests_digest": "another-digest", "candidate": "fake:small",
                 "case_id": "c1", "kind": "tool", "score": 0.0, "outcome": "wrong_tool"}
        (self.out / "cases.jsonl").write_text("not json at all\n[1, 2]\n" + json.dumps(other) + "\n",
                                              encoding="utf-8")
        candidate = fake()
        results = self.run_trial(candidates=[candidate])
        self.assertEqual(candidate["adapter"].calls, 5)
        self.assertEqual(results["candidates"][0]["score"], 1.0)

    def test_newest_line_wins(self):
        self.run_trial(candidates=[fake()])
        newer = dict(read_lines(self.out)[0], score=0.0, outcome="wrong_tool", same_action=False)
        with (self.out / "cases.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(newer) + "\n")
        again = fake()
        results = self.run_trial(candidates=[again])
        self.assertEqual(again["adapter"].calls, 0)
        self.assertEqual(results["candidates"][0]["score"], 0.8)

    def test_resume_false_runs_everything_again(self):
        self.run_trial(candidates=[fake()])
        fresh = fake()
        self.run_trial(candidates=[fresh], resume=False)
        self.assertEqual(fresh["adapter"].calls, 5)
        self.assertEqual(len(read_lines(self.out)), 5)

    def test_changed_tests_run_everything_again(self):
        self.run_trial(candidates=[fake()])
        cases = made_up_tests()["cases"]
        cases[0]["expected"]["tool_calls"][0]["arguments"] = {"command": "pytest -x"}
        changed = fake()
        results = self.run_trial(tests=made_up_tests(cases), candidates=[changed])
        self.assertEqual(changed["adapter"].calls, 5)
        self.assertEqual(results["tests"]["digest"], made_up_tests(cases)["digest"])

    def test_candidates_not_in_this_run_are_not_listed(self):
        self.run_trial(candidates=[fake("fake:a"), fake("fake:b")])
        results = self.run_trial(candidates=[fake("fake:b")])
        self.assertEqual([row["candidate"] for row in results["candidates"]], ["fake:b"])


class CandidateTests(unittest.TestCase):
    def test_parse_mock(self):
        self.assertEqual(trial.parse_candidate("mock"),
                         {"id": "mock", "provider": "mock", "model": "mock-mirror",
                          "config": {"mock_mode": "mirror", "model": "mock-mirror"}})
        parsed = trial.parse_candidate("mock:echo")
        self.assertEqual((parsed["id"], parsed["model"]), ("mock:echo", "mock-echo"))

    def test_parse_live_and_presets(self):
        parsed = trial.parse_candidate("openai:gpt-x")
        self.assertEqual((parsed["provider"], parsed["model"]), ("openai", "gpt-x"))
        groq = trial.parse_candidate("groq")
        self.assertEqual((groq["provider"], groq["model"]),
                         ("groq", providers.PROVIDER_PRESETS["groq"]["default_model"]))
        self.assertEqual(trial.parse_candidate("groq:made-up-model")["model"], "made-up-model")

    def test_model_id_with_a_colon(self):
        parsed = trial.parse_candidate("bedrock:vendor.made-up-v1:0")
        self.assertEqual((parsed["provider"], parsed["model"]), ("bedrock", "vendor.made-up-v1:0"))

    def test_bad_specs_are_contract_errors(self):
        for spec in ("nope:x", "openai", "anthropic:", "mock:sideways", "vllm", ""):
            with self.subTest(spec=spec), self.assertRaises(ContractError):
                trial.parse_candidate(spec)

    def test_mock_builds_offline(self):
        candidate = trial.build_candidate("mock:echo")
        self.assertEqual(candidate["spec"], {"kind": "mock", "model": "mock-echo", "mock_mode": "echo"})
        result = candidate["adapter"].replay({"messages": [{"role": "user", "content": "hi"}]}, {})
        self.assertEqual(result["text"], "MOCK ECHO: hi")

    def test_live_kind_needs_remote(self):
        for spec in ("openai:gpt-x", "anthropic:made-up", "bedrock:made-up", "groq"):
            with self.subTest(spec=spec), self.assertRaises(providers.ProviderError) as caught:
                trial.build_candidate(spec)
            self.assertIn("--remote", str(caught.exception))

    def test_key_reaches_the_adapter_and_nothing_else(self):
        env = {"SWITCHIT_OPENAI_API_KEY": FAKE_KEY, "GROQ_API_KEY": FAKE_KEY}
        with patch.dict(os.environ, env):
            for spec in ("openai:gpt-x", "groq"):
                with self.subTest(spec=spec):
                    candidate = trial.build_candidate(spec, remote=True, timeout=7, base_url="http://127.0.0.1:9")
                    visible = json.dumps({k: v for k, v in candidate.items() if k != "adapter"})
                    self.assertNotIn(FAKE_KEY, visible)
                    self.assertEqual(candidate["adapter"].api_key, FAKE_KEY)
                    self.assertEqual(candidate["spec"]["timeout"], 7)

    def test_keyless_preset_does_not_ask_for_a_key(self):
        candidate = trial.build_candidate("ollama", remote=True)
        self.assertFalse(candidate["adapter"].api_key_required)

    def test_trial_dir(self):
        self.assertEqual(trial.trial_dir("/tmp/s", CATEGORY),
                         Path("/tmp/s") / "trials" / bench.category_slug(CATEGORY))


class ResultsFileTests(TrialCase):
    def test_load_results_round_trip_and_wrong_version(self):
        results = self.run_trial()
        self.assertEqual(trial.load_results(self.out / "results.json"), results)
        bad = Path(self._tmp.name) / "bad.json"
        bad.write_text(json.dumps({**results, "trial_version": 2}), encoding="utf-8")
        with self.assertRaises(ContractError):
            trial.load_results(bad)
        with self.assertRaises(ContractError):
            trial.load_results(Path(self._tmp.name) / "missing.json")

    def test_format_table_names_the_pick(self):
        results = self.run_trial(candidates=[mock("mock:mirror", "mirror"), mock("mock:echo", "echo")],
                                 rule=rule(min_score=0.8))
        lines = trial.format_table(results)
        self.assertEqual(len(lines), 4)
        self.assertIn("candidate", lines[0])
        self.assertIn("score", lines[0])
        self.assertTrue(lines[1].startswith("mock:mirror") and lines[1].endswith("pass"))
        self.assertIn("fail (score_below_bar)", lines[2])
        self.assertEqual(lines[-1], "pick: mock:mirror")

    def test_format_table_without_bar_or_pass(self):
        lines = trial.format_table(self.run_trial())
        self.assertTrue(lines[1].endswith("-"))
        self.assertIn("no bar", lines[-1])
        failing = self.run_trial(candidates=[mock("mock:echo", "echo")], rule=rule(min_score=0.99))
        self.assertIn("no candidate passed", trial.format_table(failing)[-1])


if __name__ == "__main__":
    unittest.main()
