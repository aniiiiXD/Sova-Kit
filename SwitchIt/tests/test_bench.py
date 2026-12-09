"""Talon: decision points cut from made-up holdout trajectories, chosen cases, test files and scoring."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from switchit import bench
from switchit.contracts import ContractError


def call(name, arguments, call_id=None):
    found = {"name": name, "arguments": arguments}
    if call_id:
        found["id"] = call_id
    return found


def assistant(text="", calls=(), model="gpt-x", usage=None, **extra):
    step = {"role": "assistant", "text": text, "tool_calls": list(calls), "model": model, **extra}
    if usage is not None:
        step["usage"] = usage
    return step


def tool(text, call_id=None, name="bash"):
    step = {"role": "tool", "text": text, "name": name}
    if call_id:
        step["tool_call_id"] = call_id
    return step


def user(text):
    return {"role": "user", "text": text}


def row(trajectory_id, steps, category="pytest + failing", models=("gpt-x",)):
    found = {"trajectory_id": trajectory_id, "models": list(models), "steps": steps}
    if category is not None:
        found["category"] = category
    return found


def logged(trajectory_id="codex:tests-01", category="pytest + failing"):
    """A logged session: the user asks, the model runs a command, reads its result, and replies."""
    return row(trajectory_id, [
        user("Fix the failing pytest suite"),
        assistant("Running the tests.", [call("bash", {"command": "pytest -q"}, "t1")],
                  usage={"input_tokens": 100, "output_tokens": 10}),
        tool("1 failed", "t1"),
        assistant("Fixed it.", usage={"input_tokens": 140, "output_tokens": 4}),
    ], category)


def busy(trajectory_id, category="pytest + failing", tool_name="bash"):
    """Three tool actions and a reply: four decision points."""
    steps = [user(f"Work on {trajectory_id}")]
    for number in range(3):
        steps.append(assistant("", [call(tool_name, {"command": f"step {number}"})]))
        steps.append(tool(f"output {number}"))
    steps.append(assistant("All done."))
    return row(trajectory_id, steps, category)


def holdout(rows, folder):
    path = Path(folder) / "holdout.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


class DecisionPointTests(unittest.TestCase):
    def test_logged_session_gives_two_points_with_their_context_and_action(self):
        trajectory = logged()
        found = bench.decision_points(trajectory)
        self.assertEqual([(p["step_index"], p["kind"]) for p in found["points"]], [(1, "tool"), (3, "text")])
        self.assertEqual(found["skipped"], {"context_too_long": 0, "no_user_request": 0, "empty_action": 0})

        first = bench.build_case(trajectory, 1)
        self.assertEqual(first["messages"], [{"role": "user", "content": "Fix the failing pytest suite"}])
        self.assertEqual(first["expected"], {"kind": "tool", "text": "Running the tests.",
                                             "tool_calls": [{"name": "bash", "arguments": {"command": "pytest -q"}}]})
        self.assertEqual(first["recorded_model"], "gpt-x")
        self.assertEqual(first["recorded_usage"], {"input_tokens": 100, "output_tokens": 10})
        self.assertEqual(first["case_id"], "c" + bench.fingerprint(["codex:tests-01", 1])[:12])
        self.assertEqual(list(first), ["case_id", "trajectory_id", "step_index", "recorded_model",
                                       "recorded_usage", "messages", "expected"])

        second = bench.build_case(trajectory, 3)
        self.assertEqual(second["messages"], [
            {"role": "user", "content": "Fix the failing pytest suite"},
            {"role": "assistant", "content": "Running the tests.",
             "tool_calls": [{"id": "t1", "name": "bash", "arguments": {"command": "pytest -q"}}]},
            {"role": "tool", "tool_call_id": "t1", "name": "bash", "content": "1 failed"},
        ])
        self.assertEqual(second["expected"], {"kind": "text", "text": "Fixed it.", "tool_calls": []})

    def test_context_chars_count_contents_and_argument_json(self):
        found = bench.decision_points(logged())["points"]
        arguments = len(json.dumps({"command": "pytest -q"}, sort_keys=True))
        self.assertEqual(found[0]["context_chars"], len("Fix the failing pytest suite"))
        self.assertEqual(found[1]["context_chars"], len("Fix the failing pytest suite") + len("Running the tests.")
                         + arguments + len("1 failed"))

    def test_consecutive_assistant_steps_merge_into_one_action(self):
        trajectory = row("claude-code:merge", [
            user("Look at a.py"),
            assistant("Let me look.", usage={"input_tokens": 10, "output_tokens": 2}),
            assistant("", [call("read", {"path": "a.py"}, "r1")], model="claude-x", usage={"input_tokens": 5}),
            tool("print(1)", "r1", "read"),
            assistant("It prints 1."),
        ])
        found = bench.decision_points(trajectory)["points"]
        self.assertEqual([p["step_index"] for p in found], [1, 4])
        case = bench.build_case(trajectory, 1)
        self.assertEqual(case["expected"], {"kind": "tool", "text": "Let me look.",
                                            "tool_calls": [{"name": "read", "arguments": {"path": "a.py"}}]})
        self.assertEqual(case["recorded_usage"], {"input_tokens": 15, "output_tokens": 2})
        self.assertEqual(case["recorded_model"], "gpt-x")
        later = bench.build_case(trajectory, 4)
        self.assertEqual(later["messages"][1], {"role": "assistant", "content": "Let me look.", "tool_calls": [
            {"id": "r1", "name": "read", "arguments": {"path": "a.py"}}]})
        self.assertEqual(len(later["messages"]), 3)

    def test_recorded_model_falls_back_to_the_trajectory_then_null(self):
        steps = [user("Hi"), {"role": "assistant", "text": "Hello."}]
        self.assertEqual(bench.build_case(row("a:1", steps, models=("gpt-y",)), 1)["recorded_model"], "gpt-y")
        case = bench.build_case(row("a:2", steps, models=()), 1)
        self.assertIsNone(case["recorded_model"])
        self.assertIsNone(case["recorded_usage"])

    def test_synthetic_and_errored_steps_are_dropped(self):
        trajectory = row("claude-code:drop", [
            user("Summarise the log"),
            assistant("First part."),
            assistant("", error="rate limited"),
            assistant("Second part."),
            user("And?"),
            assistant("No response requested.", model="<synthetic>", synthetic=True),
            assistant("That is all."),
        ])
        found = bench.decision_points(trajectory)["points"]
        self.assertEqual([p["step_index"] for p in found], [1, 6])
        self.assertEqual(bench.build_case(trajectory, 1)["expected"]["text"], "First part.\nSecond part.")
        messages = bench.build_case(trajectory, 6)["messages"]
        self.assertEqual([m["content"] for m in messages], ["Summarise the log", "First part.\nSecond part.", "And?"])

    def test_actions_without_a_user_request_or_content_are_skipped_and_counted(self):
        trajectory = row("a:skips", [
            {"role": "system", "text": "Be brief."},
            assistant("Hello, how can I help?"),
            user("Fix it"),
            assistant(""),
            tool("stray"),
            assistant("Done."),
        ])
        found = bench.decision_points(trajectory)
        self.assertEqual([p["step_index"] for p in found["points"]], [5])
        self.assertEqual(found["skipped"], {"context_too_long": 0, "no_user_request": 1, "empty_action": 1})
        for index in (1, 3, 2, 99):
            with self.assertRaises(ContractError):
                bench.build_case(trajectory, index)

    def test_too_long_contexts_are_skipped_and_counted(self):
        found = bench.decision_points(logged(), max_context_chars=30)
        self.assertEqual([p["step_index"] for p in found["points"]], [1])
        self.assertEqual(found["skipped"]["context_too_long"], 1)

    def test_string_and_odd_arguments_become_dicts(self):
        trajectory = row("a:args", [user("Go"), assistant("", [
            call("read", '{"path": "a.py"}'), call("bash", "ls -la"), call("bash", "[1, 2]"),
            call("bash", [1, 2]), call("bash", None), call("bash", ""),
        ])])
        self.assertEqual([c["arguments"] for c in bench.build_case(trajectory, 1)["expected"]["tool_calls"]], [
            {"path": "a.py"}, {"_raw": "ls -la"}, {"_raw": "[1, 2]"}, {"_raw": "[1, 2]"}, {}, {}])


class ContextRepairTests(unittest.TestCase):
    def context(self, steps):
        trajectory = row("a:repair", steps + [assistant("Next.")])
        return bench.build_case(trajectory, len(steps))["messages"]

    def test_calls_without_ids_are_numbered_and_answered_in_order(self):
        messages = self.context([
            user("Read both"),
            assistant("", [call("read", {"path": "a"}), call("read", {"path": "b"})]),
            tool("A text"),
            tool("B text", "not-a-known-id"),
            assistant("", [call("read", {"path": "c"})]),
            tool("C text"),
        ])
        self.assertEqual([c["id"] for c in messages[1]["tool_calls"]], ["bench_0", "bench_1"])
        self.assertEqual([(m["tool_call_id"], m["content"]) for m in messages if m["role"] == "tool"],
                         [("bench_0", "A text"), ("bench_1", "B text"), ("bench_2", "C text")])

    def test_a_result_with_its_own_id_answers_that_call(self):
        messages = self.context([
            user("Read both"),
            assistant("", [call("read", {"path": "a"}, "x1"), call("grep", {"q": "b"}, "x2")]),
            tool("B hits", "x2", "grep"),
            tool("A text", None, "read"),
        ])
        self.assertEqual([(m["tool_call_id"], m["name"], m["content"]) for m in messages if m["role"] == "tool"],
                         [("x2", "grep", "B hits"), ("x1", "read", "A text")])

    def test_a_result_with_nothing_open_becomes_a_user_message(self):
        messages = self.context([user("Go"), tool("stray output")])
        self.assertEqual(messages, [{"role": "user", "content": "Go"},
                                    {"role": "user", "content": "[tool result] stray output"}])

    def test_unanswered_calls_are_removed_and_empty_messages_dropped(self):
        messages = self.context([
            user("Try twice"),
            assistant("", [call("bash", {"command": "make"}, "m1")]),
            assistant("Trying.", [call("bash", {"command": "make test"}, "m2")]),
            user("never mind"),
        ])
        self.assertEqual(messages, [{"role": "user", "content": "Try twice"},
                                    {"role": "assistant", "content": "Trying."},
                                    {"role": "user", "content": "never mind"}])
        messages = self.context([user("Try"), assistant("", [call("bash", {"command": "make"})]), user("stop")])
        self.assertEqual([m["role"] for m in messages], ["user", "user"])

    def test_unanswered_calls_do_not_count_toward_context_chars(self):
        trajectory = row("a:open", [user("Try"), assistant("", [call("bash", {"command": "make"})]),
                                    user("stop"), assistant("OK.")])
        self.assertEqual(bench.decision_points(trajectory)["points"][-1]["context_chars"], len("Try") + len("stop"))

    def test_a_repeated_id_gets_a_fresh_one(self):
        messages = self.context([
            user("Twice"),
            assistant("", [call("bash", {"command": "a"}, "same")]), tool("a out", "same"),
            assistant("", [call("bash", {"command": "b"}, "same")]), tool("b out", "same"),
        ])
        ids = [m["tool_calls"][0]["id"] for m in messages if m["role"] == "assistant"]
        self.assertEqual(ids, ["same", "bench_0"])
        self.assertEqual([m["tool_call_id"] for m in messages if m["role"] == "tool"], ["same", "bench_0"])

    def test_a_fresh_id_skips_a_recorded_one_with_the_same_name(self):
        messages = self.context([
            user("Both"),
            assistant("", [call("bash", {"command": "a"}, "bench_0"), call("bash", {"command": "b"})]),
            tool("a out", "bench_0"), tool("b out"),
        ])
        call_ids = [c["id"] for m in messages if m["role"] == "assistant" for c in m["tool_calls"]]
        result_ids = [m["tool_call_id"] for m in messages if m["role"] == "tool"]
        self.assertEqual(call_ids, ["bench_0", "bench_1"])
        self.assertEqual(result_ids, ["bench_0", "bench_1"])
        self.assertEqual(len(set(call_ids)), len(call_ids))


class ChoiceTests(unittest.TestCase):
    def rows(self):
        return [busy(f"codex:t-{n}") for n in range(5)] + [busy(f"codex:d-{n}", "docs", "edit") for n in range(2)]

    def test_max_cases_is_respected_and_spread_over_trajectories(self):
        document = bench.build_tests(self.rows(), max_cases=6)["pytest + failing"]
        self.assertEqual(len(document["cases"]), 6)
        per_trajectory = {}
        for case in document["cases"]:
            per_trajectory[case["trajectory_id"]] = per_trajectory.get(case["trajectory_id"], 0) + 1
        self.assertEqual(sorted(per_trajectory.values()), [1, 1, 1, 1, 2])
        keys = [(c["trajectory_id"], c["step_index"]) for c in document["cases"]]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(document["source"], {"trajectories": 5, "decision_points": 20, "skipped": {
            "context_too_long": 0, "no_user_request": 0, "empty_action": 0}})
        self.assertEqual(len(bench.build_tests(self.rows())["pytest + failing"]["cases"]), 20)

    def test_same_seed_same_files_and_another_seed_another_choice(self):
        with tempfile.TemporaryDirectory() as folder:
            path = holdout(self.rows(), folder)
            bench.build_from_file(path, Path(folder) / "one", max_cases=6)
            bench.build_from_file(path, Path(folder) / "two", max_cases=6)
            bench.build_from_file(path, Path(folder) / "other", max_cases=6, seed="another")
            names = sorted(p.name for p in (Path(folder) / "one").iterdir())
            self.assertEqual(names, sorted(p.name for p in (Path(folder) / "two").iterdir()))
            for name in names:
                self.assertEqual((Path(folder) / "one" / name).read_bytes(), (Path(folder) / "two" / name).read_bytes())
            chosen = {c["case_id"] for c in bench.load_tests(bench.tests_path(Path(folder) / "one", "pytest + failing"))["cases"]}
            other = bench.load_tests(bench.tests_path(Path(folder) / "other", "pytest + failing"))
            self.assertNotEqual(chosen, {c["case_id"] for c in other["cases"]})
            self.assertEqual(other["seed"], "another")

    def test_rows_without_a_usable_category_are_left_out(self):
        rows = self.rows() + [busy("codex:none", None), busy("codex:unsorted", "uncategorised")]
        documents = bench.build_tests(rows)
        self.assertEqual(sorted(documents), ["docs", "pytest + failing"])
        ids = {c["trajectory_id"] for d in documents.values() for c in d["cases"]}
        self.assertFalse({"codex:none", "codex:unsorted"} & ids)
        with self.assertRaisesRegex(ContractError, "holdout has no categories"):
            bench.build_tests([busy("codex:none", None), busy("codex:unsorted", "uncategorised")])

    def test_categories_override_the_rows_own_category(self):
        documents = bench.build_tests(self.rows(), categories={"codex:t-0": "renamed", "codex:d-0": "renamed"})
        self.assertEqual(sorted(documents), ["docs", "pytest + failing", "renamed"])
        self.assertEqual({c["trajectory_id"] for c in documents["renamed"]["cases"]}, {"codex:t-0", "codex:d-0"})
        self.assertEqual(documents["renamed"]["source"]["trajectories"], 2)
        rows = [busy("codex:x", None)]
        self.assertEqual(sorted(bench.build_tests(rows, categories={"codex:x": "found"})), ["found"])

    def test_only_limits_what_is_built(self):
        self.assertEqual(sorted(bench.build_tests(self.rows(), only={"docs"})), ["docs"])
        with self.assertRaises(ContractError):
            bench.build_tests(self.rows(), only={"no such category"})

    def test_tools_cover_every_call_in_the_category_not_only_chosen_cases(self):
        rows = [busy("codex:t-0"), row("codex:t-1", [user("Read"), assistant("", [call("read", {"path": "a"})]),
                                                     tool("x"), assistant("", [call("read", {"path": "b", "limit": 3})])])]
        document = bench.build_tests(rows, max_cases=1)["pytest + failing"]
        self.assertEqual(len(document["cases"]), 1)
        self.assertEqual(document["tools"], [
            {"name": "bash", "description": "", "observed": 3,
             "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}},
            {"name": "read", "description": "", "observed": 2,
             "parameters": {"type": "object", "properties": {"limit": {"type": "number"}, "path": {"type": "string"}},
                            "required": ["path"]}},
        ])

    def test_a_repeated_trajectory_is_refused(self):
        with self.assertRaises(ContractError):
            bench.build_tests([busy("codex:t-0"), busy("codex:t-0")])


class FileTests(unittest.TestCase):
    def rows(self):
        return [logged("codex:tests-01"), logged("codex:tests-02"), busy("codex:docs-01", "docs", "edit")]

    def test_build_from_file_writes_a_file_per_category_and_the_index(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "bench"
            index = bench.build_from_file(holdout(self.rows(), folder), out, max_cases=3)
            self.assertEqual(sorted(p.name for p in out.iterdir()),
                             sorted(["index.json", bench.category_slug("docs") + ".json",
                                     bench.category_slug("pytest + failing") + ".json"]))
            self.assertEqual(index, bench.load_index(out))
            self.assertEqual(index["bench_version"], 1)
            self.assertEqual((index["seed"], index["max_cases"]), ("switchit", 3))
            entry = index["categories"]["pytest + failing"]
            document = bench.load_tests(bench.tests_path(out, "pytest + failing"))
            self.assertEqual(entry, {"slug": document["slug"], "file": document["slug"] + ".json", "cases": 3,
                                     "tool_cases": sum(c["expected"]["kind"] == "tool" for c in document["cases"]),
                                     "text_cases": sum(c["expected"]["kind"] == "text" for c in document["cases"]),
                                     "digest": document["digest"]})
            self.assertEqual(list(document), ["bench_version", "category", "slug", "seed", "source", "tools",
                                              "cases", "digest"])
            self.assertEqual(document, bench.build_tests(self.rows(), max_cases=3)["pytest + failing"])

    def test_the_holdout_is_read_twice_choose_then_build(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(bench, "_read_jsonl", wraps=bench._read_jsonl) as reader:
                bench.build_from_file(holdout(self.rows(), folder), Path(folder) / "bench")
            self.assertEqual(reader.call_count, 2)

    def test_only_keeps_other_categories_in_the_index(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "bench"
            path = holdout(self.rows(), folder)
            bench.build_from_file(path, out)
            index = bench.build_from_file(path, out, only={"docs"})
            self.assertEqual(sorted(index["categories"]), ["docs", "pytest + failing"])
            index = bench.build_from_file(path, out, only={"docs"}, seed="fresh")
            self.assertEqual(sorted(index["categories"]), ["docs"])

    def test_load_tests_refuses_a_wrong_version_or_a_changed_file(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "bench"
            bench.build_from_file(holdout(self.rows(), folder), out)
            path = bench.tests_path(out, "docs")
            original = json.loads(path.read_text(encoding="utf-8"))
            changed = dict(original, bench_version=2)
            path.write_text(json.dumps(changed), encoding="utf-8")
            with self.assertRaisesRegex(ContractError, "bench_version"):
                bench.load_tests(path)
            changed = json.loads(json.dumps(original))
            changed["cases"][0]["expected"]["text"] = "edited"
            path.write_text(json.dumps(changed), encoding="utf-8")
            with self.assertRaisesRegex(ContractError, "digest"):
                bench.load_tests(path)
            with self.assertRaises(ContractError):
                bench.load_tests(out / "missing.json")

    def test_load_index_on_a_missing_folder_says_to_run_talon(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ContractError, "Run 'shuriken' \\(talon\\) first"):
                bench.load_index(Path(folder) / "nothing")

    def test_a_bad_line_or_missing_holdout_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ContractError):
                bench.build_from_file(Path(folder) / "none.jsonl", Path(folder) / "bench")
            path = Path(folder) / "bad.jsonl"
            path.write_text("{not json\n", encoding="utf-8")
            with self.assertRaisesRegex(ContractError, "bad.jsonl:1"):
                bench.build_from_file(path, Path(folder) / "bench")

    def test_slugs_are_file_safe_and_kept_apart(self):
        slug = bench.category_slug("pytest + failing + .py")
        self.assertTrue(slug.startswith("pytest-failing-py-"))
        self.assertEqual(slug[-6:], bench.fingerprint("pytest + failing + .py")[:6])
        self.assertTrue(bench.category_slug("+++").startswith("category-"))
        long_slug = bench.category_slug("word " * 30)
        self.assertLessEqual(len(long_slug), 47)
        self.assertNotEqual(bench.category_slug("A b"), bench.category_slug("a-b"))
        self.assertEqual(bench.tests_path("/tmp/x", "A b"), Path("/tmp/x") / (bench.category_slug("A b") + ".json"))

    def test_request_of_is_what_an_adapter_replays(self):
        from switchit.providers import MockAdapter
        document = bench.build_tests([logged()])["pytest + failing"]
        case = document["cases"][-1]
        request = bench.request_of(document, case)
        self.assertEqual(request, {"messages": case["messages"], "tools": document["tools"]})
        result = MockAdapter(mode="echo").replay(request, {"case_id": case["case_id"], "historical": case["expected"]})
        self.assertIsNone(result["error"])
        self.assertEqual(result["text"], "MOCK ECHO: Fix the failing pytest suite")
        self.assertEqual(bench.score_action(case["expected"], result)["kind"], "text")


def tool_action(*calls):
    return {"kind": "tool", "text": "", "tool_calls": list(calls)}


def text_action(text):
    return {"kind": "text", "text": text, "tool_calls": []}


def result(text="", calls=(), error=None):
    return {"text": text, "tool_calls": list(calls), "error": error}


class ScoringTests(unittest.TestCase):
    def check(self, expected, actual, score, outcome):
        found = bench.score_action(expected, actual)
        self.assertEqual((found["score"], found["outcome"]), (score, outcome))
        self.assertEqual(found["kind"], expected["kind"])
        self.assertEqual(found["same_action"], outcome in ("matched", "partial"))
        return found

    def test_worked_examples(self):
        pytest = call("bash", {"command": "pytest -q"})
        self.check(tool_action(pytest), result(calls=[pytest]), 1.0, "matched")
        self.check(tool_action(pytest), result(calls=[call("bash", {"command": "pytest tests -q"})]), 0.9286, "partial")
        self.check(tool_action(pytest), result(calls=[call("read", {"path": "a"})]), 0.0, "wrong_tool")
        self.check(tool_action(call("read", {"path": "a", "limit": 10})), result(calls=[call("read", {"path": "a"})]),
                   0.75, "partial")
        self.check(tool_action(call("read", {"path": "a"}), call("read", {"path": "b"})),
                   result(calls=[call("read", {"path": "a"})]), 0.5, "partial")
        self.check(text_action("Done."), result("Done."), 1.0, "matched")
        self.check(text_action("Done."), result("MOCK MIRROR: Done."), 0.7857, "partial")
        self.check(text_action("Done."), result(calls=[pytest]), 0.0, "unexpected_tool_call")

    def test_errors_missing_calls_and_empty_replies(self):
        self.check(tool_action(call("bash", {})), result(calls=[call("bash", {})], error="timeout"), 0.0, "error")
        self.check(text_action("Done."), result("Done.", error="boom"), 0.0, "error")
        self.check(tool_action(call("bash", {})), result("I would run bash."), 0.0, "no_tool_call")
        self.check(text_action("Done."), result("   "), 0.0, "empty")
        self.check(text_action("Done."), {"text": None, "tool_calls": None, "error": None}, 0.0, "empty")

    def test_tool_names_ignore_case_and_a_functions_prefix(self):
        self.check(tool_action(call("Bash", {"command": "ls"})),
                   result(calls=[call("functions.bash", '{"command": "ls"}')]), 1.0, "matched")
        self.check(tool_action(call("bash", {})), result(calls=[call("bash", {})]), 1.0, "matched")

    def test_extra_calls_dilute_and_matching_is_greedy(self):
        a, b = call("read", {"path": "a"}), call("read", {"path": "b"})
        self.check(tool_action(a), result(calls=[b, a]), 0.5, "partial")
        self.check(tool_action(a, b), result(calls=[b, a]), 1.0, "matched")

    def test_value_similarity(self):
        self.assertEqual(bench.value_sim(3, 3), 1.0)
        self.assertEqual(bench.value_sim(3, 4), 0.0)
        self.assertEqual(bench.value_sim(True, "true"), 0.0)
        self.assertEqual(bench.value_sim({"a": 1, "b": 2}, {"b": 2, "a": 1}), 1.0)
        self.assertGreater(bench.value_sim(["a", "b"], ["a", "c"]), 0.0)
        spec = bench.text_similarity(json.dumps(["\u00e9"], sort_keys=True), json.dumps(["e"], sort_keys=True))
        self.assertAlmostEqual(spec, 8 / 11)
        self.assertEqual(bench.value_sim(["\u00e9"], ["e"]), spec)
        self.assertEqual(bench.args_sim({}, {}), 1.0)

    def test_text_similarity_is_symmetric_token_f1(self):
        pairs = [("Done.", "MOCK MIRROR: Done."), ("pytest -q", "pytest tests -q"), ("a b c", "c d")]
        for left, right in pairs:
            self.assertEqual(bench.text_similarity(left, right), bench.text_similarity(right, left))
        self.assertAlmostEqual(bench.text_similarity("pytest -q", "pytest tests -q"), 6 / 7)
        self.assertEqual(bench.text_similarity("", ""), 1.0)
        self.assertEqual(bench.text_similarity("x", ""), 0.0)
        self.assertEqual(bench.text_similarity("abc", "xyz"), 0.0)
        self.assertEqual(bench.text_similarity("Hello World", "hello world"), 1.0)

    def test_summarize_a_mixed_list(self):
        scored = [
            {"score": 1.0, "outcome": "matched", "kind": "tool", "same_action": True},
            {"score": 0.5, "outcome": "partial", "kind": "tool", "same_action": True},
            {"score": 0.0, "outcome": "error", "kind": "text", "same_action": False},
            {"score": 0.8, "outcome": "partial", "kind": "text", "same_action": True},
        ]
        self.assertEqual(bench.summarize(scored), {
            "cases": 4, "errors": 1, "score": 0.575, "tool_cases": 2, "tool_score": 0.75,
            "text_cases": 2, "text_score": 0.4, "same_action_rate": 0.75})

    def test_summarize_nothing(self):
        self.assertEqual(bench.summarize([]), {
            "cases": 0, "errors": 0, "score": 0.0, "tool_cases": 0, "tool_score": None,
            "text_cases": 0, "text_score": None, "same_action_rate": None})


if __name__ == "__main__":
    unittest.main()
