"""Trajectories: ordered steps from calls, and a train/holdout split that does not leak."""
import copy
import json
from pathlib import Path
import random
import tempfile
import unittest

from switchit import api, grading, storage
from switchit.normalization import make_call
from switchit.trajectories import (NEAR_DUPLICATE, build_trajectories, check_separation, near_duplicate_pairs,
                                   opening_tokens, segregate, split_store_file)


def agent_call(trace, index, model, request=None, response=None, session=None, usage=None):
    raw = {"trace_id": trace, "call_id": f"{trace}:{index}", "call_index": index, "model": model,
           "session_id": session or trace.split(":", 1)[1], "request": request or {"messages": []},
           "response": response, "usage": usage}
    return make_call(raw, "agents", "agent-sessions")


def logged_session(trace, request_text, session=None):
    """A coding-agent log: the user turn, tool call and tool result are calls of their own."""
    return [
        agent_call(trace, 0, "user-turn", {"messages": [{"role": "user", "content": request_text}]}, session=session),
        agent_call(trace, 1, "claude-x", {"messages": [{"role": "user", "content": request_text}]},
                   {"text": "Reading the file.", "tool_calls": [{"id": "t1", "name": "read", "arguments": {"path": "a"}}]},
                   session=session, usage={"input_tokens": 10, "output_tokens": 3}),
        agent_call(trace, 2, "tool-result", {"messages": [{"role": "tool", "name": "read", "tool_call_id": "t1",
                                                           "content": "contents"}]}, session=session),
        agent_call(trace, 3, "claude-x", {"messages": []}, {"text": "Done."}, session=session),
    ]


def proxy_session(trace, request_text):
    """A capture proxy: each request carries the whole history."""
    system = {"role": "system", "content": "Be brief."}
    user = {"role": "user", "content": request_text}
    reply = {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "name": "search", "arguments": {}}]}
    result = {"role": "tool", "tool_call_id": "c1", "name": "search", "content": "3 hits"}
    calls = [
        {"trace_id": trace, "call_id": f"{trace}:0", "call_index": 0, "model": "gpt-x",
         "request": {"messages": [system, user]},
         "response": {"tool_calls": [{"id": "c1", "name": "search", "arguments": {}}]}},
        {"trace_id": trace, "call_id": f"{trace}:1", "call_index": 1, "model": "gpt-x",
         "request": {"messages": [system, user, reply, result]}, "response": {"text": "Found 3."}},
    ]
    return [make_call(raw, "perch", "capture.jsonl") for raw in calls]


def store_of(calls):
    return storage.build_store(calls)


class TrajectoryTests(unittest.TestCase):
    def test_logged_session_becomes_ordered_steps_without_repeats(self):
        [trajectory] = build_trajectories(store_of(logged_session("claude-code:s1", "Fix the bug")))
        self.assertEqual([(s["role"], s["text"]) for s in trajectory["steps"]], [
            ("user", "Fix the bug"), ("assistant", "Reading the file."), ("tool", "contents"), ("assistant", "Done.")])
        self.assertEqual(trajectory["agent"], "claude-code")
        self.assertEqual(trajectory["steps"][2]["tool_call_id"], "t1")
        self.assertEqual(trajectory["counts"], {"steps": 4, "user_turns": 1, "replies": 2, "tool_calls": 1,
                                                "tool_results": 1, "errors": 0})
        self.assertEqual(trajectory["steps"][1]["usage"]["input_tokens"], 10)

    def test_tool_result_ids_survive_redaction(self):
        tool_id = "3f2a9c1e-5d4b-4a7e-9123-456789012345"
        calls = [agent_call("opencode:s", 0, "user-turn", {"messages": [{"role": "user", "content": "Run it"}]}),
                 agent_call("opencode:s", 1, "m", response={"tool_calls": [{"id": tool_id, "name": "bash", "arguments": {}}]}),
                 agent_call("opencode:s", 2, "tool-result", {"messages": [{"role": "tool", "name": "bash",
                                                                           "tool_call_id": tool_id, "content": "ok"}]})]
        [trajectory] = build_trajectories(store_of(calls))
        self.assertEqual(trajectory["steps"][1]["tool_calls"][0]["id"], trajectory["steps"][2]["tool_call_id"])

    def test_proxy_history_is_not_repeated(self):
        [trajectory] = build_trajectories(store_of(proxy_session("t-proxy", "Find docs")))
        self.assertEqual([s["role"] for s in trajectory["steps"]], ["system", "user", "assistant", "tool", "assistant"])
        self.assertEqual(trajectory["agent"], "perch")
        self.assertEqual(trajectory["models"], ["gpt-x"])

    def test_system_prompt_comes_first_even_when_logged_late(self):
        calls = [agent_call("codex:s", 0, "user-turn", {"messages": [{"role": "user", "content": "Go"}]}),
                 agent_call("codex:s", 1, "gpt-x", {"messages": [{"role": "system", "content": "Rules"}]},
                            {"text": "Going."})]
        [trajectory] = build_trajectories(store_of(calls))
        self.assertEqual([s["role"] for s in trajectory["steps"]], ["system", "user", "assistant"])

    def test_synthetic_replies_are_marked_and_not_counted(self):
        calls = logged_session("claude-code:s1", "Hi") + [
            agent_call("claude-code:s1", 4, "<synthetic>", response={"text": "API error"})]
        [trajectory] = build_trajectories(store_of(calls))
        self.assertTrue(trajectory["steps"][-1]["synthetic"])
        self.assertEqual(trajectory["counts"]["replies"], 2)
        self.assertNotIn("<synthetic>", trajectory["models"])

    def test_only_selected_agents(self):
        calls = logged_session("codex:a", "One") + logged_session("claude-code:b", "Two")
        found = build_trajectories(store_of(calls), agents={"codex"})
        self.assertEqual([t["trajectory_id"] for t in found], ["codex:a"])


class SplitTests(unittest.TestCase):
    def sessions(self, count):
        calls = []
        for index in range(count):
            calls += logged_session(f"codex:s{index}", f"Task number {index}")
        return build_trajectories(store_of(calls))

    def test_split_is_stable_and_has_both_sides(self):
        first = segregate(self.sessions(30), holdout_fraction=0.2)
        second = segregate(self.sessions(30), holdout_fraction=0.2)
        self.assertEqual([t["split"] for t in first["usable"]], [t["split"] for t in second["usable"]])
        counts = first["summary"]["trajectories"]
        self.assertGreater(counts["holdout"], 0)
        self.assertGreater(counts["train"], counts["holdout"])
        other = segregate(self.sessions(30), holdout_fraction=0.2, seed="other")
        self.assertNotEqual([t["split"] for t in first["usable"]], [t["split"] for t in other["usable"]])

    def test_two_sessions_still_get_a_holdout(self):
        splits = sorted(t["split"] for t in segregate(self.sessions(2))["usable"])
        self.assertEqual(splits, ["holdout", "train"])

    def test_forks_and_retries_stay_on_one_side(self):
        calls = (logged_session("codex:root", "Ship it", session="root")
                 + logged_session("codex:fork", "Something else", session="root")
                 + logged_session("claude-code:retry", "ship   IT"))
        for index in range(20):
            calls += logged_session(f"codex:other{index}", f"Other {index}")
        result = segregate(build_trajectories(store_of(calls)), holdout_fraction=0.5)
        sides = {t["trajectory_id"]: (t["split"], t["split_group"]) for t in result["usable"]}
        self.assertEqual(sides["codex:root"], sides["codex:fork"])
        self.assertEqual(sides["codex:root"], sides["claude-code:retry"])

    def test_leaks_are_refused(self):
        trajectories = segregate(self.sessions(4))["usable"]
        trajectories[0]["session_id"] = trajectories[1]["session_id"]
        trajectories[0]["split"], trajectories[1]["split"] = "train", "holdout"
        with self.assertRaisesRegex(ValueError, "split leaks"):
            check_separation(trajectories)

    def test_unusable_trajectories_are_set_aside_with_a_reason(self):
        calls = logged_session("codex:ok", "Real task") + [
            agent_call("codex:no-reply", 0, "user-turn", {"messages": [{"role": "user", "content": "Hello?"}]}),
            agent_call("aider:no-user", 0, "claude-x", response={"text": "Unprompted."})]
        result = segregate(build_trajectories(store_of(calls)))
        self.assertEqual({e["trajectory_id"]: e["reason"] for e in result["set_aside"]},
                         {"codex:no-reply": "no_model_reply", "aider:no-user": "no_user_request"})
        self.assertEqual(result["summary"]["set_aside"], {"no_model_reply": 1, "no_user_request": 1})

    def test_bad_fraction_is_refused(self):
        with self.assertRaises(ValueError):
            segregate([], holdout_fraction=1)


def summary(name, request, session=None):
    """A trajectory without steps, as `split_store_file` decides the split on."""
    return {"trajectory_id": name, "agent": "codex", "session_id": session or name, "first_request": request,
            "counts": {"user_turns": 1, "replies": 1}}


TOPICS = ("parser", "readme", "deploy", "schema", "button", "cluster", "fixture", "tutorial", "rollback", "index",
          "modal", "pipeline", "changelog", "pandas", "sidebar", "release", "column", "coverage", "staging", "layout")


class NearDuplicateTests(unittest.TestCase):
    BASE = "Debug the flaky parser fixture traceback in the module"

    def test_detector_pairs_are_sorted_and_cover_identical_wordings(self):
        rows = [summary("d", self.BASE + " Thanks."), summary("c", "Write the readme overview"),
                summary("b", self.BASE + " Thanks!"), summary("a", self.BASE)]
        self.assertEqual(near_duplicate_pairs(rows), [("a", "b"), ("a", "d"), ("b", "d")])
        self.assertEqual(near_duplicate_pairs(list(reversed(rows))), [("a", "b"), ("a", "d"), ("b", "d")])
        self.assertEqual(opening_tokens({"first_request": None}), frozenset())

    def test_near_retries_share_a_group_and_the_summary_counts_them(self):
        rows = [summary("a", self.BASE), summary("b", self.BASE + " Thanks."), summary("c", "Write the readme overview"),
                summary("e", "Deploy the staging cluster with terraform")]
        result = segregate(rows, holdout_fraction=0.5)
        group = {t["trajectory_id"]: t["split_group"] for t in result["usable"]}
        self.assertEqual(group["a"], group["b"])
        self.assertEqual(len(set(group.values())), 3)
        self.assertEqual(result["summary"]["near_duplicates"], {"pairs": 1, "joined_groups": 1, "largest_group": 2})
        self.assertEqual(result["summary"]["trajectories_version"], 2)
        self.assertNotIn("steps", result["usable"][0])  # summaries without steps are enough

    def test_single_linkage_chains_and_reports_the_largest_group(self):
        words = "alpha bravo charlie delta foxtrot hotel india juliet kilo"
        rows = [summary("a", f"{words} lima"), summary("b", f"{words} lima mike"), summary("c", f"{words} mike oscar")]
        rows += [summary(f"z{i}", f"Write the {topic} section again") for i, topic in enumerate(TOPICS[:6])]
        self.assertEqual(near_duplicate_pairs(rows), [("a", "b"), ("b", "c")])  # a and c overlap 9 of 12 only
        result = segregate(rows, holdout_fraction=0.3)
        group = {t["trajectory_id"]: t["split_group"] for t in result["usable"]}
        self.assertEqual(group["a"], group["c"])
        self.assertEqual(result["summary"]["near_duplicates"], {"pairs": 2, "joined_groups": 1, "largest_group": 3})
        self.assertEqual(result["summary"]["groups"]["holdout"] + result["summary"]["groups"]["train"], 7)
        self.assertGreater(result["summary"]["trajectories"]["holdout"], 0)
        self.assertGreater(result["summary"]["trajectories"]["train"], 0)

    def test_requests_under_three_words_are_not_joined(self):
        rows = [summary("a", "Fix parser"), summary("b", "Please fix parser"), summary("c", "fix parser now")]
        self.assertEqual(near_duplicate_pairs(rows), [])
        result = segregate(rows, holdout_fraction=0.5)
        self.assertEqual(len({t["split_group"] for t in result["usable"]}), 3)
        self.assertEqual(result["summary"]["near_duplicates"]["pairs"], 0)

    def test_exact_duplicates_and_sessions_still_join_without_near_words(self):
        rows = [summary("a", "Ship it", session="s"), summary("b", "Something else", session="s"),
                summary("c", "ship   IT"), summary("d", "Go")]
        result = segregate(rows, holdout_fraction=0.5)
        group = {t["trajectory_id"]: t["split_group"] for t in result["usable"]}
        self.assertEqual(group["a"], group["b"])
        self.assertEqual(group["a"], group["c"])
        self.assertNotEqual(group["a"], group["d"])
        self.assertEqual(result["summary"]["near_duplicates"], {"pairs": 0, "joined_groups": 0, "largest_group": 3})

    def test_a_near_pair_across_the_sides_is_refused(self):
        rows = [dict(summary("a", self.BASE), split="train", split_group="g1"),
                dict(summary("b", self.BASE + " Thanks."), split="holdout", split_group="g2")]
        with self.assertRaisesRegex(ValueError, "near-duplicate"):
            check_separation(rows)
        rows[1]["split"] = "train"
        check_separation(rows)
        identical = [dict(summary("a", self.BASE + " Thanks."), split="train", split_group="g1"),
                     dict(summary("b", self.BASE + " thanks!"), split="holdout", split_group="g2")]
        with self.assertRaisesRegex(ValueError, "near-duplicate"):
            check_separation(identical)

    def test_shuffled_input_gives_the_same_split_and_groups(self):
        corpus = grading.planted_corpus(3, 16)
        built = build_trajectories(storage.build_store(corpus["calls"]))
        rows = [{k: v for k, v in t.items() if k != "steps"} for t in built]
        expected = segregate(copy.deepcopy(rows), holdout_fraction=0.2, seed="same", categories=corpus["truth"])
        decided = {t["trajectory_id"]: (t["split"], t["split_group"]) for t in expected["usable"]}
        self.assertGreater(expected["summary"]["near_duplicates"]["pairs"], 0)
        for order in range(3):
            shuffled = copy.deepcopy(rows)
            random.Random(order).shuffle(shuffled)
            self.assertEqual(near_duplicate_pairs(shuffled), near_duplicate_pairs(rows))
            again = segregate(shuffled, holdout_fraction=0.2, seed="same", categories=corpus["truth"])
            self.assertEqual({t["trajectory_id"]: (t["split"], t["split_group"]) for t in again["usable"]}, decided)
            self.assertEqual(again["summary"], expected["summary"])

    def test_stratified_split_still_gives_each_category_its_share(self):
        rows, categories = [], {}
        for theme, verb in (("tests", "Debug"), ("docs", "Rewrite"), ("deploy", "Promote")):
            for index, topic in enumerate(TOPICS[:10]):
                name = f"{theme}-{index:02d}"
                rows.append(summary(name, f"{verb} the {theme} {topic} work"))
                categories[name] = theme
            rows.append(summary(f"{theme}-retry", f"{verb} the {theme} {TOPICS[0]} work today"))
            categories[f"{theme}-retry"] = theme
        result = segregate(rows, holdout_fraction=0.2, categories=categories)
        self.assertEqual(result["summary"]["near_duplicates"]["joined_groups"], 3)
        group = {t["trajectory_id"]: (t["split_group"], t["split"]) for t in result["usable"]}
        for theme in ("tests", "docs", "deploy"):
            self.assertEqual(group[f"{theme}-00"], group[f"{theme}-retry"])
            held = {g for name, (g, side) in group.items() if name.startswith(theme) and side == "holdout"}
            self.assertEqual(len(held), 2, theme)  # 20% of the theme's 10 groups, counted in groups
        check_separation(result["usable"])

    def test_short_request_plus_one_word_is_the_same_ask(self):
        rows = [summary("a", "Fix flaky parser"), summary("b", "Fix flaky parser. Thanks."),
                summary("c", "Fix flaky parser tests now"), summary("d", "Fix flaky lexer. Thanks."),
                summary("e", "Fix flaky lexer parser"), summary("f", "Fix parser"), summary("g", "Fix parser. Thanks.")]
        # a and b: 3 of 4 words (0.75), joined because b is a with one word at the end. c adds two words, d swaps
        # one, e puts its extra word in the middle: none joins. f is under three words, so g (f plus a tail)
        # is not joined to it either.
        self.assertEqual(near_duplicate_pairs(rows), [("a", "b")])
        result = segregate(rows, holdout_fraction=0.5)
        group = {t["trajectory_id"]: t["split_group"] for t in result["usable"]}
        self.assertEqual(group["a"], group["b"])
        self.assertEqual(len(set(group.values())), 6)
        with self.assertRaisesRegex(ValueError, "near-duplicate"):
            check_separation([dict(rows[0], split="train", split_group="g1"),
                              dict(rows[1], split="holdout", split_group="g2")])

    def test_codex_context_blocks_are_left_out_of_the_opening(self):
        # A Codex session's first user message can carry its <environment_context>: the same settings every
        # time and a folder that differs by one word. Only the ask after it may decide what is a retry.
        def opening(folder, ask):
            return (f"<environment_context>\n  <cwd>/home/dev/work/{folder}</cwd>\n"
                    "  <approval_policy>on-request</approval_policy>\n  <sandbox_mode>workspace-write</sandbox_mode>\n"
                    "  <network_access>restricted</network_access>\n  <shell>zsh</shell>\n</environment_context>\n"
                    f"<user_instructions>Keep commits small.</user_instructions>\n{ask}")

        rows = [summary(f"s{i:02d}", opening(f"project{i}", f"Write the {topic} section for the guide"))
                for i, topic in enumerate(TOPICS[:15])]
        rows.append(summary("s00-retry", opening("elsewhere", "Write the parser section for the guide. Thanks.")))
        rows += [summary(f"bare{i}", opening(f"bare{i}", "")) for i in range(3)]  # only context: no words at all
        self.assertEqual(opening_tokens(rows[0]), frozenset({"write", "parser", "section", "guide"}))
        self.assertEqual(opening_tokens(rows[-1]), frozenset())
        self.assertEqual(near_duplicate_pairs(rows), [("s00", "s00-retry")])
        result = segregate(rows, holdout_fraction=0.2)
        group = {t["trajectory_id"]: t["split_group"] for t in result["usable"]}
        self.assertEqual(group["s00"], group["s00-retry"])
        self.assertEqual(len(set(group.values())), 18)
        self.assertEqual(result["summary"]["near_duplicates"], {"pairs": 1, "joined_groups": 1, "largest_group": 2})
        self.assertGreater(result["summary"]["trajectories"]["holdout"], 0)
        self.assertGreater(result["summary"]["groups"]["holdout"], 0)
        check_separation(result["usable"])

    def test_only_the_first_4000_characters_of_an_opening_count(self):
        head = "Profile the slow export endpoint and report the hot path"
        rows = [summary("a", head + " " + "x" * 4000 + " alpha bravo charlie delta echo"),
                summary("b", head + " " + "x" * 4000 + " kilo lima mike november oscar")]
        self.assertEqual(near_duplicate_pairs(rows), [("a", "b")])

    def test_threshold_is_the_documented_one(self):
        self.assertEqual(NEAR_DUPLICATE, 0.8)


class ApiTests(unittest.TestCase):
    def test_build_trajectories_writes_the_split(self):
        calls = []
        for index in range(10):
            calls += logged_session(f"codex:s{index}", f"Task {index}")
        with tempfile.TemporaryDirectory() as folder:
            storage.save_store(store_of(calls), Path(folder) / "store.db")
            built = api.build_trajectories(state_dir=folder, holdout=0.3)
            out = Path(folder) / "trajectories"
            self.assertEqual(built["out_dir"], str(out))
            self.assertEqual(sorted(p.name for p in out.iterdir()),
                             ["holdout.jsonl", "set_aside.json", "summary.json", "train.jsonl"])
            rows = [json.loads(line) for name in ("train.jsonl", "holdout.jsonl")
                    for line in (out / name).read_text().splitlines()]
            self.assertEqual(len(rows), 10)
            summary = json.loads((out / "summary.json").read_text())
            self.assertEqual(summary["by_agent"]["codex"]["train"] + summary["by_agent"]["codex"]["holdout"], 10)
            self.assertEqual(built["summary"], summary)


class StoreFileTests(unittest.TestCase):
    def calls(self):
        return (logged_session("codex:b", "Second") + logged_session("claude-code:a", "First")
                + proxy_session("t-proxy", "Third"))

    def test_sqlite_store_round_trips_and_streams_by_trace(self):
        store = store_of(self.calls())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "store.db"
            storage.save_store(store, path)
            self.assertEqual(json.loads(json.dumps(storage.load_store(path))), json.loads(json.dumps(store)))
            traces = [[c["call_id"] for c in calls] for calls in storage.iter_trace_calls(path)]
            self.assertEqual([ids[0].rsplit(":", 1)[0] for ids in traces], ["claude-code:a", "codex:b", "t-proxy"])
            self.assertEqual(traces[1], [f"codex:b:{i}" for i in range(4)])
            only = [calls[0]["trace_id"] for calls in storage.iter_trace_calls(path, {"perch", "codex"})]
            self.assertEqual(only, ["codex:b", "t-proxy"])
            self.assertEqual([p.name for p in Path(folder).iterdir()], ["store.db"])  # no temp file left

    def test_streamed_split_matches_the_in_memory_split(self):
        calls = []
        for index in range(12):
            calls += logged_session(f"codex:s{index}", f"Task {index}")
        store = store_of(calls)
        expected = segregate(build_trajectories(store), holdout_fraction=0.3)
        with tempfile.TemporaryDirectory() as folder:
            for name in ("store.db", "store.json"):  # an older JSON store still works
                path = Path(folder) / name
                storage.save_store(store, path)
                out = Path(folder) / ("out-" + name)
                result = split_store_file(path, out, holdout_fraction=0.3)
                self.assertEqual(result["summary"], expected["summary"])
                written = [json.loads(line) for split in ("train", "holdout")
                           for line in (out / f"{split}.jsonl").read_text().splitlines()]
                self.assertEqual(sorted(written, key=lambda t: t["trajectory_id"]),
                                 sorted(expected["usable"], key=lambda t: t["trajectory_id"]))


    def test_streamed_writer_matches_the_in_memory_store(self):
        calls = self.calls() + logged_session("codex:copy", "Copy")
        kept = sorted((c for c in calls if c["trace_id"] != "codex:copy"),
                      key=lambda c: (c["trace_id"], c["call_index"], c["call_id"]))  # import order: by trace
        expected = store_of(kept)
        with tempfile.TemporaryDirectory() as folder:
            writer = storage.StoreWriter(Path(folder) / "store.db")
            for call in reversed(calls):  # any arrival order: the store is kept in trace order
                writer.add([call])
            summary = writer.finish(drop_traces={"codex:copy"})
            loaded = storage.load_store(Path(folder) / "store.db")
            self.assertEqual(json.loads(json.dumps(loaded["calls"])), json.loads(json.dumps(expected["calls"])))
            self.assertEqual(loaded["traces"], expected["traces"])
            self.assertEqual(loaded["sessions"], expected["sessions"])
            self.assertEqual(loaded["totals"], expected["totals"])
            self.assertEqual(summary["totals"], expected["totals"])
            self.assertEqual([p.name for p in Path(folder).iterdir()], ["store.db"])

    def test_a_failed_import_keeps_the_old_store(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "store.db"
            storage.save_store(store_of(self.calls()), path)
            writer = storage.StoreWriter(path)
            writer.add(logged_session("codex:new", "New"))
            writer.abort()
            self.assertEqual(storage.load_store(path)["totals"]["traces"], 3)
            self.assertEqual([p.name for p in Path(folder).iterdir()], ["store.db"])

if __name__ == "__main__":
    unittest.main()
