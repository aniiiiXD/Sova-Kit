"""Trajectories: ordered steps from calls, and a train/holdout split that does not leak."""
import json
from pathlib import Path
import tempfile
import unittest

from switchit import cli, storage
from switchit.normalization import make_call
from switchit.trajectories import build_trajectories, check_separation, segregate, split_store_file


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


class CommandTests(unittest.TestCase):
    def test_command_writes_the_split(self):
        calls = []
        for index in range(10):
            calls += logged_session(f"codex:s{index}", f"Task {index}")
        with tempfile.TemporaryDirectory() as folder:
            storage.save_store(store_of(calls), Path(folder) / "store.db")
            self.assertEqual(cli.main(["trajectories", "--state-dir", folder, "--holdout", "0.3"]), 0)
            out = Path(folder) / "trajectories"
            self.assertEqual(sorted(p.name for p in out.iterdir()),
                             ["holdout.jsonl", "set_aside.json", "summary.json", "train.jsonl"])
            rows = [json.loads(line) for name in ("train.jsonl", "holdout.jsonl")
                    for line in (out / name).read_text().splitlines()]
            self.assertEqual(len(rows), 10)
            summary = json.loads((out / "summary.json").read_text())
            self.assertEqual(summary["by_agent"]["codex"]["train"] + summary["by_agent"]["codex"]["holdout"], 10)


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
