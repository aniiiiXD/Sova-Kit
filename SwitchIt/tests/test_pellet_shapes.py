"""Importers against store layouts found on a real machine in December 2026.

Every fixture copies the shape of a real store (tables, keys, record order)
with invented values: OpenCode's session_v2/session_message tables beside
the legacy message/part tables, Codex forks that replay their parent's
history, Codex threads stored twice under two ids, the Cursor editor's
state.vscdb, and OpenClaw session files.
"""

import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from switchit.importers.codex import import_codex
from switchit.importers.cursor_editor import import_cursor_editor
from switchit.importers.openclaw import import_openclaw
from switchit.importers.opencode import import_opencode
from switchit.importers.registry import drop_copied_traces, import_agent_sessions
from switchit.normalization import make_call
from switchit.importers.layouts import session_files


def replies(calls):
    return [c for c in calls if c["model"] not in ("user-turn", "tool-result", "tool-call", "custom-tool-call")]


class OpenCodeTablesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.db = self.tmp / "opencode.db"
        connection = sqlite3.connect(self.db)
        connection.executescript(
            "CREATE TABLE message (id TEXT PRIMARY KEY, session_id TEXT, time_created INTEGER,"
            " time_updated INTEGER, data TEXT);"
            "CREATE TABLE part (id TEXT PRIMARY KEY, message_id TEXT, session_id TEXT,"
            " time_created INTEGER, time_updated INTEGER, data TEXT);"
            "CREATE TABLE session_v2 (id TEXT PRIMARY KEY, parent_id TEXT, title TEXT, time_created INTEGER);"
            "CREATE TABLE session_message (id TEXT PRIMARY KEY, session_id TEXT, type TEXT, seq INTEGER,"
            " time_created INTEGER, time_updated INTEGER, data TEXT);"
        )
        tokens = lambda i, o, r, w: {"input": i, "output": o, "reasoning": 0, "cache": {"read": r, "write": w}}
        # ses_a was migrated: its reply is in both generations with the same id.
        connection.execute("INSERT INTO message VALUES ('msg_a1', 'ses_a', 1, 1, ?)", (json.dumps({
            "role": "assistant", "providerID": "anthropic", "modelID": "fable-5",
            "tokens": tokens(10, 5, 100, 20), "finish": "stop"}),))
        connection.execute("INSERT INTO part VALUES ('prt_1', 'msg_a1', 'ses_a', 1, 1, ?)",
                           (json.dumps({"type": "text", "text": "old copy"}),))
        # ses_old exists only in the legacy tables.
        connection.execute("INSERT INTO message VALUES ('msg_o1', 'ses_old', 1, 1, ?)", (json.dumps({
            "role": "assistant", "providerID": "openai", "modelID": "terra-1",
            "tokens": tokens(7, 3, 0, 0), "finish": "stop"}),))
        rows = [
            ("msg_u0", "ses_a", "user", 1, {"text": "Fix the build", "time": {"created": 1795000000000}}),
            ("msg_a1", "ses_a", "assistant", 2, {
                "agent": "build", "model": {"providerID": "anthropic", "id": "fable-5", "variant": "default"},
                "content": [{"type": "reasoning", "text": "thinking"},
                            {"type": "text", "text": "Fixed."},
                            {"type": "tool", "id": "t1", "name": "bash",
                             "state": {"status": "completed", "input": {"command": "make"}}}],
                "finish": "tool-calls", "tokens": tokens(10, 5, 100, 20), "time": {"created": 1795000001000}}),
            ("msg_i0", "ses_a", "idle", 3, {"time": {"created": 1795000002000}, "outcome": "done"}),
            ("msg_b1", "ses_b", "assistant", 1, {
                "agent": "build", "model": {"providerID": "openai", "id": "terra-1", "variant": "x"},
                "content": [{"type": "text", "text": "Hi"}], "finish": "error",
                "error": {"type": "api", "message": "boom"}, "time": {"created": 1795000003000}}),
            ("msg_c1", "ses_b", "compaction", 2, {"model": {"id": "terra-1"}, "tokens": tokens(1, 1, 0, 0)}),
        ]
        for message_id, session_id, kind, seq, data in rows:
            connection.execute("INSERT INTO session_message VALUES (?, ?, ?, ?, 1, 1, ?)",
                               (message_id, session_id, kind, seq, json.dumps(data)))
        connection.commit()
        connection.close()

    def test_reads_new_and_legacy_tables_once(self):
        calls = import_opencode(self.db)
        found = replies(calls)
        self.assertEqual(sorted(c["call_id"] for c in found), ["msg_a1", "msg_b1", "msg_o1"])
        self.assertEqual({c["trace_id"] for c in calls}, {"opencode:ses_a", "opencode:ses_b", "opencode:ses_old"})
        first = next(c for c in found if c["call_id"] == "msg_a1")
        self.assertEqual(first["response"]["text"], "Fixed.")  # new table wins over the legacy copy
        self.assertEqual(first["response"]["tool_calls"][0]["name"], "bash")
        self.assertEqual(first["model"], "fable-5")
        self.assertEqual(first["usage"]["input_tokens"], 130)  # input + cache read + cache write
        self.assertEqual(first["usage"]["cache_read_input_tokens"], 100)
        self.assertEqual(first["usage"]["cache_write_input_tokens"], 20)
        self.assertEqual(first["timestamp"], "2026-11-18T11:06:41Z")
        self.assertIsNone(next(c for c in found if c["call_id"] == "msg_b1")["usage"])
        self.assertEqual(len([c for c in calls if c["model"] == "user-turn"]), 1)

    def test_tool_results_follow_their_reply(self):
        connection = sqlite3.connect(self.db)
        connection.execute("INSERT INTO session_message VALUES ('msg_t1', 'ses_t', 'assistant', 1, 1, 1, ?)", (json.dumps({
            "model": {"providerID": "anthropic", "id": "fable-5"}, "finish": "tool-calls",
            "content": [{"type": "tool", "id": "t-ok", "name": "read",
                         "state": {"status": "completed", "input": {"path": "a"},
                                   "content": [{"type": "text", "text": "line one"},
                                               {"type": "file", "name": "a.png", "mime": "image/png", "uri": "x"}]}},
                        {"type": "tool", "id": "t-bad", "name": "bash",
                         "state": {"status": "error", "input": {}, "error": {"type": "tool", "message": "exit 1"}}},
                        {"type": "tool", "id": "t-run", "name": "bash", "state": {"status": "running", "input": {}}}]}),))
        connection.execute("INSERT INTO message VALUES ('msg_o2', 'ses_old', 2, 2, ?)", (json.dumps({
            "role": "assistant", "providerID": "openai", "modelID": "terra-1"}),))
        connection.execute("INSERT INTO part VALUES ('prt_o2', 'msg_o2', 'ses_old', 2, 2, ?)", (json.dumps({
            "type": "tool", "tool": "grep", "callID": "call-9",
            "state": {"status": "completed", "input": {"q": "x"}, "output": "3 matches", "title": "grep"}}),))
        connection.commit()
        connection.close()
        calls = import_opencode(self.db)
        results = {c["request"]["messages"][0]["tool_call_id"]: c for c in calls if c["model"] == "tool-result"
                   and c["trace_id"] in ("opencode:ses_t", "opencode:ses_old")}
        self.assertEqual(set(results), {"t-ok", "t-bad", "call-9"})  # still running: no result yet
        self.assertEqual(results["t-ok"]["request"]["messages"][0]["content"], "line one\n[file a.png]")
        self.assertEqual(results["t-bad"]["request"]["messages"][0]["content"], "Error: exit 1")
        self.assertEqual(results["call-9"]["request"]["messages"][0]["content"], "3 matches")
        legacy = next(c for c in calls if c["call_id"] == "msg_o2")
        self.assertEqual(legacy["response"]["tool_calls"][0]["id"], "call-9")
        session = [c for c in calls if c["trace_id"] == "opencode:ses_t"]
        self.assertEqual([c["model"] for c in session], ["fable-5", "tool-result", "tool-result"])
        self.assertEqual([c["call_index"] for c in session], [0, 1, 2])

    def test_live_database_is_read_through_a_copy(self):
        # A writer holding the database open must not block or be touched.
        holder = sqlite3.connect(self.db)
        holder.execute("BEGIN IMMEDIATE")
        try:
            self.assertEqual(len(replies(import_opencode(self.db))), 3)
        finally:
            holder.rollback()
            holder.close()


def _write_jsonl(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(line) for line in lines) + "\n", encoding="utf-8")


def _usage_record(n, output):
    return {"timestamp": f"2026-11-05T10:05:3{n}.000Z", "type": "token_usage_record", "payload": {
        "thread_id": "child", "response_id": f"r{n}",
        "usage": {"input_tokens": 1000 * n, "cached_input_tokens": 500, "cache_write_input_tokens": 0,
                  "output_tokens": output, "reasoning_output_tokens": 0, "total_tokens": 0}}}


def _message(ts, role, text):
    kind = "output_text" if role == "assistant" else "input_text"
    return {"timestamp": ts, "type": "response_item",
            "payload": {"type": "message", "role": role, "content": [{"type": kind, "text": text}]}}


class CodexForkReplayTest(unittest.TestCase):
    def test_fork_skips_the_parent_history_it_replays(self):
        burst = "2026-11-05T10:05:19.103Z"
        lines = [
            {"timestamp": burst, "type": "session_meta", "payload": {
                "id": "child", "session_id": "root", "forked_from_id": "root",
                "source": {"subagent": {"thread_spawn": {"parent_thread_id": "root"}}}}},
            {"timestamp": burst, "type": "session_meta", "payload": {"id": "root", "session_id": "root"}},
            {"timestamp": burst, "type": "compacted", "payload": {"message": "summary"}},
            {"timestamp": burst, "type": "turn_context", "payload": {"model": "parent-model"}},
            _message(burst, "user", "parent task"),
            _message(burst, "assistant", "parent answer one"),
            {"timestamp": burst, "type": "response_item", "payload": {
                "type": "custom_tool_call", "call_id": "parent_call", "name": "apply_patch", "input": "x"}},
            _message("2026-11-05T10:05:19.108Z", "assistant", "parent answer two"),
            {"timestamp": "2026-11-05T10:05:19.135Z", "type": "event_msg",
             "payload": {"type": "thread_settings_applied"}},
            {"timestamp": "2026-11-05T10:05:20.000Z", "type": "turn_context", "payload": {"model": "child-model"}},
            _message("2026-11-05T10:05:20.468Z", "user", "child task"),
            {"timestamp": "2026-11-05T10:05:30.000Z", "type": "response_item", "payload": {
                "type": "custom_tool_call", "call_id": "child_call", "name": "apply_patch", "input": "y"}},
            _usage_record(1, 40),
            _message("2026-11-05T10:05:32.000Z", "assistant", "child done"),
            _usage_record(2, 9),
        ]
        path = Path(tempfile.mkdtemp()) / "rollout-2026-11-05T15-35-19-child.jsonl"
        _write_jsonl(path, lines)
        calls = import_codex(path)
        texts = [c["response"]["text"] for c in replies(calls)]
        self.assertEqual(texts, ["child done"])
        self.assertNotIn("parent_call", json.dumps([c["call_id"] for c in calls]))
        reply = replies(calls)[0]
        self.assertEqual(reply["model"], "child-model")
        self.assertEqual(reply["usage"]["output_tokens"], 9)
        tool = next(c for c in calls if c["model"] == "custom-tool-call")
        self.assertEqual(tool["usage"]["output_tokens"], 40)  # the first request had only a tool call
        self.assertEqual({c["trace_id"] for c in calls}, {"codex:root"})

    def test_fork_without_marker_ends_replay_at_first_usage_or_late_line(self):
        burst = "2026-11-05T10:05:19.103Z"
        lines = [
            {"timestamp": burst, "type": "session_meta", "payload": {"id": "child", "session_id": "root",
                                                                      "forked_from_id": "root"}},
            {"timestamp": burst, "type": "session_meta", "payload": {"id": "root", "session_id": "root"}},
            _message(burst, "assistant", "parent answer"),
            _message("2026-11-05T10:05:25.000Z", "assistant", "child answer"),
            _usage_record(1, 5),
        ]
        path = Path(tempfile.mkdtemp()) / "rollout-child.jsonl"
        _write_jsonl(path, lines)
        self.assertEqual([c["response"]["text"] for c in replies(import_codex(path))], ["child answer"])


class CodexContinuationFileTest(unittest.TestCase):
    def test_thread_continued_in_a_second_file_keeps_ids_unique(self):
        folder = Path(tempfile.mkdtemp())
        thread = "01a12466-f71e-7502-804a-ef937e79c8ed"
        def rollout(name, day):
            path = folder / name
            _write_jsonl(path, [
                {"timestamp": f"2026-10-{day}T06:00:00.000Z", "type": "session_meta", "payload": {"id": thread}},
                _message(f"2026-10-{day}T06:00:01.000Z", "user", "next step"),
                {"timestamp": f"2026-10-{day}T06:00:02.000Z", "type": "response_item", "payload": {
                    "type": "function_call_output", "call_id": "c9", "output": "ok"}},
                _message(f"2026-10-{day}T06:00:03.000Z", "assistant", "done")])
            return str(path)
        sessions = [{"agent": "codex", "path": rollout(f"rollout-2026-10-10T11-31-31-{thread}.jsonl", 10)},
                    {"agent": "codex", "path": rollout(
                        f"rollout-2026-10-11T11-55-08-{thread}_01a129a2-f74c-7652-aa69-9ff1066c897b.jsonl", 11)}]
        calls = import_agent_sessions(sessions)
        ids = [c["call_id"] for c in calls]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual({c["trace_id"] for c in calls}, {f"codex:{thread}"})
        self.assertEqual(len(replies(calls)), 2)


class CopiedSessionTest(unittest.TestCase):
    def _rollout(self, folder, thread_id, provider, extra=()):
        lines = [
            {"timestamp": "2026-09-04T05:08:11.807Z", "type": "session_meta", "payload": {
                "id": thread_id, "session_id": thread_id, "model_provider": provider}},
            {"timestamp": "2026-09-04T05:08:12.000Z", "type": "turn_context", "payload": {"model": "terra-1"}},
            _message("2026-09-04T05:08:13.000Z", "user", "Plan the release"),
            {"timestamp": "2026-09-04T05:08:14.000Z", "type": "response_item", "payload": {
                "type": "function_call", "call_id": "call_1", "name": "shell", "arguments": "{}"}},
            {"timestamp": "2026-09-04T05:08:15.000Z", "type": "response_item", "payload": {
                "type": "function_call_output", "call_id": "call_1", "output": "ok"}},
            _message("2026-09-04T05:08:16.000Z", "assistant", "Release planned."),
            *extra,
        ]
        path = folder / f"rollout-2026-09-04T10-38-11-{thread_id}.jsonl"
        _write_jsonl(path, lines)
        return str(path)

    def test_thread_stored_twice_is_imported_once(self):
        folder = Path(tempfile.mkdtemp())
        original = "01a06ad1-399b-7832-aaf7-8b38a6c8aaaa"
        copy = "3a710c2e-5126-5969-8638-813a7518bbbb"   # name-based (v5) id, as Codex gave the copies
        distinct = "01a06ad1-1111-7000-8000-000000000000"
        sessions = [{"agent": "codex", "path": self._rollout(folder, copy, "vercel")},
                    {"agent": "codex", "path": self._rollout(folder, original, "openai")}]
        distinct_path = folder / f"rollout-{distinct}.jsonl"
        _write_jsonl(distinct_path, [
            {"timestamp": "2026-09-05T01:00:00.000Z", "type": "session_meta", "payload": {"id": distinct}},
            _message("2026-09-05T01:00:01.000Z", "user", "Plan the release"),
            _message("2026-09-05T01:00:02.000Z", "assistant", "Release planned.")])
        sessions.append({"agent": "codex", "path": str(distinct_path)})
        calls = import_agent_sessions(sessions)
        self.assertEqual({c["trace_id"] for c in calls}, {f"codex:{original}", f"codex:{distinct}"})
        ids = [c["call_id"] for c in calls]
        self.assertEqual(len(ids), len(set(ids)))  # the copy's call_1 no longer repeats
        canonical = [make_call(raw, "agents", "x") for raw in calls]
        self.assertEqual(len(replies(canonical)), 2)

    def test_session_contained_in_a_longer_one_is_counted_once(self):
        folder = Path(tempfile.mkdtemp())
        short = "01a06ad1-399b-7832-aaf7-8b38a6c8aaaa"
        longer = "01a06ad1-0000-7000-8000-000000000000"
        sessions = [{"agent": "codex", "path": self._rollout(folder, short, "openai")},
                    {"agent": "codex", "path": self._rollout(folder, longer, "openai", extra=[
                        _message("2026-09-04T05:09:00.000Z", "assistant", "And one more thing.")])}]
        calls = import_agent_sessions(sessions)
        self.assertEqual({c["trace_id"] for c in calls}, {f"codex:{longer}"})
        self.assertEqual(len(replies(calls)), 2)

    def test_untimed_calls_are_never_dropped(self):
        calls = [{"trace_id": "x:a", "model": "m", "request": {}, "response": {"text": "same"}},
                 {"trace_id": "x:b", "model": "m", "request": {}, "response": {"text": "same"}}]
        self.assertEqual(drop_copied_traces(calls), calls)


class CodexImportedThreadTest(unittest.TestCase):
    """Codex Desktop imports Claude Code sessions as threads with no model and
    a closing token report of zeros; the manifest names the source file."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.claude = self.tmp / ".claude" / "projects" / "-work" / "claude-session-1.jsonl"
        _write_jsonl(self.claude, [
            {"type": "user", "sessionId": "claude-session-1", "timestamp": "2026-12-01T10:00:00Z",
             "message": {"role": "user", "content": "Refactor"}},
            {"type": "assistant", "sessionId": "claude-session-1", "timestamp": "2026-12-01T10:00:05Z",
             "message": {"id": "msg_1", "role": "assistant", "model": "claude-fable-5",
                         "content": [{"type": "text", "text": "Done."}],
                         "usage": {"input_tokens": 3, "output_tokens": 9}}}])
        home = self.tmp / "codex"
        self.rollout = home / "sessions" / "2026" / "12" / "05" / "rollout-2026-12-05T19-14-09-imp-1.jsonl"
        zeros = {"input_tokens": 0, "cached_input_tokens": 0, "cache_write_input_tokens": 0,
                 "output_tokens": 0, "reasoning_output_tokens": 0, "total_tokens": 1200}
        _write_jsonl(self.rollout, [
            {"timestamp": "2026-12-05T13:44:09.000Z", "type": "session_meta",
             "payload": {"id": "imp-1", "session_id": "imp-1", "model_provider": "openai"}},
            {"timestamp": "2026-12-05T13:44:09.001Z", "type": "event_msg", "payload": {"type": "task_started"}},
            _message("2026-12-05T13:44:09.002Z", "user", "Refactor"),
            _message("2026-12-05T13:44:09.003Z", "assistant", "Done."),
            {"timestamp": "2026-12-05T13:44:09.004Z", "type": "event_msg", "payload": {
                "type": "token_count", "info": {"total_token_usage": zeros, "last_token_usage": zeros}}}])
        (home / "external_agent_session_imports.json").write_text(json.dumps({"records": [{
            "source_path": str(self.claude), "content_sha256": "0" * 64, "imported_thread_id": "imp-1",
            "imported_at": 1, "source_modified_at": 1, "connector_names": []}],
            "detected_connector_records": []}), encoding="utf-8")

    def test_imported_thread_is_marked_and_has_no_usage(self):
        calls = import_codex(self.rollout)
        reply = replies(calls)[0]
        self.assertEqual(reply["provider"], "anthropic")
        self.assertIsNone(reply["model"])
        self.assertIsNone(reply["usage"])  # the all-zero report is not usage
        self.assertEqual(reply["imported_from"]["session_id"], "claude-session-1")

    def test_copy_is_dropped_when_the_original_is_imported_too(self):
        both = import_agent_sessions([{"agent": "codex", "path": str(self.rollout)},
                                      {"agent": "claude-code", "path": str(self.claude)}])
        self.assertEqual({c["trace_id"] for c in both}, {"claude-code:claude-session-1"})
        alone = import_agent_sessions([{"agent": "codex", "path": str(self.rollout)}])
        self.assertEqual({c["trace_id"] for c in alone}, {"codex:imp-1"})


class CursorEditorTest(unittest.TestCase):
    def test_reads_listed_bubbles_in_order(self):
        db = Path(tempfile.mkdtemp()) / "state.vscdb"
        connection = sqlite3.connect(db)
        connection.executescript(
            "CREATE TABLE ItemTable (key TEXT UNIQUE ON CONFLICT REPLACE, value BLOB);"
            "CREATE TABLE cursorDiskKV (key TEXT UNIQUE ON CONFLICT REPLACE, value BLOB);")
        headers = [{"bubbleId": b, "type": t} for b, t in
                   [("u1", 1), ("a1", 2), ("a2", 2), ("a3", 2), ("a4", 2), ("a2", 2)]]
        composers = {
            "comp-1": {"_v": 16, "composerId": "comp-1", "status": "completed",
                       "fullConversationHeadersOnly": headers, "modelConfig": {"modelName": "default"}},
            "comp-empty": {"_v": 16, "composerId": "comp-empty", "status": "none",
                           "fullConversationHeadersOnly": [], "modelConfig": {"modelName": "default"}},
        }
        zero = {"inputTokens": 0, "outputTokens": 0}
        bubbles = {
            "u1": {"_v": 3, "type": 1, "bubbleId": "u1", "text": "Add tests", "tokenCount": zero,
                   "createdAt": "2026-11-07T10:00:00.000Z"},
            "a1": {"_v": 3, "type": 2, "bubbleId": "a1", "text": "", "thinking": {"text": "hmm"},
                   "tokenCount": zero, "createdAt": "2026-11-07T10:00:01.000Z"},
            "a2": {"_v": 3, "type": 2, "bubbleId": "a2", "text": "",
                   "toolFormerData": {"toolCallId": "tc1", "name": "read_file", "tool": 5,
                                      "params": json.dumps({"path": "a.py"}), "modelCallId": "m1",
                                      "status": "completed", "result": json.dumps({"contents": "x = 1"})},
                   "tokenCount": zero, "createdAt": "2026-11-07T10:00:02.000Z"},
            "a3": {"_v": 3, "type": 2, "bubbleId": "a3", "text": "Tests added.",
                   "modelInfo": {"modelName": "composer-2.5"},
                   "tokenCount": {"inputTokens": 1200, "outputTokens": 80},
                   "createdAt": "2026-11-07T10:00:03.000Z"},
            "a4": {"_v": 3, "type": 2, "bubbleId": "a4", "text": "", "tokenCount": zero},
            "stale": {"_v": 3, "type": 2, "bubbleId": "stale", "text": "superseded answer"},
        }
        for composer_id, data in composers.items():
            connection.execute("INSERT INTO cursorDiskKV VALUES (?, ?)",
                               (f"composerData:{composer_id}", json.dumps(data)))
        for bubble_id, data in bubbles.items():
            connection.execute("INSERT INTO cursorDiskKV VALUES (?, ?)",
                               (f"bubbleId:comp-1:{bubble_id}", json.dumps(data)))
        connection.execute("INSERT INTO cursorDiskKV VALUES ('agentKv:blob:ab12', ?)", (b"\x0a\x01",))
        connection.commit()
        connection.close()
        calls = import_cursor_editor(db)
        self.assertEqual({c["trace_id"] for c in calls}, {"cursor-editor:comp-1"})
        found = replies(calls)
        self.assertEqual([c["call_id"] for c in found], ["comp-1:a2", "comp-1:a3"])
        self.assertEqual(found[0]["response"]["tool_calls"][0],
                         {"id": "tc1", "name": "read_file", "arguments": {"path": "a.py"}})
        self.assertEqual(found[0]["model"], "default")
        self.assertIsNone(found[0]["usage"])  # Cursor writes zero counts
        self.assertEqual(found[1]["model"], "composer-2.5")
        self.assertEqual(found[1]["usage"]["input_tokens"], 1200)
        self.assertEqual(len([c for c in calls if c["model"] == "user-turn"]), 1)
        self.assertEqual([c["model"] for c in calls][1:4], ["default", "tool-result", "composer-2.5"])
        result = calls[2]["request"]["messages"][0]
        self.assertEqual((result["tool_call_id"], result["name"]), ("tc1", "read_file"))
        self.assertEqual(json.loads(result["content"]), {"contents": "x = 1"})

    def test_tool_results_only_for_finished_calls(self):
        from switchit.importers.cursor_editor import _tool_result
        self.assertEqual(_tool_result({"name": "run", "status": "error", "error": {"message": "denied"}}),
                         "Error: denied")
        self.assertIsNone(_tool_result({"name": "run", "status": "loading"}))
        self.assertIsNone(_tool_result({"name": "run", "status": "cancelled", "result": "partial"}))
        self.assertIsNone(_tool_result({"name": "edit", "status": "completed", "result": None}))


class OpenClawTest(unittest.TestCase):
    def test_session_and_reset_files(self):
        folder = Path(tempfile.mkdtemp()) / "agents" / "main" / "sessions"
        def session(session_id, turns, minute):
            stamp = lambda second: f"2026-03-26T23:{minute:02d}:0{second}Z"
            lines = [{"type": "session", "version": 3, "id": session_id, "timestamp": stamp(0),
                      "cwd": "/tmp/w"},
                     {"type": "model_change", "id": "mc", "parentId": None, "timestamp": "2026-03-26T23:00:00Z",
                      "provider": "fireworks", "modelId": "kimi-k3"}]
            for n in range(turns):
                lines.append({"type": "message", "id": f"u{n}", "parentId": None, "timestamp": stamp(1),
                              "message": {"role": "user", "content": [{"type": "text", "text": "hi"}]}})
                lines.append({"type": "message", "id": f"a{n}", "parentId": f"u{n}",
                              "timestamp": stamp(2),
                              "message": {"role": "assistant", "content": [
                                  {"type": "text", "text": "hello"},
                                  {"type": "toolCall", "id": f"t{n}", "name": "exec", "arguments": {"cmd": "ls"}}],
                                  "api": "openai-completions", "provider": "fireworks", "model": "kimi-k3",
                                  "usage": {"input": 100, "output": 7, "cacheRead": 50, "cacheWrite": 0,
                                            "totalTokens": 157, "cost": {"total": 0}},
                                  "stopReason": "toolUse"}})
                lines.append({"type": "message", "id": f"r{n}", "parentId": f"a{n}",
                              "timestamp": stamp(3),
                              "message": {"role": "toolResult", "toolCallId": f"t{n}", "toolName": "exec",
                                          "content": [{"type": "text", "text": "a.txt"}]}})
            return lines
        _write_jsonl(folder / "s-live.jsonl", session("s-live", 1, 10))
        _write_jsonl(folder / "s-old.jsonl.reset.2026-03-26T23-59-49.043Z", session("s-old", 2, 20))
        (folder / "sessions.json").write_text("{}", encoding="utf-8")
        found = session_files("openclaw", folder.parent.parent)
        self.assertEqual(len(found), 2)
        calls = import_agent_sessions(found)
        self.assertEqual({c["trace_id"] for c in calls}, {"openclaw:s-live", "openclaw:s-old"})
        found_replies = replies(calls)
        self.assertEqual(len(found_replies), 3)
        self.assertEqual(found_replies[0]["usage"]["input_tokens"], 150)
        self.assertEqual(found_replies[0]["response"]["tool_calls"][0]["name"], "exec")
        self.assertEqual(len([c for c in calls if c["model"] == "tool-result"]), 3)


class LayoutTest(unittest.TestCase):
    def test_claude_desktop_sessions_skip_audit_copies(self):
        root = Path(tempfile.mkdtemp()) / "local-agent-mode-sessions"
        session = root / "org" / "acct" / "local_1"
        _write_jsonl(session / "audit.jsonl", [{"type": "user"}])
        _write_jsonl(session / ".claude" / "projects" / "-sessions-x" / "s1.jsonl", [{"type": "user"}])
        found = session_files("claude-code", root)
        self.assertEqual([Path(e["path"]).name for e in found], ["s1.jsonl"])

    def test_database_agents_are_found_as_single_files(self):
        folder = Path(tempfile.mkdtemp())
        (folder / "opencode.db").write_bytes(b"")
        (folder / "state.vscdb").write_bytes(b"")
        found = session_files("opencode", folder / "opencode.db") + session_files("cursor-editor", folder)
        self.assertEqual(sorted(e["agent"] for e in found), ["cursor-editor", "opencode"])
        with self.assertRaises(FileNotFoundError):
            session_files("opencode", folder / "missing.db")


if __name__ == "__main__":
    unittest.main()
