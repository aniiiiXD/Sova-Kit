"""The capture proxy against a fake local upstream: answers pass through
byte for byte, and each model call becomes one importable trace line."""

import http.client
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from switchit.importers.files import import_jsonl
from switchit.normalization import make_call
from switchit.proxy import decode_body, serve, server_status, summarize

KEY = "sk-test-0123456789abcdefghij"

CHAT_ANSWER = {
    "id": "chatcmpl-1", "model": "gpt-test",
    "choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
        {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{\"order\": 7}"}}]},
        "finish_reason": "tool_calls"}],
    "usage": {"prompt_tokens": 120, "completion_tokens": 9, "prompt_tokens_details": {"cached_tokens": 100}},
}

CHAT_STREAM = [
    {"id": "chatcmpl-2", "model": "gpt-test", "choices": [{"delta": {"role": "assistant", "content": "Hel"}}]},
    {"id": "chatcmpl-2", "model": "gpt-test", "choices": [{"delta": {"content": "lo"}, "finish_reason": "stop"}]},
    {"id": "chatcmpl-2", "model": "gpt-test", "choices": [], "usage": {"prompt_tokens": 30, "completion_tokens": 2}},
]

MESSAGES_STREAM = [
    ("message_start", {"type": "message_start", "message": {"id": "msg_1", "model": "claude-test",
        "usage": {"input_tokens": 5, "cache_read_input_tokens": 400, "cache_creation_input_tokens": 20,
                  "output_tokens": 1}}}),
    ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
    ("content_block_delta", {"type": "content_block_delta", "index": 0,
                             "delta": {"type": "text_delta", "text": "Checking."}}),
    ("content_block_start", {"type": "content_block_start", "index": 1,
                             "content_block": {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}}}),
    ("content_block_delta", {"type": "content_block_delta", "index": 1,
                             "delta": {"type": "input_json_delta", "partial_json": "{\"order\""}}),
    ("content_block_delta", {"type": "content_block_delta", "index": 1,
                             "delta": {"type": "input_json_delta", "partial_json": ": 7}"}}),
    ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 31}}),
    ("message_stop", {"type": "message_stop"}),
]

RESPONSES_DONE = {"id": "resp_1", "model": "gpt-test", "status": "completed", "output": [
    {"type": "message", "content": [{"type": "output_text", "text": "Done."}]},
    {"type": "function_call", "call_id": "fc_1", "name": "lookup", "arguments": "{\"order\": 8}"}],
    "usage": {"input_tokens": 50, "output_tokens": 4, "input_tokens_details": {"cached_tokens": 40}}}


class FakeUpstream(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    seen = []

    def log_message(self, *args):
        pass

    def do_GET(self):
        self._json(200, {"data": [{"id": "gpt-test"}]})

    def do_HEAD(self):
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self):
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        body = json.loads(decode_body(raw, self.headers.get("Content-Encoding")))
        FakeUpstream.seen.append({"path": self.path, "headers": dict(self.headers), "body": body, "raw": raw})
        if body.get("model") == "broken":
            return self._json(429, {"error": {"message": "rate limited"}})
        if self.path == "/v1/chat/completions" and not body.get("stream"):
            return self._json(200, CHAT_ANSWER)
        if self.path == "/v1/chat/completions":
            return self._sse([(None, chunk) for chunk in CHAT_STREAM] + [(None, "[DONE]")])
        if self.path == "/v1/messages":
            return self._sse(MESSAGES_STREAM)
        if self.path.endswith("/responses") and body.get("model") == "unlabeled":
            return self._unlabeled_stream()
        if self.path.endswith("/responses"):
            return self._sse([("response.created", {"type": "response.created", "response": {"id": "resp_1"}}),
                              ("response.completed", {"type": "response.completed", "response": RESPONSES_DONE})])
        self._json(404, {"error": "unknown"})

    def _unlabeled_stream(self):
        """Like the ChatGPT backend: chunked events with no Content-Type at all."""
        self.send_response(200)
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        event = "event: response.completed\ndata: " + json.dumps({"type": "response.completed", "response": RESPONSES_DONE}) + "\n\n"
        data = event.encode()
        for start in range(0, len(data), 64):
            piece = data[start:start + 64]
            self.wfile.write(b"%x\r\n%s\r\n" % (len(piece), piece))
        self.wfile.write(b"0\r\n\r\n")

    def _json(self, status, payload):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _sse(self, events):
        lines = []
        for name, data in events:
            if name:
                lines.append(f"event: {name}\n")
            lines.append(f"data: {data if isinstance(data, str) else json.dumps(data)}\n\n")
        data = "".join(lines).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
        FakeUpstream.last_stream = data


class ProxyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.upstream = ThreadingHTTPServer(("127.0.0.1", 0), FakeUpstream)
        threading.Thread(target=cls.upstream.serve_forever, daemon=True).start()
        up = f"http://127.0.0.1:{cls.upstream.server_address[1]}"
        cls.tmp = tempfile.TemporaryDirectory()
        cls.proxy = serve(port=0, routes={"openai": up, "anthropic": up, "local": up}, out_dir=cls.tmp.name, quiet=True)
        threading.Thread(target=cls.proxy.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.proxy.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.proxy.shutdown()
        cls.proxy.server_close()
        cls.upstream.shutdown()
        cls.upstream.server_close()
        cls.tmp.cleanup()

    def setUp(self):
        FakeUpstream.seen = []

    def post(self, path, body, headers=None):
        request = urllib.request.Request(self.base + path, data=json.dumps(body).encode(), method="POST",
                                         headers={"Content-Type": "application/json",
                                                  "Authorization": f"Bearer {KEY}", **(headers or {})})
        with urllib.request.urlopen(request, timeout=10) as answer:
            return answer.read()

    def records(self):
        lines = []
        for path in sorted(Path(self.tmp.name).glob("*.jsonl")):
            lines += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        return lines

    def last(self):
        return self.records()[-1]

    def test_chat_answer_passes_through_and_is_recorded(self):
        body = {"model": "gpt-test", "temperature": 0.2,
                "messages": [{"role": "system", "content": "You route orders."},
                             {"role": "user", "content": "Where is order 7? Mail me at a@b.co"}],
                "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]}
        self.assertEqual(json.loads(self.post("/v1/chat/completions", body)), CHAT_ANSWER)
        seen = FakeUpstream.seen[-1]
        self.assertEqual(seen["body"], body)
        self.assertEqual(seen["headers"]["Authorization"], f"Bearer {KEY}")
        record = self.last()
        self.assertEqual(record["provider"], "openai")
        self.assertEqual(record["call_id"], "chatcmpl-1")
        self.assertEqual(record["response"]["tool_calls"], [{"id": "call_1", "name": "lookup", "arguments": {"order": 7}}])
        self.assertEqual(record["usage"]["input_tokens"], 120)
        self.assertEqual(record["usage"]["cache_read_input_tokens"], 100)
        self.assertEqual(record["context"]["proxy"]["params"], {"temperature": 0.2})
        self.assertEqual(record["request"]["tools"][0]["name"], "lookup")
        self.assertIn("[EMAIL]", record["request"]["messages"][1]["content"])
        self.assertRegex(record["timestamp"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d+\+00:00$")
        self.assertIsInstance(record["latency_ms"], int)
        self.assertNotIn(KEY, json.dumps(self.records()))

    def test_chat_stream_is_relayed_unchanged_and_assembled(self):
        streamed = self.post("/v1/chat/completions", {"model": "gpt-test", "stream": True,
                                                      "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(streamed, FakeUpstream.last_stream)
        record = self.last()
        self.assertEqual(record["response"]["text"], "Hello")
        self.assertEqual(record["response"]["finish_reason"], "stop")
        self.assertEqual((record["usage"]["input_tokens"], record["usage"]["output_tokens"]), (30, 2))
        self.assertTrue(record["context"]["proxy"]["stream"])

    def test_anthropic_stream_rebuilds_text_tool_call_and_cache_usage(self):
        body = {"model": "claude-test", "stream": True, "system": [{"type": "text", "text": "Be brief."}],
                "messages": [{"role": "user", "content": "order 7?"},
                             {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_0", "name": "lookup",
                                                                "input": {"order": 6}}]},
                             {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_0",
                                                           "content": "shipped"}]}],
                "tools": [{"name": "lookup", "input_schema": {"type": "object"}}]}
        streamed = self.post("/v1/messages", body, {"x-api-key": KEY, "anthropic-version": "2023-06-01"})
        self.assertEqual(streamed, FakeUpstream.last_stream)
        sent = {k.lower(): v for k, v in FakeUpstream.seen[-1]["headers"].items()}
        self.assertEqual(sent["x-api-key"], KEY)
        record = self.last()
        self.assertEqual(record["provider"], "anthropic")
        self.assertEqual(record["model"], "claude-test")
        self.assertEqual(record["response"]["text"], "Checking.")
        self.assertEqual(record["response"]["tool_calls"], [{"id": "toolu_1", "name": "lookup", "arguments": {"order": 7}}])
        self.assertEqual(record["usage"]["input_tokens"], 425)
        self.assertEqual(record["usage"]["output_tokens"], 31)
        roles = [m["role"] for m in record["request"]["messages"]]
        self.assertEqual(roles, ["system", "user", "assistant", "tool"])
        self.assertEqual(record["request"]["messages"][3]["tool_call_id"], "toolu_0")
        self.assertEqual(record["request"]["tools"][0]["parameters"], {"type": "object"})
        self.assertNotIn(KEY, json.dumps(self.records()))

    def test_responses_stream_uses_the_final_response(self):
        self.post("/v1/responses", {"model": "gpt-test", "stream": True, "instructions": "Be brief.",
                                    "input": [{"role": "user", "content": [{"type": "input_text", "text": "order 8"}]}]})
        record = self.last()
        self.assertEqual(record["call_id"], "resp_1")
        self.assertEqual(record["response"]["text"], "Done.")
        self.assertEqual(record["response"]["tool_calls"][0]["arguments"], {"order": 8})
        self.assertEqual(record["usage"]["cache_read_input_tokens"], 40)

    def test_turns_of_one_conversation_share_a_trace(self):
        first = [{"role": "system", "content": "S"}, {"role": "user", "content": "task A"}]
        self.post("/v1/chat/completions", {"model": "gpt-test", "messages": first})
        self.post("/v1/chat/completions", {"model": "gpt-test", "messages": first + [
            {"role": "assistant", "content": "ok"}, {"role": "user", "content": "more"}]})
        self.post("/v1/chat/completions", {"model": "gpt-test", "messages": [{"role": "user", "content": "task B"}]})
        a1, a2, b = self.records()[-3:]
        self.assertEqual(a1["trace_id"], a2["trace_id"])
        self.assertEqual((a1["call_index"], a2["call_index"]), (0, 1))
        self.assertNotEqual(a1["trace_id"], b["trace_id"])

    def test_trace_header_wins_and_is_not_forwarded(self):
        self.post("/v1/chat/completions", {"model": "gpt-test", "messages": [{"role": "user", "content": "x"}]},
                  {"x-sova-trace-id": "run-42"})
        self.assertEqual(self.last()["trace_id"], "run-42")
        self.assertNotIn("x-sova-trace-id", {k.lower() for k in FakeUpstream.seen[-1]["headers"]})

    def test_upstream_errors_pass_through_and_are_recorded(self):
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self.post("/v1/chat/completions", {"model": "broken", "messages": [{"role": "user", "content": "x"}]})
        self.assertEqual(caught.exception.code, 429)
        self.assertEqual(json.loads(caught.exception.read()), {"error": {"message": "rate limited"}})
        caught.exception.close()
        record = self.last()
        self.assertEqual(record["error"], "rate limited")
        self.assertEqual(record["context"]["proxy"]["status"], 429)

    def test_named_route_and_other_paths(self):
        self.post("/u/local/v1/chat/completions", {"model": "gpt-test", "messages": [{"role": "user", "content": "x"}]})
        self.assertEqual(FakeUpstream.seen[-1]["path"], "/v1/chat/completions")
        self.assertEqual(self.last()["provider"], "local")
        count = len(self.records())
        with urllib.request.urlopen(self.base + "/v1/models", timeout=10) as answer:
            self.assertEqual(json.loads(answer.read())["data"][0]["id"], "gpt-test")
        self.assertEqual(len(self.records()), count)  # listing models is not a model call
        head = urllib.request.Request(self.base + "/api/hello", method="HEAD")
        with urllib.request.urlopen(head, timeout=10) as answer:  # Claude Code's startup check
            self.assertEqual(answer.status, 200)

    def post_compressed(self, encoding, compress):
        body = {"model": "gpt-test", "stream": True, "instructions": "Be brief.", "input": f"order via {encoding}"}
        request = urllib.request.Request(self.base + "/u/local/backend-api/codex/responses",
                                         data=compress(json.dumps(body).encode()), method="POST",
                                         headers={"Content-Type": "application/json", "Content-Encoding": encoding,
                                                  "Authorization": f"Bearer {KEY}"})
        with urllib.request.urlopen(request, timeout=10) as answer:
            answer.read()
        self.assertEqual(FakeUpstream.seen[-1]["path"], "/backend-api/codex/responses")
        record = self.last()
        self.assertEqual(record["request"]["messages"][-1]["content"], f"order via {encoding}")
        self.assertEqual(record["response"]["text"], "Done.")

    def test_gzip_request_bodies_are_read_and_forwarded_as_sent(self):
        import gzip
        self.post_compressed("gzip", gzip.compress)

    def test_zstd_request_bodies_like_codex_sends(self):
        try:
            from compression import zstd
        except ImportError:
            self.skipTest("zstd needs Python 3.14")
        self.post_compressed("zstd", zstd.compress)

    def test_a_stream_without_a_content_type_is_still_relayed_and_read(self):
        streamed = self.post("/u/local/backend-api/codex/responses",
                             {"model": "unlabeled", "stream": True, "input": "order 8"})
        self.assertIn(b"response.completed", streamed)
        record = self.last()
        self.assertEqual(record["response"]["text"], "Done.")
        self.assertEqual(record["usage"]["input_tokens"], 50)
        self.assertTrue(record["context"]["proxy"]["stream"])

    def test_streams_end_cleanly_on_a_kept_open_connection(self):
        """SDKs and agents keep the connection open: each streamed answer must end with the chunked end
        marker, or the client waits forever. urllib closes the connection, so it cannot tell."""
        host, port = self.proxy.server_address[:2]
        connection = http.client.HTTPConnection(host, port, timeout=5)
        try:
            calls = [("/v1/chat/completions", {"model": "gpt-test", "stream": True,
                                               "messages": [{"role": "user", "content": "hi"}]}),
                     ("/u/local/backend-api/codex/responses", {"model": "unlabeled", "stream": True,
                                                               "input": "order 8"}),
                     ("/v1/chat/completions", {"model": "gpt-test", "stream": True,
                                               "messages": [{"role": "user", "content": "again"}]})]
            bodies = []
            for path, body in calls:  # three requests, one connection
                connection.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
                answer = connection.getresponse()
                self.assertEqual(answer.status, 200)
                bodies.append(answer.read())  # times out if the stream never ends
                self.assertFalse(answer.will_close, path)
        finally:
            connection.close()
        self.assertEqual(bodies[0], FakeUpstream.last_stream)
        self.assertIn(b"response.completed", bodies[1])
        self.assertIn(b"[DONE]", bodies[2])

    def test_status_reports_the_server_and_todays_calls(self):
        self.post("/v1/chat/completions", {"model": "gpt-test", "messages": [{"role": "user", "content": "s"}]})
        running = server_status("127.0.0.1", self.proxy.server_address[1])
        self.assertTrue(running["ok"])
        self.assertGreaterEqual(running["recorded_since_start"], 1)
        self.assertTrue(running["routes"]["local"].startswith("http://127.0.0.1:"))
        today = summarize(running["trace_dir"])
        self.assertEqual(today["calls"], len(self.records()))
        self.assertEqual(today["last_call"]["model"], "gpt-test")
        self.assertIn("openai/gpt-test", today["by_provider_model"])
        self.assertIsNone(server_status("127.0.0.1", 9))  # nothing listens there

    def test_without_glide_nothing_is_decided(self):
        self.post("/v1/chat/completions", {"model": "gpt-test", "messages": [{"role": "user", "content": "g"}]})
        self.assertNotIn("glide", self.last()["context"]["proxy"])
        self.assertIsNone(server_status("127.0.0.1", self.proxy.server_address[1])["glide"])
        self.assertIsNone(self.proxy.router)

    def test_recorded_file_imports_into_canonical_calls(self):
        self.post("/v1/chat/completions", {"model": "gpt-test", "messages": [{"role": "user", "content": "x"}]})
        path = sorted(Path(self.tmp.name).glob("*.jsonl"))[-1]
        calls = [make_call(raw, "jsonl", str(path)) for raw in import_jsonl(path)]
        self.assertTrue(calls)
        self.assertEqual(calls[-1]["usage"]["basis"], "recorded")
        self.assertEqual(calls[-1]["response"]["tool_calls"][0]["name"], "lookup")
        self.assertEqual(calls[-1]["call_id"], "chatcmpl-1")


if __name__ == "__main__":
    unittest.main()


class CodexShapeTests(unittest.TestCase):
    """Shapes seen from Codex on a ChatGPT login (December 2026)."""

    FINAL = {"id": "resp_9", "model": "gpt-6-luna", "status": "completed",
             "tools": [{"type": "function", "name": "shell", "parameters": {"type": "object"}},
                       {"type": "namespace", "name": "mcp__docs", "tools": [
                           {"type": "function", "name": "search", "parameters": {"type": "object"}}]},
                       {"type": "custom", "name": "apply_patch", "format": {"type": "grammar", "syntax": "lark"}}],
             "output": [{"type": "message", "content": [{"type": "output_text", "text": "x" * 70000}]},
                        {"type": "custom_tool_call", "call_id": "ct_1", "name": "apply_patch", "input": "*** Begin Patch"}],
             "usage": {"input_tokens": 21011, "output_tokens": 10, "input_tokens_details": {"cached_tokens": 7296}}}

    def test_a_long_event_split_across_reads_is_still_parsed(self):
        from switchit.proxy import StreamAssembler
        line = ("event: response.completed\ndata: " + json.dumps({"type": "response.completed", "response": self.FINAL})
                + "\n\n").encode()
        assembler = StreamAssembler("responses")
        for start in range(0, len(line), 8192):  # network-sized pieces, none ending on a newline
            assembler.feed_line(line[start:start + 8192])
        meta, response, usage = assembler.result()
        self.assertEqual(len(response["text"]), 70000)
        self.assertEqual(response["tool_calls"], [{"id": "ct_1", "name": "apply_patch", "type": "custom",
                                                   "input": "*** Begin Patch"}])
        self.assertEqual((usage["input_tokens"], usage["cache_read_input_tokens"]), (21011, 7296))
        self.assertEqual(len(meta["tools"]), 3)

    def test_namespaced_and_custom_tools_are_listed(self):
        from switchit.proxy import tool_list
        tools = tool_list(self.FINAL["tools"])
        self.assertEqual([t["name"] for t in tools], ["shell", "search", "apply_patch"])
        self.assertEqual(tools[1]["namespace"], "mcp__docs")
        self.assertEqual(tools[2]["type"], "custom")
        self.assertEqual(tools[2]["format"]["type"], "grammar")


def themed_trajectory(theme, index):
    request, tool, argument = GLIDE_THEMES[theme]
    return {"trajectory_id": f"codex:{theme}-{index:02d}", "agent": "codex", "session_id": f"{theme}-{index:02d}",
            "first_request": f"{request} #{index}", "counts": {"user_turns": 1, "replies": 1},
            "steps": [{"role": "user", "text": f"{request} #{index}"},
                      {"role": "assistant", "text": "", "tool_calls": [{"name": tool, "arguments": {"input": argument}}]},
                      {"role": "tool", "text": "ok"},
                      {"role": "assistant", "text": "Done.", "tool_calls": []}]}


GLIDE_THEMES = {
    "tests": ("Fix the failing pytest suite in parser module", "bash", "pytest tests/test_parser.py"),
    "docs": ("Write the readme documentation section for install", "edit", "README.md"),
}
TESTS_TEXT = "Fix the failing pytest suite in parser module, the ocelot case"


class CountingRouter:
    """Stands in for a Glide router: counts calls and returns a fixed decision, or raises."""

    def __init__(self, mode="watch", send=None, fail=False):
        self.mode, self.send, self.fail = mode, send, fail
        self.decisions = 0
        self.asked = []

    def decide(self, messages, original_model, provider=None, trace_id=None):
        self.decisions += 1
        self.asked.append({"messages": messages, "model": original_model, "provider": provider, "trace_id": trace_id})
        if self.fail:
            raise RuntimeError("the classifier broke")
        chosen = self.send or original_model
        return {"mode": self.mode, "category": "made-up", "confidence": 0.9, "original_model": original_model,
                "chosen_model": chosen, "send_model": chosen if self.mode == "live" else original_model,
                "reason": "route", "detail": "matched"}


class GlideProxyTests(unittest.TestCase):
    """Perch with Glide: watch logs the choice and sends what the client asked for; live sends the route."""

    @classmethod
    def setUpClass(cls):
        from switchit import roost
        cls.upstream = ThreadingHTTPServer(("127.0.0.1", 0), FakeUpstream)
        threading.Thread(target=cls.upstream.serve_forever, daemon=True).start()
        cls.up = f"http://127.0.0.1:{cls.upstream.server_address[1]}"
        cls.taxonomy = roost.build([themed_trajectory(theme, i) for theme in GLIDE_THEMES for i in range(8)])
        cls.category = roost.classify([{"role": "user", "content": TESTS_TEXT}], cls.taxonomy)["category"]

    @classmethod
    def tearDownClass(cls):
        cls.upstream.shutdown()
        cls.upstream.server_close()

    def setUp(self):
        FakeUpstream.seen = []
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.state = Path(folder.name)

    def real_router(self, mode):
        from switchit import roost, routelog, router
        router.save_routes({"routes_version": 1, "history": [], "routes": {self.category: {
            "model": "gpt-small", "provider": "local", "candidate": "local:gpt-small", "previous": None}}},
            self.state / "routes.json")
        return router.Router(roost.Classifier(self.taxonomy), self.state / "routes.json",
                             log=routelog.RouteLog(self.state / "routelog"), mode=mode)

    def start(self, router):
        proxy = serve(port=0, routes={"openai": self.up, "anthropic": self.up, "local": self.up},
                      out_dir=self.state / "traces", quiet=True, router=router)
        threading.Thread(target=proxy.serve_forever, daemon=True).start()
        self.addCleanup(proxy.server_close)
        self.addCleanup(proxy.shutdown)
        return proxy

    def post(self, proxy, body, data=None, headers=None):
        request = urllib.request.Request(f"http://127.0.0.1:{proxy.server_address[1]}/u/local/v1/chat/completions",
                                         data=data if data is not None else json.dumps(body).encode(), method="POST",
                                         headers={"Content-Type": "application/json",
                                                  "Authorization": f"Bearer {KEY}", **(headers or {})})
        with urllib.request.urlopen(request, timeout=10) as answer:
            return json.loads(answer.read())

    def glide_lines(self):
        return [json.loads(line) for path in sorted((self.state / "routelog").glob("*.jsonl"))
                for line in path.read_text().splitlines()]

    def traces(self):
        return [json.loads(line) for path in sorted((self.state / "traces").glob("*.jsonl"))
                for line in path.read_text().splitlines()]

    def chat(self, text, model="gpt-big"):
        return {"model": model, "temperature": 0, "messages": [{"role": "user", "content": text}]}

    def test_watch_forwards_the_original_bytes_and_logs_the_choice(self):
        proxy = self.start(self.real_router("watch"))
        data = b'{"model":  "gpt-big", "messages": [{"role": "user", "content": "' + TESTS_TEXT.encode() + b'"}]}'
        self.assertEqual(self.post(proxy, None, data=data), CHAT_ANSWER)
        self.assertEqual(FakeUpstream.seen[-1]["raw"], data)
        self.post(proxy, self.chat("Write the readme documentation section for install"))
        first, second = self.glide_lines()
        self.assertEqual((first["mode"], first["category"], first["original_model"], first["chosen_model"],
                          first["reason"], first["provider"]),
                         ("watch", self.category, "gpt-big", "gpt-small", "route", "local"))
        self.assertEqual(second["reason"], "no_route")
        self.assertTrue(first["trace_id"].startswith("proxy:"))
        logged = json.dumps(self.glide_lines())
        self.assertNotIn("ocelot", logged)
        self.assertNotIn(KEY, logged)
        glide = self.traces()[0]["context"]["proxy"]["glide"]
        self.assertEqual(glide, {"mode": "watch", "category": self.category, "confidence": first["confidence"],
                                 "original_model": "gpt-big", "chosen_model": "gpt-small", "reason": "route"})
        self.assertEqual(server_status("127.0.0.1", proxy.server_address[1])["glide"], {"mode": "watch", "decisions": 2})
        self.assertNotIn(KEY, json.dumps(self.traces()))

    def test_live_sends_the_chosen_model_and_records_it(self):
        proxy = self.start(self.real_router("live"))
        self.post(proxy, self.chat(TESTS_TEXT), headers={"x-sova-trace-id": "run-7"})
        seen = FakeUpstream.seen[-1]
        self.assertEqual(seen["body"], {**self.chat(TESTS_TEXT), "model": "gpt-small"})
        self.assertEqual(int(seen["headers"]["Content-Length"]), len(seen["raw"]))
        self.assertEqual(seen["headers"]["Authorization"], f"Bearer {KEY}")
        [line] = self.glide_lines()
        self.assertEqual((line["mode"], line["chosen_model"], line["trace_id"]), ("live", "gpt-small", "run-7"))
        trace = self.traces()[-1]
        self.assertEqual(trace["context"]["proxy"]["glide"]["chosen_model"], "gpt-small")
        self.assertEqual(trace["trace_id"], "run-7")
        self.post(proxy, self.chat("Write the readme documentation section for install"))
        self.assertEqual(FakeUpstream.seen[-1]["body"]["model"], "gpt-big")

    def test_live_resends_a_compressed_body_as_plain_json(self):
        import gzip
        proxy = self.start(self.real_router("live"))
        body = self.chat(TESTS_TEXT)
        self.post(proxy, None, data=gzip.compress(json.dumps(body).encode()), headers={"Content-Encoding": "gzip"})
        seen = FakeUpstream.seen[-1]
        self.assertNotIn("content-encoding", {key.lower() for key in seen["headers"]})
        self.assertEqual(json.loads(seen["raw"]), {**body, "model": "gpt-small"})

    def test_a_router_that_fails_never_breaks_the_call(self):
        import contextlib
        import io
        proxy = self.start(CountingRouter(mode="live", fail=True))
        body = self.chat(TESTS_TEXT)
        with contextlib.redirect_stderr(io.StringIO()) as said:
            self.assertEqual(self.post(proxy, body), CHAT_ANSWER)
        self.assertIn("Glide could not decide", said.getvalue())
        self.assertEqual(FakeUpstream.seen[-1]["body"], body)
        self.assertNotIn("glide", self.traces()[-1]["context"]["proxy"])

    def test_listing_models_and_reading_status_decide_nothing(self):
        router = CountingRouter(mode="live", send="gpt-small")
        proxy = self.start(router)
        with urllib.request.urlopen(f"http://127.0.0.1:{proxy.server_address[1]}/u/local/v1/models", timeout=10) as answer:
            self.assertEqual(json.loads(answer.read())["data"][0]["id"], "gpt-test")
        self.assertEqual(server_status("127.0.0.1", proxy.server_address[1])["glide"], {"mode": "live", "decisions": 0})
        self.post(proxy, {"messages": [{"role": "user", "content": "no model named"}]})
        self.assertEqual(router.decisions, 0)
        self.post(proxy, self.chat("hello"))
        self.assertEqual(router.decisions, 1)
        self.assertEqual(router.asked[0]["provider"], "local")
        self.assertEqual(router.asked[0]["messages"], [{"role": "user", "content": "hello"}])

    def test_start_relay_needs_a_classifier_for_routing_and_builds_the_router(self):
        from switchit import api, roost
        common = dict(port=0, state_dir=str(self.state), out_dir=self.state / "traces", routes={"local": self.up})
        with self.assertRaises(api.ContractError) as caught:
            api.start_relay(watch=True, **common)
        self.assertIn("build_trajectories", str(caught.exception))
        with self.assertRaisesRegex(api.ContractError, "not both"):
            api.start_relay(watch=True, live=True, **common)
        with self.assertRaisesRegex(api.ContractError, "allow_remote_hosts"):
            api.start_relay(host="0.0.0.0", **common)
        with self.assertRaisesRegex(api.ContractError, "routes needs"):
            api.start_relay(**{**common, "routes": {"local": "not-a-url"}})
        roost.save(self.taxonomy, self.state / "taxonomy.json")
        self.real_router("live")  # writes routes.json: this kind of call goes to gpt-small
        said = []
        with api.start_relay(live=True, log=said.append, **common) as relay:
            info = relay.info()
            self.assertEqual((relay.router.mode, relay.router.routes_path), ("live", self.state / "routes.json"))
            self.assertEqual((info["routing"], info["route_log_dir"]), ("live", str(self.state / "routelog")))
            self.assertEqual(info["extra_routes"], {"local": f"{relay.url}/u/local/v1"})
            request = urllib.request.Request(f"{relay.url}/u/local/v1/chat/completions",
                                             data=json.dumps(self.chat(TESTS_TEXT)).encode(), method="POST",
                                             headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=10) as answer:
                self.assertEqual(json.loads(answer.read()), CHAT_ANSWER)
            self.assertEqual(FakeUpstream.seen[-1]["body"]["model"], "gpt-small")
            self.assertEqual(relay.recorded, 1)
            status = api.relay_status(port=relay.port, out_dir=self.state / "traces")
            self.assertTrue(status["running"])
            self.assertEqual(status["today"]["calls"], 1)
        self.assertTrue(any("recorded" in line for line in said), said)
        self.assertFalse(api.relay_status(port=relay.port)["running"])
        with api.start_relay(watch=True, **common) as relay:
            self.assertEqual(relay.router.mode, "watch")
        with api.start_relay(**common) as relay:
            self.assertIsNone(relay.router)
