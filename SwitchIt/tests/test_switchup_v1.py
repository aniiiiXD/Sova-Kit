"""SwitchUp v1 end to end, through the commands and Perch only: made-up calls become Talon tests,
the bar is drafted and approved, Fledge tries two mock models, Glide accepts the one that passed,
and Perch watches, then routes, then stops routing after a rollback. Offline: the only servers are
a fake upstream and Perch, both on 127.0.0.1."""

import contextlib
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.request

from switchit import cli, storage
from switchit.normalization import make_call
from switchit.proxy import glide_router, serve, server_status

THEMES = {
    "tests": ("Fix the failing pytest suite in the parser module", "bash", {"command": "pytest tests/test_parser.py"}),
    "docs": ("Write the readme documentation section for install", "edit", {"path": "README.md"}),
    "deploy": ("Deploy the service to railway and check the health logs", "railway_deploy", {"service": "api"}),
}
SESSIONS = 15
SECRET_WORD = "quokkaberry"
CLIENT_KEY = "sk-test-not-a-real-key-0123456789"


def agent_call(trace, index, model, request=None, response=None, usage=None):
    raw = {"trace_id": trace, "call_id": f"{trace}:{index}", "call_index": index, "model": model,
           "session_id": trace.split(":", 1)[1], "request": request or {"messages": []},
           "response": response, "usage": usage}
    return make_call(raw, "agents", "agent-sessions")


def session(theme, index):
    """A user turn, a model step with a tool call, the tool's result and a final reply."""
    request, tool, arguments = THEMES[theme]
    trace, text = f"codex:{theme}-{index:02d}", f"{request} {theme}{index:02d} #{index}"
    return [
        agent_call(trace, 0, "user-turn", {"messages": [{"role": "user", "content": text}]}),
        agent_call(trace, 1, "big-model", {"messages": [{"role": "user", "content": text}]},
                   {"text": "", "tool_calls": [{"id": "t1", "name": tool, "arguments": arguments}]},
                   usage={"input_tokens": 400, "output_tokens": 20}),
        agent_call(trace, 2, "tool-result", {"messages": [{"role": "tool", "name": tool, "tool_call_id": "t1",
                                                           "content": "ok"}]}),
        agent_call(trace, 3, "big-model", {"messages": []}, {"text": "Done."},
                   usage={"input_tokens": 500, "output_tokens": 5}),
    ]


class Upstream(BaseHTTPRequestHandler):
    """An OpenAI-style server that answers every chat call and remembers the models it was asked for."""
    protocol_version = "HTTP/1.1"
    seen = []

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Upstream.seen.append(body)
        data = json.dumps({"id": f"chatcmpl-{len(Upstream.seen)}", "model": body.get("model"),
                           "choices": [{"message": {"role": "assistant", "content": "Done."},
                                        "finish_reason": "stop"}],
                           "usage": {"prompt_tokens": 12, "completion_tokens": 2}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class SwitchUpV1Tests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.state = self.root / "state"
        self.state.mkdir()
        self.upstream = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
        threading.Thread(target=self.upstream.serve_forever, daemon=True).start()
        self.addCleanup(self.upstream.server_close)
        self.addCleanup(self.upstream.shutdown)
        Upstream.seen = []

    def run_cli(self, *argv):
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            self.assertEqual(cli.main(list(argv) + ["--state-dir", str(self.state)]), 0)
        return printed.getvalue()

    def perch(self, mode):
        """A Perch with a route named `mock`, so calls on it arrive on the provider the route was tried on."""
        upstream = f"http://127.0.0.1:{self.upstream.server_address[1]}"
        server = serve(port=0, routes={"openai": upstream, "anthropic": upstream, "mock": upstream},
                       out_dir=self.root / "traces" / mode, quiet=True, router=glide_router(self.state, mode))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server

    def ask(self, server, text, model="big-model"):
        body = {"model": model, "messages": [{"role": "system", "content": "Be brief."},
                                             {"role": "user", "content": text}]}
        request = urllib.request.Request(f"http://127.0.0.1:{server.server_address[1]}/u/mock/v1/chat/completions",
                                         data=json.dumps(body).encode(), method="POST",
                                         headers={"Content-Type": "application/json",
                                                  "Authorization": f"Bearer {CLIENT_KEY}"})
        with urllib.request.urlopen(request, timeout=10) as answer:
            answer.read()
        return Upstream.seen[-1]["model"]

    def glide_log(self):
        return "".join(path.read_text() for path in sorted((self.state / "routelog").glob("*.jsonl")))

    def traces(self, mode):
        return [json.loads(line) for path in sorted((self.root / "traces" / mode).glob("*.jsonl"))
                for line in path.read_text().splitlines()]

    def build_store(self):
        calls = [call for theme in THEMES for index in range(SESSIONS) for call in session(theme, index)]
        storage.save_store(storage.build_store(calls), self.state / "store.db")

    def category_of(self, theme):
        """The Roost category holding a theme's trajectories."""
        taxonomy = json.loads((self.state / "taxonomy.json").read_text())
        return next(group["name"] for group in taxonomy["groups"]
                    if any(f":{theme}-" in tid for tid in group["trajectory_ids"]))

    def test_the_dojo_names_run_the_same_flow(self):
        self.build_store()
        self.run_cli("trajectories")
        self.assertIn("Shuriken drills written", self.run_cli("shuriken"))
        clan = self.category_of("tests")
        self.run_cli("clans")
        self.run_cli("belt", "--draft")
        self.run_cli("belt", "--approve", clan, "--min-score", "0.8", "--min-cases", "4", "--max-cost-usd", "1")
        prices = self.root / "prices.json"
        prices.write_text(json.dumps({"big-model": {"input": 3, "output": 15}, "mock-": {"input": 0.1, "output": 0.5}}))
        printed = self.run_cli("duel", "--sensei", "mock:mirror", "--student", "mock:mirror", "--student", "mock:echo",
                               "--prices", str(prices))
        self.assertIn("sensei (the ceiling)", printed)
        self.assertIn("sova katana promote --clan", printed)
        self.assertIn("Promoted", self.run_cli("katana", "promote", "--clan", clan))
        self.assertIn(clan, self.run_cli("katana", "show"))
        self.run_cli("katana", "demote", "--clan", clan)
        routes = json.loads((self.state / "routes.json").read_text())
        self.assertNotIn(clan, routes["routes"])
        self.assertEqual([entry["action"] for entry in routes["history"]], ["accept", "rollback"])

    def test_perch_takes_shadow_and_strike(self):
        parser = cli.build_parser()
        self.assertTrue(parser.parse_args(["perch", "--shadow"]).watch)
        self.assertTrue(parser.parse_args(["perch", "--strike"]).live)
        self.assertTrue(parser.parse_args(["proxy", "--watch"]).watch)

    def test_from_made_up_calls_to_a_route_and_back(self):
        self.build_store()
        self.run_cli("trajectories")
        printed = self.run_cli("talon")
        self.assertIn("Shuriken drills written", printed)
        index = json.loads((self.state / "bench" / "index.json").read_text())
        self.assertEqual(len(index["categories"]), 3)
        tests_category, docs_category = self.category_of("tests"), self.category_of("docs")
        self.assertGreaterEqual(index["categories"][tests_category]["tool_cases"], 2)
        self.assertGreaterEqual(index["categories"][tests_category]["text_cases"], 2)

        self.assertIn("A draft routes nothing", self.run_cli("bar", "--draft"))
        self.run_cli("bar", "--approve", tests_category, "--min-score", "0.8", "--min-cases", "4",
                     "--max-cost-usd", "1")
        bar = json.loads((self.state / "bar.json").read_text())
        self.assertTrue(bar["categories"][tests_category]["reviewed"])
        self.assertFalse(bar["categories"][docs_category]["reviewed"])
        self.assertIn("reviewed", self.run_cli("bar"))

        prices = self.root / "prices.json"
        prices.write_text(json.dumps({"big-model": {"input": 3, "output": 15}, "mock-": {"input": 0.1, "output": 0.5}}))
        printed = self.run_cli("fledge", "--candidate", "mock:mirror", "--candidate", "mock:echo")
        self.assertIn("No --sensei given", printed)
        self.assertIn("no_reference", printed)
        printed = self.run_cli("fledge", "--reference", "mock:mirror", "--candidate", "mock:mirror",
                               "--candidate", "mock:echo", "--prices", str(prices), "--fresh")
        self.assertIn("pick: mock:mirror", printed)
        self.assertIn("sensei (the ceiling)", printed)
        slug = index["categories"][tests_category]["slug"]
        results = json.loads((self.state / "trials" / slug / "results.json").read_text())
        rows = {row["candidate"]: row for row in results["candidates"]}
        self.assertTrue(rows["mock:mirror"]["passed"])
        self.assertFalse(rows["mock:echo"]["passed"])
        self.assertIn("score_below_bar", rows["mock:echo"]["reasons"])
        self.assertIn("gap_above_bar", rows["mock:echo"]["reasons"])
        self.assertEqual(results["reference"], "mock:mirror (reference)")
        self.assertEqual(rows["mock:mirror"]["gap"], 0.0)
        self.assertEqual(results["pick"], "mock:mirror")

        with self.assertRaises(SystemExit):  # the docs bar is still a draft
            self.run_cli("glide", "accept", "--category", docs_category)
        self.assertFalse((self.state / "routes.json").exists())
        printed = self.run_cli("glide", "accept", "--category", tests_category)
        self.assertIn("mock-mirror", printed)
        routes = json.loads((self.state / "routes.json").read_text())
        route = routes["routes"][tests_category]
        self.assertEqual((route["model"], route["provider"]), ("mock-mirror", "mock"))
        self.assertEqual(Path(route["evidence"]["results"]), self.state / "trials" / slug / "results.json")
        self.assertIn(tests_category, self.run_cli("glide", "show"))
        which = json.loads(self.run_cli("glide", "which", "Fix the failing pytest suite", "--model", "big-model"))
        self.assertEqual((which["category"], which["chosen_model"]), (tests_category, "mock-mirror"))
        self.assertFalse((self.state / "routelog").exists())  # `which` writes no log

        watching = self.perch("watch")
        asked = f"Fix the failing pytest suite in the parser module, the {SECRET_WORD} one"
        self.assertEqual(self.ask(watching, asked), "big-model")
        [line] = [json.loads(raw) for raw in self.glide_log().splitlines()]
        self.assertEqual((line["category"], line["chosen_model"], line["original_model"], line["mode"], line["reason"]),
                         (tests_category, "mock-mirror", "big-model", "watch", "route"))
        self.assertEqual(line["provider"], "mock")
        self.assertNotIn(SECRET_WORD, self.glide_log())
        self.assertNotIn(CLIENT_KEY, self.glide_log())
        trace = self.traces("watch")[-1]
        self.assertEqual(trace["context"]["proxy"]["glide"]["chosen_model"], "mock-mirror")
        self.assertEqual(server_status("127.0.0.1", watching.server_address[1])["glide"],
                         {"mode": "watch", "decisions": 1})

        self.assertEqual(self.ask(watching, "zzz qqq"), "big-model")
        last = json.loads(self.glide_log().splitlines()[-1])
        self.assertEqual((last["category"], last["chosen_model"], last["reason"]), (None, "big-model", "unsure"))

        live = self.perch("live")
        self.assertEqual(self.ask(live, asked), "mock-mirror")
        self.assertEqual(self.traces("live")[-1]["context"]["proxy"]["glide"]["mode"], "live")
        self.assertEqual(self.ask(live, "Write the readme documentation section for install"), "big-model")
        self.assertEqual(json.loads(self.glide_log().splitlines()[-1])["reason"], "no_route")

        self.assertIn("no route now", self.run_cli("glide", "rollback", "--category", tests_category))
        self.assertEqual(self.ask(live, asked), "big-model")
        summary = json.loads(self.run_cli("glide", "log"))
        self.assertEqual(summary["calls"], 5)
        self.assertEqual(summary["by_mode"], {"watch": 2, "live": 3})
        self.assertEqual(summary["routed"], 2)  # the watched route and the one live route
        self.assertNotIn(SECRET_WORD, self.glide_log())

    def test_the_flags_reach_talon_the_bar_and_fledge(self):
        self.build_store()
        self.run_cli("trajectories")
        category = self.category_of("tests")
        holdout = self.state / "trajectories" / "holdout.jsonl"
        self.run_cli("bench", "--holdout", str(holdout), "--max-cases", "2", "--seed", "other",
                     "--max-context-chars", "100000", "--only", category)
        index = json.loads((self.state / "bench" / "index.json").read_text())
        self.assertEqual((list(index["categories"]), index["seed"]), ([category], "other"))
        self.assertEqual(index["categories"][category]["cases"], 2)

        self.run_cli("bar", "--draft")
        self.run_cli("bar", "--approve", category, "--min-score", "0.75", "--max-cost-usd", "1",
                     "--max-cost-ratio", "2", "--min-cases", "2", "--max-gap", "0.1")
        rule = json.loads((self.state / "bar.json").read_text())["categories"][category]
        self.assertEqual((rule["max_cost_usd"], rule["max_cost_ratio"], rule["min_cases"], rule["max_gap"]),
                         (1.0, 2.0, 2, 0.1))

        prices = self.root / "prices.json"
        prices.write_text(json.dumps({"big-model": {"input": 3, "output": 15}, "mock-": {"input": 0.1, "output": 0.5}}))
        flags = ["--reference", "mock:mirror", "--candidate", "mock:mirror", "--candidate", "mock:echo", "--category", category,
                 "--prices", str(prices), "--max-cases", "1", "--timeout", "5", "--base-url", "http://127.0.0.1:9"]
        self.run_cli("trial", *flags)
        self.run_cli("fledge", *flags[:-6], "--fresh")
        results = json.loads((self.state / "trials" / index["categories"][category]["slug"] / "results.json").read_text())
        mirror = next(row for row in results["candidates"] if row["candidate"] == "mock:mirror")
        self.assertEqual((results["tests"]["cases"], mirror["cases"]), (2, 2))
        self.assertTrue(results["prices_given"])
        self.assertIsNotNone(mirror["cost_ratio"])
        self.assertLess(mirror["cost_ratio"], 2)
        self.assertTrue(mirror["passed"])

        self.run_cli("route", "accept", "--category", category, "--candidate", "mock:mirror")
        with self.assertRaises(SystemExit):
            self.run_cli("glide", "accept", "--category", category, "--candidate", "mock:echo")
        routes = json.loads((self.state / "routes.json").read_text())
        self.assertEqual(routes["routes"][category]["candidate"], "mock:mirror")
        self.assertEqual([entry["action"] for entry in routes["history"]], ["accept"])


if __name__ == "__main__":
    unittest.main()
