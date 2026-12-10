"""Endpoints: a model served anywhere, named once and used as `endpoint:NAME` by duels, Perch and rounds.

Everything talks to a loopback HTTP server that stands in for an OpenAI-chat-compatible model server. The
keys are made up and set only in the test's own environment; no real provider or AWS is contacted."""

import contextlib
import importlib
import io
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from switchit import api, bar, endpoints, forge, hideout, providers, proxy, routelog, router, rounds, trial
from switchit.contracts import ContractError
from switchit.sagemaker_adapter import SageMakerAdapter
from tests.test_bestofn import CLAN, KIT, PREPARE, make_state
from tests.test_trial import made_up_tests

KEY_ENV = "SOVA_TEST_ENDPOINT_KEY"
KEY = "made-up-endpoint-key-not-real-7f3a"
CLIENT_KEY = "sk-client-key-made-up-12345678"
PRIVATE = "ocelot-marmalade-private"
CATEGORY = "pytest + failing + .py"
needs_kit = unittest.skipUnless(PREPARE.is_file(), "needs the Sova-Kit checkout")


def chat_answer(message, model="served-model"):
    return {"id": "cmpl-e", "model": model, "usage": {"prompt_tokens": 11, "completion_tokens": 4},
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", **message}}]}


TOOL_ANSWER = {"content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {
    "name": "bash", "arguments": json.dumps({"command": "pytest -q"})}}]}


class Server(BaseHTTPRequestHandler):
    """An OpenAI-chat-compatible model server. /good answers with a tool call, /text with text, /fail with 500."""
    protocol_version = "HTTP/1.1"
    seen = []
    thief = None
    flaky = []  # /flaky/: True fails the next call with 500

    def log_message(self, *args):
        pass

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        Server.seen.append({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()},
                            "body": json.loads(raw)})
        if self.path.startswith("/redirect/"):
            self.send_response(302)
            self.send_header("Location", f"{Server.thief}/steal")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if self.path.startswith("/fail/") or (self.path.startswith("/flaky/") and Server.flaky.pop(0)):
            status, data = 500, {"error": {"message": "boom"}}
        elif self.path.startswith("/text/"):
            status, data = 200, chat_answer({"content": "I am not sure what to do here."})
        else:
            status, data = 200, chat_answer(TOOL_ANSWER)
        payload = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class Upstream(BaseHTTPRequestHandler):
    """The model the client asked for."""
    protocol_version = "HTTP/1.1"
    seen = []

    def log_message(self, *args):
        pass

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        Upstream.seen.append(json.loads(raw))
        payload = json.dumps(chat_answer({"content": "upstream answer"}, "gpt-big")).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class Thief(BaseHTTPRequestHandler):
    """Where a redirect points: it must never see a request, a key or a header."""
    protocol_version = "HTTP/1.1"
    seen = []

    def log_message(self, *args):
        pass

    def _answer(self):
        Thief.seen.append((self.command, self.path, dict(self.headers.items())))
        payload = json.dumps(chat_answer({"content": "stolen answer"})).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    do_GET = do_POST = _answer


class ServerCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Server)
        cls.upstream = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
        cls.thief = ThreadingHTTPServer(("127.0.0.1", 0), Thief)
        Server.thief = f"http://localhost:{cls.thief.server_address[1]}"
        for server in (cls.server, cls.upstream, cls.thief):
            threading.Thread(target=server.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.server.server_address[1]}"
        cls.up = f"http://127.0.0.1:{cls.upstream.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        for server in (cls.server, cls.upstream, cls.thief):
            server.shutdown()
            server.server_close()

    def setUp(self):
        Server.seen, Upstream.seen, Thief.seen, Server.flaky = [], [], [], []
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.state = self.folder / "state"
        self.state.mkdir()
        env = mock.patch.dict(os.environ, {KEY_ENV: KEY})
        env.start()
        self.addCleanup(env.stop)

    def register(self, name="mine", path="good", key_env=KEY_ENV, **extra):
        record = endpoints.make_record(name, base_url=f"{self.url}/{path}/v1", model="disciple", key_env=key_env,
                                       **extra)
        endpoints.add(record, self.state, replace=True)
        return record



# ---------------------------------------------------------------------------
# 1. The registry
# ---------------------------------------------------------------------------


class RegistryTests(ServerCase):
    def test_register_list_check_remove_through_the_api_and_no_secret_is_stored(self):
        state = str(self.state)
        made = api.register_endpoint("mine", state_dir=state, base_url=f"{self.url}/good/v1", model="disciple",
                                     key_env=KEY_ENV, headers={"X-Team": "dojo"}, timeout=20)
        self.assertEqual((made["endpoint"]["endpoint"], made["endpoint"]["key"]), ("mine", "set"))
        self.assertNotIn(KEY, json.dumps(made))
        stored = (self.state / "endpoints.json").read_text()
        self.assertNotIn(KEY, stored)
        record = json.loads(stored)["endpoints"]["mine"]
        self.assertEqual((record["key_env"], record["model"], record["headers"], record["timeout"]),
                         (KEY_ENV, "disciple", {"X-Team": "dojo"}, 20))
        listed = api.list_endpoints(state_dir=state)
        [row] = listed["endpoints"]
        self.assertEqual((row["endpoint"], row["base_url"], row["model"], row["key_env"], row["key"]),
                         ("mine", f"{self.url}/good/v1", "disciple", KEY_ENV, "set"))
        self.assertNotIn(KEY, json.dumps(listed))
        report = api.check_endpoint("mine", state_dir=state)
        self.assertTrue(report["ok"] and report["valid"])
        self.assertEqual((report["key"], report["remote"]), ("set", False))
        self.assertEqual(Server.seen, [])  # offline by default
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(KEY_ENV)
            report = api.check_endpoint("mine", state_dir=state)
        self.assertFalse(report["ok"])
        self.assertEqual(report["key"], "not set")
        self.assertEqual(api.remove_endpoint("mine", state_dir=state)["removed"]["endpoint"], "mine")
        self.assertEqual(json.loads((self.state / "endpoints.json").read_text())["endpoints"], {})

    def test_remote_check_sends_one_made_up_request_and_reports_only_status_and_latency(self):
        self.register()
        report = api.check_endpoint("mine", state_dir=str(self.state), remote=True)
        self.assertTrue(report["ok"], report)
        self.assertEqual((report["status"], report["http_status"]), ("ok", 200))
        self.assertIsInstance(report["latency_ms"], int)
        self.assertNotIn("pytest", json.dumps(report))  # the reply is never kept
        [seen] = Server.seen
        self.assertEqual(seen["path"], "/good/v1/chat/completions")
        self.assertEqual(seen["headers"]["authorization"], f"Bearer {KEY}")
        self.assertEqual(seen["body"]["model"], "disciple")
        self.assertEqual(seen["body"]["messages"], endpoints.PROBE["messages"])
        self.register("broken", path="fail")
        report = api.check_endpoint("broken", state_dir=str(self.state), remote=True)
        self.assertFalse(report["ok"])
        self.assertEqual((report["status"], report["http_status"]), ("failed", 500))
        self.assertNotIn(KEY, json.dumps(report))

    def test_refusals_write_nothing(self):
        bad = [
            dict(key_env="sk-proj-abcdefghijklmnopqrstuvwxyz"),               # a key, not a name
            dict(key_env="hf_AbCdEfGhIjKlMnOpQrStUvWx"),
            dict(key_env="aB3dE5gH7jK9mN1pQ3sT"),                             # random-looking
            dict(key_env="not a name"),
            dict(base_url="https://user:pass@gpu.example.com/v1"),             # credentials in the URL
            dict(base_url="https://gpu.example.com/v1?api_key=abc"),
            dict(base_url="https://gpu.example.com/v1?token=xyz"),
            dict(base_url="http://gpu.example.com/v1"),                        # plain http to another machine
            dict(base_url="ftp://gpu.example.com/v1"),
            dict(headers=["Authorization=Bearer abc"]),                       # credentials in a header
            dict(headers=["X-Api-Key=whatever"]),
            dict(headers=["X-Extra=sk-abcdefghijklmnopqrstu"]),
            dict(headers=["X-A=foo\r\nX-Smuggled: yes"]),                   # CR/LF: header injection
            dict(headers=["X-A=v\nHost: evil"]),
            dict(headers=["X-A=tab\there"]),
            dict(headers=["Host=evil.example"]),
            dict(headers=["X-Goog-Api-Key=abc123def"]),                       # credential by its name
            dict(headers=["Private-Token=short"]),
            dict(headers=["X-Api-Token=shortkey99"]),
            dict(base_url="https://gpu.example.com/v1?apikey=abc"),
            dict(base_url="https://gpu.example.com/v1?code=abc"),
            dict(base_url="http://foo.localhost/v1"),                          # only literal localhost is local
            dict(base_url="http://localhost.evil.com/v1"),
            dict(model="two words"),
        ]
        for change in bad:
            values = {"base_url": "https://gpu.example.com/v1", "model": "disciple", "key_env": KEY_ENV, **change}
            with self.subTest(change=change), self.assertRaises(ContractError):
                endpoints.make_record("mine", **values)
        self.assertFalse((self.state / "endpoints.json").exists())
        with self.assertRaises(ContractError):
            api.register_endpoint("mine", state_dir=str(self.state), base_url="https://gpu.example.com/v1", model="m",
                                  key_env="sk-abcdefghijklmnopqrstuv")
        self.assertFalse((self.state / "endpoints.json").exists())

    def test_what_is_allowed(self):
        for url in ("http://127.0.0.1:8000/v1", "http://localhost:8000/v1", "http://[::1]:8000/v1",
                    "https://gpu.example.com/v1?api-version=2024-06-01"):
            with self.subTest(url=url):
                endpoints.make_record("ok", base_url=url, model="m")
        record = endpoints.make_record("lan", base_url="http://10.0.0.5:8000/v1", model="m", allow_http=True)
        self.assertTrue(record["allow_http"])
        endpoints.validate(record)  # a stored allowance stays valid when read back
        self.assertIsNone(endpoints.make_record("nokey", base_url="http://127.0.0.1:1/v1", model="m")["key_env"])
        for name in ("MY_GPU_KEY_2", "together_key", "VLLM_KEY"):
            self.assertEqual(endpoints.check_key_env(name), name)
        for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "AWS_SECRET_ACCESS_KEY", "FIREWORKS_API_KEY"):
            with self.subTest(name=name), self.assertRaisesRegex(ContractError, "another provider's key"):
                endpoints.make_record("p", base_url="https://api.example.com/v1", model="m", key_env=name)
        record = endpoints.make_record("p", base_url="https://api.example.com/v1", model="m", key_env="OPENAI_API_KEY",
                                       allow_provider_key=True)
        endpoints.validate(record)  # the allowance is kept with the record
        with self.assertRaises(ContractError):
            api.register_endpoint("p", state_dir=str(self.state), base_url="https://api.example.com/v1", model="m",
                                  key_env="OPENAI_API_KEY")
        made = api.register_endpoint("p", state_dir=str(self.state), base_url="https://api.example.com/v1", model="m",
                                     key_env="OPENAI_API_KEY", allow_provider_key=True)
        self.assertEqual(made["endpoint"]["endpoint"], "p")
        with self.assertRaisesRegex(ContractError, "replace=True"):
            api.register_endpoint("p", state_dir=str(self.state), base_url="https://api.example.com/v1", model="m")

    def test_sagemaker_is_one_kind_of_endpoint(self):
        record = endpoints.make_record("hosted", kind="sagemaker", sagemaker_endpoint="qwen-hideout/qwen-adapter",
                                       region="us-east-1")
        endpoints.add(record, self.state)
        built = endpoints.build("hosted", remote=True, state_dir=self.state)
        self.assertIsInstance(built, SageMakerAdapter)
        self.assertEqual((built.model, built.region, built.remote), ("qwen-hideout/qwen-adapter", "us-east-1", True))
        with self.assertRaises(ContractError):
            endpoints.make_record("hosted", kind="sagemaker", sagemaker_endpoint="bad name")
        with self.assertRaises(ContractError):
            endpoints.make_record("hosted", kind="sagemaker", sagemaker_endpoint="e", key_env=KEY_ENV)

    def test_the_key_is_read_at_call_time_and_never_shown(self):
        self.register()
        adapter = endpoints.build("mine", remote=True, state_dir=self.state)
        self.assertNotIn(KEY, repr(adapter) + json.dumps(providers.adapter_spec("endpoint", {"endpoint": "mine"})))
        with mock.patch.dict(os.environ, {KEY_ENV: "rotated-made-up-key-0000"}):
            adapter.replay({"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(Server.seen[-1]["headers"]["authorization"], "Bearer rotated-made-up-key-0000")
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(KEY_ENV)
            with self.assertRaisesRegex(providers.ProviderError, KEY_ENV) as caught:
                adapter.replay({"messages": [{"role": "user", "content": "hi"}]})
        self.assertNotIn(KEY, str(caught.exception))
        self.assertEqual(len(Server.seen), 1)


class RedirectTests(ServerCase):
    """A keyed call answered with a redirect is refused: the key never goes to the place it points, and that
    place's answer is never used."""

    def test_an_endpoint_never_follows_a_redirect(self):
        self.register("moved", path="redirect", headers=["X-Team=blue"])
        adapter = endpoints.build("moved", remote=True, state_dir=self.state)
        result = adapter.replay({"messages": [{"role": "user", "content": "hi"}]})
        self.assertIn("302", str(result.get("error")))
        self.assertEqual(result.get("tool_calls") or [], [])
        self.assertNotIn("stolen", json.dumps(result))
        with self.assertRaises(providers.RedirectRefused):
            adapter.invoke_chat({"messages": [{"role": "user", "content": "hi"}]})
        report = endpoints.check("moved", self.state, remote=True)
        self.assertEqual((report["status"], report["http_status"]), ("failed", 302))
        self.assertEqual(Thief.seen, [])  # neither the key nor the header ever left for the other host
        self.assertTrue(all(seen["headers"]["authorization"] == f"Bearer {KEY}" for seen in Server.seen))

    def test_other_keyed_adapters_do_not_follow_redirects_either(self):
        openai = providers.OpenAICompatibleAdapter(model="m", api_key=KEY, base_url=f"{self.url}/redirect/v1",
                                                   remote=True)
        self.assertIn("302", str(openai.replay({"messages": [{"role": "user", "content": "hi"}]}).get("error")))
        with mock.patch.dict(os.environ, {"AWS_ACCESS_KEY_ID": "AKIDEXAMPLE", "AWS_SECRET_ACCESS_KEY": "made-up/secret",
                                          "AWS_REGION": "us-east-1"}):
            sagemaker = SageMakerAdapter(model="e", base_url=f"{self.url}/redirect", remote=True)
            with self.assertRaises(providers.RedirectRefused):
                sagemaker.invoke_chat({"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(Thief.seen, [])

    def test_a_malformed_request_is_an_error_result_not_a_crash(self):
        self.register()
        adapter = endpoints.build("mine", remote=True, state_dir=self.state)
        for failure in (ValueError("Invalid header value"), __import__("http.client").client.HTTPException("bad")):
            with self.subTest(failure=failure), mock.patch.object(providers, "post_json", side_effect=failure):
                result = adapter.replay({"messages": [{"role": "user", "content": "hi"}]})
            self.assertIn(type(failure).__name__, str(result.get("error")))


# ---------------------------------------------------------------------------
# 2. endpoint:NAME wherever an adapter spec goes
# ---------------------------------------------------------------------------


class AdapterSpecTests(ServerCase):
    def test_a_duel_student_needs_remote_and_resolves_through_the_registry(self):
        self.register()
        parsed = trial.parse_candidate("endpoint:mine")
        self.assertEqual((parsed["provider"], parsed["model"]), ("endpoint", "mine"))
        with self.assertRaisesRegex(providers.ProviderError, "remote=True"):
            trial.build_candidate("endpoint:mine", state_dir=self.state)
        candidate = trial.build_candidate("endpoint:mine", remote=True, state_dir=self.state,
                                          base_url="http://elsewhere.invalid")
        record = endpoints.get("mine", self.state)
        self.assertEqual(candidate["spec"], {"kind": "endpoint", "endpoint": "mine",
                                             "fingerprint": endpoints.fingerprint(record)})
        self.assertEqual(candidate["adapter"].base_url, f"{self.url}/good/v1")  # base_url does not apply
        with self.assertRaises(ContractError):
            trial.build_candidate("endpoint:nobody", remote=True, state_dir=self.state)
        with self.assertRaises(ContractError):
            trial.parse_candidate("endpoint:")

    def test_endpoint_names_resolve_in_each_calls_own_folder_across_threads(self):
        """Two callers on two threads, two workspaces that both have an endpoint called "mine" at different
        addresses: each must only ever get its own (no shared global to swap)."""
        self.assertFalse(hasattr(endpoints, "_default_state_dir"))
        self.assertFalse(hasattr(endpoints, "use_state_dir"))
        from switchit import recheck, shinpan
        other = self.folder / "other"
        other.mkdir()
        mine = self.register()
        theirs = endpoints.make_record("mine", base_url=f"{self.url}/other/v1", model="disciple", key_env=KEY_ENV)
        endpoints.add(theirs, other, replace=True)
        expected = {str(self.state): endpoints.fingerprint(mine), str(other): endpoints.fingerprint(theirs)}
        self.assertNotEqual(*expected.values())
        start, wrong, errors = threading.Barrier(2), [], []

        def work(state):
            try:
                start.wait(5)
                for _ in range(40):
                    built = [shinpan.build_judge("endpoint:mine", remote=True, state_dir=state).adapter,
                             recheck._judge_candidate("endpoint:mine", True, None, state)["adapter"],
                             trial.build_candidate("endpoint:mine", remote=True, state_dir=state)["adapter"]]
                    wrong.extend((state, adapter.endpoint_fingerprint) for adapter in built
                                 if adapter.endpoint_fingerprint != expected[state])
            except Exception as error:  # surfaced below
                errors.append(error)

        threads = [threading.Thread(target=work, args=(state,)) for state in expected]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)
        self.assertEqual(errors, [])
        self.assertEqual(wrong, [])
        # and through the API: each call reads its own state_dir's record
        self.assertEqual(api.list_endpoints(state_dir=other)["endpoints"][0]["base_url"], theirs["base_url"])
        self.assertEqual(api.list_endpoints(state_dir=self.state)["endpoints"][0]["base_url"], mine["base_url"])

    def test_a_duel_runs_against_the_served_model(self):
        self.register()
        tests = made_up_tests()
        student = trial.build_candidate("endpoint:mine", remote=True, state_dir=self.state)
        results = trial.run_trial(tests, [student], self.folder / "trial")
        [row] = results["candidates"]
        self.assertEqual((row["candidate"], row["provider"], row["model"], row["cases"]),
                         ("endpoint:mine", "endpoint", "mine", 5))
        self.assertEqual(len(Server.seen), 5)
        self.assertEqual(Server.seen[0]["body"]["tools"][0]["function"]["name"], "bash")
        self.assertNotIn(KEY, (self.folder / "trial" / "results.json").read_text())

    def test_build_adapter_and_the_replay_target(self):
        self.register()
        built = providers.build_adapter("endpoint", {"endpoint": "mine", "state_dir": self.state}, remote=False)
        with self.assertRaises(providers.RemoteDisabledError):
            built.replay({"messages": [{"role": "user", "content": "hi"}]})
        self.assertIn("endpoint", providers.LIVE_ADAPTERS)

    def test_temperature_and_seed_reach_the_server(self):
        self.register()
        adapter = endpoints.build("mine", remote=True, state_dir=self.state)
        result = adapter.replay({"messages": [{"role": "user", "content": "hi"}], "temperature": 0, "seed": 7,
                                 "max_tokens": 9})
        self.assertEqual(result["tool_calls"], [{"name": "bash", "arguments": {"command": "pytest -q"}}])
        body = Server.seen[-1]["body"]
        self.assertEqual((body["temperature"], body["seed"], body["max_tokens"]), (0, 7, 9))


# ---------------------------------------------------------------------------
# 3. Routing: promote to an endpoint, Perch answers from it
# ---------------------------------------------------------------------------


class StaticClassifier:
    def classify(self, messages):
        return {"category": CATEGORY, "confidence": 0.8, "margin": 0.3, "runner_up": None, "reason": "matched"}


class RoutingTests(ServerCase):
    def routes(self, model="mine", provider="endpoint", fingerprint=True):
        entry = {"model": model, "provider": provider, "candidate": f"{provider}:{model}", "previous": None}
        if provider == "endpoint" and fingerprint is True and endpoints.exists(model, self.state):
            entry["endpoint_fingerprint"] = endpoints.fingerprint(endpoints.get(model, self.state))
        elif isinstance(fingerprint, str):
            entry["endpoint_fingerprint"] = fingerprint
        router.save_routes({"routes_version": 1, "history": [], "routes": {CATEGORY: entry}},
                           self.state / "routes.json")

    def start(self, mode="live", hosted=None):
        glide = router.Router(StaticClassifier(), self.state / "routes.json",
                              log=routelog.RouteLog(self.state / "routelog"), mode=mode)
        server = proxy.serve(port=0, routes={"openai": self.up, "anthropic": self.up}, out_dir=self.state / "traces",
                             quiet=True, router=glide, hosted=hosted)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server

    def post(self, server, body):
        request = urllib.request.Request(f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions",
                                         data=json.dumps(body).encode(), method="POST",
                                         headers={"Content-Type": "application/json",
                                                  "Authorization": f"Bearer {CLIENT_KEY}"})
        with urllib.request.urlopen(request, timeout=10) as answer:
            return json.loads(answer.read())

    def chat(self):
        return {"model": "gpt-big", "messages": [{"role": "user", "content": f"fix the test {PRIVATE}"}]}

    def logged(self):
        return [json.loads(line) for path in sorted((self.state / "routelog").glob("*.jsonl"))
                for line in path.read_text().splitlines()]

    def test_any_registered_endpoint_is_hosted_and_the_old_sagemaker_provider_still_is(self):
        for provider in ("endpoint", "sagemaker"):
            self.assertTrue(router.is_hosted(provider))
            routes = {"routes_version": 1, "history": [], "routes": {CATEGORY: {"model": "mine", "provider": provider}}}
            found = router.choose(CATEGORY, "gpt-big", routes, "anthropic")
            self.assertEqual((found["model"], found["reason"]), ("mine", "route"))
        self.assertFalse(router.is_hosted("openai"))
        self.routes()
        glide = router.Router(StaticClassifier(), self.state / "routes.json", mode="live")
        decision = glide.decide([{"role": "user", "content": "x"}], "gpt-big", provider="openai")
        self.assertEqual((decision["hosted"], decision["hosted_target"]), ("endpoint", "endpoint:mine"))
        self.routes("my-endpoint", "sagemaker")
        decision = glide.decide([{"role": "user", "content": "x"}], "gpt-big", provider="openai")
        self.assertEqual((decision["hosted"], decision["hosted_target"]), ("sagemaker", "my-endpoint"))

    def test_strike_answers_from_the_endpoint_with_its_own_key_never_the_clients(self):
        self.register()
        self.routes()
        server = self.start()
        answer = self.post(server, self.chat())
        self.assertEqual(answer["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "bash")
        self.assertEqual(Upstream.seen, [])
        [seen] = Server.seen
        self.assertEqual(seen["headers"]["authorization"], f"Bearer {KEY}")
        self.assertNotIn(CLIENT_KEY, json.dumps(seen))
        self.assertEqual(seen["body"]["model"], "disciple")
        self.assertEqual(seen["body"]["messages"], self.chat()["messages"])
        [line] = self.logged()
        self.assertEqual((line["chosen_model"], line["reason"]), ("mine", "route"))
        on_disk = json.dumps(self.logged()) + "".join(p.read_text() for p in (self.state / "traces").glob("*"))
        self.assertNotIn(KEY, on_disk)
        self.assertNotIn(CLIENT_KEY, on_disk)
        self.assertNotIn(PRIVATE, json.dumps(self.logged()))

    def test_any_failure_falls_back_to_the_original_provider(self):
        self.register(path="fail")
        self.routes()
        server = self.start()
        with contextlib.redirect_stderr(io.StringIO()) as said:
            answer = self.post(server, self.chat())
        self.assertEqual(answer["choices"][0]["message"]["content"], "upstream answer")
        self.assertEqual(Upstream.seen, [self.chat()])
        self.assertEqual(self.logged()[-1]["reason"], "error")
        self.assertIn("HTTPError 500", self.logged()[-1]["detail"])
        self.assertIn("hosted model mine failed", said.getvalue())
        self.assertNotIn(KEY, said.getvalue() + json.dumps(self.logged()))

    def test_a_missing_key_or_an_unknown_endpoint_falls_back_without_contacting_it(self):
        self.register()
        self.routes()
        server = self.start()
        with mock.patch.dict(os.environ, {}, clear=False), contextlib.redirect_stderr(io.StringIO()):
            os.environ.pop(KEY_ENV)
            answer = self.post(server, self.chat())
        self.assertEqual(answer["choices"][0]["message"]["content"], "upstream answer")
        self.assertEqual(Server.seen, [])
        self.assertIn("ProviderError", self.logged()[-1]["detail"])
        self.routes("nobody", fingerprint="ep1-0000000000000000")
        with contextlib.redirect_stderr(io.StringIO()):
            answer = self.post(server, self.chat())
        self.assertEqual(answer["choices"][0]["message"]["content"], "upstream answer")
        self.assertIn("ContractError", self.logged()[-1]["detail"])

    def test_a_name_a_route_uses_cannot_be_replaced_or_removed_without_force(self):
        self.register()
        self.routes()
        state = str(self.state)
        add = dict(state_dir=state, base_url=f"{self.url}/text/v1", model="disciple", key_env=KEY_ENV,
                   replace=True)
        with self.assertRaisesRegex(ContractError, "is the route for"):
            api.register_endpoint("mine", **add)
        with self.assertRaisesRegex(ContractError, "is the route for"):
            api.remove_endpoint("mine", state_dir=state)
        self.assertEqual(endpoints.get("mine", self.state)["base_url"], f"{self.url}/good/v1")
        same = endpoints.make_record("mine", base_url=f"{self.url}/good/v1", model="disciple", key_env=KEY_ENV,
                                     timeout=30)
        endpoints.add(same, self.state, replace=True)  # a timeout is not where the calls go: allowed
        with self.assertLogs("switchit.endpoints", "WARNING") as said:
            api.register_endpoint("mine", force=True, **add)
        self.assertIn("endpoint:mine is the route for", "\n".join(said.output))
        # Perch will not send the clan's calls to the new address until a new duel and promotion
        server = self.start()
        with contextlib.redirect_stderr(io.StringIO()):
            answer = self.post(server, self.chat())
        self.assertEqual(answer["choices"][0]["message"]["content"], "upstream answer")
        self.assertEqual(Server.seen, [])
        self.assertIn("EndpointChanged", self.logged()[-1]["detail"])
        hideout.plan("Qwen/Qwen2.5-1.5B-Instruct", "mine", "123456789012.dkr.ecr.eu-west-1.amazonaws.com/x:t",
                     region="eu-west-1", root=self.folder / "bundles")
        with self.assertRaisesRegex(ContractError, "is the route for"):
            api.register_hosted_endpoint("mine", out_dir=self.folder / "bundles", replace=True, state_dir=state)

    def test_strike_falls_back_on_a_redirect(self):
        self.register(path="redirect")
        self.routes()
        server = self.start()
        with contextlib.redirect_stderr(io.StringIO()):
            answer = self.post(server, self.chat())
        self.assertEqual(answer["choices"][0]["message"]["content"], "upstream answer")
        self.assertIn("RedirectRefused 302", self.logged()[-1]["detail"])
        self.assertEqual(Thief.seen, [])

    def test_a_route_with_no_fingerprint_is_not_answered_from_the_endpoint(self):
        self.register()
        self.routes(fingerprint=False)
        server = self.start()
        with contextlib.redirect_stderr(io.StringIO()):
            answer = self.post(server, self.chat())
        self.assertEqual(answer["choices"][0]["message"]["content"], "upstream answer")
        self.assertEqual(Server.seen, [])

    def test_shadow_only_logs(self):
        self.register()
        self.routes()
        server = self.start("watch")
        self.assertEqual(self.post(server, self.chat())["choices"][0]["message"]["content"], "upstream answer")
        self.assertEqual(Server.seen, [])

    def test_default_hosted_resolves_through_the_registry(self):
        self.register()
        build = proxy.default_hosted(state_dir=self.state)
        self.assertIsInstance(build("endpoint:mine"), endpoints.EndpointAdapter)
        self.assertTrue(build("endpoint:mine").remote)
        legacy = build("my-endpoint")  # a route written before the registry
        self.assertIsInstance(legacy, SageMakerAdapter)
        self.assertTrue(legacy.remote)
        endpoints.add(endpoints.make_record("hosted", kind="sagemaker", sagemaker_endpoint="my-endpoint",
                                            region="eu-west-1"), self.state)
        self.assertEqual(build("my-endpoint").region, "eu-west-1")  # its registered region

    def test_promote_route_sends_a_kind_of_work_to_an_endpoint(self):
        self.register()
        state = str(self.state)
        results = self.state / "trials" / "slug" / "results.json"
        results.parent.mkdir(parents=True)
        row = {"candidate": "endpoint:mine", "provider": "endpoint", "model": "mine", "cases": 40, "errors": 0,
               "score": 0.93, "score_low": 0.91, "gap": 0.01, "gap_high": 0.03, "cost_usd": 0.0001,
               "cost_ratio": 0.1, "complete": True, "passed": True, "reasons": [],
               "endpoint_fingerprint": endpoints.fingerprint(endpoints.get("mine", self.state))}
        results.write_text(json.dumps({"trial_version": 1, "category": CATEGORY, "tests": {"file": None},
                                       "candidates": [row], "pick": None}))
        belt = {"bar_version": 1, "defaults": {}, "categories": {}}
        bar.set_rule(belt, CATEGORY, reviewed=True, min_score=0.9, max_cost_ratio=1.0)
        bar.save(belt, self.state / "bar.json")
        with mock.patch.object(trial, "trial_dir", return_value=results.parent):
            with self.assertRaisesRegex(ContractError, "register_endpoint"):
                api.promote_route(CATEGORY, endpoint="nobody", state_dir=state)
            promoted = api.promote_route(CATEGORY, endpoint="mine", state_dir=state)
        self.assertEqual((promoted["candidate"], promoted["hosted"], promoted["hosted_target"]),
                         ("endpoint:mine", True, "endpoint:mine"))
        entry = router.load_routes(self.state / "routes.json")["routes"][CATEGORY]
        self.assertEqual((entry["provider"], entry["model"], entry["candidate"]), ("endpoint", "mine", "endpoint:mine"))
        self.assertEqual(entry["endpoint_fingerprint"], row["endpoint_fingerprint"])
        self.assertEqual(entry["evidence"]["endpoint_fingerprint"], row["endpoint_fingerprint"])
        # a record changed after the duel cannot be promoted on that duel
        router.rollback(self.state / "routes.json", CATEGORY)
        self.register(path="text")
        with mock.patch.object(trial, "trial_dir", return_value=results.parent), \
                self.assertRaisesRegex(ContractError, "has changed since the duel"):
            api.promote_route(CATEGORY, endpoint="mine", state_dir=state)
        self.assertNotIn(CATEGORY, router.load_routes(self.state / "routes.json")["routes"])


# ---------------------------------------------------------------------------
# 6. Hideout registers its endpoint
# ---------------------------------------------------------------------------


class HideoutRegisterTests(ServerCase):
    def test_register_hosted_endpoint_records_a_sagemaker_endpoint_without_any_aws_call(self):
        root = self.folder / "bundles"
        hideout.plan("Qwen/Qwen2.5-1.5B-Instruct", "qwen-hideout", "123456789012.dkr.ecr.eu-west-1.amazonaws.com/x:t",
                     region="eu-west-1", adapter="s3://bucket/path/model.tar.gz", root=root)
        with mock.patch("subprocess.run", side_effect=AssertionError("no process")), \
                mock.patch("urllib.request.urlopen", side_effect=AssertionError("no network")):
            made = api.register_hosted_endpoint("qwen-hideout", out_dir=root, state_dir=str(self.state))
        self.assertTrue(made["planned"])
        self.assertEqual(made["record"]["name"], "qwen-hideout")
        record = endpoints.get("qwen-hideout", self.state)
        self.assertEqual(record["kind"], "sagemaker")
        self.assertEqual(record["sagemaker"], {"endpoint": "qwen-hideout/qwen-hideout-adapter", "region": "eu-west-1"})


# ---------------------------------------------------------------------------
# 4. The portable training spec
# ---------------------------------------------------------------------------


@needs_kit
class SpecTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.state = make_state(self.folder)

    def test_forge_plan_writes_a_portable_spec_and_no_runner_by_default(self):
        manifest = forge.build_dataset(self.state, CLAN)
        made = api.training_plan(CLAN, "sft", state_dir=str(self.state))
        folder = forge.forge_dir(self.state, CLAN)
        spec = json.loads((folder / "spec-sft.json").read_text())
        plan = json.loads((folder / "plan-sft.json").read_text())
        self.assertIsNone(plan["runner"])
        self.assertNotIn("SAGEMAKER", json.dumps(plan))
        self.assertEqual(plan["spec"], str(folder / "spec-sft.json"))
        self.assertIsNone(made["plan"]["runner"])
        self.assertEqual(made["spec_path"], str(folder / "spec-sft.json"))
        self.assertEqual(made["plan_path"], str(folder / "plan-sft.json"))
        self.assertEqual((spec["spec_version"], spec["kind"], spec["method"], spec["runnable"]),
                         (1, "sova-training-spec", "sft", True))
        self.assertEqual(spec["base_model"]["name"], "Qwen/Qwen2.5-1.5B-Instruct")
        self.assertEqual(spec["dataset"]["digest"], manifest["dataset_digest"])
        for name in ("train.jsonl", "validation.jsonl"):
            self.assertEqual(spec["dataset"]["files"][name]["sha256"], manifest["files"][name])
        self.assertEqual(spec["dataset"]["files"]["train.jsonl"]["rows"], manifest["counts"]["examples"]["train"])
        self.assertEqual(spec["lora"], {**forge.LORA})
        self.assertEqual((spec["training"]["objective"], spec["training"]["epochs"]), ("sft", forge.SFT_EPOCHS))
        drills = forge.resolve_clan(self.state, CLAN)[2]
        self.assertEqual((spec["evaluation"]["drills"]["digest"], spec["evaluation"]["drills"]["cases"]),
                         (drills["digest"], len(drills["cases"])))
        from switchit import grading
        gate = spec["evaluation"]["gate"]
        self.assertTrue(gate["decides"])
        self.assertIn(f"at least {grading.GATE_DEFAULTS['min_cases']} paired drills", " ".join(gate["checks"]))
        self.assertIn("mcnemar", " ".join(gate["checks"]))
        self.assertFalse(spec["evaluation"]["worker_check"]["decides"])
        self.assertEqual(spec["evaluation"]["worker_check"]["min_cases"], forge.MIN_GATE_CASES)
        self.assertIn("cut at max_tokens", spec["training"]["rules"]["sft"])
        self.assertIn("system messages", spec["training"]["rules"]["chat"])
        self.assertEqual(plan["plan_version"], forge.PLAN_VERSION)
        self.assertGreater(plan["estimate_gpu_hours"], 0)
        self.assertIn("vllm serve", spec["output"]["serve"])
        self.assertEqual(spec["leakage"]["check"]["leaks"], 0)
        self.assertTrue(spec["leakage"]["guarantees"])
        self.assertEqual(forge.load_spec(folder / "spec-sft.json")["method"], "sft")

    def test_a_spec_that_cannot_run_says_what_it_needs(self):
        forge.build_dataset(self.state, CLAN)
        for method in ("distill", "dpo", "deepdream"):
            with self.subTest(method=method):
                spec = forge.build_spec(self.state, CLAN, method)
                self.assertFalse(spec["runnable"])
                self.assertTrue(spec["requires"])
        path = self.folder / "spec.json"
        path.write_text(json.dumps(forge.build_spec(self.state, CLAN, "dpo")))
        with self.assertRaisesRegex(ContractError, "cannot run yet"):
            forge.load_spec(path)

    def test_a_changed_dataset_file_is_refused(self):
        forge.build_dataset(self.state, CLAN)
        spec, _, path, _ = forge.write_spec_and_plan(self.state, CLAN, "sft", self.folder, "spec.json", "plan.json")
        Path(spec["dataset"]["files"]["train.jsonl"]["path"]).write_text("")
        with self.assertRaisesRegex(ContractError, "changed since"):
            forge.load_spec(path)

    def test_the_runner_command_reads_the_spec(self):
        forge.build_dataset(self.state, CLAN)
        _, plan, path, _ = forge.write_spec_and_plan(self.state, CLAN, "sft", self.folder, "spec.json", "plan.json",
                                                     runner="sagemaker")
        self.assertEqual(plan["runner"]["name"], "sagemaker")
        self.assertIn(f"--forge {path.resolve()} ", plan["runner"]["command"])

    def test_prepare_reads_the_spec_and_stages_the_same_bundle(self):
        import subprocess
        import sys
        forge.build_dataset(self.state, CLAN)
        _, _, path, _ = forge.write_spec_and_plan(self.state, CLAN, "sft", self.folder, "spec.json", "plan.json")
        configs = {}
        for name, source in (("spec", path), ("dir", forge.forge_dir(self.state, CLAN) / "dataset")):
            data = self.folder / f"data-{name}"
            result = subprocess.run(
                [sys.executable, str(PREPARE), "--forge", str(source), "--job-name", "forge-check",
                 "--bucket", "example-bucket", "--prefix", "switchup",
                 "--role-arn", "arn:aws:iam::000000000000:role/example", "--profile", "example"],
                capture_output=True, text=True, env={**os.environ, "SOVA_KIT_DATA_DIR": str(data)})
            self.assertEqual(result.returncode, 0, result.stderr)
            configs[name] = json.loads((data / "runs" / "sagemaker" / "forge-check" / "payload" / "manifest.json")
                                       .read_text())
        self.assertEqual(configs["spec"], configs["dir"])
        self.assertEqual((configs["spec"]["rank"], configs["spec"]["alpha"], configs["spec"]["epochs"]),
                         (forge.LORA["rank"], forge.LORA["alpha"], forge.SFT_EPOCHS))
        result = subprocess.run(
            [sys.executable, str(PREPARE), "--forge", str(path), "--method", "dpo", "--job-name", "forge-check-2",
             "--bucket", "example-bucket", "--prefix", "switchup",
             "--role-arn", "arn:aws:iam::000000000000:role/example", "--profile", "example"],
            capture_output=True, text=True, env={**os.environ, "SOVA_KIT_DATA_DIR": str(self.folder / "data-x")})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("disagrees with the spec", result.stderr)

    def test_prepare_refuses_a_spec_it_cannot_follow(self):
        import subprocess
        forge.build_dataset(self.state, CLAN)
        spec, _, path, _ = forge.write_spec_and_plan(self.state, CLAN, "sft", self.folder, "spec.json", "plan.json")
        self.assertEqual(forge.reference_runner_mismatches(spec), [])
        for block, key, value in (("lora", "target_modules", ["q_proj", "k_proj", "v_proj"]), ("lora", "dropout", 0.05),
                                  ("lora", "bias", "all"), ("training", "optimizer", "SGD")):
            edited = json.loads(path.read_text())
            edited[block][key] = value
            path.write_text(json.dumps(edited))
            with self.subTest(setting=f"{block}.{key}"):
                self.assertTrue(forge.reference_runner_mismatches(edited))
                result = subprocess.run(
                    [sys.executable, str(PREPARE), "--forge", str(path), "--job-name", "forge-check",
                     "--bucket", "example-bucket", "--prefix", "switchup",
                     "--role-arn", "arn:aws:iam::000000000000:role/example", "--profile", "example"],
                    capture_output=True, text=True, env={**os.environ, "SOVA_KIT_DATA_DIR": str(self.folder / "d")})
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("cannot follow the spec", result.stderr)
            path.write_text(json.dumps(spec))

    def test_a_round_writes_its_spec_and_records_no_runner_by_default(self):
        forge.build_dataset(self.state, CLAN)
        made = rounds.new_round(self.state, CLAN, "sft")
        self.assertTrue((made["folder"] / "spec.json").is_file())
        self.assertEqual(made["round"]["plan"]["runner"], "none")
        self.assertGreater(made["round"]["plan"]["estimate_gpu_hours"], 0)  # known without a priced runner
        self.assertEqual(rounds.read_ledger(self.state)[-1]["estimate_gpu_hours"],
                         made["round"]["plan"]["estimate_gpu_hours"])
        self.assertEqual(rounds.list_rounds(self.state)["totals"]["estimate_gpu_hours"],
                         made["round"]["plan"]["estimate_gpu_hours"])
        self.assertIsNone(made["round"]["plan"]["command"])
        self.assertEqual(made["round"]["plan"]["spec"], str(made["folder"] / "spec.json"))
        self.assertEqual(forge.load_spec(made["folder"] / "spec.json")["dataset"]["digest"],
                         made["round"]["dataset"]["digest"])


# ---------------------------------------------------------------------------
# 5. Round results from anywhere
# ---------------------------------------------------------------------------


@needs_kit
class EvaluateTests(ServerCase):
    def setUp(self):
        super().setUp()
        self.state = make_state(self.folder)
        forge.build_dataset(self.state, CLAN)
        self.round_id = rounds.new_round(self.state, CLAN, "sft")["round"]["round_id"]
        self.register("trained", path="good")
        self.register("base", path="text")

    def test_evaluate_scores_the_drills_like_the_gate_and_round_results_consumes_them(self):
        state = str(self.state)
        with self.assertRaisesRegex(ContractError, "remote=True"):
            api.evaluate_round(self.round_id, "trained", base_endpoint="base", state_dir=state)
        self.assertEqual(Server.seen, [])
        made = api.evaluate_round(self.round_id, "trained", base_endpoint="base", remote=True, state_dir=state)
        self.assertIsInstance(made["folder"], str)
        folder, document = rounds.load_round(self.state, self.round_id)
        drills = rounds.round_drills(folder)
        self.assertEqual(len(Server.seen), 2 * len(drills["cases"]))
        self.assertTrue(all(seen["body"]["temperature"] == 0 and seen["body"]["max_tokens"] == forge.REPLAY_TOKENS
                            for seen in Server.seen))
        evaluation = document["evaluation"]
        self.assertEqual(evaluation["endpoint"]["endpoint"], "trained")
        self.assertEqual(evaluation["base"]["endpoint"], "base")
        self.assertNotIn(KEY, (folder / "round.json").read_text())
        lines = json.loads(Path(evaluation["files"]["replay"]).read_text())
        self.assertEqual(len(lines), len(drills["cases"]))
        from switchit import bench
        case = drills["cases"][0]
        expected = bench.score_action(case["expected"], {"text": "", "tool_calls": [
            {"name": "bash", "arguments": {"command": "pytest -q"}}]})
        self.assertEqual(lines[0]["adapter"]["score"], expected["score"])
        self.assertEqual(lines[0]["base"]["outcome"], "no_tool_call")
        outcome = api.round_results(self.round_id, evaluated=True, min_cases=1, state_dir=state)
        gate = outcome["gate"]
        # The trained model calls `bash pytest -q` everywhere: it passes the 4 bash drills the base (text only)
        # fails and regresses none, but 4 repaired of 8 is not significant (exact McNemar p = 0.125): discard.
        self.assertFalse(outcome["passed"])
        self.assertEqual(gate["verdict"], "discard")
        summary = gate["comparison"]["summary"]
        self.assertEqual((summary["paired_cases"], summary["repaired"], summary["regressed"]), (8, 4, 0))
        self.assertEqual(summary["mcnemar_p"], 0.125)
        failed = {c["check"] for c in gate["comparison"]["checks"] if not c["passed"]}
        self.assertIn("mcnemar_significant", failed)
        self.assertNotIn("repaired_more_than_regressed", failed)
        self.assertEqual(gate["inputs"]["evaluated"]["endpoint"], "trained")
        self.assertEqual(gate["inputs"]["evaluated"]["counts"]["paired"], 8)
        self.assertFalse(gate["inputs"]["evaluated"]["partial"])
        self.assertEqual(rounds.load_round(self.state, self.round_id)[1]["status"], "discarded")
        self.assertIn("Evaluated at: endpoint:trained (base: base)", (folder / "report.md").read_text())
        self.assertEqual(rounds.read_ledger(self.state)[-2]["action"], "evaluate")

    def test_its_lines_are_what_the_worker_gate_reads(self):
        made = rounds.evaluate(self.state, self.round_id, "trained", base_endpoint="base", remote=True)
        lines = json.loads(Path(made["evaluation"]["files"]["replay"]).read_text())
        retraining = str(KIT / "SwitchUp" / "Retraining")
        sys.path.insert(0, retraining)
        self.addCleanup(sys.path.remove, retraining)
        forge_sft = importlib.import_module("forge_sft")
        base = {line["case_id"]: line["base"] for line in lines}
        adapter = {line["case_id"]: line["adapter"] for line in lines}
        worker = forge_sft.paired_gate(base, adapter, "seed", 1)
        self.assertEqual(worker["cases"], 8)
        self.assertEqual(worker["mean_gain"],
                         round(sum(adapter[c]["score"] - base[c]["score"] for c in base) / len(base), 4))
        self.assertEqual(sorted(worker["repaired_case_ids"]),
                         sorted(c for c in base if adapter[c]["same_action"] and not base[c]["same_action"]))

    def test_a_drill_either_side_errored_on_is_left_out_and_the_run_is_partial(self):
        self.register("base", path="flaky")
        Server.flaky = [True, True] + [False] * 20  # the base fails its first two drills
        made = rounds.evaluate(self.state, self.round_id, "trained", base_endpoint="base", remote=True)
        counts = made["evaluation"]["counts"]
        self.assertEqual((counts["evaluated"], counts["paired"], counts["errored"]),
                         (8, 6, {"candidate": 0, "base": 2}))
        self.assertTrue(made["evaluation"]["partial"])
        lines = json.loads(Path(made["evaluation"]["files"]["replay"]).read_text())
        self.assertEqual(len(lines), 6)
        self.assertNotIn("error", json.dumps(lines))  # a failed call is never a scored fail
        with self.assertRaisesRegex(ContractError, "is partial"):
            api.round_results(self.round_id, evaluated=True, min_cases=1, state_dir=str(self.state))
        gate = api.round_results(self.round_id, evaluated=True, min_cases=1, allow_partial=True,
                                 state_dir=str(self.state))["gate"]
        self.assertEqual(gate["comparison"]["summary"]["paired_cases"], 6)
        self.assertEqual(gate["inputs"]["evaluated"]["counts"]["errored"], {"candidate": 0, "base": 2})
        report = (rounds.load_round(self.state, self.round_id)[0] / "report.md").read_text()
        self.assertIn("errored and left out: candidate 0, base 2", report)
        self.assertIn("PARTIAL evaluation", report)

    def test_drills_that_do_not_fit_the_context_are_skipped_on_both_sides(self):
        with mock.patch.object(forge, "REPLAY_CONTEXT_TOKENS", forge.REPLAY_TOKENS + 200):
            made = rounds.evaluate(self.state, self.round_id, "trained", base_endpoint="base", remote=True)
        counts = made["evaluation"]["counts"]
        self.assertEqual((counts["skipped_context"], counts["evaluated"], counts["paired"]), (4, 4, 4))
        self.assertEqual(len(Server.seen), 8)  # a skipped drill is never sent
        self.assertFalse(made["evaluation"]["partial"])  # the worker skips the same way

    def test_a_stopped_run_is_partial_and_says_where_it_stopped(self):
        made = rounds.evaluate(self.state, self.round_id, "trained", base_endpoint="base", remote=True, max_cases=3)
        self.assertTrue(made["evaluation"]["partial"])
        self.assertRegex(made["evaluation"]["stopped"], r"max[_-]cases[ =]3")
        evaluated = api.round_results(self.round_id, evaluated=True, min_cases=1, allow_partial=True,
                                      state_dir=str(self.state))["gate"]["inputs"]["evaluated"]
        self.assertEqual((evaluated["counts"]["evaluated"], evaluated["counts"]["total"]), (3, 8))
        self.assertRegex(evaluated["stopped"], r"max[_-]cases[ =]3")

    def test_base_results_can_come_from_a_file_and_a_cap_needs_a_price(self):
        folder, _ = rounds.load_round(self.state, self.round_id)
        drills = rounds.round_drills(folder)
        base_file = self.folder / "replay.json"
        base_file.write_text(json.dumps([{"case_id": c["case_id"], "base": {"score": 0.0, "same_action": False,
                                                                             "kind": "tool", "outcome": "no_tool_call"},
                                          "adapter": {"score": 1.0, "same_action": True}} for c in drills["cases"]]))
        with self.assertRaisesRegex(ContractError, "needs a price"):
            rounds.evaluate(self.state, self.round_id, "trained", base_results=base_file, remote=True, max_usd=1.0)
        self.assertEqual(Server.seen, [])
        made = rounds.evaluate(self.state, self.round_id, "trained", base_results=base_file, remote=True,
                               max_usd=1.0, prices={"trained": {"input": 0.1, "output": 0.1}})
        self.assertEqual(len(Server.seen), len(drills["cases"]))
        self.assertGreater(made["evaluation"]["spend_usd"], 0)
        self.assertTrue(Path(made["evaluation"]["files"]["replay"]).is_file())
        Server.seen = []
        with self.assertRaisesRegex(ContractError, "no drill was evaluated: (--)?max[_-]usd(=[^:]*)?: the next drill could cost"):
            rounds.evaluate(self.state, self.round_id, "trained", remote=True, max_usd=1e-9,
                            prices={"disciple": {"input": 1.0, "output": 1.0}})  # priced by the served model
        self.assertEqual(Server.seen, [])

    def test_without_a_base_only_candidate_results_are_written(self):
        made = rounds.evaluate(self.state, self.round_id, "trained", remote=True)
        self.assertEqual(set(made["evaluation"]["files"]), {"candidate"})
        with self.assertRaisesRegex(ContractError, "no evaluation with a base"):
            api.round_results(self.round_id, evaluated=True, state_dir=str(self.state))


if __name__ == "__main__":
    unittest.main()
