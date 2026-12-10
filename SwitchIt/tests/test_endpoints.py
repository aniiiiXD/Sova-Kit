"""Endpoints: a model served anywhere, named once and used as `endpoint:NAME` by duels, Perch and rounds.

Everything talks to a loopback HTTP server that stands in for an OpenAI-chat-compatible model server. The
keys are made up and set only in the test's own environment; no real provider or AWS is contacted."""

import contextlib
import io
import json
import os
import tempfile
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from switchit import bar, cli, endpoints, forge, hideout, providers, proxy, routelog, router, rounds, trial
from switchit.contracts import ContractError
from switchit.sagemaker_adapter import SageMakerAdapter
from tests.test_bestofn import CLAN, PREPARE, make_state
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

    def log_message(self, *args):
        pass

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        Server.seen.append({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()},
                            "body": json.loads(raw)})
        if self.path.startswith("/fail/"):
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


class ServerCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Server)
        cls.upstream = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
        for server in (cls.server, cls.upstream):
            threading.Thread(target=server.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.server.server_address[1]}"
        cls.up = f"http://127.0.0.1:{cls.upstream.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        for server in (cls.server, cls.upstream):
            server.shutdown()
            server.server_close()

    def setUp(self):
        Server.seen, Upstream.seen = [], []
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.state = self.folder / "state"
        self.state.mkdir()
        env = mock.patch.dict(os.environ, {KEY_ENV: KEY})
        env.start()
        self.addCleanup(env.stop)
        self.addCleanup(endpoints.use_state_dir, None)

    def register(self, name="mine", path="good", key_env=KEY_ENV, **extra):
        record = endpoints.make_record(name, base_url=f"{self.url}/{path}/v1", model="disciple", key_env=key_env,
                                       **extra)
        endpoints.add(record, self.state, replace=True)
        return record

    def cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = cli.main(list(argv))
            except SystemExit as stop:
                code = stop.code
        return code, out.getvalue(), err.getvalue()


# ---------------------------------------------------------------------------
# 1. The registry
# ---------------------------------------------------------------------------


class RegistryTests(ServerCase):
    def test_add_list_check_remove_from_the_command_line_and_no_secret_is_stored(self):
        state = str(self.state)
        code, out, _ = self.cli("endpoint", "add", "--state-dir", state, "--name", "mine", "--base-url",
                                f"{self.url}/good/v1", "--model", "disciple", "--key-env", KEY_ENV,
                                "--header", "X-Team=dojo", "--timeout", "20")
        self.assertEqual(code, 0, out)
        stored = (self.state / "endpoints.json").read_text()
        self.assertNotIn(KEY, stored)
        record = json.loads(stored)["endpoints"]["mine"]
        self.assertEqual((record["key_env"], record["model"], record["headers"], record["timeout"]),
                         (KEY_ENV, "disciple", {"X-Team": "dojo"}, 20))
        code, out, _ = self.cli("endpoint", "list", "--state-dir", state)
        self.assertIn(f"endpoint:mine  {self.url}/good/v1  model disciple  key: ${KEY_ENV} set", out)
        self.assertNotIn(KEY, out)
        code, out, _ = self.cli("endpoint", "check", "--state-dir", state, "--name", "mine")
        self.assertEqual(code, 0)
        self.assertIn("record valid; key set", out)
        self.assertEqual(Server.seen, [])  # offline by default
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(KEY_ENV)
            code, out, err = self.cli("endpoint", "check", "--state-dir", state, "--name", "mine")
        self.assertEqual(code, 1)
        self.assertIn("key not set", out)
        code, out, _ = self.cli("endpoint", "remove", "--state-dir", state, "--name", "mine")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads((self.state / "endpoints.json").read_text())["endpoints"], {})

    def test_remote_check_sends_one_made_up_request_and_prints_only_status_and_latency(self):
        self.register()
        code, out, _ = self.cli("endpoint", "check", "--state-dir", str(self.state), "--name", "mine", "--remote")
        self.assertEqual(code, 0, out)
        self.assertIn("remote: ok (HTTP 200)", out)
        self.assertIn(" ms", out)
        self.assertNotIn("pytest", out)  # the reply is never printed
        [seen] = Server.seen
        self.assertEqual(seen["path"], "/good/v1/chat/completions")
        self.assertEqual(seen["headers"]["authorization"], f"Bearer {KEY}")
        self.assertEqual(seen["body"]["model"], "disciple")
        self.assertEqual(seen["body"]["messages"], endpoints.PROBE["messages"])
        self.register("broken", path="fail")
        code, out, _ = self.cli("endpoint", "check", "--state-dir", str(self.state), "--name", "broken", "--remote",
                                "--json")
        self.assertEqual(code, 1)
        report = json.loads(out)
        self.assertEqual((report["status"], report["http_status"]), ("failed", 500))
        self.assertNotIn(KEY, out)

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
            dict(model="two words"),
        ]
        for change in bad:
            values = {"base_url": "https://gpu.example.com/v1", "model": "disciple", "key_env": KEY_ENV, **change}
            with self.subTest(change=change), self.assertRaises(ContractError):
                endpoints.make_record("mine", **values)
        self.assertFalse((self.state / "endpoints.json").exists())
        code, _, err = self.cli("endpoint", "add", "--state-dir", str(self.state), "--name", "mine", "--base-url",
                                "https://gpu.example.com/v1", "--model", "m", "--key-env", "sk-abcdefghijklmnopqrstuv")
        self.assertNotEqual(code, 0)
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
        for name in ("OPENAI_API_KEY", "MY_GPU_KEY_2", "together_key"):
            self.assertEqual(endpoints.check_key_env(name), name)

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


# ---------------------------------------------------------------------------
# 2. endpoint:NAME wherever an adapter spec goes
# ---------------------------------------------------------------------------


class AdapterSpecTests(ServerCase):
    def test_a_duel_student_needs_remote_and_resolves_through_the_registry(self):
        self.register()
        parsed = trial.parse_candidate("endpoint:mine")
        self.assertEqual((parsed["provider"], parsed["model"]), ("endpoint", "mine"))
        with self.assertRaisesRegex(providers.ProviderError, "--remote"):
            trial.build_candidate("endpoint:mine", state_dir=self.state)
        candidate = trial.build_candidate("endpoint:mine", remote=True, state_dir=self.state,
                                          base_url="http://elsewhere.invalid")
        self.assertEqual(candidate["spec"], {"kind": "endpoint", "endpoint": "mine"})
        self.assertEqual(candidate["adapter"].base_url, f"{self.url}/good/v1")  # --base-url does not apply
        with self.assertRaises(ContractError):
            trial.build_candidate("endpoint:nobody", remote=True, state_dir=self.state)
        with self.assertRaises(ContractError):
            trial.parse_candidate("endpoint:")

    def test_the_cli_state_dir_is_where_endpoint_names_are_looked_up(self):
        self.register()
        endpoints.use_state_dir(self.state)
        candidate = trial.build_candidate("endpoint:mine", remote=True)  # as a judge or teacher is built
        self.assertEqual(candidate["adapter"].endpoint, "mine")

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
        self.assertEqual(cli._target("endpoint:mine"), "endpoint:mine")
        parsed = cli.build_parser().parse_args(["replay", "--target", "endpoint:mine"])
        self.assertEqual(parsed.target, "endpoint:mine")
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
    def routes(self, model="mine", provider="endpoint"):
        router.save_routes({"routes_version": 1, "history": [], "routes": {CATEGORY: {
            "model": model, "provider": provider, "candidate": f"{provider}:{model}", "previous": None}}},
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
        self.routes("nobody")
        with contextlib.redirect_stderr(io.StringIO()):
            answer = self.post(server, self.chat())
        self.assertEqual(answer["choices"][0]["message"]["content"], "upstream answer")
        self.assertIn("ContractError", self.logged()[-1]["detail"])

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

    def test_katana_promote_routes_a_clan_to_an_endpoint(self):
        self.register()
        state = str(self.state)
        results = self.state / "trials" / "slug" / "results.json"
        results.parent.mkdir(parents=True)
        row = {"candidate": "endpoint:mine", "provider": "endpoint", "model": "mine", "cases": 40, "errors": 0,
               "score": 0.93, "score_low": 0.91, "gap": 0.01, "gap_high": 0.03, "cost_usd": 0.0001,
               "cost_ratio": 0.1, "complete": True, "passed": True, "reasons": []}
        results.write_text(json.dumps({"trial_version": 1, "category": CATEGORY, "tests": {"file": None},
                                       "candidates": [row], "pick": None}))
        belt = {"bar_version": 1, "defaults": {}, "categories": {}}
        bar.set_rule(belt, CATEGORY, reviewed=True, min_score=0.9, max_cost_ratio=1.0)
        bar.save(belt, self.state / "bar.json")
        with mock.patch.object(trial, "trial_dir", return_value=results.parent):
            code, out, err = self.cli("katana", "promote", "--state-dir", state, "--clan", CATEGORY,
                                      "--endpoint", "nobody")
            self.assertNotEqual(code, 0)
            code, out, err = self.cli("katana", "promote", "--state-dir", state, "--clan", CATEGORY,
                                      "--endpoint", "mine")
        self.assertEqual(code, 0, err)
        self.assertIn("endpoint:mine", out)
        entry = router.load_routes(self.state / "routes.json")["routes"][CATEGORY]
        self.assertEqual((entry["provider"], entry["model"], entry["candidate"]), ("endpoint", "mine", "endpoint:mine"))


# ---------------------------------------------------------------------------
# 6. Hideout registers its endpoint
# ---------------------------------------------------------------------------


class HideoutRegisterTests(ServerCase):
    def test_status_register_records_a_sagemaker_endpoint_without_any_aws_call(self):
        root = self.folder / "bundles"
        hideout.plan("Qwen/Qwen2.5-1.5B-Instruct", "qwen-hideout", "123456789012.dkr.ecr.eu-west-1.amazonaws.com/x:t",
                     region="eu-west-1", adapter="s3://bucket/path/model.tar.gz", root=root)
        with mock.patch("subprocess.run", side_effect=AssertionError("no process")), \
                mock.patch("urllib.request.urlopen", side_effect=AssertionError("no network")):
            code, out, err = self.cli("hideout", "status", "--name", "qwen-hideout", "--out", str(root), "--register",
                                      "--state-dir", str(self.state))
        self.assertEqual(code, 0, err)
        self.assertIn("Registered endpoint:qwen-hideout", out)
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
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(cli.main(["forge", "plan", "--state-dir", str(self.state), "--clan", CLAN,
                                       "--method", "sft"]), 0)
        folder = forge.forge_dir(self.state, CLAN)
        spec = json.loads((folder / "spec-sft.json").read_text())
        plan = json.loads((folder / "plan-sft.json").read_text())
        self.assertIsNone(plan["runner"])
        self.assertNotIn("SAGEMAKER", json.dumps(plan))
        self.assertEqual(plan["spec"], str(folder / "spec-sft.json"))
        self.assertIn("runner: none", out.getvalue())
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
        self.assertEqual(spec["evaluation"]["gate"]["min_cases"], forge.MIN_GATE_CASES)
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

    def test_a_round_writes_its_spec_and_records_no_runner_by_default(self):
        forge.build_dataset(self.state, CLAN)
        made = rounds.new_round(self.state, CLAN, "sft")
        self.assertTrue((made["folder"] / "spec.json").is_file())
        self.assertEqual(made["round"]["plan"]["runner"], "none")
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
        code, out, err = self.cli("forge", "round", "evaluate", "--state-dir", state, "--round", self.round_id,
                                  "--endpoint", "trained", "--base-endpoint", "base")
        self.assertNotEqual(code, 0)  # needs --remote
        self.assertEqual(Server.seen, [])
        code, out, err = self.cli("forge", "round", "evaluate", "--state-dir", state, "--round", self.round_id,
                                  "--endpoint", "trained", "--base-endpoint", "base", "--remote")
        self.assertEqual(code, 0, err)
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
        code, out, err = self.cli("forge", "round", "results", "--state-dir", state, "--round", self.round_id,
                                  "--evaluated", "--min-cases", "1", "--json")
        self.assertIn(code, (0, 1), err)
        gate = json.loads(out)["gate"]
        self.assertEqual(gate["inputs"]["evaluated"]["endpoint"], "trained")
        self.assertEqual(gate["comparison"]["summary"]["paired_cases"], len(drills["cases"]))
        self.assertIn("Evaluated at: endpoint:trained (base: base)", (folder / "report.md").read_text())
        self.assertEqual(rounds.read_ledger(self.state)[-2]["action"], "evaluate")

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
        with self.assertRaisesRegex(ContractError, "no drill was evaluated: the next drill could cost"):
            rounds.evaluate(self.state, self.round_id, "trained", remote=True, max_usd=1e-9,
                            prices={"disciple": {"input": 1.0, "output": 1.0}})  # priced by the served model
        self.assertEqual(Server.seen, [])

    def test_without_a_base_only_candidate_results_are_written(self):
        made = rounds.evaluate(self.state, self.round_id, "trained", remote=True)
        self.assertEqual(set(made["evaluation"]["files"]), {"candidate"})
        code, out, err = self.cli("forge", "round", "results", "--state-dir", str(self.state), "--round",
                                  self.round_id, "--evaluated")
        self.assertIn("no evaluation with a base", str(code))


if __name__ == "__main__":
    unittest.main()
