"""Hideout: the bundle `hideout plan` writes (with no AWS call), the status command, and routing a clan's
calls to a hosted `sagemaker:` student through Perch, with fallback. Everything runs against localhost fakes."""

import contextlib
import io
import json
import os
import subprocess
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from switchit import api, hideout, providers, routelog, router
from switchit.contracts import ContractError
from switchit.proxy import serve
from switchit.sagemaker_adapter import SageMakerAdapter

IMAGE = "123456789012.dkr.ecr.us-east-1.amazonaws.com/example-lmi:tag"
ACCESS = "AKIDEXAMPLE"
SECRET = "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY"
CATEGORY = "pytest + failing + .py"
PRIVATE = "ocelot-marmalade-private"
HOSTED_ANSWER = {"id": "cmpl-h", "model": "hosted-model", "usage": {"prompt_tokens": 9, "completion_tokens": 3},
                 "choices": [{"index": 0, "finish_reason": "stop",
                              "message": {"role": "assistant", "content": "hosted answer"}}]}
UPSTREAM_ANSWER = {"id": "chatcmpl-u", "model": "gpt-big",
                   "choices": [{"index": 0, "finish_reason": "stop",
                                "message": {"role": "assistant", "content": "upstream answer"}}],
                   "usage": {"prompt_tokens": 5, "completion_tokens": 2}}


def plan(root, **kw):
    args = {"model": "Qwen/Qwen2.5-1.5B-Instruct", "name": "qwen-hideout", "image": IMAGE, "root": root}
    args.update(kw)
    return hideout.plan(**args)


class PlanTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        patcher = mock.patch.dict(os.environ, {}, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        for name in ("AWS_REGION", "AWS_DEFAULT_REGION"):
            os.environ.pop(name, None)

    def bundle(self, name="qwen-hideout"):
        return self.root / name

    def read(self, file, name="qwen-hideout"):
        return json.loads((self.bundle(name) / file).read_text())

    def test_plan_writes_the_bundle_and_makes_no_aws_call(self):
        with mock.patch("urllib.request.urlopen") as net, mock.patch("subprocess.run") as run, \
                mock.patch("subprocess.Popen") as popen:
            manifest = plan(self.root, env=["OPTION_MAX_MODEL_LEN=2048"])
        net.assert_not_called()
        run.assert_not_called()
        popen.assert_not_called()
        names = {path.name for path in self.bundle().iterdir()}
        self.assertEqual(names, {"model.json", "endpoint-config.json", "endpoint.json", "hideout.json",
                                 "deploy.sh", "teardown.sh", "README.md"})
        model, config, endpoint = (self.read(f) for f in ("model.json", "endpoint-config.json", "endpoint.json"))
        self.assertEqual(model["PrimaryContainer"]["Image"], IMAGE)
        self.assertEqual(model["PrimaryContainer"]["Environment"],
                         {"HF_MODEL_ID": "Qwen/Qwen2.5-1.5B-Instruct", "OPTION_MAX_MODEL_LEN": "2048"})
        self.assertNotIn("ExecutionRoleArn", model)
        variant = config["ProductionVariants"][0]
        self.assertEqual((variant["InstanceType"], variant["ModelName"], variant["InitialInstanceCount"]),
                         ("ml.g5.xlarge", "qwen-hideout", 1))
        self.assertEqual(endpoint, {"EndpointName": "qwen-hideout", "EndpointConfigName": "qwen-hideout",
                                    "Tags": endpoint["Tags"]})
        self.assertEqual(manifest["student"], "sagemaker:qwen-hideout")
        self.assertEqual(self.read("hideout.json")["region"], "us-east-1")

    def test_the_cost_estimate_has_a_source_and_unknown_instances_get_none(self):
        cost = plan(self.root)["estimate"]
        self.assertEqual((cost["known"], cost["usd_per_hour"], cost["usd_per_day"]), (True, 1.408, 33.79))
        self.assertIn("check current aws pricing", cost["basis"].lower())
        self.assertTrue(cost["pricing_url"].startswith("https://"))
        readme = (self.bundle() / "README.md").read_text()
        self.assertIn("check current aws pricing", readme.lower())
        other = plan(self.root, name="odd", instance="ml.p9.99xlarge")["estimate"]
        self.assertFalse(other["known"])
        self.assertNotIn("usd_per_hour", other)
        self.assertIn("no price", (self.bundle("odd") / "README.md").read_text().lower())
        elsewhere = plan(self.root, name="eu", region="eu-west-1")["estimate"]
        self.assertIn("us-east-1 figure", elsewhere["note"])

    def test_image_is_required_and_the_error_points_at_awss_list(self):
        for missing in (None, "", "  "):
            with self.assertRaises(ContractError) as caught:
                plan(self.root, image=missing)
            self.assertIn("never guessed", str(caught.exception))
            self.assertIn("available_images", str(caught.exception))
        self.assertFalse(self.bundle().exists())

    def test_secret_looking_env_is_refused(self):
        for pair in ("HF_TOKEN=abc", "API_KEY=1", "my_secret=2", "DB_PASSWORD=x", "OPTION_X=hf_" + "a" * 30,
                     "NOEQUALS", "1BAD=1"):
            with self.subTest(pair=pair), self.assertRaises(ContractError):
                plan(self.root, env=[pair])
        self.assertFalse(self.bundle().exists())

    def test_names_regions_and_instances_are_checked_and_bundles_are_not_overwritten(self):
        for kwargs in ({"name": "bad name"}, {"name": "-lead"}, {"name": "x" * 64}, {"region": "mars"},
                       {"instance": "g5.xlarge"}, {"adapter": "https://x/y"}, {"role_arn": "role"},
                       {"profile": "a b; rm -rf"}, {"model": "two words"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ContractError):
                plan(self.root, **kwargs)
        plan(self.root)
        with self.assertRaises(ContractError) as caught:
            plan(self.root)
        self.assertIn("already exists", str(caught.exception))

    def test_deploy_refuses_without_approval_and_never_calls_aws(self):
        plan(self.root)
        calls = self.root / "aws-calls.txt"
        fake = self.root / "bin"
        fake.mkdir()
        (fake / "aws").write_text(f'#!/bin/bash\necho "$@" >> {calls}\n')
        (fake / "aws").chmod(0o755)
        env = {**os.environ, "PATH": f"{fake}:{os.environ['PATH']}", "HIDEOUT_ROLE_ARN": "arn:aws:iam::123456789012:role/r"}
        env.pop("HIDEOUT_APPROVED", None)
        for approval in (None, "no", "YES", "1"):
            run_env = dict(env, **({"HIDEOUT_APPROVED": approval} if approval else {}))
            done = subprocess.run(["bash", str(self.bundle() / "deploy.sh")], env=run_env, capture_output=True, text=True)
            self.assertEqual(done.returncode, 1, approval)
            self.assertIn("Refusing to deploy", done.stderr)
            self.assertIn("HIDEOUT_APPROVED=yes", done.stderr)
        self.assertFalse(calls.exists())

    def test_approved_deploy_runs_the_create_commands_in_order_and_teardown_deletes(self):
        plan(self.root, profile="work")
        calls = self.root / "aws-calls.txt"
        fake = self.root / "bin"
        fake.mkdir()
        (fake / "aws").write_text(f'#!/bin/bash\necho "$@" >> {calls}\n')
        (fake / "aws").chmod(0o755)
        env = {**os.environ, "PATH": f"{fake}:{os.environ['PATH']}"}
        env.pop("HIDEOUT_ROLE_ARN", None)
        done = subprocess.run(["bash", str(self.bundle() / "deploy.sh")], env=dict(env, HIDEOUT_APPROVED="yes"),
                              capture_output=True, text=True)
        self.assertEqual(done.returncode, 1)  # approved, but no execution role named
        self.assertIn("HIDEOUT_ROLE_ARN", done.stderr)
        self.assertFalse(calls.exists())
        env.update(HIDEOUT_APPROVED="yes", HIDEOUT_ROLE_ARN="arn:aws:iam::123456789012:role/r")
        done = subprocess.run(["bash", str(self.bundle() / "deploy.sh")], env=env, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        lines = calls.read_text().splitlines()
        self.assertEqual([line.split()[1] for line in lines],
                         ["create-model", "create-endpoint-config", "create-endpoint", "wait"])
        self.assertIn("--execution-role-arn arn:aws:iam::123456789012:role/r", lines[0])
        self.assertTrue(all("--region us-east-1" in line and "--profile work" in line for line in lines))
        calls.unlink()
        done = subprocess.run(["bash", str(self.bundle() / "teardown.sh")], env=env, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual([line.split()[1] for line in calls.read_text().splitlines()],
                         ["delete-endpoint", "delete-endpoint-config", "delete-model"])

    def test_scripts_are_valid_bash_in_both_modes(self):
        plan(self.root)
        plan(self.root, name="lora", adapter="s3://my-bucket/adapters/model.tar.gz")
        for name in ("qwen-hideout", "lora"):
            for script in ("deploy.sh", "teardown.sh"):
                done = subprocess.run(["bash", "-n", str(self.bundle(name) / script)], capture_output=True, text=True)
                self.assertEqual(done.returncode, 0, done.stderr)

    def test_an_adapter_uses_inference_components_and_says_it_is_unverified(self):
        manifest = plan(self.root, adapter="s3://my-bucket/adapters/model.tar.gz")
        self.assertFalse((self.bundle() / "model.json").exists())
        base = self.read("inference-component-base.json")
        adapter = self.read("inference-component-adapter.json")
        self.assertEqual(base["Specification"]["Container"]["Image"], IMAGE)
        self.assertEqual(adapter["Specification"]["BaseInferenceComponentName"], "qwen-hideout-base")
        self.assertEqual(adapter["Specification"]["Container"]["ArtifactUrl"], "s3://my-bucket/adapters/model.tar.gz")
        self.assertEqual(manifest["student"], "sagemaker:qwen-hideout/qwen-hideout-adapter")
        self.assertIn("RoutingConfig", self.read("endpoint-config.json")["ProductionVariants"][0])
        readme = (self.bundle() / "README.md").read_text()
        self.assertIn("unverified", readme)
        self.assertIn("not been run against live AWS", readme)
        self.assertIn("inference-component LoRA serving", manifest["unverified"])
        self.assertIn("create-inference-component", (self.bundle() / "deploy.sh").read_text())
        self.assertIn("delete-inference-component", (self.bundle() / "teardown.sh").read_text())

    def test_a_role_in_the_bundle_needs_no_environment_variable(self):
        plan(self.root, role_arn="arn:aws:iam::123456789012:role/service-role/Hosting")
        self.assertEqual(self.read("model.json")["ExecutionRoleArn"], "arn:aws:iam::123456789012:role/service-role/Hosting")
        self.assertNotIn("HIDEOUT_ROLE_ARN", (self.bundle() / "deploy.sh").read_text())

    def test_nothing_secret_lands_in_the_bundle(self):
        os.environ.update({"AWS_ACCESS_KEY_ID": ACCESS, "AWS_SECRET_ACCESS_KEY": SECRET, "AWS_SESSION_TOKEN": "tok-123"})
        plan(self.root)
        text = "".join(path.read_text() for path in self.bundle().iterdir())
        for secret in (SECRET, ACCESS, "tok-123"):
            self.assertNotIn(secret, text)

    def test_status_prints_the_command_and_runs_nothing(self):
        plan(self.root, region="eu-west-1", profile="work")
        with mock.patch("subprocess.run") as run, mock.patch("urllib.request.urlopen") as net:
            found = hideout.status("qwen-hideout", root=self.root)
        run.assert_not_called()
        net.assert_not_called()
        self.assertTrue(found["planned"])
        self.assertTrue(found["command"].startswith("aws sagemaker describe-endpoint --endpoint-name qwen-hideout"))
        self.assertIn("--region eu-west-1", found["command"])
        self.assertIn("--profile work", found["command"])
        other = hideout.status("unplanned", region="us-west-2", root=self.root)
        self.assertFalse(other["planned"])
        self.assertIn("--region us-west-2", other["command"])

    def test_the_api_plans_and_returns_status(self):
        with mock.patch("subprocess.run") as run, mock.patch("urllib.request.urlopen") as net:
            manifest = api.plan_hosting("Qwen/Qwen2.5-1.5B-Instruct", "api-one", IMAGE, out_dir=self.root,
                                        env={"OPTION_A": "1"})
            found = api.hosting_status("api-one", out_dir=self.root)
        run.assert_not_called()
        net.assert_not_called()
        self.assertEqual(manifest["student"], "sagemaker:api-one")
        self.assertEqual(self.read("model.json", "api-one")["PrimaryContainer"]["Environment"]["OPTION_A"], "1")
        self.assertTrue(found["planned"])
        self.assertTrue(found["command"].startswith("aws sagemaker describe-endpoint --endpoint-name api-one"))
        readme = (self.bundle("api-one") / "README.md").read_text()
        self.assertIn("HIDEOUT_APPROVED=yes bash", readme)
        self.assertIn("api.register_hosted_endpoint('api-one')", readme)
        self.assertIn("api.compare_models(['endpoint:api-one']", readme)
        self.assertNotIn("sova ", readme + (self.bundle("api-one") / "deploy.sh").read_text())
        with self.assertRaises(api.ContractError) as caught:  # a missing image is a plain error, not a guess
            api.plan_hosting("a/b", "no-image", None, out_dir=self.root)
        self.assertIn("never guessed", str(caught.exception))
        self.assertFalse(self.bundle("no-image").exists())


# ---------------------------------------------------------------------------
# Routing to a hosted student
# ---------------------------------------------------------------------------


class Upstream(BaseHTTPRequestHandler):
    """The model the client asked for."""
    protocol_version = "HTTP/1.1"
    seen = []

    def log_message(self, *args):
        pass

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        Upstream.seen.append({"path": self.path, "raw": raw, "body": json.loads(raw)})
        data = json.dumps(UPSTREAM_ANSWER).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class Endpoint(BaseHTTPRequestHandler):
    """Stands in for the SageMaker runtime."""
    protocol_version = "HTTP/1.1"
    seen = []
    status = 200

    def log_message(self, *args):
        pass

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        Endpoint.seen.append({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()},
                              "body": json.loads(raw)})
        data = json.dumps(HOSTED_ANSWER if Endpoint.status == 200 else {"message": "boom"}).encode()
        self.send_response(Endpoint.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class StaticClassifier:
    def classify(self, messages):
        return {"category": CATEGORY, "confidence": 0.8, "margin": 0.3, "runner_up": None, "reason": "matched"}


class ChooseTests(unittest.TestCase):
    def routes(self, provider):
        return {"routes_version": 1, "history": [], "routes": {CATEGORY: {"model": "ep", "provider": provider}}}

    def test_a_route_to_a_hosted_model_applies_on_any_provider(self):
        for provider in ("openai", "anthropic", "local"):
            found = router.choose(CATEGORY, "gpt-big", self.routes("sagemaker"), provider)
            self.assertEqual((found["model"], found["reason"], found["routed"]), ("ep", "route", True))

    def test_other_providers_are_still_kept_apart(self):
        found = router.choose(CATEGORY, "gpt-big", self.routes("anthropic"), "openai")
        self.assertEqual((found["model"], found["reason"]), ("gpt-big", "other_provider"))

    def test_the_reasons_did_not_change(self):
        self.assertEqual(router.REASONS, ("route", "no_route", "unsure", "same_model", "other_provider", "error"))

    def test_a_decision_says_when_the_route_is_hosted(self):
        glide = router.Router(StaticClassifier(), "/nonexistent/routes.json", mode="live")
        self.assertNotIn("hosted", glide.decide([{"role": "user", "content": "x"}], "gpt-big"))


class StrikeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.upstream = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
        cls.endpoint = ThreadingHTTPServer(("127.0.0.1", 0), Endpoint)
        for server in (cls.upstream, cls.endpoint):
            threading.Thread(target=server.serve_forever, daemon=True).start()
        cls.up = f"http://127.0.0.1:{cls.upstream.server_address[1]}"
        cls.ep = f"http://127.0.0.1:{cls.endpoint.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        for server in (cls.upstream, cls.endpoint):
            server.shutdown()
            server.server_close()

    def setUp(self):
        Upstream.seen, Endpoint.seen, Endpoint.status = [], [], 200
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.state = Path(folder.name)
        router.save_routes({"routes_version": 1, "history": [], "routes": {CATEGORY: {
            "model": "my-endpoint", "provider": "sagemaker", "candidate": "sagemaker:my-endpoint", "previous": None}}},
            self.state / "routes.json")

    def factory(self, with_credentials=True):
        def build(model):
            keys = {"access_key_id": ACCESS, "secret_access_key": SECRET} if with_credentials else {}
            return SageMakerAdapter(model=model, region="us-east-1", base_url=self.ep, remote=True, **keys)
        return build

    def start(self, mode, **kw):
        glide = router.Router(StaticClassifier(), self.state / "routes.json",
                              log=routelog.RouteLog(self.state / "routelog"), mode=mode)
        proxy = serve(port=0, routes={"openai": self.up, "anthropic": self.up}, out_dir=self.state / "traces",
                      quiet=True, router=glide, hosted=kw.get("hosted", self.factory()))
        threading.Thread(target=proxy.serve_forever, daemon=True).start()
        self.addCleanup(proxy.server_close)
        self.addCleanup(proxy.shutdown)
        return proxy

    def post(self, proxy, body, path="/v1/chat/completions"):
        request = urllib.request.Request(f"http://127.0.0.1:{proxy.server_address[1]}{path}",
                                         data=json.dumps(body).encode(), method="POST",
                                         headers={"Content-Type": "application/json", "Authorization": "Bearer sk-client-key-12345"})
        with urllib.request.urlopen(request, timeout=10) as answer:
            return answer.headers.get("Content-Type"), answer.read()

    def chat(self, **extra):
        return {"model": "gpt-big", "temperature": 0, "messages": [{"role": "user", "content": f"fix the test {PRIVATE}"}], **extra}

    def log_lines(self):
        return [json.loads(line) for path in sorted((self.state / "routelog").glob("*.jsonl"))
                for line in path.read_text().splitlines()]

    def traces(self):
        return [json.loads(line) for path in sorted((self.state / "traces").glob("*.jsonl"))
                for line in path.read_text().splitlines()]

    def test_strike_answers_from_the_hosted_endpoint_in_the_clients_shape(self):
        proxy = self.start("live")
        kind, data = self.post(proxy, self.chat())
        self.assertEqual(kind, "application/json")
        self.assertEqual(json.loads(data)["choices"][0]["message"]["content"], "hosted answer")
        self.assertEqual(Upstream.seen, [])
        [seen] = Endpoint.seen
        self.assertEqual(seen["path"], "/endpoints/my-endpoint/invocations")
        self.assertTrue(seen["headers"]["authorization"].startswith("AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/"))
        self.assertNotIn("sk-client-key-12345", json.dumps(seen["headers"]))  # the client's own key stays home
        self.assertEqual(seen["body"]["messages"], self.chat()["messages"])
        self.assertNotIn("model", seen["body"])
        [line] = self.log_lines()
        self.assertEqual((line["mode"], line["chosen_model"], line["reason"], line["original_model"]),
                         ("live", "my-endpoint", "route", "gpt-big"))
        [trace] = self.traces()
        self.assertEqual(trace["response"]["text"], "hosted answer")
        self.assertEqual(trace["context"]["proxy"]["glide"]["chosen_model"], "my-endpoint")
        self.assertNotIn(SECRET, json.dumps(trace) + json.dumps(line))
        self.assertNotIn(PRIVATE, json.dumps(line))

    def test_a_streaming_client_gets_an_event_stream(self):
        proxy = self.start("live")
        kind, data = self.post(proxy, self.chat(stream=True, stream_options={"include_usage": True}))
        self.assertEqual(kind, "text/event-stream")
        events = [line[6:] for line in data.decode().splitlines() if line.startswith("data: ")]
        self.assertEqual(events[-1], "[DONE]")
        chunks = [json.loads(event) for event in events[:-1]]
        self.assertEqual("".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"]), "hosted answer")
        self.assertEqual(chunks[1]["choices"][0]["finish_reason"], "stop")
        self.assertEqual(chunks[-1]["usage"]["prompt_tokens"], 9)
        self.assertNotIn("stream", Endpoint.seen[0]["body"])
        self.assertEqual(self.traces()[0]["response"]["text"], "hosted answer")

    def test_a_failing_endpoint_falls_back_to_the_original_provider_and_logs_it(self):
        Endpoint.status = 500
        proxy = self.start("live")
        with contextlib.redirect_stderr(io.StringIO()) as said:
            _, data = self.post(proxy, self.chat())
        self.assertEqual(json.loads(data)["choices"][0]["message"]["content"], "upstream answer")
        [sent] = Upstream.seen
        self.assertEqual(sent["body"], self.chat())  # exactly what the client sent, original model included
        first, second = self.log_lines()
        self.assertEqual((first["reason"], first["chosen_model"]), ("route", "my-endpoint"))
        self.assertEqual((second["reason"], second["chosen_model"], second["original_model"]), ("error", "gpt-big", "gpt-big"))
        self.assertIn("HTTPError 500", second["detail"])
        self.assertIn("hosted model my-endpoint failed", said.getvalue())
        self.assertNotIn(PRIVATE, json.dumps(self.log_lines()))
        self.assertEqual(self.traces()[0]["context"]["proxy"]["glide"]["chosen_model"], "gpt-big")

    def test_missing_credentials_fall_back_without_contacting_the_endpoint(self):
        proxy = self.start("live", hosted=self.factory(with_credentials=False))
        with mock.patch.dict(os.environ, {}, clear=False):
            for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
                os.environ.pop(name, None)
            with contextlib.redirect_stderr(io.StringIO()):
                _, data = self.post(proxy, self.chat())
        self.assertEqual(json.loads(data)["choices"][0]["message"]["content"], "upstream answer")
        self.assertEqual(Endpoint.seen, [])
        self.assertEqual(self.log_lines()[-1]["reason"], "error")
        self.assertIn("ProviderError", self.log_lines()[-1]["detail"])

    def test_watch_mode_only_logs(self):
        proxy = self.start("watch")
        _, data = self.post(proxy, self.chat())
        self.assertEqual(json.loads(data)["choices"][0]["message"]["content"], "upstream answer")
        self.assertEqual(Endpoint.seen, [])
        self.assertEqual(Upstream.seen[0]["body"], self.chat())
        [line] = self.log_lines()
        self.assertEqual((line["mode"], line["chosen_model"], line["reason"]), ("watch", "my-endpoint", "route"))

    def test_a_call_that_is_not_openai_chat_goes_to_its_own_provider(self):
        proxy = self.start("live")
        body = {"model": "claude-big", "max_tokens": 50, "messages": [{"role": "user", "content": "fix the test"}]}
        with contextlib.redirect_stderr(io.StringIO()):
            self.post(proxy, body, path="/v1/messages")
        self.assertEqual(Endpoint.seen, [])
        self.assertEqual(Upstream.seen[0]["path"], "/v1/messages")
        self.assertEqual(self.log_lines()[-1]["reason"], "error")
        self.assertIn("messages", self.log_lines()[-1]["detail"])

    def test_without_a_hosted_route_calls_pass_as_before(self):
        router.save_routes({"routes_version": 1, "history": [], "routes": {}}, self.state / "routes.json")
        proxy = self.start("live")
        self.post(proxy, self.chat())
        self.assertEqual(Endpoint.seen, [])
        self.assertEqual(Upstream.seen[0]["body"], self.chat())

    def test_perch_default_hosted_client_is_a_sagemaker_adapter_with_remote_on(self):
        from switchit import proxy as perch
        built = perch.default_hosted()("my-endpoint")
        self.assertTrue(built.remote)
        self.assertEqual(built.name, "sagemaker")


if __name__ == "__main__":
    unittest.main()
