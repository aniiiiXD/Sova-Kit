"""The public API surface: everything importable from switchit.api, documented, quiet, and offline by default.

Every network test here uses loopback only; a guard fails any connection the API makes on its own."""

import contextlib
import inspect
import io
import json
import shutil
import socket
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from switchit import api, router

PLAIN_POSITIONALS = {
    # function: the arguments a caller passes positionally (the subject of the call); the rest are keywords
    "approve_bar": 1, "compare_models": 1, "run_whole_tasks": 1, "judge_rollouts": 1, "calibrate_judge": 1,
    "add_labels": 1, "label_interactively": 1, "export_labels": 1, "import_labels": 1, "verify_rollouts": 1,
    "promote_route": 1, "demote_route": 1, "which_route": 1, "recheck": 2, "register_endpoint": 1,
    "remove_endpoint": 1, "check_endpoint": 1, "build_dataset": 1, "distill": 2, "best_of_n": 2,
    "training_plan": 2, "new_round": 2, "evaluate_round": 2, "round_results": 1, "retrain_gate": 2,
    "plan_hosting": 3, "hosting_status": 1, "register_hosted_endpoint": 1, "create_project": 2,
    "ingest_evidence": 2, "add_feedback": 3, "pin_cases": 1, "prepare_update": 1, "propose_update": 2,
    "verify_update": 2, "run_update_cycle": 2, "activate_update": 2, "rollback_update": 1, "abandon_update": 2,
    "project_status": 1, "active_version": 1, "show_update": 2, "export_evidence": 1, "invoke_project": 2,
}
ERRORS = {"NotReadyError", "ContractError", "ProviderError", "RemoteDisabledError", "Stopped"}


class NoNetwork:
    """Fail any socket connection that is not to this machine, and count the ones that are."""

    def __init__(self):
        self.loopback = 0

    def __enter__(self):
        real = socket.socket.connect
        guard = self

        def connect(sock, address):
            host = address[0] if isinstance(address, tuple) else str(address)
            if host not in ("127.0.0.1", "::1", "localhost"):
                raise AssertionError(f"the API tried to reach {address!r}")
            guard.loopback += 1
            return real(sock, address)

        self._patch = mock.patch.object(socket.socket, "connect", connect)
        self._patch.start()
        return self

    def __exit__(self, *exc):
        self._patch.stop()


class SurfaceTests(unittest.TestCase):
    def test_every_public_name_is_importable_and_documented(self):
        self.assertGreater(len(api.__all__), 60)
        self.assertEqual(len(api.__all__), len(set(api.__all__)))
        for name in api.__all__:
            with self.subTest(name=name):
                value = getattr(api, name)
                self.assertTrue((value.__doc__ or "").strip(), f"{name} has no docstring")

    def test_functions_take_keywords_with_defaults_after_their_subject(self):
        for name in api.__all__:
            value = getattr(api, name)
            if not inspect.isfunction(value):
                continue
            with self.subTest(name=name):
                parameters = list(inspect.signature(value).parameters.values())
                positional = [p for p in parameters if p.kind == p.POSITIONAL_OR_KEYWORD]
                self.assertEqual(len(positional), PLAIN_POSITIONALS.get(name, 0), [p.name for p in positional])
                for parameter in parameters:
                    if parameter.kind == parameter.KEYWORD_ONLY and parameter.name not in ("expected_generation",):
                        if name == "sandbox_options":
                            continue
                        self.assertIsNot(parameter.default, parameter.empty, f"{name}({parameter.name}) needs a default")

    def test_safety_switches_default_off(self):
        switches = ("remote", "live", "allow_http", "allow_provider_key", "allow_remote_hosts", "allow_partial",
                    "apply", "force", "replace", "overwrite", "watch", "activate", "fresh", "rejudge")
        for name in api.__all__:
            value = getattr(api, name)
            if not inspect.isfunction(value):
                continue
            for parameter in inspect.signature(value).parameters.values():
                if parameter.name in switches:
                    with self.subTest(function=name, switch=parameter.name):
                        self.assertIs(parameter.default, False)
                if parameter.name == "max_usd":
                    with self.subTest(function=name, cap=parameter.name):
                        self.assertIsNone(parameter.default)

    def test_the_errors_are_the_documented_ones(self):
        self.assertTrue(ERRORS <= set(api.__all__))
        self.assertTrue(issubclass(api.NotReadyError, FileNotFoundError))
        self.assertTrue(issubclass(api.ContractError, ValueError))
        self.assertTrue(issubclass(api.RemoteDisabledError, api.ProviderError))

    def test_no_command_line_is_left(self):
        root = Path(api.__file__).resolve().parent
        self.assertFalse((root / "cli.py").exists())
        self.assertFalse((root / "__main__.py").exists())
        for path in root.rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            with self.subTest(path=path.name):
                self.assertNotIn("import argparse", text)
                self.assertNotIn("add_parser(", text)
                self.assertNotIn('__name__ == "__main__"', text)
                self.assertNotIn("sys.exit(", text)
        pyproject = (root.parent / "pyproject.toml").read_text(encoding="utf-8")
        self.assertNotIn("[project.scripts]", pyproject)


    def test_the_reference_matches_the_docstrings(self):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        try:
            import api_reference
        finally:
            sys.path.pop(0)
        self.assertEqual(api_reference.REFERENCE.read_text(encoding="utf-8"), api_reference.render(),
                         "docs/api-reference.md is stale: rewrite it with tests/api_reference.write()")


class LoopbackModel:
    """A made-up OpenAI-style chat server on 127.0.0.1 that answers every request with one short text."""

    def __enter__(self):
        owner = self
        self.requests = 0

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                owner.requests += 1
                body = json.dumps({"id": "x", "object": "chat.completion", "model": "m",
                                   "choices": [{"index": 0, "finish_reason": "stop",
                                                "message": {"role": "assistant", "content": "done"}}],
                                   "usage": {"prompt_tokens": 3, "completion_tokens": 1}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


def after(count):
    """A should_stop that says stop once it has been asked more than `count` times."""
    asked = []

    def should_stop():
        asked.append(1)
        return len(asked) > count
    return should_stop


class OfflineByDefaultTests(unittest.TestCase):
    """A state folder built through the API alone, then every live path refused without remote=True."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="switchit-api-")
        cls.state = Path(cls.tmp) / "state"
        out, err = io.StringIO(), io.StringIO()
        with NoNetwork() as guard, contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            cls.pipeline = api.run_pipeline(demo=True, state_dir=cls.state)
            cls.split = api.build_trajectories(state_dir=cls.state)
            cls.tests = api.make_tests(state_dir=cls.state)
            cls.bar = api.draft_bar(state_dir=cls.state)
        cls.loopback = guard.loopback
        cls.printed = out.getvalue() + err.getvalue()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_building_the_state_prints_nothing_and_connects_nowhere(self):
        self.assertEqual(self.printed, "")
        self.assertEqual(self.loopback, 0)

    def test_results_are_plain_data(self):
        for result in (self.pipeline, self.split, self.tests, self.bar):
            json.dumps(result)  # no objects, paths or sets inside
        self.assertEqual(self.pipeline["import"]["totals"]["calls"], 16)
        self.assertTrue(Path(self.pipeline["report"]["html"]).is_file())
        self.assertTrue(self.tests["categories"])

    def test_every_live_path_is_refused_without_remote(self):
        category = next(iter(self.tests["categories"]))
        refusals = {
            "replay_cases": lambda: api.replay_cases(state_dir=self.state, target="openai"),
            "replay_cases preset": lambda: api.replay_cases(state_dir=self.state, target="groq"),
            "compare_models": lambda: api.compare_models(["openai:gpt-x"], state_dir=self.state),
            "compare_models reference": lambda: api.compare_models(["mock:mirror"], reference="anthropic:claude-x",
                                                                   state_dir=self.state),
            "run_whole_tasks": lambda: api.run_whole_tasks(["groq"], state_dir=self.state),
            "run_whole_tasks judge": lambda: api.run_whole_tasks(["mock:mirror"], judge="openai:gpt-x",
                                                                 state_dir=self.state),
            "distill": lambda: api.distill(category, "openai:gpt-x", state_dir=self.state),
            "best_of_n": lambda: api.best_of_n(category, "openai:gpt-x", state_dir=self.state),
            "calibrate_judge with a model judge": lambda: api.calibrate_judge(labels, judge="openai:gpt-x",
                                                                              state_dir=self.state),
            "replay_cases endpoint": lambda: api.replay_cases(state_dir=self.state, target="endpoint:offline"),
            "compare_models endpoint": lambda: api.compare_models(["endpoint:offline"], state_dir=self.state),
            "compare_models endpoint reference": lambda: api.compare_models(
                ["mock:mirror"], reference="endpoint:offline", state_dir=self.state),
            "recheck reference": lambda: api.recheck(category, "openai:gpt-x", state_dir=routed),
            "recheck endpoint reference": lambda: api.recheck(category, "endpoint:offline", state_dir=routed),
            "recheck judge": lambda: api.recheck(category, "mock:mirror", judge="openai:gpt-x", state_dir=routed),
        }
        labels = Path(self.tmp) / "labels.jsonl"
        labels.write_text(json.dumps({"rollout_id": "r1", "label": "yes"}) + "\n", encoding="utf-8")
        routed = Path(self.tmp) / "routed"
        shutil.copytree(self.state, routed)
        self.addCleanup(shutil.rmtree, routed, True)
        api.approve_bar(category, state_dir=routed)
        router.save_routes({"routes_version": 1, "history": [], "routes": {
            category: {"model": "small", "provider": "openai", "candidate": "openai:small",
                       "accepted_at": "2026-12-01T00:00:00+00:00", "previous": None}}}, routed / "routes.json")
        for state in (self.state, routed):
            api.register_endpoint("offline", state_dir=state, base_url="http://127.0.0.1:9/v1", model="m")
            self.addCleanup(api.remove_endpoint, "offline", state_dir=state)
        routes_before = (routed / "routes.json").read_bytes()
        with NoNetwork() as guard:
            for name, call in refusals.items():
                with self.subTest(name):
                    with self.assertRaises(api.RemoteDisabledError) as raised:
                        call()
                    self.assertIn("remote", str(raised.exception))
            with self.assertRaisesRegex(api.ContractError, "remote=True"):
                api.evaluate_round("r001", "mine", state_dir=self.state)
        self.assertEqual(guard.loopback, 0)
        self.assertEqual((routed / "routes.json").read_bytes(), routes_before)
        self.assertFalse((routed / "recheck").exists())

    def test_a_remote_endpoint_check_only_reaches_the_endpoint(self):
        with LoopbackModel() as model, NoNetwork() as guard:
            api.register_endpoint("served", state_dir=self.state, base_url=model.url, model="m")
            self.addCleanup(api.remove_endpoint, "served", state_dir=self.state)
            offline = api.check_endpoint("served", state_dir=self.state)
            self.assertEqual((guard.loopback, model.requests), (0, 0))
            report = api.check_endpoint("served", state_dir=self.state, remote=True)
        self.assertTrue(report["remote"])
        self.assertFalse(offline["remote"])
        self.assertEqual(model.requests, 1)
        self.assertGreaterEqual(guard.loopback, 1)

    def test_an_endpoint_is_checked_offline_unless_remote(self):
        with NoNetwork() as guard:
            api.register_endpoint("local", state_dir=self.state, base_url="http://127.0.0.1:9/v1", model="m")
            report = api.check_endpoint("local", state_dir=self.state)
            self.assertFalse(report["remote"])
            self.assertTrue(report["ok"])
            self.assertEqual([row["endpoint"] for row in api.list_endpoints(state_dir=self.state)["endpoints"]],
                             ["local"])
            api.remove_endpoint("local", state_dir=self.state)
        self.assertEqual(guard.loopback, 0)

    def test_steps_out_of_order_raise_not_ready(self):
        empty = Path(self.tmp) / "empty"
        for call in (lambda: api.map_workflows(state_dir=empty), lambda: api.build_trajectories(state_dir=empty),
                     lambda: api.make_tests(state_dir=empty), lambda: api.show_bar(state_dir=empty),
                     lambda: api.list_job_types(state_dir=empty), lambda: api.write_report(state_dir=empty)):
            with self.assertRaises(api.NotReadyError):
                call()
        with self.assertRaises(api.ContractError):
            api.import_sessions(state_dir=empty)


class StopTests(unittest.TestCase):
    """`should_stop` on the long calls: checked between cases, raises Stopped, and the same call resumes."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="switchit-stop-")
        cls.base = Path(cls.tmp) / "base"
        api.run_pipeline(demo=True, state_dir=cls.base)
        api.build_trajectories(state_dir=cls.base)
        cls.category = next(iter(api.make_tests(state_dir=cls.base)["categories"]))
        api.draft_bar(state_dir=cls.base)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        self.state = Path(tempfile.mkdtemp(dir=self.tmp))
        shutil.rmtree(self.state)
        shutil.copytree(self.base, self.state)

    def test_replay_stops_between_cases_and_resumes(self):
        run_dir = self.state / "stopped-run"
        with self.assertRaises(api.Stopped):
            api.replay_cases(state_dir=self.state, run_dir=run_dir, should_stop=after(1))
        checkpoint = json.loads(next(run_dir.glob("*.json")).read_text(encoding="utf-8"))
        self.assertEqual(len(checkpoint["completed"]), 1)
        self.assertFalse((run_dir / "results.json").exists())
        resumed = api.replay_cases(state_dir=self.state, run_dir=run_dir, should_stop=lambda: False)
        whole = api.replay_cases(state_dir=self.state, run_dir=self.state / "whole-run")
        self.assertEqual(resumed["verdicts"], whole["verdicts"])
        with self.assertRaises(api.Stopped):  # through the pipeline too
            api.run_pipeline(demo=True, state_dir=self.state, run_dir=self.state / "piped", should_stop=after(0))

    def test_comparisons_and_whole_tasks_keep_what_finished(self):
        seen = []
        with self.assertRaises(api.Stopped):
            api.compare_models(["mock:mirror"], state_dir=self.state, should_stop=after(1),
                               progress=lambda *args: seen.append(args))
        self.assertEqual(len(seen), 2)  # progress still hears of each saved case
        cases = list((self.state / "trials").rglob("cases.jsonl"))
        self.assertEqual(sum(len(path.read_text().splitlines()) for path in cases), 2)
        finished = api.compare_models(["mock:mirror"], state_dir=self.state)
        self.assertTrue(finished["categories"])
        with self.assertRaises(api.Stopped):
            api.run_whole_tasks(["mock:mirror"], state_dir=self.state, should_stop=after(0))
        rollouts = list((self.state / "kumite").rglob("rollouts.jsonl"))
        self.assertEqual(sum(len(path.read_text().splitlines()) for path in rollouts), 1)
        api.run_whole_tasks(["mock:mirror"], state_dir=self.state)
        for prices, priced in ((None, False), ({"mock": {"input": 1.0, "output": 2.0}}, True)):
            judged = api.judge_rollouts(["mock:mirror"], state_dir=self.state, prices=prices)
            [row] = next(iter(judged["categories"].values()))["results"]["students"]
            self.assertEqual(row["cost_usd"] is not None, priced)  # the stored runs, priced again
        verified = list((self.state / "kumite").rglob("verified.jsonl"))
        with self.assertRaises(api.Stopped):
            api.verify_rollouts(self.category, state_dir=self.state, should_stop=lambda: True)
        self.assertEqual(list((self.state / "kumite").rglob("verified.jsonl")), verified)
        self.assertTrue(api.verify_rollouts(self.category, state_dir=self.state)["results"])

    def test_training_data_calls_stop_and_resume(self):
        with self.assertRaises(api.Stopped):
            api.distill(self.category, "mock:mirror", state_dir=self.state, partial=True, should_stop=after(0))
        self.assertTrue(list((self.state / "forge").rglob("teacher_cache.jsonl")))
        self.assertIn("out", api.distill(self.category, "mock:mirror", state_dir=self.state, partial=True))
        with self.assertRaises(api.Stopped):
            api.best_of_n(self.category, "mock:mirror", state_dir=self.state, n=2, should_stop=after(0))
        report = api.best_of_n(self.category, "mock:mirror", state_dir=self.state, n=2)
        self.assertIsNone(report["stopped"])
        self.assertGreaterEqual(report["attempts"]["planned"], report["attempts"]["ran_now"] + 1)

    def test_an_evaluation_stops_before_sending_more_and_records_nothing(self):
        api.build_dataset(self.category, state_dir=self.state)
        made = api.new_round(self.category, "sft", state_dir=self.state)
        round_id = made["round"]["round_id"] if isinstance(made["round"], dict) else made["round"]
        with LoopbackModel() as model:
            api.register_endpoint("served", state_dir=self.state, base_url=model.url, model="m")
            with self.assertRaises(api.Stopped):
                api.evaluate_round(round_id, "served", state_dir=self.state, remote=True, should_stop=after(1))
            self.assertEqual(model.requests, 1)
            self.assertFalse(list(Path(made["folder"]).rglob("candidate.json")))
            done = api.evaluate_round(round_id, "served", state_dir=self.state, remote=True)
        self.assertTrue(done["evaluation"])

    def test_should_stop_must_be_callable(self):
        with self.assertRaisesRegex(api.ContractError, "should_stop"):
            api.replay_cases(state_dir=self.state, should_stop=True)


class RelayTests(unittest.TestCase):
    def test_start_relay_serves_on_loopback_until_stopped(self):
        with tempfile.TemporaryDirectory() as folder:
            lines = []
            relay = api.start_relay(port=0, out_dir=folder, log=lines.append)
            try:
                self.assertTrue(relay.url.startswith("http://127.0.0.1:"))
                status = api.relay_status(port=relay.port, out_dir=folder)
                self.assertTrue(status["running"])
                self.assertEqual(status["today"]["calls"], 0)
                self.assertIsNone(relay.info()["routing"])
            finally:
                self.assertEqual(relay.stop(), {"recorded": 0})
            self.assertFalse(api.relay_status(port=relay.port, out_dir=folder)["running"])

    def test_listening_beyond_this_machine_is_refused(self):
        with self.assertRaisesRegex(api.ContractError, "allow_remote_hosts"):
            api.start_relay(host="0.0.0.0", port=0)

    def test_routing_needs_a_classifier(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(api.ContractError, "classifier"):
                api.start_relay(port=0, out_dir=folder, watch=True, state_dir=folder)


class FixtureModel:
    remote = False

    def __init__(self, model):
        self.model = model

    def replay(self, request, case=None):
        if self.model == "optimizer":
            packet = json.loads(request["messages"][-1]["content"])
            return {"text": json.dumps({"system_prompt": "Always confirm a cancellation.",
                                        "rationale": "Follow the recorded correction.",
                                        "evidence_ids": [item["event_id"] for item in packet["evidence"]]}),
                    "tool_calls": []}
        revised = any("Always confirm" in msg["content"] for msg in request["messages"] if msg["role"] == "system")
        return {"text": "CONFIRMATION_REQUIRED" if revised else "Proceeding.", "tool_calls": [], "model": self.model,
                "latency_ms": 1, "usage": {"basis": "recorded", "input_tokens": 10, "output_tokens": 2}}


class InstructionLoopTests(unittest.TestCase):
    """SwitchUp's loop through the API, with a fixture model in place of any provider."""

    def test_capture_to_verified_update_activate_and_roll_back(self):
        with tempfile.TemporaryDirectory() as folder:
            connection = {"kind": "openai", "model": "target", "base_url": "http://127.0.0.1:8000/v1"}
            checks = [{"type": "output_contains", "text": "CONFIRMATION_REQUIRED"}]
            created = api.create_project("support", connection, checks=checks, reviewer="fixture",
                                         prompt="Respond to the user.", state_dir=folder)
            self.assertEqual(created["generation"], 0)
            events = [{"event_id": key, "trace_id": key, "session_id": key, "kind": "model_call",
                       "source": {"importer": "fixture"},
                       "payload": {"request": {"messages": [{"role": "user", "content": "Cancel my order."}]}}}
                      for key in ("learning", "holdout")]
            self.assertEqual(api.ingest_evidence("support", events, state_dir=folder), {"added": 2, "duplicates": 0})
            api.add_feedback("support", "learning", "Ask before cancelling.", state_dir=folder)
            pinned = api.pin_cases("support", holdout=["holdout"], expected_generation=0, state_dir=folder)
            optimizer = {**connection, "model": "optimizer"}
            with self.assertRaisesRegex(api.ContractError, "live=True"):
                api.run_update_cycle("support", optimizer, state_dir=folder)
            prepared = api.prepare_update("support", output=Path(folder) / "packet.json", state_dir=folder)
            self.assertIn("learning", prepared["event_ids"])  # with the feedback event; never the holdout
            self.assertNotIn("holdout", prepared["event_ids"])
            self.assertTrue((Path(folder) / "packet.json").is_file())
            with self.assertRaises(api.ContractError):  # sending the packet to a model needs live=True
                api.propose_update("support", prepared["id"], optimizer=optimizer, state_dir=folder)
            api.abandon_update("support", prepared["id"], state_dir=folder)
            with mock.patch("switchit.switchup.loop.model_adapter",
                            side_effect=lambda settings, **kwargs: FixtureModel(settings["model"])):
                with self.assertRaises(api.Stopped):
                    api.run_update_cycle("support", optimizer, live=True, max_model_calls=4, state_dir=folder,
                                         should_stop=lambda: True)
            statuses = [entry["status"] for entry in api.project_status(state_dir=folder)["projects"][0]["rounds"]]
            self.assertEqual(statuses[0], "verification_failed", statuses)  # the stopped round, newest first
            with mock.patch("switchit.switchup.loop.model_adapter",
                            side_effect=lambda settings, **kwargs: FixtureModel(settings["model"])):
                cycle = api.run_update_cycle("support", optimizer, live=True, max_model_calls=4, state_dir=folder)
            self.assertTrue(cycle["passed"], cycle)
            shown = api.show_update("support", cycle["id"], state_dir=folder)
            self.assertFalse(any(event["trace_id"] == "holdout" for event in shown["evidence"]))
            active = api.activate_update("support", cycle["id"], expected_generation=cycle["generation"],
                                         state_dir=folder)
            self.assertIn("Always confirm", api.active_version("support", state_dir=folder)["recipe"]["system_prompt"])
            rolled = api.rollback_update("support", expected_generation=active["generation"], state_dir=folder)
            self.assertEqual(api.active_version("support", state_dir=folder)["recipe"]["system_prompt"],
                             "Respond to the user.")
            self.assertGreater(rolled["generation"], active["generation"])
            self.assertEqual(len(api.export_evidence("support", state_dir=folder)["events"]), 3)
            self.assertEqual(api.project_status(state_dir=folder)["projects"][0]["name"], "support")
            self.assertEqual(pinned["name"], "support")
            with self.assertRaisesRegex(api.ContractError, "live"):
                api.invoke_project("support", {"request_id": "q1", "trace_id": "t1",
                                               "request": {"messages": [{"role": "user", "content": "hi"}]}},
                                   state_dir=folder)

    def test_bad_evidence_is_a_contract_error(self):
        with tempfile.TemporaryDirectory() as folder:
            api.create_project("support", {"kind": "openai", "model": "target", "base_url": "http://127.0.0.1:8000/v1"},
                               checks=[{"type": "output_contains", "text": "OK"}], reviewer="fixture",
                               prompt="Respond.", state_dir=folder)
            calls = Path(folder) / "calls.json"
            for content in (json.dumps({"calls": [{"no": "trace"}]}), json.dumps({"calls": "nope"}), "not json {"):
                calls.write_text(content, encoding="utf-8")
                with self.subTest(content), self.assertRaises(api.ContractError):
                    api.ingest_evidence("support", calls, state_dir=folder)
            for events in ({"calls": [{"no": "trace"}]}, Path(folder) / "missing.json", [1, 2]):
                with self.subTest(events), self.assertRaises(api.ContractError):
                    api.ingest_evidence("support", events, state_dir=folder)
            self.assertEqual(api.project_status(state_dir=folder)["projects"][0]["event_count"], 0)

    def test_an_unknown_project_is_a_clear_error(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(api.ContractError):
                api.active_version("nobody", state_dir=folder)


if __name__ == "__main__":
    unittest.main()
