"""The replay pipeline through switchit.api: import, map, cases, replay, report, fully offline."""

import json
import os
import shutil
import tempfile
import unittest

from switchit import api
from switchit.storage import load_store


class PipelineApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="switchit-api-")
        self.addCleanup(shutil.rmtree, self.tmp)
        self.state_dir = os.path.join(self.tmp, "state")
        self.examples_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples"
        )

    def test_run_demo_produces_every_artifact(self):
        result = api.run_pipeline(demo=True, state_dir=self.state_dir)
        self.assertEqual(result["import"]["totals"]["calls"], 16)
        self.assertEqual(sum(result["report"]["verdicts"].values()), len(result["cases"]["cases"]))
        self.assertTrue(os.path.isfile(result["report"]["html"]))
        for relative in (
            "store.db", "workflows.json", "cases.json",
            os.path.join("run", "results.json"), os.path.join("run", "run_state.json"),
            os.path.join("run", "report.json"), os.path.join("run", "report.html"),
        ):
            self.assertTrue(os.path.exists(os.path.join(self.state_dir, relative)), relative)

        store = load_store(os.path.join(self.state_dir, "store.db"))
        self.assertEqual(store["totals"]["calls"], 16)
        self.assertEqual(store["totals"]["traces"], 9)
        # Every call counted exactly once across the three usage bases.
        counted = sum(bucket["calls"] for bucket in store["totals"]["usage"].values())
        self.assertEqual(counted, 16)

        with open(os.path.join(self.state_dir, "run", "report.json"), "r", encoding="utf-8") as stream:
            report = json.load(stream)
        verdicts = report["verdicts"]
        self.assertEqual(sum(verdicts.values()), len(report["cases"]))
        # The historically failed trace stays visible as an error.
        self.assertGreaterEqual(verdicts["error"], 1)
        self.assertGreaterEqual(verdicts["pass"], 1)

    def test_no_secrets_anywhere_in_outputs(self):
        api.run_pipeline(demo=True, state_dir=self.state_dir)
        secrets = ("dana@example.com", "+1 (555) 010-9988", "555) 010-9988")
        for root, _dirs, files in os.walk(self.state_dir):
            for name in files:
                if name.endswith(".db"):
                    content = json.dumps(load_store(os.path.join(root, name)), ensure_ascii=False)
                else:
                    with open(os.path.join(root, name), "r", encoding="utf-8") as stream:
                        content = stream.read()
                for secret in secrets:
                    self.assertNotIn(secret, content, f"{name} leaked {secret}")
        # Redaction markers prove the redactor actually ran.
        self.assertIn("[EMAIL]", json.dumps(load_store(os.path.join(self.state_dir, "store.db"))))

    def test_stepwise_pipeline_with_example_files(self):
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        examples = os.path.join(repo_root, "examples")
        imported = api.import_sessions(
            state_dir=self.state_dir,
            jsonl=[os.path.join(examples, "traces.jsonl")],
            otlp=[os.path.join(examples, "otlp_traces.json")],
            langfuse=[os.path.join(examples, "langfuse_export.json")],
            app_config=os.path.join(examples, "app_config.json"),
        )
        self.assertEqual([source["importer"] for source in imported["sources"]], ["jsonl", "otlp", "langfuse"])
        mapped = api.map_workflows(state_dir=self.state_dir)
        self.assertTrue(mapped["workflows"])
        chosen = api.select_cases(state_dir=self.state_dir)
        replayed = api.replay_cases(state_dir=self.state_dir)
        self.assertEqual(sum(replayed["verdicts"].values()), len(chosen["cases"]))
        report = api.write_report(state_dir=self.state_dir)
        self.assertTrue(os.path.isfile(report["json"]) and os.path.isfile(report["html"]))
        store = load_store(os.path.join(self.state_dir, "store.db"))
        # 16 jsonl + 2 otlp gen_ai spans + 2 langfuse generations = 20 calls.
        self.assertEqual(store["totals"]["calls"], 20)
        self.assertEqual(imported["totals"]["calls"], 20)

    def test_map_keep_edits_preserves_reviewer_changes(self):
        api.run_pipeline(demo=True, state_dir=self.state_dir)
        with open(os.path.join(self.state_dir, "workflows.json"), "r", encoding="utf-8") as stream:
            workflows = json.load(stream)
        target = [wf for wf in workflows["workflows"] if "t-order-001" in wf["trace_ids"]][0]
        target["edited"] = True
        target["name"] = "Order tracking (human reviewed)"
        with open(os.path.join(self.state_dir, "workflows.json"), "w", encoding="utf-8") as stream:
            json.dump(workflows, stream)
        mapped = api.map_workflows(keep_edits=True, state_dir=self.state_dir)
        self.assertEqual([wf["name"] for wf in mapped["workflows"] if wf.get("edited")],
                         ["Order tracking (human reviewed)"])
        with open(os.path.join(self.state_dir, "workflows.json"), "r", encoding="utf-8") as stream:
            refreshed = json.load(stream)
        kept = [wf for wf in refreshed["workflows"] if wf.get("edited")]
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["name"], "Order tracking (human reviewed)")

    def test_profile_digs_through_the_sessions(self):
        api.import_sessions(jsonl=[os.path.join(self.examples_dir, "traces.jsonl")],
                            app_config=os.path.join(self.examples_dir, "app_config.json"), state_dir=self.state_dir)
        result = api.profile(state_dir=self.state_dir)
        self.assertEqual(result["profile"]["totals"]["calls"], 16)
        self.assertTrue(os.path.isfile(result["paths"]["app_config_inferred"]))
        with open(os.path.join(self.state_dir, "profile.json"), "r", encoding="utf-8") as stream:
            profile = json.load(stream)
        self.assertEqual(profile["totals"]["calls"], 16)
        tool_names = {tool["name"] for tool in profile["tools"]}
        self.assertIn("get_order_status", tool_names)
        with open(os.path.join(self.state_dir, "app_config.inferred.json"), "r", encoding="utf-8") as stream:
            inferred = json.load(stream)
        self.assertTrue(inferred["inferred"])
        self.assertTrue(inferred["tools"])

    def test_live_target_without_remote_flag_is_refused(self):
        api.run_pipeline(demo=True, state_dir=self.state_dir)
        with open(os.path.join(self.state_dir, "run", "results.json"), "rb") as stream:
            before = stream.read()
        for target in ("openai", "anthropic", "groq", "endpoint:mine"):
            with self.subTest(target=target), self.assertRaises(api.RemoteDisabledError) as caught:
                api.replay_cases(target=target, state_dir=self.state_dir)
            self.assertIn("remote=True", str(caught.exception))
        with self.assertRaises(api.ContractError):
            api.replay_cases(target="nonsense", state_dir=self.state_dir)
        with open(os.path.join(self.state_dir, "run", "results.json"), "rb") as stream:
            self.assertEqual(stream.read(), before)

    def test_missing_store_gives_clear_error(self):
        with self.assertRaises(api.NotReadyError) as caught:
            api.map_workflows(state_dir=os.path.join(self.tmp, "empty"))
        self.assertIn("import_sessions", str(caught.exception))
        for step in (api.select_cases, api.profile, api.build_trajectories):
            with self.subTest(step=step.__name__), self.assertRaises(api.NotReadyError):
                step(state_dir=os.path.join(self.tmp, "empty"))

    def test_import_requires_inputs(self):
        with self.assertRaises(api.ContractError):
            api.import_sessions(state_dir=self.state_dir)
        with self.assertRaises(api.ContractError):
            api.run_pipeline(state_dir=self.state_dir)
        with self.assertRaises(api.ContractError):
            api.import_sessions(agents={"codex": os.path.join(self.tmp, "missing")}, state_dir=self.state_dir)
        self.assertFalse(os.path.exists(os.path.join(self.state_dir, "store.db")))

    def test_report_before_replay_gives_clear_error(self):
        state_dir2 = os.path.join(self.tmp, "state2")
        api.run_pipeline(demo=True, state_dir=state_dir2)
        os.remove(os.path.join(state_dir2, "run", "results.json"))
        with self.assertRaises(api.NotReadyError):
            api.write_report(state_dir=state_dir2)
        os.remove(os.path.join(state_dir2, "cases.json"))
        with self.assertRaises(api.NotReadyError):
            api.replay_cases(state_dir=state_dir2)

    def test_resume_reuses_checkpoint_on_second_replay(self):
        api.run_pipeline(demo=True, state_dir=self.state_dir)
        with open(os.path.join(self.state_dir, "run", "results.json"), "r", encoding="utf-8") as stream:
            first = json.load(stream)
        api.replay_cases(state_dir=self.state_dir)
        with open(os.path.join(self.state_dir, "run", "results.json"), "r", encoding="utf-8") as stream:
            second = json.load(stream)
        self.assertEqual(first["fingerprint"], second["fingerprint"])
        self.assertEqual(first["case_results"], second["case_results"])


class LoopStepErrorTests(unittest.TestCase):
    """Tests, the bar, comparisons and routes say what to run first instead of failing obscurely."""

    CATEGORY = "pytest + failing + .py"

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="switchit-cli-")
        self.addCleanup(shutil.rmtree, self.tmp)
        self.state_dir = os.path.join(self.tmp, "state")
        os.makedirs(self.state_dir)

    def write(self, relative, document):
        path = os.path.join(self.state_dir, relative)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as stream:
            json.dump(document, stream)

    def write_draft_bar_and_results(self):
        from switchit import bar, trial
        self.write("bar.json", bar.draft({self.CATEGORY: {"trajectories": 6, "by_model": {"big": {}}}}))
        results = os.path.relpath(trial.trial_dir(self.state_dir, self.CATEGORY) / "results.json", self.state_dir)
        self.write(results, {"trial_version": 1, "category": self.CATEGORY,
                             "tests": {"file": None, "digest": "d", "cases": 6}, "pick": "mock:mirror",
                             "candidates": [{"candidate": "mock:mirror", "provider": "mock", "model": "mock-mirror",
                                             "cases": 6, "score": 0.9, "complete": True, "passed": True,
                                             "reasons": []}]})

    def test_make_tests_without_a_holdout_says_build_trajectories(self):
        with self.assertRaises(api.NotReadyError) as caught:
            api.make_tests(state_dir=self.state_dir)
        self.assertIn("build_trajectories", str(caught.exception))

    def test_bar_without_a_bar_says_draft_it(self):
        with self.assertRaises(api.NotReadyError) as caught:
            api.show_bar(state_dir=self.state_dir)
        self.assertIn("draft_bar", str(caught.exception))
        with self.assertRaises(api.NotReadyError) as caught:
            api.draft_bar(state_dir=self.state_dir)
        self.assertIn("build_trajectories", str(caught.exception))

    def test_approve_bar_refuses_a_category_nobody_knows(self):
        self.write_draft_bar_and_results()
        with self.assertRaises(api.ContractError) as caught:
            api.approve_bar("pytest + failing", state_dir=self.state_dir)
        self.assertIn("Unknown category", str(caught.exception))
        approved = api.approve_bar(self.CATEGORY, min_score=0.8, state_dir=self.state_dir)
        self.assertTrue(approved["rule"]["reviewed"])
        self.assertEqual(approved["rule"]["min_score"], 0.8)
        shown = api.show_bar(state_dir=self.state_dir)["rules"][self.CATEGORY]
        self.assertTrue(shown["reviewed"])

    def test_compare_models_needs_tests_and_remote_for_live_models(self):
        with self.assertRaises(api.NotReadyError) as caught:
            api.compare_models(["mock:mirror"], state_dir=self.state_dir)
        self.assertIn("make_tests", str(caught.exception))
        self.write("bench/index.json", {"bench_version": 1, "seed": "switchit", "max_cases": 40, "categories": {}})
        with self.assertRaises(api.ProviderError) as caught:
            api.compare_models(["openai:gpt-x"], state_dir=self.state_dir)
        self.assertIn("remote=True", str(caught.exception))
        self.assertNotIn("sk-", str(caught.exception))

    def test_promote_route_refuses_a_draft_bar_and_missing_results(self):
        with self.assertRaises(api.NotReadyError) as caught:
            api.promote_route(self.CATEGORY, state_dir=self.state_dir)
        self.assertIn("draft_bar", str(caught.exception))
        from switchit import bar
        self.write("bar.json", bar.draft({}))
        with self.assertRaises(api.NotReadyError) as caught:
            api.promote_route(self.CATEGORY, state_dir=self.state_dir)
        self.assertIn("compare_models", str(caught.exception))
        self.write_draft_bar_and_results()
        with self.assertRaises(api.ContractError) as caught:
            api.promote_route(self.CATEGORY, state_dir=self.state_dir)
        self.assertIn("still a draft", str(caught.exception))
        self.assertFalse(os.path.exists(os.path.join(self.state_dir, "routes.json")))
        with self.assertRaises(api.ContractError):
            api.promote_route(self.CATEGORY, endpoint="mine", state_dir=self.state_dir)

    def test_demote_without_a_route_and_which_without_a_classifier(self):
        with self.assertRaises(api.ContractError) as caught:
            api.demote_route(self.CATEGORY, state_dir=self.state_dir)
        self.assertIn("no route", str(caught.exception))
        with self.assertRaises(api.NotReadyError) as caught:
            api.which_route("fix the tests", state_dir=self.state_dir)
        self.assertIn("build_trajectories", str(caught.exception))

    def test_list_routes_and_route_log_work_on_an_empty_state(self):
        self.assertEqual(api.list_routes(state_dir=self.state_dir)["routes"], {})
        self.assertIsInstance(api.route_log(days=3, state_dir=self.state_dir), dict)
        with self.assertRaises(api.ContractError) as caught:
            api.route_log(days=0, state_dir=self.state_dir)
        self.assertIn("days must be", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
