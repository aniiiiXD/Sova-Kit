"""Teacher data: made-up kata, scripted teachers, the cache, the dollar cap and the leak refusal (no network)."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from switchit import bench, cli, distill, forge
from switchit.contracts import ContractError
from tests.test_forge import CLAN, PREPARE, TRAIN, HOLDOUT, kata, make_state, read_jsonl

TEACHER_TEXT = "TEACHER ANSWER: run the tests first"
PRICES = {"big-model": {"input": 3.0, "output": 15.0}}


class Scripted:
    """A fake teacher: counts calls and answers from a script (the last answer repeats)."""

    def __init__(self, answers=None):
        self.requests, self.cases = [], []
        self.answers = answers or [{"text": TEACHER_TEXT, "tool_calls": [
            {"name": "bash", "arguments": {"command": "pytest -q"}}], "error": None}]

    def replay(self, request, case=None):
        self.requests.append(request)
        self.cases.append(case)
        answer = dict(self.answers[min(len(self.requests) - 1, len(self.answers) - 1)])
        answer.setdefault("usage", {"input_tokens": 1000, "output_tokens": 200, "basis": "recorded"})
        return answer


def teacher(adapter, live=False):
    model = "big-model" if live else "teacher-1"
    return {"id": f"fake:{model}", "provider": "fake-live" if live else "mock", "model": model, "adapter": adapter}


def clan_folder(state):
    return state / "forge" / bench.category_slug(CLAN) / "distill"


class DistillTests(unittest.TestCase):
    def setUp(self):
        self._folder = tempfile.TemporaryDirectory()
        self.addCleanup(self._folder.cleanup)
        self.state = make_state(self._folder.name)

    def build(self, adapter=None, **options):
        adapter = adapter or Scripted()
        options.setdefault("max_tokens", 1024)
        return distill.build(self.state, CLAN, teacher(adapter, options.pop("live", False)), **options)

    def test_second_run_makes_no_teacher_calls(self):
        first = Scripted()
        manifest = self.build(first)
        chosen = manifest["distill"]["points_chosen"]
        self.assertEqual(len(first.requests), chosen)
        self.assertGreater(chosen, 5)
        self.assertEqual(manifest["distill"]["from_cache"], 0)
        second = Scripted()
        again = self.build(second)
        self.assertEqual(second.requests, [])
        self.assertEqual(again["distill"]["from_cache"], chosen)
        self.assertEqual(again["dataset_digest"], manifest["dataset_digest"])
        self.assertEqual(len(read_jsonl(clan_folder(self.state) / "teacher_cache.jsonl")), chosen)

    def test_teacher_sees_the_context_without_any_recorded_answer(self):
        adapter = Scripted()
        self.build(adapter)
        for request, case in zip(adapter.requests, adapter.cases):
            self.assertEqual(sorted(case), ["case_id"])
            self.assertEqual(request["messages"][-1]["role"] in ("user", "tool"), True)
            self.assertTrue(request["tools"])
        self.assertNotIn("Fixed parse.py", json.dumps(adapter.requests))

    def test_targets_are_the_teachers_answers(self):
        manifest = self.build()
        out = clan_folder(self.state) / "dataset"
        rows = read_jsonl(out / "train.jsonl") + read_jsonl(out / "validation.jsonl")
        self.assertEqual(len(rows), manifest["distill"]["answered"])
        for row in rows:
            self.assertEqual(row["targets"], [len(row["messages"]) - 1])
            last = row["messages"][-1]
            self.assertEqual((last["role"], last["content"]), ("assistant", TEACHER_TEXT))
            self.assertEqual(last["tool_calls"][0]["name"], "bash")
            self.assertEqual(last["tool_calls"][0]["arguments"], {"command": "pytest -q"})
            self.assertTrue(last["tool_calls"][0]["id"])
            self.assertTrue(row["tokens_estimate"] > 0)
            self.assertEqual(set(row), {"example_id", "trajectory_id", "session_id", "group", "messages", "targets",
                                        "tokens_estimate"})
        self.assertEqual(len({row["example_id"] for row in rows}), len(rows))

    def test_manifest_passes_forge_loaders_and_has_every_forge_key(self):
        manifest = self.build()
        out = clan_folder(self.state) / "dataset"
        loaded = forge.load_dataset(out)
        forge.check_drills(loaded)
        plain = forge.build_dataset(self.state, CLAN)
        self.assertLessEqual(set(plain), set(manifest))
        for key in plain["counts"]:
            self.assertIn(key, manifest["counts"])
        self.assertEqual(manifest["method"], "distill")
        self.assertEqual(sorted(manifest["distill"])[:3], ["answered", "errors", "from_cache"])
        self.assertEqual(manifest["distill"]["teacher"], "fake:teacher-1")
        self.assertEqual(manifest["spend"], {"usd": 0.0, "cap_usd": None, "calls": 0, "basis": "none"})
        self.assertEqual(manifest["leakage_check"]["leaks"], 0)

    def test_points_per_kata_are_capped_and_stable(self):
        a, b = Scripted(), Scripted()
        one = self.build(a, max_points_per_kata=1)
        self.assertEqual(one["distill"]["points_chosen"], 5)
        self.assertEqual(len(a.requests), 5)
        with tempfile.TemporaryDirectory() as other:
            state = make_state(other)
            two = distill.build(state, CLAN, teacher(b), max_points_per_kata=1, max_tokens=1024)
            self.assertEqual([r["messages"] for r in a.requests], [r["messages"] for r in b.requests])
            self.assertEqual(one["distill"]["points_chosen"], two["distill"]["points_chosen"])

    def test_repeated_contexts_are_asked_once(self):
        twin = kata("t6", "s7", "Fix the failing parser tests")  # same opening and history as t1, other session
        state_dir = Path(self._folder.name) / "twin"
        state = make_state(state_dir, train=TRAIN + [twin])
        adapter = Scripted()
        manifest = distill.build(state, CLAN, teacher(adapter), max_tokens=1024)
        plain = self.build(Scripted())
        self.assertEqual(manifest["distill"]["points_chosen"], plain["distill"]["points_chosen"])
        self.assertGreaterEqual(manifest["counts"]["duplicate_targets"], 3)

    def test_leak_refusal_asks_nothing_and_writes_nothing(self):
        leak = kata("t9", "s90", "A fresh request", command="pytest tests/test_new.py")  # a sealed session
        with tempfile.TemporaryDirectory() as other:
            state = make_state(other, train=TRAIN + [leak])
            adapter = Scripted()
            with self.assertRaisesRegex(ContractError, r"forge refused.*t9 \(.*session"):
                distill.build(state, CLAN, teacher(adapter), max_tokens=1024)
            self.assertEqual(adapter.requests, [])
            self.assertFalse((state / "forge").exists())

    def test_errors_and_empty_answers_are_not_cached(self):
        adapter = Scripted([{"text": "", "tool_calls": [], "error": "rate limited"},
                            {"text": "  ", "tool_calls": [], "error": None}])
        with self.assertRaisesRegex(ContractError, r"unanswered"):
            self.build(adapter, max_points_per_kata=1)
        self.assertEqual(len(adapter.requests), 5)
        cache = clan_folder(self.state) / "teacher_cache.jsonl"
        self.assertFalse(cache.exists() and cache.read_text().strip())
        self.assertFalse((clan_folder(self.state) / "dataset").exists())
        good = Scripted()
        manifest = self.build(good, max_points_per_kata=1)
        self.assertEqual(len(good.requests), manifest["distill"]["points_chosen"])  # asked again, none were cached

    def test_partial_builds_from_what_was_answered(self):
        answers = [{"text": TEACHER_TEXT, "tool_calls": [], "error": None},
                   {"text": "", "tool_calls": [], "error": "boom"}]
        manifest = self.build(Scripted(answers), max_points_per_kata=1, partial=True)
        self.assertEqual(manifest["distill"]["answered"], 1)
        self.assertEqual(manifest["distill"]["errors"], 4)
        self.assertEqual(manifest["distill"]["unanswered"], 4)
        forge.load_dataset(clan_folder(self.state) / "dataset")

    def test_live_teacher_needs_a_price_and_a_cap_before_any_call(self):
        adapter = Scripted()
        with self.assertRaisesRegex(ContractError, "no price"):
            self.build(adapter, live=True, max_usd=1.0, prices={})
        with self.assertRaisesRegex(ContractError, "max-usd"):
            self.build(adapter, live=True, prices=PRICES)
        with self.assertRaisesRegex(ContractError, "no price"):
            self.build(adapter, live=True, max_usd=1.0, prices={"big-model": {"input": 3.0}})
        self.assertEqual(adapter.requests, [])
        self.assertFalse((self.state / "forge").exists())

    def test_cap_stops_before_the_call_that_would_exceed_it_and_resumes_for_free(self):
        adapter = Scripted()
        with self.assertRaisesRegex(ContractError, r"stopped with (\d+) of (\d+) decision points unanswered"):
            self.build(adapter, live=True, prices=PRICES, max_usd=0.03, max_tokens=1024)
        made = len(adapter.requests)
        self.assertTrue(0 < made < 14)
        spend = json.loads((clan_folder(self.state) / "spend.json").read_text())
        self.assertEqual(spend["calls"], made)
        self.assertAlmostEqual(spend["usd"], made * 0.006, places=6)
        self.assertLessEqual(spend["usd"], 0.03)
        self.assertEqual(spend["basis"], "recorded")
        self.assertFalse((clan_folder(self.state) / "dataset").exists())
        rest = Scripted()
        manifest = self.build(rest, live=True, prices=PRICES, max_usd=1.0, max_tokens=1024)
        self.assertEqual(len(rest.requests) + made, manifest["distill"]["points_chosen"])
        self.assertEqual(manifest["distill"]["from_cache"], made)
        self.assertEqual(manifest["spend"]["calls"], manifest["distill"]["points_chosen"])
        self.assertEqual(manifest["spend"]["cap_usd"], 1.0)
        self.assertAlmostEqual(manifest["spend"]["usd"], manifest["spend"]["calls"] * 0.006, places=5)
        again = Scripted()
        self.build(again, live=True, prices=PRICES, max_usd=1.0, max_tokens=1024)
        self.assertEqual(again.requests, [])

    def test_providers_send_the_reply_limit(self):
        from unittest import mock
        from switchit import providers
        request = {"messages": [{"role": "user", "content": "hi"}], "tools": [], "max_tokens": 321}
        seen = []

        def stop(*args, **kwargs):
            seen.append(args[1] if len(args) > 1 else kwargs.get("payload"))
            raise OSError("stop")

        openai = providers.OpenAICompatibleAdapter(model="m", api_key="x", remote=True)
        with mock.patch.object(openai, "_post", side_effect=lambda payload: stop(None, payload)):
            openai.replay(request)
        anthropic = providers.AnthropicAdapter(model="m", api_key="x", remote=True)
        with mock.patch.object(providers, "post_json", side_effect=stop):
            anthropic.replay(request)
        self.assertEqual([payload["max_tokens"] for payload in seen], [321, 321])

    def test_cap_too_small_for_one_call_asks_nothing(self):
        adapter = Scripted()
        with self.assertRaisesRegex(ContractError, "unanswered"):
            self.build(adapter, live=True, prices=PRICES, max_usd=0.001, max_tokens=1024)
        self.assertEqual(adapter.requests, [])

    def test_cache_is_per_teacher(self):
        self.build(Scripted())
        other = Scripted()
        distill.build(self.state, CLAN, {**teacher(other), "id": "fake:teacher-2", "model": "teacher-2"},
                      max_tokens=1024)
        self.assertGreater(len(other.requests), 5)


class PlanAndCommandTests(unittest.TestCase):
    def setUp(self):
        self._folder = tempfile.TemporaryDirectory()
        self.addCleanup(self._folder.cleanup)
        self.state = make_state(self._folder.name)

    def test_plan_without_teacher_data_says_what_to_run(self):
        plan = forge.build_plan(self.state, CLAN, "distill")
        self.assertFalse(plan["runnable"])
        self.assertEqual(plan["requires"], ["run 'sova forge distill' first"])
        self.assertNotIn("not built", json.dumps(plan))

    def test_plan_with_teacher_data_is_the_sft_plan_on_that_folder(self):
        distill.build(self.state, CLAN, teacher(Scripted()), max_tokens=1024)
        plan = forge.build_plan(self.state, CLAN, "distill", runner="sagemaker")
        folder = (clan_folder(self.state) / "dataset").resolve()
        self.assertTrue(plan["runnable"])
        self.assertEqual(plan["method"], "distill")
        self.assertEqual(plan["training_method"], "forge-sft")
        self.assertIn(f"--forge {folder}", plan["runner"]["command"])
        self.assertEqual(plan["teacher"], "fake:teacher-1")
        self.assertEqual(plan["data_spend_usd"], 0.0)
        self.assertFalse(plan["launched"])
        sft = forge.build_plan(self.state, CLAN, "sft", dataset_dir=folder, runner="sagemaker")
        for key in ("runtime_cap_seconds", "gate", "estimate_seconds"):
            self.assertEqual(plan[key], sft[key], key)
        for key in ("instance", "rate_usd_per_hour", "expected_cost_usd"):
            self.assertEqual(plan["runner"][key], sft["runner"][key], key)

    def test_plain_dataset_is_not_teacher_data(self):
        forge.build_dataset(self.state, CLAN)
        with self.assertRaisesRegex(ContractError, "not teacher data"):
            forge.build_plan(self.state, CLAN, "distill",
                             dataset_dir=self.state / "forge" / bench.category_slug(CLAN) / "dataset")

    def test_cli_smoke_with_a_mock_teacher_then_plan(self):
        base = ["--state-dir", str(self.state), "--clan", CLAN]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli.main(["forge", "distill", *base, "--teacher", "mock:canned", "--max-tokens", "1024",
                             "--max-points-per-kata", "2"])
        self.assertEqual(code, 0)
        self.assertIn("leakage check: 0 shared", out.getvalue())
        self.assertIn("--method distill", out.getvalue())
        manifest = forge.load_dataset(clan_folder(self.state) / "dataset")
        self.assertEqual(manifest["distill"]["teacher"], "mock:canned")
        self.assertEqual(manifest["distill"]["max_points_per_kata"], 2)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(cli.main(["forge", "plan", *base, "--method", "distill"]), 0)
        self.assertIn("runnable now: yes", out.getvalue())
        self.assertIn("spec-distill.json", out.getvalue())
        spec = json.loads((clan_folder(self.state).parent / "spec-distill.json").read_text())
        self.assertEqual(spec["dataset"]["path"], str((clan_folder(self.state) / "dataset").resolve()))
        self.assertEqual(spec["teacher"], "mock:canned")

    def test_cli_refuses_a_live_teacher_without_remote(self):
        base = ["--state-dir", str(self.state), "--clan", CLAN, "--teacher", "openai:gpt-example"]
        with self.assertRaises(SystemExit) as raised, contextlib.redirect_stderr(io.StringIO()):
            cli.main(["forge", "distill", *base, "--max-usd", "1", "--prices", str(Path(self._folder.name) / "p.json")])
        self.assertIn("--remote", str(raised.exception))
        self.assertFalse((self.state / "forge").exists())

    def test_cli_live_without_price_or_cap_is_refused(self):
        # a live teacher is built only with --remote; here the adapter is faked in by patching the builder
        from unittest import mock
        from switchit import trial
        fake = teacher(Scripted(), live=True)
        base = ["forge", "distill", "--state-dir", str(self.state), "--clan", CLAN, "--teacher", "openai:big-model",
                "--remote"]
        prices = Path(self._folder.name) / "prices.json"
        prices.write_text(json.dumps(PRICES))
        with mock.patch.object(trial, "build_candidate", return_value=fake):
            with self.assertRaises(SystemExit) as no_price:
                cli.main(base + ["--max-usd", "1"])
            with self.assertRaises(SystemExit) as no_cap:
                cli.main(base + ["--prices", str(prices)])
        self.assertIn("no price", str(no_price.exception))
        self.assertIn("--max-usd", str(no_cap.exception))
        self.assertEqual(fake["adapter"].requests, [])

    @unittest.skipUnless(PREPARE.is_file(), "needs the Sova-Kit checkout")
    def test_prepare_stages_teacher_data_unchanged(self):
        manifest = distill.build(self.state, CLAN, teacher(Scripted()), max_tokens=1024)
        dataset = clan_folder(self.state) / "dataset"
        data = Path(self._folder.name) / "data"
        result = subprocess.run(
            [sys.executable, str(PREPARE), "--forge", str(dataset), "--job-name", "forge-distill-check",
             "--bucket", "example-bucket", "--prefix", "switchup",
             "--role-arn", "arn:aws:iam::000000000000:role/example", "--profile", "example"],
            capture_output=True, text=True, env={**os.environ, "SOVA_KIT_DATA_DIR": str(data)})
        self.assertEqual(result.returncode, 0, result.stderr)
        config = json.loads((data / "runs" / "sagemaker" / "forge-distill-check" / "payload" / "manifest.json")
                            .read_text())
        self.assertEqual(config["training_method"], "forge-sft")
        self.assertEqual(config["dataset_digest"], manifest["dataset_digest"])


if __name__ == "__main__":
    unittest.main()
