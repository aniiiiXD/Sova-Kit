"""Forge: datasets from made-up kata, the leakage refusal, plans and a staged bundle (local files only)."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

from switchit import api, bench, forge
from switchit.contracts import ContractError, fingerprint

KIT = Path(__file__).resolve().parents[2]
PREPARE = KIT / "SwitchUp" / "LoRA-Route" / "prepare.py"
RETRAINING = KIT / "SwitchUp" / "Retraining"
CLAN = "pytest + failing"
OTHER = "docs + markdown"


def call(name, arguments, call_id):
    return {"name": name, "arguments": arguments, "id": call_id}


def kata(trajectory_id, session, request, *, category=CLAN, finished=True, command="pytest -q", group=None):
    """User asks, the model runs a command, reads the result, edits a file, and (if finished) replies."""
    steps = [
        {"role": "system", "text": "You are a coding agent."},
        {"role": "user", "text": request},
        {"role": "assistant", "text": "Running the tests.", "model": "sensei-1",
         "tool_calls": [call("bash", {"command": command}, f"{trajectory_id}-a")]},
        {"role": "tool", "text": "1 failed: test_parse", "name": "bash", "tool_call_id": f"{trajectory_id}-a"},
        {"role": "assistant", "text": "", "model": "sensei-1",
         "tool_calls": [call("edit", {"path": "parse.py", "old": "x", "new": "y"}, f"{trajectory_id}-b")]},
        {"role": "tool", "text": "edited", "name": "edit", "tool_call_id": f"{trajectory_id}-b"},
    ]
    if finished:
        steps.append({"role": "assistant", "text": "Fixed parse.py; the tests pass.", "model": "sensei-1",
                      "tool_calls": []})
    return {"trajectory_id": trajectory_id, "session_id": session, "first_request": request,
            "agent": "codex", "models": ["sensei-1"], "category": category,
            "split_group": group or f"g-{session}", "counts": {}, "steps": steps}


TRAIN = [
    kata("t1", "s1", "Fix the failing parser tests"),
    kata("t2", "s2", "The date tests fail, fix them", command="pytest tests/test_dates.py"),
    kata("t3", "s3", "Make the CI green again", command="pytest -x"),
    kata("t4", "s4", "Repair the broken import tests", command="pytest tests/test_imports.py", finished=False),
    kata("t5", "s5", "Fix test_cli failures", command="pytest tests/test_cli.py"),
    kata("d1", "s6", "Update the README", category=OTHER, command="cat README.md"),
]
HOLDOUT = [
    kata("h1", "s90", "Tests in test_money fail, please fix", command="pytest tests/test_money.py"),
    kata("h2", "s91", "Fix the flaky retry test", command="pytest tests/test_retry.py"),
    kata("h3", "s92", "Write docs for the API", category=OTHER, command="ls docs"),
]


def make_state(folder, train=TRAIN, holdout=HOLDOUT):
    state = Path(folder) / "state"
    (state / "trajectories").mkdir(parents=True)
    for name, rows in (("train", train), ("holdout", holdout)):
        (state / "trajectories" / f"{name}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    bench.build_from_file(state / "trajectories" / "holdout.jsonl", state / "bench", max_cases=20)
    return state


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


class ConversationTests(unittest.TestCase):
    def test_messages_pair_every_call_with_its_result_and_mark_assistant_targets(self):
        messages, targets = forge.conversation(kata("t1", "s1", "Fix the failing parser tests"))
        self.assertEqual([m["role"] for m in messages], ["system", "user", "assistant", "tool", "assistant", "tool",
                                                          "assistant"])
        self.assertEqual(targets, [2, 4, 6])
        first = messages[2]["tool_calls"][0]
        self.assertEqual(first, {"id": "t1-a", "name": "bash", "arguments": {"command": "pytest -q"}})
        self.assertEqual(messages[3], {"role": "tool", "tool_call_id": "t1-a", "name": "bash",
                                       "content": "1 failed: test_parse"})

    def test_a_call_left_without_a_result_is_not_learned(self):
        row = kata("t9", "s9", "Fix it", finished=False)
        row["steps"] = row["steps"][:-1]  # the edit never got its result
        messages, targets = forge.conversation(row)
        self.assertEqual(targets, [2])
        self.assertEqual([m["role"] for m in messages], ["system", "user", "assistant", "tool"])

    def test_a_drill_and_its_kata_have_the_same_decision_digest(self):
        with tempfile.TemporaryDirectory() as folder:
            state = make_state(folder)
            _, _, drills = forge.resolve_clan(state, CLAN)
            holdout = {row["trajectory_id"]: row for row in HOLDOUT}
            for case in drills["cases"]:
                digests = forge.decision_digests(forge.conversation(holdout[case["trajectory_id"]])[0])
                self.assertIn(forge.chain(forge._case_messages(case))[-1], digests)


class DatasetTests(unittest.TestCase):
    def test_dataset_holds_only_the_clans_train_kata_split_by_session(self):
        with tempfile.TemporaryDirectory() as folder:
            state = make_state(folder)
            manifest = forge.build_dataset(state, CLAN, validation_fraction=0.25)
            out = state / "forge" / bench.category_slug(CLAN) / "dataset"
            train, validation = read_jsonl(out / "train.jsonl"), read_jsonl(out / "validation.jsonl")
            ids = {row["trajectory_id"] for row in train + validation}
            self.assertEqual(ids, {"t1", "t2", "t3", "t4", "t5"})
            self.assertEqual(len(validation), 1)
            self.assertFalse({r["group"] for r in train} & {r["group"] for r in validation})
            for row in train + validation:
                self.assertTrue(all(row["messages"][t]["role"] == "assistant" for t in row["targets"]))
                self.assertGreater(row["tokens_estimate"], 0)
            self.assertEqual([tool["name"] for tool in manifest["tools"]], ["bash", "edit"])
            self.assertEqual(manifest["tools"][1]["parameters"]["required"], ["new", "old", "path"])
            self.assertEqual(manifest["counts"]["examples"], {"train": 4, "validation": 1})
            self.assertEqual(manifest["leakage_check"]["leaks"], 0)
            self.assertEqual(manifest["leakage_check"]["holdout_trajectories"], 3)

    def test_manifest_digests_every_source_kata_and_file(self):
        with tempfile.TemporaryDirectory() as folder:
            state = make_state(folder)
            manifest = forge.build_dataset(state, CLAN)
            out = state / "forge" / bench.category_slug(CLAN) / "dataset"
            rows = {row["trajectory_id"]: row for row in TRAIN}
            self.assertEqual({e["trajectory_id"]: e["digest"] for e in manifest["kata"]},
                             {tid: fingerprint(rows[tid]) for tid in ("t1", "t2", "t3", "t4", "t5")})
            for name, digest in manifest["files"].items():
                self.assertEqual(hashlib.sha256((out / name).read_bytes()).hexdigest(), digest)
            self.assertEqual(forge.load_dataset(out)["dataset_digest"], manifest["dataset_digest"])
            (out / "train.jsonl").write_text("{}\n")
            with self.assertRaisesRegex(ContractError, "changed since the dataset was built"):
                forge.load_dataset(out)

    def test_duplicates_and_forked_history_are_learned_once(self):
        copy = {**kata("t1", "s7", "Fix the failing parser tests"), "trajectory_id": "t1-copy"}
        fork = kata("t1-fork", "s1", "Fix the failing parser tests")
        fork["steps"] = fork["steps"][:4] + [{"role": "assistant", "text": "Different route.", "model": "sensei-1",
                                              "tool_calls": []}]
        for step in fork["steps"]:
            for c in step.get("tool_calls") or []:
                c["id"] = c["id"].replace("t1-fork", "t1")
            if step.get("tool_call_id"):
                step["tool_call_id"] = step["tool_call_id"].replace("t1-fork", "t1")
        with tempfile.TemporaryDirectory() as folder:
            state = make_state(folder, train=TRAIN + [copy, fork])
            manifest = forge.build_dataset(state, CLAN)
            self.assertEqual(manifest["counts"]["duplicate_examples"], 1)
            self.assertEqual(manifest["counts"]["duplicate_targets"], 3 + 1)
            status = {entry["trajectory_id"]: entry["status"] for entry in manifest["kata"]}
            self.assertEqual(status["t1-copy"], "duplicate")
            self.assertEqual(status["t1-fork"], "used")

    def test_finished_only_and_token_budget(self):
        with tempfile.TemporaryDirectory() as folder:
            state = make_state(folder)
            manifest = forge.build_dataset(state, CLAN, finished_only=True)
            self.assertEqual(manifest["counts"]["unfinished"], 1)
            self.assertNotIn("t4", {e["trajectory_id"] for e in manifest["kata"] if e["status"] == "used"})
            small = forge.build_dataset(state, CLAN, max_tokens=256, out_dir=Path(folder) / "small")
            rows = read_jsonl(Path(folder) / "small" / "train.jsonl") + read_jsonl(Path(folder) / "small" /
                                                                                   "validation.jsonl")
            self.assertTrue(rows and all(row["tokens_estimate"] <= 256 for row in rows))
            self.assertEqual(small["counts"]["truncated"] + small["counts"]["over_max_tokens"] > 0,
                             any(forge.estimate_tokens(forge.conversation(r)[0], small["tools"]) > 256
                                 for r in TRAIN[:5]))
            messages, targets = forge.conversation(TRAIN[0])
            cut, kept, was_cut = forge._fit(messages, targets, forge.estimate_tokens(messages[:3]))
            self.assertEqual((len(cut), kept, was_cut), (3, [2], True))
            self.assertFalse(forge._fit(messages, targets, 10_000)[2])
            self.assertEqual(forge._fit(messages, targets, 5)[:2], ([], []))

    def test_secrets_are_scrubbed_without_touching_layout(self):
        row = kata("t1", "s1", "Fix the failing parser tests")
        row["steps"][3]["text"] = "line one\n    api_key=abc123secret\nline three"
        with tempfile.TemporaryDirectory() as folder:
            state = make_state(folder, train=[row])
            manifest = forge.build_dataset(state, CLAN, validation_fraction=0)
            out = state / "forge" / bench.category_slug(CLAN) / "dataset"
            text = read_jsonl(out / "train.jsonl")[0]["messages"][3]["content"]
            self.assertEqual(text, "line one\n    api_key=[REDACTED]\nline three")
            self.assertEqual(manifest["counts"]["redacted_strings"], 1)

    def test_clan_by_slug_and_unknown_clan(self):
        with tempfile.TemporaryDirectory() as folder:
            state = make_state(folder)
            self.assertEqual(forge.resolve_clan(state, bench.category_slug(CLAN))[0], CLAN)
            with self.assertRaisesRegex(ContractError, "no shuriken drills for clan 'nope'"):
                forge.build_dataset(state, "nope")


class LeakageTests(unittest.TestCase):
    def assert_refused(self, leak, reason):
        with tempfile.TemporaryDirectory() as folder:
            state = make_state(folder, train=TRAIN + [leak])
            with self.assertRaisesRegex(ContractError, f"forge refused.*{leak['trajectory_id']} \\(.*{reason}"):
                forge.build_dataset(state, CLAN)
            self.assertFalse((state / "forge").exists(), "nothing may be written when a leak is found")

    def test_shared_session_is_refused(self):
        self.assert_refused(kata("t8", "s90", "Something new entirely"), "session")

    def test_shared_opening_request_is_refused(self):
        self.assert_refused(kata("t8", "s77", "tests in TEST_MONEY fail,   please fix"), "opening request")

    def test_a_drill_copied_into_train_is_refused(self):
        copied = {**kata("h2", "s91", "Fix the flaky retry test", command="pytest tests/test_retry.py"),
                  "trajectory_id": "t8", "session_id": "s78", "first_request": "different label"}
        self.assert_refused(copied, "decision point")

    def test_decision_digest_ignores_ids_case_and_spacing(self):
        messages = forge.conversation(TRAIN[0])[0]
        varied = json.loads(json.dumps(messages))
        varied[1]["content"] = "  fix THE failing   parser tests "
        varied[2]["tool_calls"][0]["id"] = "other"
        varied[3]["tool_call_id"] = "other"
        self.assertEqual(forge.decision_digests(messages), forge.decision_digests(varied))


@unittest.skipUnless(PREPARE.is_file(), "needs the Sova-Kit checkout")
class PlanAndBundleTests(unittest.TestCase):
    def test_sft_plan_prints_command_instance_cap_and_cost_and_launches_nothing(self):
        with tempfile.TemporaryDirectory() as folder:
            state = make_state(folder)
            forge.build_dataset(state, CLAN)
            plan = forge.build_plan(state, CLAN, "sft", runner="sagemaker")
            self.assertTrue(plan["runnable"])
            self.assertFalse(plan["launched"])
            runner = plan["runner"]  # the Amazon launch is one optional runner section
            self.assertEqual((runner["name"], runner["instance"], runner["rate_usd_per_hour"]),
                             ("sagemaker", "ml.g5.xlarge", 1.408))
            self.assertIn(f"{PREPARE} --forge ", runner["command"])
            self.assertIn('--bucket "$SAGEMAKER_BUCKET"', runner["command"])
            self.assertGreaterEqual(plan["runtime_cap_seconds"], 2700)
            self.assertEqual(runner["cost_at_cap_usd"], round(1.408 * plan["runtime_cap_seconds"] / 3600, 3))
            self.assertLess(runner["expected_cost_usd"], runner["cost_at_cap_usd"])
            self.assertEqual(plan["dataset"]["drill_cases"], len(forge.resolve_clan(state, CLAN)[2]["cases"]))
            self.assertEqual(plan["estimate_seconds"]["total"], sum(v for k, v in plan["estimate_seconds"].items()
                                                                    if k != "total"))
            self.assertEqual(plan["base_model"]["name"], "Qwen/Qwen2.5-1.5B-Instruct")

    def test_distill_and_deepdream_plans_say_what_they_need(self):
        with tempfile.TemporaryDirectory() as folder:
            state = make_state(folder)
            forge.build_dataset(state, CLAN)
            distill = forge.build_plan(state, CLAN, "distill")
            self.assertFalse(distill["runnable"])
            self.assertEqual(distill["requires"], ["run api.distill(category, teacher) first"])
            dream = forge.build_plan(state, CLAN, "deepdream", runner="sagemaker")
            self.assertFalse(dream["runnable"])
            self.assertIn('--dream "$SWITCHUP_PROJECT" --round "$SWITCHUP_ROUND"', dream["runner"]["command"])
            self.assertEqual(dream["runtime_cap_seconds"], 2700)

    def test_plan_refuses_when_drills_were_rebuilt(self):
        with tempfile.TemporaryDirectory() as folder:
            state = make_state(folder)
            forge.build_dataset(state, CLAN)
            bench.build_from_file(state / "trajectories" / "holdout.jsonl", state / "bench", max_cases=1)
            with self.assertRaisesRegex(ContractError, "drills changed since the dataset was built"):
                forge.build_plan(state, CLAN, "sft")

    def test_runtime_cap_bounds(self):
        self.assertEqual(forge.runtime_cap(60), 2700)
        self.assertEqual(forge.runtime_cap(3600), 5400)
        with self.assertRaisesRegex(ContractError, "above the 4-hour cap"):
            forge.runtime_cap(4 * 3600)

    def test_prepare_forge_writes_a_bundle_and_calls_no_aws(self):
        with tempfile.TemporaryDirectory() as folder:
            state = make_state(folder)
            manifest = forge.build_dataset(state, CLAN)
            dataset = state / "forge" / bench.category_slug(CLAN) / "dataset"
            data = Path(folder) / "data"
            result = subprocess.run(
                [sys.executable, str(PREPARE), "--forge", str(dataset), "--job-name", "forge-check",
                 "--bucket", "example-bucket", "--prefix", "switchup",
                 "--role-arn", "arn:aws:iam::000000000000:role/example", "--profile", "example"],
                capture_output=True, text=True, env={**os.environ, "SOVA_KIT_DATA_DIR": str(data)})
            self.assertEqual(result.returncode, 0, result.stderr)
            summary = json.loads(result.stdout)
            local = data / "runs" / "sagemaker" / "forge-check"
            payload = local / "payload"
            config = json.loads((payload / "manifest.json").read_text())
            self.assertEqual(sorted(config["files"]), ["drills.json", "forge-dataset.json", "forge-train.jsonl",
                                                       "forge-validation.jsonl", "forge_sft.py", "switchit.zip",
                                                       "worker.py"])
            for name, digest in config["files"].items():
                self.assertEqual(hashlib.sha256((payload / name).read_bytes()).hexdigest(), digest, name)
            self.assertEqual((payload / "forge-train.jsonl").read_bytes(), (dataset / "train.jsonl").read_bytes())
            self.assertEqual((payload / "forge_sft.py").read_bytes(), (RETRAINING / "forge_sft.py").read_bytes())
            self.assertEqual(config["training_method"], "forge-sft")
            self.assertEqual(config["dataset_digest"], manifest["dataset_digest"])
            self.assertNotIn("system_prompt", config)
            job = json.loads((local / "training-job.json").read_text())
            self.assertEqual(job["ResourceConfig"]["InstanceType"], "ml.g5.xlarge")
            self.assertEqual(job["StoppingCondition"]["MaxRuntimeInSeconds"], summary["runtime_minutes"] * 60)
            self.assertEqual(summary["training_examples"] + summary["validation_examples"], 5)
            self.assertEqual({t["Value"] for t in job["Tags"]}, {"SwitchUP", "forge-sft"})

    def test_prepare_forge_refuses_a_changed_dataset(self):
        with tempfile.TemporaryDirectory() as folder:
            state = make_state(folder)
            forge.build_dataset(state, CLAN)
            dataset = state / "forge" / bench.category_slug(CLAN) / "dataset"
            (dataset / "validation.jsonl").write_text("")
            result = subprocess.run(
                [sys.executable, str(PREPARE), "--forge", str(dataset), "--job-name", "forge-check",
                 "--bucket", "example-bucket", "--prefix", "switchup",
                 "--role-arn", "arn:aws:iam::000000000000:role/example", "--profile", "example"],
                capture_output=True, text=True, env={**os.environ, "SOVA_KIT_DATA_DIR": str(Path(folder) / "d")})
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("changed since the dataset was built", result.stderr)
            self.assertFalse((Path(folder) / "d").exists())


def load_prepare():
    """The reference runner's module, loaded as forge.load_prepare does (it is a job internal, not a package)."""
    spec = importlib.util.spec_from_file_location("switchup_lora_prepare_test", PREPARE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(PREPARE.is_file(), "needs the Sova-Kit checkout")
class PrepareAsFunctionTests(unittest.TestCase):
    """prepare.py stays a runnable job script, and is callable as prepare(...) too."""
    AWS = dict(bucket="example-bucket", prefix="switchup", role_arn="arn:aws:iam::000000000000:role/example",
               profile="example")

    def test_prepare_returns_the_summary_and_writes_only_under_data_root(self):
        with tempfile.TemporaryDirectory() as folder:
            state = make_state(folder)
            manifest = forge.build_dataset(state, CLAN)
            dataset = state / "forge" / bench.category_slug(CLAN) / "dataset"
            data = Path(folder) / "data"
            summary = load_prepare().prepare("forge-fn", forge=dataset, data_root=data, **self.AWS)
            self.assertEqual(summary["training_method"], "forge-sft")
            self.assertEqual(summary["training_examples"] + summary["validation_examples"], 5)
            self.assertEqual(summary["clan"], CLAN)
            local = data / "runs" / "sagemaker" / "forge-fn"
            self.assertIn(str(local / "launch.sh"), summary["launch"])
            config = json.loads((local / "payload" / "manifest.json").read_text())
            self.assertEqual(config["dataset_digest"], manifest["dataset_digest"])

    def test_prepare_refusals_raise_value_error_and_write_nothing(self):
        prepare = load_prepare()
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder) / "data"
            with self.assertRaisesRegex(ValueError, "job name must be lowercase"):
                prepare.prepare("Bad_Name", data_root=data, **self.AWS)
            with self.assertRaisesRegex(ValueError, "needs --forge DATASET_DIR with preference pairs"):
                prepare.prepare("x-check", method="dpo", data_root=data, **self.AWS)
            self.assertFalse(data.exists())


class ApiTests(unittest.TestCase):
    def test_api_build_dataset_and_training_plan(self):
        with tempfile.TemporaryDirectory() as folder:
            state = make_state(folder)
            built = api.build_dataset(CLAN, state_dir=state)
            self.assertGreater(built["leakage_check"]["holdout_trajectories"], 0)
            self.assertEqual(built["out"], str(state / "forge" / bench.category_slug(CLAN) / "dataset"))
            self.assertTrue((Path(built["out"]) / "train.jsonl").is_file())
            if PREPARE.is_file():
                planned = api.training_plan(CLAN, "sft", state_dir=state)
                self.assertFalse(planned["plan"]["launched"])
                self.assertTrue(planned["plan"]["runnable"])
                self.assertIsNone(planned["plan"]["runner"])
                self.assertTrue(Path(planned["plan_path"]).is_file())
                self.assertEqual(Path(planned["plan_path"]).name, "plan-sft.json")
                spec = json.loads(Path(planned["spec_path"]).read_text())
                self.assertIn("api.register_endpoint(", spec["output"]["then"])
                self.assertIn("api.evaluate_round(", spec["evaluation"]["from_anywhere"])
                self.assertNotIn("sova ", json.dumps(spec))

    def test_api_build_dataset_needs_trajectories(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ContractError, r"api\.build_trajectories\(\)"):
                api.build_dataset(CLAN, state_dir=folder)


class TemplateTokenizer:
    """A prefix-stable chat template over bytes, like Qwen's: enough to check label spans."""
    pad_token_id, eos_token_id = 0, 1

    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False):
        text = f"<tools>{json.dumps(tools)}</tools>" if tools else ""
        for message in messages:
            body = message.get("content") or ""
            for c in message.get("tool_calls") or []:
                body += "<tool_call>" + json.dumps({"name": c["function"]["name"],
                                                    "arguments": c["function"]["arguments"]}) + "</tool_call>"
            text += f"<|{message['role']}|>{body}<|end|>\n"
        return text + ("<|assistant|>" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False):
        return SimpleNamespace(input_ids=[byte + 2 for byte in text.encode()])

    def decode(self, ids, skip_special_tokens=True):
        return bytes(i - 2 for i in ids if i >= 2).decode()


@unittest.skipUnless((RETRAINING / "forge_sft.py").is_file(), "needs the Sova-Kit checkout")
class ForgeSftPureTests(unittest.TestCase):
    """The parts of forge_sft that need no torch: label spans, reply parsing and the paired gate."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(RETRAINING))
        import forge_sft
        cls.sft = forge_sft

    @classmethod
    def tearDownClass(cls):
        sys.path.remove(str(RETRAINING))

    def test_labels_cover_exactly_the_marked_assistant_turns(self):
        messages, targets = forge.conversation(TRAIN[0])
        tokenizer = TemplateTokenizer()
        ids, labels = self.sft.encode_example(tokenizer, {"messages": messages, "targets": targets}, [], 10_000)
        learned = tokenizer.decode([i for i, label in zip(ids, labels) if label != -100])
        self.assertEqual(learned.count("<|end|>"), 3)
        self.assertIn('<tool_call>{"name": "bash", "arguments": {"command": "pytest -q"}}</tool_call>', learned)
        self.assertIn("Fixed parse.py; the tests pass.", learned)
        self.assertNotIn("Fix the failing parser tests", learned)
        self.assertNotIn("1 failed", learned)
        self.assertEqual(tokenizer.decode(ids), tokenizer.apply_chat_template(self.sft.chat(messages)))
        cut = self.sft.encode_example(tokenizer, {"messages": messages, "targets": targets}, [], 20)
        self.assertIsNone(cut, "no marked turn fits in 20 tokens")

    def test_reply_parsing_matches_the_scorer(self):
        reply = self.sft.parse_reply('Running.<tool_call>{"name": "bash", "arguments": {"command": "pytest -q"}}'
                                     '</tool_call><tool_call>not json</tool_call>')
        self.assertEqual(reply, {"text": "Running.", "tool_calls": [{"name": "bash",
                                                                    "arguments": {"command": "pytest -q"}}]})
        expected = {"kind": "tool", "text": "", "tool_calls": [{"name": "bash", "arguments": {"command": "pytest -q"}}]}
        self.assertEqual(bench.score_action(expected, reply)["outcome"], "matched")

    def test_paired_gate_needs_a_gain_above_zero_over_enough_cases(self):
        def scored(score, same):
            return {"score": score, "same_action": same, "kind": "tool", "outcome": "partial"}
        base = {f"c{i}": scored(0.2, False) for i in range(12)}
        better = {f"c{i}": scored(0.8, True) for i in range(12)}
        gate = self.sft.paired_gate(base, better, "seed", 10)
        self.assertTrue(gate["candidate_passed_gate"])
        self.assertEqual(len(gate["repaired_case_ids"]), 12)
        self.assertFalse(self.sft.paired_gate(base, better, "seed", 20)["candidate_passed_gate"])
        mixed = {**better, "c0": scored(0.0, False), "c1": scored(0.0, False)}
        mixed.update({f"c{i}": scored(0.2, False) for i in range(2, 12)})
        self.assertFalse(self.sft.paired_gate(base, mixed, "seed", 10)["candidate_passed_gate"])


if __name__ == "__main__":
    unittest.main()
