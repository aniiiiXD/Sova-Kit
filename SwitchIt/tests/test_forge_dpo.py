"""Preference training (DPO): pair formatting, label spans, the loss by hand, the plan and a staged
bundle. Made-up kata and pairs in temp folders; no network, no AWS. Torch tests skip without torch."""
import hashlib
import importlib.util
import io
import json
import math
import os
from contextlib import redirect_stdout
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

from switchit import api, bench, forge
from switchit.contracts import ContractError, fingerprint
from switchit.storage import atomic_write_json, digest_file

KIT = Path(__file__).resolve().parents[2]
PREPARE = KIT / "SwitchUp" / "LoRA-Route" / "prepare.py"
RETRAINING = KIT / "SwitchUp" / "Retraining"
CLAN = "pytest + failing"
OTHER = "docs + markdown"
HAS_TORCH = importlib.util.find_spec("torch") is not None
AWS_FLAGS = ["--bucket", "example-bucket", "--prefix", "switchup",
             "--role-arn", "arn:aws:iam::000000000000:role/example", "--profile", "example"]


def call(name, arguments, call_id):
    return {"name": name, "arguments": arguments, "id": call_id}


def kata(trajectory_id, session, request, *, category=CLAN, command="pytest -q"):
    steps = [
        {"role": "system", "text": "You are a coding agent."},
        {"role": "user", "text": request},
        {"role": "assistant", "text": "Running the tests.", "model": "sensei-1",
         "tool_calls": [call("bash", {"command": command}, f"{trajectory_id}-a")]},
        {"role": "tool", "text": "1 failed: test_parse", "name": "bash", "tool_call_id": f"{trajectory_id}-a"},
        {"role": "assistant", "text": "Fixed parse.py; the tests pass.", "model": "sensei-1", "tool_calls": []},
    ]
    return {"trajectory_id": trajectory_id, "session_id": session, "first_request": request,
            "agent": "codex", "models": ["sensei-1"], "category": category,
            "split_group": f"g-{session}", "counts": {}, "steps": steps}


TRAIN = [kata(f"t{i}", f"s{i}", f"Fix failing test number {i}", command=f"pytest tests/test_{i}.py")
         for i in range(1, 6)] + [kata("d1", "s6", "Update the README", category=OTHER, command="cat README.md")]
HOLDOUT = [kata("h1", "s90", "Tests in test_money fail, please fix", command="pytest tests/test_money.py"),
           kata("h2", "s91", "Fix the flaky retry test", command="pytest tests/test_retry.py"),
           kata("h3", "s92", "Write docs for the API", category=OTHER, command="ls docs")]


def make_state(folder):
    state = Path(folder) / "state"
    (state / "trajectories").mkdir(parents=True)
    for name, rows in (("train", TRAIN), ("holdout", HOLDOUT)):
        (state / "trajectories" / f"{name}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    bench.build_from_file(state / "trajectories" / "holdout.jsonl", state / "bench", max_cases=20)
    return state


def made_up_pair(number, split="train"):
    prompt = [{"role": "system", "content": "You are a coding agent."},
              {"role": "user", "content": f"Fix failing test number {number}"}]
    return {"pair_id": f"p{number:04d}", "trajectory_id": f"t{number}", "group": f"g-s{number}", "split": split,
            "prompt": prompt,
            "chosen": {"role": "assistant", "content": "Running the tests.",
                       "tool_calls": [call("bash", {"command": f"pytest tests/test_{number}.py"}, f"c{number}")]},
            "rejected": {"role": "assistant", "content": "The tests are probably fine.", "tool_calls": []},
            "chosen_rollout": f"r{number}a", "rejected_rollout": f"r{number}b", "chosen_score": 1.0,
            "rejected_score": 0.0, "judged_by": "rules", "tokens_estimate": 40}


def make_bestofn_dataset(state, train_pairs, validation_pairs=2, with_pairs=True):
    """A forge dataset in the best-of-N folder with pairs.jsonl, laid out as 'forge bestofn' writes it."""
    out = forge.forge_dir(state, CLAN) / "bestofn" / "dataset"
    manifest = forge.build_dataset(state, CLAN, out_dir=out)
    if not with_pairs:
        return out, manifest
    pairs = ([made_up_pair(i) for i in range(train_pairs)]
             + [made_up_pair(1000 + i, "validation") for i in range(validation_pairs)])
    forge._write_jsonl(out / "pairs.jsonl", pairs)
    sides = ("train", "validation")
    manifest["files"]["pairs.jsonl"] = digest_file(out / "pairs.jsonl")
    manifest["counts"]["pairs"] = {side: sum(p["split"] == side for p in pairs) for side in sides}
    manifest["tokens"]["pairs"] = {side: sum(p["tokens_estimate"] for p in pairs if p["split"] == side)
                                   for side in sides}
    manifest["method"] = "bestofn"
    manifest["dataset_digest"] = fingerprint({key: manifest[key] for key in
                                              ("clan", "settings", "tools", "files", "kata")})
    atomic_write_json(out / "manifest.json", manifest)
    return out, manifest


def prepare(dataset, data, *extra):
    return subprocess.run([sys.executable, str(PREPARE), "--forge", str(dataset), *extra, *AWS_FLAGS],
                          capture_output=True, text=True, env={**os.environ, "SOVA_KIT_DATA_DIR": str(data)})


class TemplateTokenizer:
    """A prefix-stable chat template over bytes, like Qwen's: enough to check label spans."""
    pad_token_id, eos_token_id = 0, 1
    rerender = False

    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False):
        text = f"<tools>{json.dumps(tools)}</tools>" if tools else ""
        if self.rerender and not add_generation_prompt:
            text += "<|history|>"  # like a template that rewrites earlier turns once a reply is in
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


_ADDED_TO_PATH = []


def load_dpo():
    if str(RETRAINING) not in sys.path:
        sys.path.insert(0, str(RETRAINING))
        _ADDED_TO_PATH.append(str(RETRAINING))
    import forge_dpo
    return forge_dpo


def tearDownModule():
    for entry in _ADDED_TO_PATH:
        if entry in sys.path:
            sys.path.remove(entry)


# ---------------------------------------------------------------------------
# Pure Python: pairs, spans and the loss
# ---------------------------------------------------------------------------


@unittest.skipUnless((RETRAINING / "forge_dpo.py").is_file(), "needs the Sova-Kit checkout")
class PairEncodingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dpo = load_dpo()

    def test_pair_messages_share_the_prompt_and_end_in_one_assistant_message_each(self):
        pair = made_up_pair(3)
        chosen, rejected = self.dpo.pair_messages(pair)
        self.assertEqual(chosen[:-1], pair["prompt"])
        self.assertEqual(rejected[:-1], pair["prompt"])
        self.assertEqual((chosen[-1], rejected[-1]), (pair["chosen"], pair["rejected"]))
        self.assertEqual(len(pair["prompt"]), 2, "the prompt is not changed in place")
        broken = {**pair, "rejected": {"role": "user", "content": "hi"}}
        with self.assertRaisesRegex(ContractError, "one assistant message on each side"):
            self.dpo.pair_messages(broken)
        with self.assertRaisesRegex(ContractError, "no prompt"):
            self.dpo.pair_messages({**pair, "prompt": []})

    def test_only_the_final_reply_is_labelled_and_the_prompt_is_masked(self):
        tokenizer = TemplateTokenizer()
        pair = made_up_pair(3)
        (ids, labels), (r_ids, r_labels) = self.dpo.encode_pair(tokenizer, pair, [], 10_000)
        learned = tokenizer.decode([i for i, label in zip(ids, labels) if label != -100])
        self.assertEqual(learned, 'Running the tests.<tool_call>{"name": "bash", "arguments": '
                                  '{"command": "pytest tests/test_3.py"}}</tool_call><|end|>\n')
        self.assertEqual(tokenizer.decode([i for i, label in zip(r_ids, r_labels) if label != -100]),
                         "The tests are probably fine.<|end|>\n")
        chosen_messages, _ = self.dpo.pair_messages(pair)
        self.assertEqual(tokenizer.decode(ids), tokenizer.apply_chat_template(self.dpo.forge_sft.chat(chosen_messages)))
        masked = [i for i, label in zip(ids, labels) if label == -100]
        self.assertEqual(tokenizer.decode(masked), tokenizer.apply_chat_template(
            self.dpo.forge_sft.chat(pair["prompt"]), add_generation_prompt=True))
        self.assertEqual(ids[:len(masked)], r_ids[:len(masked)], "both sides share the prompt tokens")
        first = next(i for i, label in enumerate(labels) if label != -100)
        self.assertTrue(all(label == -100 for label in labels[:first]))
        self.assertTrue(all(label != -100 for label in labels[first:]))

    def test_rerendered_history_or_a_side_that_does_not_fit_gives_none(self):
        pair = made_up_pair(3)
        rerendering = TemplateTokenizer()
        rerendering.rerender = True
        self.assertIsNone(self.dpo.encode_pair(rerendering, pair, [], 10_000))
        tokenizer = TemplateTokenizer()
        (ids, _), (r_ids, _) = self.dpo.encode_pair(tokenizer, pair, [], 10_000)
        self.assertLess(len(r_ids), len(ids))
        self.assertIsNone(self.dpo.encode_pair(tokenizer, pair, [], len(ids) - 1),
                          "a pair is learned whole or not at all: nothing is cut")
        self.assertIsNotNone(self.dpo.encode_pair(tokenizer, pair, [], len(ids)))
        encoded, skipped = self.dpo.encode_all(tokenizer, [pair, made_up_pair(10)], [], len(ids))
        self.assertEqual((len(encoded), skipped), (1, 1), "number 10 makes the second pair longer")


@unittest.skipUnless((RETRAINING / "forge_dpo.py").is_file(), "needs the Sova-Kit checkout")
class LossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dpo = load_dpo()

    def test_sequence_logprob_by_hand(self):
        rows = [[0.0, 0.0], [math.log(3), 0.0], [0.0, 0.0]]
        # row 0 predicts token 1: p(0) = 1/2; row 1 predicts token 2: p(1) = 1 / (3 + 1)
        self.assertAlmostEqual(self.dpo.sequence_logprob_reference(rows, [-100, 0, 1]), math.log(1 / 8))
        self.assertAlmostEqual(self.dpo.sequence_logprob_reference(rows, [-100, -100, 1]), math.log(1 / 4))
        self.assertEqual(self.dpo.sequence_logprob_reference(rows, [-100, -100, -100]), 0)
        big = [[1000.0, 0.0], [0.0, 1000.0], [0.0, 0.0]]
        self.assertAlmostEqual(self.dpo.sequence_logprob_reference(big, [-100, 1, 0]), -2000.0)

    def test_equal_margins_give_log_two(self):
        loss = self.dpo.dpo_loss_reference
        self.assertAlmostEqual(loss(-5.0, -7.0, -5.0, -7.0, 0.1), math.log(2))
        self.assertAlmostEqual(loss(-4.0, -6.0, -5.0, -7.0, 0.5), math.log(2), msg="both sides moved by +1")

    def test_known_margin_and_beta(self):
        # beta * ((-10 - -12) - (-20 - -18)) = 0.5 * (2 + 2) = 2, so the loss is -log(sigmoid(2)) = log(1 + e^-2)
        self.assertAlmostEqual(self.dpo.reward_margin(-10.0, -20.0, -12.0, -18.0, 0.5), 2.0)
        self.assertAlmostEqual(self.dpo.dpo_loss_reference(-10.0, -20.0, -12.0, -18.0, 0.5), 0.1269280110429725)

    def test_swapping_chosen_and_rejected_differs_by_the_margin(self):
        loss = self.dpo.dpo_loss_reference
        args = (-10.0, -20.0, -12.0, -18.0, 0.5)
        swapped = (-20.0, -10.0, -18.0, -12.0, 0.5)
        self.assertAlmostEqual(self.dpo.reward_margin(*swapped), -2.0)
        # softplus(z) - softplus(-z) = z
        self.assertAlmostEqual(loss(*swapped) - loss(*args), 2.0)
        self.assertAlmostEqual(loss(*swapped), 2.1269280110429727)

    def test_large_margins_stay_finite(self):
        loss = self.dpo.dpo_loss_reference
        self.assertEqual(loss(0.0, -1e6, 0.0, 0.0, 1.0), 0.0)
        self.assertAlmostEqual(loss(-1e6, 0.0, 0.0, 0.0, 1.0), 1e6)
        for value in (loss(0.0, -1e308, 0.0, 0.0, 1.0), loss(-1e300, 0.0, 0.0, 0.0, 1.0)):
            self.assertTrue(math.isfinite(value))

    def test_preference_summary(self):
        reference = [(-10.0, -10.0), (-10.0, -10.0)]
        policy = [(-9.0, -11.0), (-12.0, -10.0)]
        summary = self.dpo.preference_summary(policy, reference, 0.5)
        self.assertEqual(summary["pairs"], 2)
        self.assertEqual(summary["mean_reward_margin"], 0.0)  # +1 and -1
        self.assertEqual((summary["reward_accuracy"], summary["prefers_chosen"]), (0.5, 0.5))
        self.assertAlmostEqual(summary["mean_loss"], round((math.log1p(math.exp(-1)) + math.log1p(math.exp(1))) / 2, 4))
        before = self.dpo.preference_summary(reference, reference, 0.5)
        self.assertEqual((before["mean_loss"], before["mean_reward_margin"]), (round(math.log(2), 4), 0.0))
        self.assertIsNone(self.dpo.preference_summary([], [], 0.5)["mean_loss"])


# ---------------------------------------------------------------------------
# Plan and bundle
# ---------------------------------------------------------------------------


@unittest.skipUnless(PREPARE.is_file(), "needs the Sova-Kit checkout")
class PlanTests(unittest.TestCase):
    def test_dpo_is_a_method(self):
        self.assertIn("dpo", forge.METHODS)
        self.assertEqual(forge.MIN_DPO_PAIRS, 20)

    def test_not_runnable_without_a_bestofn_dataset_or_enough_pairs(self):
        with tempfile.TemporaryDirectory() as folder:
            state = make_state(folder)
            plan = forge.build_plan(state, CLAN, "dpo", runner="sagemaker")
            self.assertFalse(plan["runnable"])
            self.assertFalse(plan["launched"])
            self.assertIsNone(plan["runner"])  # nothing to stage yet, so no runner command either
            self.assertIn("api.best_of_n(category, student)", plan["requires"][0])
            self.assertEqual(plan["pairs"], {"train": 0, "validation": 0})
            make_bestofn_dataset(state, forge.MIN_DPO_PAIRS - 1)
            plan = forge.build_plan(state, CLAN, "dpo")
            self.assertFalse(plan["runnable"])
            self.assertEqual(plan["pairs"]["train"], forge.MIN_DPO_PAIRS - 1)
            self.assertIn("(this one has 19)", plan["requires"][0])
            sft_folder = forge.forge_dir(state, CLAN) / "sft-elsewhere"
            forge.build_dataset(state, CLAN, out_dir=sft_folder)
            plan = forge.build_plan(state, CLAN, "dpo", dataset_dir=sft_folder)
            self.assertFalse(plan["runnable"], "a dataset without pairs.jsonl")

    def test_runnable_plan_mirrors_sft(self):
        with tempfile.TemporaryDirectory() as folder:
            state = make_state(folder)
            out, manifest = make_bestofn_dataset(state, 24, 3)
            plan = forge.build_plan(state, CLAN, "dpo", runner="sagemaker")
            runner = plan["runner"]
            self.assertTrue(plan["runnable"])
            self.assertFalse(plan["launched"])
            self.assertEqual(plan["training_method"], "forge-dpo")
            self.assertEqual((runner["instance"], runner["rate_usd_per_hour"]), ("ml.g5.xlarge", 1.408))
            self.assertEqual(plan["pairs"], {"train": 24, "validation": 3})
            self.assertIn(f"{PREPARE} --forge {out.resolve()} --method dpo --job-name forge-dpo-", runner["command"])
            self.assertIn('--bucket "$SAGEMAKER_BUCKET"', runner["command"])
            drills = len(forge.resolve_clan(state, CLAN)[2]["cases"])
            expected = forge.estimate_seconds(24 * 40 * 3, 3 * 40 * 3, drills, epochs=2)
            self.assertEqual(plan["estimate_seconds"], expected)
            self.assertEqual(plan["runtime_cap_seconds"], forge.runtime_cap(expected["total"]))
            self.assertEqual(runner["cost_at_cap_usd"], round(1.408 * plan["runtime_cap_seconds"] / 3600, 3))
            self.assertEqual(runner["expected_cost_usd"], round(1.408 * expected["total"] / 3600, 3))
            self.assertEqual(plan["dataset"]["digest"], manifest["dataset_digest"])
            self.assertEqual(plan["assumptions"]["dpo_compute_factor"], 3)
            self.assertIn("guesses", plan["assumptions"]["status"])
            self.assertIn("paired replay", plan["gate"])

    def test_plan_refuses_a_changed_pairs_file(self):
        with tempfile.TemporaryDirectory() as folder:
            state = make_state(folder)
            out, _ = make_bestofn_dataset(state, 24)
            (out / "pairs.jsonl").write_text("")
            with self.assertRaisesRegex(ContractError, "changed since the dataset was built"):
                forge.build_plan(state, CLAN, "dpo")

    def test_api_training_plan_method_dpo(self):
        with tempfile.TemporaryDirectory() as folder:
            state = make_state(folder)
            make_bestofn_dataset(state, 24)
            planned = api.training_plan(CLAN, "dpo", state_dir=state, runner="sagemaker")
            plan = planned["plan"]
            self.assertTrue(plan["runnable"])
            self.assertFalse(plan["launched"])
            self.assertIn("--method dpo", plan["runner"]["command"])
            self.assertEqual(Path(planned["spec_path"]).name, "spec-dpo.json")
            self.assertIn(f"--forge {Path(planned['spec_path']).resolve()} ", plan["runner"]["command"])  # stages the spec
            saved = json.loads(Path(planned["plan_path"]).read_text())
            self.assertEqual(saved["training_method"], "forge-dpo")
            self.assertEqual(Path(planned["plan_path"]), forge.forge_dir(state, CLAN) / "plan-dpo.json")


@unittest.skipUnless(PREPARE.is_file(), "needs the Sova-Kit checkout")
class BundleTests(unittest.TestCase):
    def test_prepare_dpo_stages_pairs_both_trainers_and_the_config(self):
        with tempfile.TemporaryDirectory() as folder:
            state = make_state(folder)
            out, manifest = make_bestofn_dataset(state, 24, 3)
            plan = forge.build_plan(state, CLAN, "dpo")
            data = Path(folder) / "data"
            result = prepare(out, data, "--method", "dpo", "--job-name", "forge-dpo-check")
            self.assertEqual(result.returncode, 0, result.stderr)
            summary = json.loads(result.stdout)
            local = data / "runs" / "sagemaker" / "forge-dpo-check"
            payload = local / "payload"
            config = json.loads((payload / "manifest.json").read_text())
            self.assertEqual(sorted(config["files"]), ["drills.json", "forge-dataset.json", "forge-pairs.jsonl",
                                                       "forge_dpo.py", "forge_sft.py", "switchit.zip", "worker.py"])
            for name, digest in config["files"].items():
                self.assertEqual(hashlib.sha256((payload / name).read_bytes()).hexdigest(), digest, name)
            self.assertEqual((payload / "forge-pairs.jsonl").read_bytes(), (out / "pairs.jsonl").read_bytes())
            for name in ("forge_dpo.py", "forge_sft.py", "worker.py"):
                self.assertEqual((payload / name).read_bytes(), (RETRAINING / name).read_bytes())
            self.assertEqual({key: config[key] for key in ("training_method", "beta", "epochs", "learning_rate",
                                                           "batch_size")},
                             {"training_method": "forge-dpo", "beta": 0.1, "epochs": 2, "learning_rate": 5e-05,
                              "batch_size": 1})
            self.assertEqual((config["clan"], config["dataset_digest"]), (CLAN, manifest["dataset_digest"]))
            for key in ("drills_digest", "max_context_tokens", "replay_tokens", "replay_context_tokens",
                        "min_gate_cases"):
                self.assertIn(key, config)
            self.assertNotIn("system_prompt", config)
            job = json.loads((local / "training-job.json").read_text())
            self.assertEqual({t["Value"] for t in job["Tags"]}, {"SwitchUP", "forge-dpo"})
            self.assertEqual(job["StoppingCondition"]["MaxRuntimeInSeconds"], plan["runtime_cap_seconds"])
            self.assertEqual((summary["training_pairs"], summary["validation_pairs"]), (24, 3))
            self.assertEqual(summary["training_method"], "forge-dpo")

    def test_prepare_dpo_refusals_write_nothing(self):
        with tempfile.TemporaryDirectory() as folder:
            state = make_state(folder)
            out, _ = make_bestofn_dataset(state, 5)
            data = Path(folder) / "data"
            result = prepare(out, data, "--method", "dpo", "--job-name", "forge-dpo-check")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("at least 20 train preference pairs", result.stderr)
            result = subprocess.run([sys.executable, str(PREPARE), "--method", "dpo", "--job-name", "x-check",
                                     *AWS_FLAGS], capture_output=True, text=True,
                                    env={**os.environ, "SOVA_KIT_DATA_DIR": str(data)})
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("--method dpo needs --forge", result.stderr)
            self.assertFalse(data.exists())

    def test_prepare_sft_is_unchanged_by_default(self):
        with tempfile.TemporaryDirectory() as folder:
            state = make_state(folder)
            out, _ = make_bestofn_dataset(state, 24)
            data = Path(folder) / "data"
            result = prepare(out, data, "--job-name", "forge-sft-check")
            self.assertEqual(result.returncode, 0, result.stderr)
            config = json.loads((data / "runs" / "sagemaker" / "forge-sft-check" / "payload" / "manifest.json")
                                .read_text())
            self.assertEqual(config["training_method"], "forge-sft")
            self.assertNotIn("forge_dpo.py", config["files"])
            self.assertNotIn("beta", config)


# ---------------------------------------------------------------------------
# Torch (skipped where torch is not installed)
# ---------------------------------------------------------------------------


def tiny_model(vocab=260, width=8, rank=2, seed=0):
    """A one-layer stand-in for a causal LM, with one LoRA layer that has the worker's switch."""
    import torch

    torch.manual_seed(seed)

    class Adapter(torch.nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base, self.enabled, self.use_reference = base, True, False
            self.lora_A = torch.nn.Linear(width, rank, bias=False)
            self.lora_B = torch.nn.Linear(rank, width, bias=False)
            torch.nn.init.zeros_(self.lora_B.weight)

        def forward(self, inputs):
            output = self.base(inputs)
            return output + self.lora_B(self.lora_A(inputs)) * 2.0 if self.enabled else output

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(vocab, width)
            self.proj = torch.nn.Linear(width, width)
            self.head = torch.nn.Linear(width, vocab)

        @property
        def device(self):
            return self.head.weight.device

        def forward(self, input_ids, use_cache=False):
            return SimpleNamespace(logits=self.head(torch.tanh(self.proj(self.embed(input_ids)))))

    model = Model()
    model.requires_grad_(False)
    model.proj = Adapter(model.proj)
    return model, {"proj": model.proj}


@unittest.skipUnless(HAS_TORCH and (RETRAINING / "forge_dpo.py").is_file(), "needs torch")
class TorchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dpo = load_dpo()

    def test_torch_loss_and_logprob_equal_the_reference(self):
        import torch
        rng = random.Random(7)
        for _ in range(20):
            values = [rng.uniform(-50, 0) for _ in range(4)]
            beta = rng.choice([0.05, 0.1, 0.5, 2.0])
            expected = self.dpo.dpo_loss_reference(*values, beta)
            got = self.dpo.dpo_loss(*[torch.tensor(v, dtype=torch.float64) for v in values], beta).item()
            self.assertAlmostEqual(got, expected, places=9)
        logits = [[rng.uniform(-5, 5) for _ in range(6)] for _ in range(5)]
        labels = [-100, -100, 3, 0, 5]
        got = self.dpo.logprob_from_logits(torch.tensor(logits, dtype=torch.float64), labels).item()
        self.assertAlmostEqual(got, self.dpo.sequence_logprob_reference(logits, labels), places=5)

    def test_one_small_step_lowers_the_loss_and_lora_off_is_the_reference(self):
        model, adapters = tiny_model()
        tokenizer = TemplateTokenizer()
        encoded, skipped = self.dpo.encode_all(tokenizer, [made_up_pair(3)], [], 10_000)
        self.assertEqual(skipped, 0)
        reference = self.dpo.logprobs(model, adapters, encoded, False)
        self.assertEqual(self.dpo.logprobs(model, adapters, encoded, True), reference,
                         "a zero adapter is the reference")
        before = self.dpo.preference_summary(reference, reference, 0.1)["mean_loss"]
        self.assertAlmostEqual(before, round(math.log(2), 4))
        frozen = {name: p.detach().clone() for name, p in model.named_parameters() if not p.requires_grad}
        config = {"beta": 0.1, "batch_size": 1, "learning_rate": 1e-2, "seed": 1, "epochs": 1}
        with redirect_stdout(io.StringIO()):
            losses, held = self.dpo.train(model, adapters, encoded, reference, [], [], config)
        self.assertEqual(held, [None])
        self.assertAlmostEqual(losses[0], math.log(2), places=5)
        (pc, pr), = self.dpo.logprobs(model, adapters, encoded, True)
        (rc, rr), = reference
        self.assertGreater(self.dpo.reward_margin(pc, pr, rc, rr, 0.1), 0)
        self.assertLess(self.dpo.dpo_loss_reference(pc, pr, rc, rr, 0.1), math.log(2))
        self.assertEqual(self.dpo.logprobs(model, adapters, encoded, False), reference,
                         "with the adapter off the trained model is the reference")
        for name, p in model.named_parameters():
            if name in frozen:
                self.assertTrue(bool((p == frozen[name]).all()), name)


if __name__ == "__main__":
    unittest.main()
