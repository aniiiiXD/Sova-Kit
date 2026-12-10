"""Best-of-N: a scripted student tries made-up train kata N times; winners, pairs, resume, the spend
cap, the Verifier path and the command. Offline, in temp folders; no network, no real sessions."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from switchit import api, bench, bestofn, forge, shinpan, verifier
from switchit.contracts import ContractError

KIT = Path(__file__).resolve().parents[2]
PREPARE = KIT / "SwitchUp" / "LoRA-Route" / "prepare.py"
CLAN = "pytest + failing"
OTHER = "docs + markdown"
SEED = "switchit"
FINAL = "Fixed parse.py; the tests pass."


def call(name, arguments, call_id):
    return {"name": name, "arguments": arguments, "id": call_id}


def kata(trajectory_id, session, request, *, category=CLAN, command="pytest -q"):
    """User asks; the model runs the tests, edits a file, looks at the diff and replies."""
    steps = [{"role": "system", "text": "You are a coding agent."}, {"role": "user", "text": request}]
    for number, (name, arguments, result) in enumerate((
            ("bash", {"command": command}, "1 failed: test_parse"),
            ("edit", {"path": "parse.py", "old": "x", "new": "y"}, "edited"),
            ("bash", {"command": "git diff --stat"}, "1 file changed"))):
        steps.append({"role": "assistant", "text": "", "model": "sensei-1",
                      "tool_calls": [call(name, arguments, f"{trajectory_id}-{number}")]})
        steps.append({"role": "tool", "text": result, "name": name, "tool_call_id": f"{trajectory_id}-{number}"})
    steps.append({"role": "assistant", "text": FINAL, "model": "sensei-1", "tool_calls": []})
    return {"trajectory_id": trajectory_id, "session_id": session, "first_request": request, "agent": "codex",
            "models": ["sensei-1"], "category": category, "split_group": f"g-{session}", "counts": {},
            "steps": steps}


TRAIN = [
    kata("ta", "s1", "Fix the failing parser tests"),
    kata("tb", "s2", "The date tests fail, fix them"),
    kata("tc", "s3", "Make the CI green again"),
    kata("td", "s4", "Repair the broken import tests"),
    kata("d1", "s6", "Update the README", category=OTHER, command="cat README.md"),
]
HOLDOUT = [
    kata("h1", "s90", "Tests in test_money fail, please fix", command="pytest tests/test_money.py"),
    kata("h2", "s91", "Fix the flaky retry test", command="pytest tests/test_retry.py"),
    kata("h3", "s92", "Write docs for the API", category=OTHER, command="ls docs"),
]

BASH = {"tool_calls": [{"name": "bash", "arguments": {"command": "pytest -q"}}]}
EDIT = {"tool_calls": [{"name": "edit", "arguments": {"path": "parse.py", "old": "x", "new": "y"}}]}
DIFF = {"tool_calls": [{"name": "bash", "arguments": {"command": "git diff --stat"}}]}
WEB = {"tool_calls": [{"name": "web_search", "arguments": {"query": "python parse error"}}]}
SCRIPTS = {
    "good": [BASH, EDIT, DIFF, {"text": FINAL}],
    "slow": [BASH, BASH, EDIT, DIFF, {"text": FINAL}],          # a repeated call: still on-script
    "offscript": [BASH, WEB, EDIT, DIFF, {"text": FINAL}],      # succeeds, but one call had no result
    "bad": [{"text": "I cannot fix this."}],
    "late": [BASH, {"text": "Gave up after the tests."}],
    "error": [{"error": "HTTP 503 from the provider"}],
}


class Policy:
    """A scripted student: which script an attempt plays is chosen by the seed it is sent."""

    bounds_output = True  # honours request["max_tokens"], as the real provider adapters do

    def __init__(self, plans=None, default="good", usage=None):
        self.plans = {bestofn.attempt_seed(SEED, kata_id, k): name for (kata_id, k), name in (plans or {}).items()}
        self.default = default
        self.requests = []
        self.usage = usage or {"input_tokens": 1000, "output_tokens": 50, "basis": "recorded"}

    def replay(self, request, case=None):
        self.requests.append(copy.deepcopy(request))
        turn = int(case["case_id"].rsplit(":", 1)[1])
        script = SCRIPTS[self.plans.get(request.get("seed"), self.default)]
        return {"text": "", "tool_calls": [], "error": None, "usage": self.usage, **script[min(turn, len(script) - 1)]}


def student(adapter, provider="mock", model="student-1"):
    return {"id": f"{provider}:{model}", "provider": provider, "model": model, "adapter": adapter}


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


def folder_of(state):
    return bestofn.bestofn_dir(state, CLAN)


def dataset(state):
    return folder_of(state) / "dataset"


def assistant_indexes(messages):
    return [i for i, m in enumerate(messages) if m["role"] == "assistant"]


class RefusalTests(unittest.TestCase):
    def test_a_leak_refuses_before_a_single_student_call(self):
        leaky = TRAIN + [kata("tx", "s90", "Something else entirely")]  # shares a sealed session
        with tempfile.TemporaryDirectory() as folder:
            state = make_state(folder, train=leaky)
            policy = Policy()
            with self.assertRaisesRegex(ContractError, "forge refused: 1 train kata .*no student was asked"):
                bestofn.build(state, CLAN, student(policy), n=2)
            self.assertEqual(policy.requests, [])
            self.assertFalse(folder_of(state).exists())

    def test_a_live_student_needs_a_price_and_a_cap(self):
        with tempfile.TemporaryDirectory() as folder:
            state = make_state(folder)
            policy = Policy()
            live = student(policy, provider="fireworks", model="student-model")
            with self.assertRaisesRegex(ContractError, "no price"):
                bestofn.build(state, CLAN, live, max_usd=1.0)
            with self.assertRaisesRegex(ContractError, "give max_usd"):
                bestofn.build(state, CLAN, live, prices={"student-model": {"input": 1.0, "output": 1.0}})
            judge = shinpan.LLMJudge(Policy(), "llm:fireworks:judge-model/r1", remote=True)
            with self.assertRaisesRegex(ContractError, "judge .* no price"):
                bestofn.build(state, CLAN, student(policy), judge=judge, max_usd=1.0)
            self.assertEqual(policy.requests, [])

    def test_the_sealed_kata_and_other_clans_are_never_played(self):
        with tempfile.TemporaryDirectory() as folder:
            state = make_state(folder)
            policy = Policy()
            bestofn.build(state, CLAN, student(policy), n=2)
            asked = {m["content"] for request in policy.requests for m in request["messages"] if m["role"] == "user"}
            self.assertEqual(asked, {row["first_request"] for row in TRAIN if row["category"] == CLAN})
            played = {line["kata_id"] for line in read_jsonl(folder_of(state) / bestofn.ATTEMPTS_FILE)}
            self.assertEqual(played, {"ta", "tb", "tc", "td"})


class WinnerAndPairTests(unittest.TestCase):
    PLANS = {("ta", 0): "bad", ("ta", 1): "slow", ("ta", 2): "good", ("ta", 3): "late",
             ("tb", 0): "slow", ("tb", 1): "slow", ("tb", 2): "slow", ("tb", 3): "slow",
             ("tc", 0): "bad", ("tc", 1): "bad", ("tc", 2): "late", ("tc", 3): "bad",
             ("td", 0): "offscript", ("td", 1): "bad", ("td", 2): "offscript", ("td", 3): "bad"}

    def run_build(self, folder, **options):
        state = make_state(folder)
        policy = Policy(self.PLANS)
        report = bestofn.build(state, CLAN, student(policy), n=4, **options)
        return state, policy, report

    def test_winners_are_chosen_by_score_then_turns_then_k_and_only_clean(self):
        with tempfile.TemporaryDirectory() as folder:
            state, _, report = self.run_build(folder)
            manifest = report["manifest"]
            examples = {row["trajectory_id"]: row for name in ("train", "validation")
                        for row in read_jsonl(dataset(state) / f"{name}.jsonl")}
            self.assertEqual(set(examples), {"ta", "tb"})
            attempts = bestofn.read_attempts(folder_of(state) / bestofn.ATTEMPTS_FILE).values()
            by = {(line["kata_id"], line["k"]): line for line in attempts}
            self.assertEqual(len(by), 16)
            # ta: the good attempt (4 turns) beats the slow one (5 turns); both scored 1.0
            ta = examples["ta"]
            self.assertEqual(len(assistant_indexes(ta["messages"])), 4)
            self.assertEqual(ta["targets"], assistant_indexes(ta["messages"]))
            self.assertEqual(ta["messages"], by[("ta", 2)]["transcript"])
            # tb: four identical attempts are one attempt; the lowest k wins
            self.assertEqual(len({by[("tb", k)]["rollout_id"] for k in range(4)}), 1)
            self.assertEqual(examples["tb"]["example_id"][0], "b")
            status = {entry["trajectory_id"]: entry["status"] for entry in manifest["kata"]}
            self.assertEqual(status, {"ta": "used", "tb": "used", "tc": "no_winner", "td": "only_unclean_wins"})
            block = manifest["bestofn"]
            self.assertEqual((block["kata_run"], block["kata_won"], block["n"], block["judge"]),
                             (4, 2, 4, "rules/v1"))
            self.assertEqual(block["attempts"], 4 + 1 + 2 + 2)  # distinct rollouts per kata
            self.assertEqual(block["unclean_wins"], 1)
            self.assertEqual(manifest["method"], "bestofn")
            self.assertEqual(manifest["spend"], {"usd": 0.0, "cap_usd": None, "calls": 0, "basis": "none"})

    def test_pairs_start_where_the_winner_and_a_failure_part(self):
        with tempfile.TemporaryDirectory() as folder:
            state, _, report = self.run_build(folder)
            pairs = read_jsonl(dataset(state) / bestofn.PAIRS_FILE)
            self.assertEqual({pair["trajectory_id"] for pair in pairs}, {"ta"})  # tb has no failure, tc no winner
            attempts = {(line["kata_id"], line["k"]): line
                        for line in bestofn.read_attempts(folder_of(state) / bestofn.ATTEMPTS_FILE).values()}
            winner = attempts[("ta", 2)]["transcript"]
            self.assertEqual(len(pairs), 2)
            for pair in pairs:
                prefix = len(pair["prompt"])
                self.assertEqual(pair["prompt"], winner[:prefix])
                self.assertEqual(pair["chosen"], winner[prefix])
                self.assertEqual((pair["chosen"]["role"], pair["rejected"]["role"]), ("assistant", "assistant"))
                self.assertNotEqual(pair["chosen"], pair["rejected"])
                self.assertEqual(pair["chosen_rollout"], attempts[("ta", 2)]["rollout_id"])
                self.assertEqual(pair["judged_by"], "rules/v1")
                self.assertGreater(pair["chosen_score"], pair["rejected_score"])
                self.assertIn(pair["split"], ("train", "validation"))
                self.assertEqual(set(pair), {"pair_id", "trajectory_id", "group", "split", "prompt", "chosen",
                                             "rejected", "chosen_rollout", "rejected_rollout", "chosen_score",
                                             "rejected_score", "judged_by", "tokens_estimate"})
            early, late = sorted(pairs, key=lambda pair: len(pair["prompt"]))
            self.assertEqual([m["role"] for m in early["prompt"]], ["system", "user"])
            self.assertEqual(early["rejected"]["content"], "I cannot fix this.")
            self.assertEqual([m["role"] for m in late["prompt"]], ["system", "user", "assistant", "tool"])
            self.assertEqual(late["rejected"]["content"], "Gave up after the tests.")
            manifest = report["manifest"]
            self.assertEqual(sum(manifest["counts"]["pairs"].values()), 2)
            self.assertEqual(sum(manifest["tokens"]["pairs"].values()), sum(p["tokens_estimate"] for p in pairs))
            self.assertIn("pairs.jsonl", manifest["files"])

    def test_pairs_per_kata_caps_the_pairs(self):
        with tempfile.TemporaryDirectory() as folder:
            state, _, report = self.run_build(folder, pairs_per_kata=1)
            self.assertEqual(len(read_jsonl(dataset(state) / bestofn.PAIRS_FILE)), 1)
            self.assertEqual(report["manifest"]["bestofn"]["pairs"], 1)

    def test_an_all_fail_clan_writes_nothing(self):
        with tempfile.TemporaryDirectory() as folder:
            state = make_state(folder)
            with self.assertRaisesRegex(ContractError, "no clean winning attempt"):
                bestofn.build(state, CLAN, student(Policy(default="bad")), n=2)
            self.assertFalse(dataset(state).exists())
            self.assertEqual(len(read_jsonl(folder_of(state) / bestofn.ATTEMPTS_FILE)), 8)

    def test_identical_attempts_give_an_empty_pairs_file(self):
        with tempfile.TemporaryDirectory() as folder:
            state = make_state(folder)
            report = bestofn.build(state, CLAN, student(Policy()), n=3)
            self.assertEqual((dataset(state) / bestofn.PAIRS_FILE).read_text(), "")
            self.assertEqual(report["manifest"]["bestofn"]["attempts"], 4)

    def test_common_prefix(self):
        a = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "a"}]
        self.assertEqual(bestofn.common_prefix(a, a[:1] + [{"role": "assistant", "content": "b"}]), 1)
        self.assertEqual(bestofn.common_prefix(a, a), 2)


class ManifestTests(unittest.TestCase):
    def test_the_dataset_loads_like_a_forge_dataset_and_has_every_forge_key(self):
        with tempfile.TemporaryDirectory() as folder:
            state = make_state(folder)
            manifest = bestofn.build(state, CLAN, student(Policy({("ta", 1): "bad"})), n=2)["manifest"]
            loaded = forge.load_dataset(dataset(state))
            self.assertEqual(loaded["dataset_digest"], manifest["dataset_digest"])
            forge.check_drills(loaded)
            sft = forge.build_dataset(state, CLAN)
            self.assertLessEqual(set(sft), set(manifest))
            for block in ("counts", "tokens", "settings", "leakage_check", "sources"):
                self.assertLessEqual(set(sft[block]), set(manifest[block]), block)
            self.assertEqual(set(manifest["spend"]), {"usd", "cap_usd", "calls", "basis"})
            for name in ("student", "n", "judge", "temperature", "kata_run", "kata_won", "attempts", "pairs"):
                self.assertIn(name, manifest["bestofn"])
            for row in read_jsonl(dataset(state) / "train.jsonl") + read_jsonl(dataset(state) / "validation.jsonl"):
                self.assertEqual(set(row), {"example_id", "trajectory_id", "session_id", "group", "messages",
                                            "targets", "tokens_estimate"})
                self.assertLessEqual(row["tokens_estimate"], 4096)
            plan = forge.build_plan(state, CLAN, "sft", dataset_dir=dataset(state))
            self.assertTrue(plan["runnable"])
            self.assertEqual(plan["dataset"]["digest"], manifest["dataset_digest"])

    @unittest.skipUnless(PREPARE.is_file(), "needs the Sova-Kit checkout")
    def test_the_bundle_builder_takes_it_and_calls_no_aws(self):
        with tempfile.TemporaryDirectory() as folder:
            state = make_state(folder)
            manifest = bestofn.build(state, CLAN, student(Policy()), n=1)["manifest"]
            data = Path(folder) / "data"
            result = subprocess.run(
                [sys.executable, str(PREPARE), "--forge", str(dataset(state)), "--job-name", "bestofn-check",
                 "--bucket", "example-bucket", "--prefix", "switchup",
                 "--role-arn", "arn:aws:iam::000000000000:role/example", "--profile", "example"],
                capture_output=True, text=True, env={**os.environ, "SOVA_KIT_DATA_DIR": str(data)})
            self.assertEqual(result.returncode, 0, result.stderr)
            config = json.loads((data / "runs" / "sagemaker" / "bestofn-check" / "payload" / "manifest.json").read_text())
            self.assertEqual(config["dataset_digest"], manifest["dataset_digest"])
            self.assertEqual(config["training_method"], "forge-sft")

    def test_secrets_in_attempts_are_scrubbed_from_the_dataset(self):
        secret = "sk-ant-api03-" + "A" * 40
        leaky = dict(SCRIPTS["good"][-1], text=f"Fixed it. Key was {secret}")
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(SCRIPTS, {"good": SCRIPTS["good"][:-1] + [leaky]}):
            state = make_state(folder)
            manifest = bestofn.build(state, CLAN, student(Policy()), n=1)["manifest"]
            text = (dataset(state) / "train.jsonl").read_text() + (dataset(state) / "validation.jsonl").read_text()
            self.assertNotIn(secret, text)
            # the stored attempts are redacted already (kumite redacts the transcript it hands back)
            attempts = (bestofn.bestofn_dir(state, CLAN) / bestofn.ATTEMPTS_FILE).read_text()
            self.assertNotIn(secret, attempts)
            self.assertIn("[REDACTED_KEY]", attempts)
            self.assertEqual(manifest["counts"]["redacted_strings"], 0)


class ResumeAndCapTests(unittest.TestCase):
    def test_a_second_run_makes_no_calls_and_provider_errors_run_again(self):
        with tempfile.TemporaryDirectory() as folder:
            state = make_state(folder)
            first = Policy({("tb", 1): "error"})
            report = bestofn.build(state, CLAN, student(first), n=2)
            self.assertEqual(report["attempts"]["provider_errors"], 1)
            path = folder_of(state) / bestofn.ATTEMPTS_FILE
            lines = len(read_jsonl(path))
            again = Policy({("tb", 1): "error"})
            bestofn.build(state, CLAN, student(again), n=2)
            self.assertEqual(len(again.requests), 1)  # only the provider error is asked again
            fixed = Policy()
            report = bestofn.build(state, CLAN, student(fixed), n=2)
            self.assertEqual(len(fixed.requests), 4)
            self.assertEqual(report["attempts"]["provider_errors"], 0)
            self.assertEqual(len(read_jsonl(path)), lines + 2)
            quiet = Policy()
            bestofn.build(state, CLAN, student(quiet), n=2)
            self.assertEqual(quiet.requests, [])
            fresh = Policy()
            bestofn.build(state, CLAN, student(fresh), n=2, fresh=True)
            self.assertEqual(len(fresh.requests), 8 * 4)

    def test_the_cap_stops_cleanly_and_a_later_run_continues(self):
        prices = {"student-model": {"input": 1.0, "output": 1.0}}  # dollars per million tokens
        with tempfile.TemporaryDirectory() as folder:
            state = make_state(folder)
            first = Policy()
            report = bestofn.build(state, CLAN, student(first, "fireworks", "student-model"), n=2,
                                   prices=prices, max_usd=0.02)
            self.assertIn("spend cap", report["stopped"])
            self.assertIsNone(report["manifest"])
            self.assertFalse(dataset(state).exists())
            spend = json.loads((folder_of(state) / bestofn.SPEND_FILE).read_text())
            self.assertLessEqual(spend["usd"], 0.02)
            self.assertEqual(spend["calls"], len(first.requests))
            self.assertAlmostEqual(spend["usd"], 0.00105 * len(first.requests), places=6)
            kept = read_jsonl(folder_of(state) / bestofn.ATTEMPTS_FILE)
            self.assertTrue(0 < len(kept) < 8)
            done = {(line["kata_id"], line["k"]) for line in kept}
            second = Policy()
            report = bestofn.build(state, CLAN, student(second, "fireworks", "student-model"), n=2,
                                   prices=prices, max_usd=1.0)
            self.assertIsNone(report["stopped"])
            new = read_jsonl(folder_of(state) / bestofn.ATTEMPTS_FILE)[len(kept):]
            self.assertFalse(done & {(line["kata_id"], line["k"]) for line in new})
            self.assertEqual(len(new), 8 - len(kept))
            manifest = report["manifest"]
            self.assertEqual(manifest["spend"]["cap_usd"], 1.0)
            self.assertEqual(manifest["spend"]["calls"], len(first.requests) + len(second.requests))
            self.assertEqual(manifest["spend"]["basis"], "recorded")

    def test_a_live_call_carries_the_output_cap_it_was_priced_with(self):
        prices = {"student-model": {"input": 1.0, "output": 1.0}}
        with tempfile.TemporaryDirectory() as folder:
            state = make_state(folder)
            policy = Policy()
            bestofn.build(state, CLAN, student(policy, "fireworks", "student-model"), n=1, max_kata=1,
                          prices=prices, max_usd=1.0, max_tokens=900)
            self.assertEqual({request["max_tokens"] for request in policy.requests}, {900})

    def test_a_live_adapter_that_cannot_cap_its_output_is_refused(self):
        class Unbounded(Policy):
            bounds_output = False

        prices = {"student-model": {"input": 1.0, "output": 1.0}}
        with tempfile.TemporaryDirectory() as folder:
            state = make_state(folder)
            policy = Unbounded()
            with self.assertRaisesRegex(ContractError, "cannot cap"):
                bestofn.build(state, CLAN, student(policy, "fireworks", "student-model"), n=1,
                              prices=prices, max_usd=1.0)
            self.assertEqual(policy.requests, [])

    def test_openai_compatible_adapters_send_the_output_cap(self):
        from switchit import providers
        sent = []
        adapter = providers.OpenAICompatibleAdapter("some-model", api_key="not-a-key", remote=True)
        self.assertTrue(bestofn._bounds_output(adapter))
        answer = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                  "usage": {"prompt_tokens": 3, "completion_tokens": 1}}
        with mock.patch.object(adapter, "_post", side_effect=lambda payload: sent.append(payload) or answer):
            adapter.replay({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 300})
            adapter.replay({"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(sent[0]["max_tokens"], 300)
        self.assertNotIn("max_tokens", sent[1])

    def test_the_sampling_settings_reach_the_adapter(self):
        with tempfile.TemporaryDirectory() as folder:
            state = make_state(folder)
            policy = Policy()
            bestofn.build(state, CLAN, student(policy), n=2, temperature=0.6, max_kata=1)
            self.assertEqual({request["temperature"] for request in policy.requests}, {0.6})
            seeds = {request["seed"] for request in policy.requests}
            self.assertEqual(len(seeds), 2)
            kata_id = read_jsonl(folder_of(state) / bestofn.ATTEMPTS_FILE)[0]["kata_id"]
            self.assertEqual(seeds, {bestofn.attempt_seed(SEED, kata_id, k) for k in range(2)})

    def test_a_model_judge_is_metered_and_recorded(self):
        verdict = json.dumps({"success": True, "score": 0.9, "reason": "done"})

        class Judge:
            bounds_output = True

            def __init__(self):
                self.requests = 0
                self.limits = set()

            def replay(self, request, case=None):
                self.requests += 1
                self.limits.add(request.get("max_tokens"))
                return {"text": verdict, "tool_calls": [], "error": None,
                        "usage": {"input_tokens": 2000, "output_tokens": 20, "basis": "recorded"}}

        with tempfile.TemporaryDirectory() as folder:
            state = make_state(folder)
            adapter = Judge()
            judge = shinpan.LLMJudge(adapter, "llm:fireworks:judge-model/r1", remote=True)
            report = bestofn.build(state, CLAN, student(Policy()), n=1, judge=judge, max_usd=1.0,
                                   prices={"judge-model": {"input": 1.0, "output": 1.0}})
            self.assertEqual(adapter.requests, 4)
            self.assertEqual(adapter.limits, {forge.DEFAULT_MAX_TOKENS})  # the priced output cap is sent
            manifest = report["manifest"]
            self.assertEqual(manifest["bestofn"]["judge"], "llm:fireworks:judge-model/r1")
            self.assertEqual(manifest["spend"]["calls"], 4)
            self.assertAlmostEqual(manifest["spend"]["usd"], 4 * 0.00202, places=6)
            bestofn.build(state, CLAN, student(Policy()), n=1, judge=judge, max_usd=1.0,
                          prices={"judge-model": {"input": 1.0, "output": 1.0}})
            self.assertEqual(adapter.requests, 4)  # stored verdicts are kept
            quiet = Policy()
            report = bestofn.build(state, CLAN, student(quiet), n=1)  # back to the rules: judged again, not played
            self.assertEqual(quiet.requests, [])
            self.assertEqual(report["attempts"]["rejudged"], 4)
            self.assertEqual(report["manifest"]["bestofn"]["judged_by"], {"rules/v1": 4})


class FakeBox:
    """A sandbox stand-in: every call gets a real-looking answer; it passes when the web was searched."""

    def __init__(self, passed=None):
        self.calls, self.passed = [], passed

    def __call__(self, name, arguments):
        self.calls.append(name)
        return {"content": f"ran {name} for real", "ok": True, "kind": "shell", "blocked": None}

    def finish(self, rollout, kata):
        passed = ("web_search" in self.calls) if self.passed is None else self.passed
        return {"verifier_version": verifier.VERIFIER_VERSION, "rollout_id": rollout["rollout_id"],
                "kata_id": kata["trajectory_id"], "passed": passed, "checks": [], "reason": "fake checks",
                "runner": "docker", "diff": None, "error": None}


class VerifierTests(unittest.TestCase):
    STATUS = {"rebuildable": True, "reason": "recorded", "commit": "a" * 40, "source": "recorded",
              "approximate": False, "root": "/nowhere"}

    def test_rebuildable_kata_run_in_the_sandbox_and_its_word_decides(self):
        boxes = []

        @contextlib.contextmanager
        def fake_open(kata, options, status=None):
            boxes.append(FakeBox())
            yield boxes[-1]

        plans = {(kata_id, 0): "offscript" for kata_id in ("ta", "tb", "tc", "td")}
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(verifier, "rebuild_status", return_value=self.STATUS), \
                mock.patch.object(verifier, "open_sandbox", fake_open):
            state = make_state(folder)
            report = bestofn.build(state, CLAN, student(Policy(plans)), n=2, judge="verifier")
            self.assertEqual(len(boxes), 8)
            lines = list(bestofn.read_attempts(folder_of(state) / bestofn.ATTEMPTS_FILE).values())
            self.assertTrue(all(line["sandboxed"] and line["judged_by"] == "verifier" for line in lines))
            # the off-script attempt passed the checks and ran for real, so it is clean and wins
            example = read_jsonl(dataset(state) / "train.jsonl") + read_jsonl(dataset(state) / "validation.jsonl")
            self.assertEqual(len(example), 4)
            tools = [m["content"] for row in example for m in row["messages"] if m["role"] == "tool"]
            self.assertTrue(tools and all(text.startswith("ran ") for text in tools))
            self.assertEqual(report["manifest"]["bestofn"]["judge"], "verifier")
            pairs = read_jsonl(dataset(state) / bestofn.PAIRS_FILE)
            self.assertEqual(len(pairs), 4)
            self.assertTrue(all(pair["judged_by"] == "verifier" for pair in pairs))

    def test_no_verifier_answer_falls_back_to_the_rules_judge(self):
        class Undecided(FakeBox):
            def finish(self, rollout, kata):
                return {**super().finish(rollout, kata), "passed": None}

        @contextlib.contextmanager
        def undecided(kata, options, status=None):
            yield Undecided()

        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(verifier, "rebuild_status", return_value=self.STATUS), \
                mock.patch.object(verifier, "open_sandbox", undecided):
            state = make_state(folder)
            bestofn.build(state, CLAN, student(Policy()), n=1, judge="verifier")
            lines = list(bestofn.read_attempts(folder_of(state) / bestofn.ATTEMPTS_FILE).values())
            self.assertTrue(all(line["sandboxed"] and line["judged_by"] == "rules/v1" for line in lines))

    def _placeholder_run(self, box_class, plans=None):
        @contextlib.contextmanager
        def fake_open(kata, options, status=None):
            yield box_class()

        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(verifier, "rebuild_status", return_value=self.STATUS), \
                mock.patch.object(verifier, "open_sandbox", fake_open):
            state = make_state(folder)
            with self.assertRaisesRegex(ContractError, "no clean winning attempt"):
                bestofn.build(state, CLAN, student(Policy(plans)), n=1, judge="verifier")
            self.assertFalse(dataset(state).exists())
            return list(bestofn.read_attempts(folder_of(state) / bestofn.ATTEMPTS_FILE).values())

    def test_a_win_with_refused_shell_calls_is_not_clean(self):
        class Refusing(FakeBox):  # no --image and no --allow-host: every shell call is refused
            def __call__(self, name, arguments):
                self.calls.append(name)
                if name == "bash":
                    return {"content": "[refused: shell commands need docker (--image) or --allow-host]",
                            "ok": False, "kind": "shell", "blocked": False}
                return super().__call__(name, arguments)

            def finish(self, rollout, kata):
                return {**super().finish(rollout, kata), "passed": None,
                        "error": "the recorded checks need docker (--image) or --allow-host"}

        lines = self._placeholder_run(Refusing)
        self.assertEqual(len(lines), 4)
        # the rules judge still calls them successes, but none may become an example
        self.assertTrue(all(line["sandboxed"] and line["judged_by"] == "rules/v1" for line in lines))
        self.assertTrue(all(bestofn._success(line) and line["placeholders"] == 2 for line in lines))

    def test_a_win_with_unsupported_or_blocked_calls_is_not_clean(self):
        class Unsupported(FakeBox):
            def __call__(self, name, arguments):
                self.calls.append(name)
                if name == "web_search":
                    return {"content": "[unsupported tool in the verifier sandbox: web_search]", "ok": False,
                            "kind": "unsupported", "blocked": False}
                if name == "edit":
                    return {"content": "[blocked: writes must stay inside the workspace]", "ok": False,
                            "kind": "edit", "blocked": True}
                return super().__call__(name, arguments)

        plans = {(kata_id, 0): "offscript" for kata_id in ("ta", "tb", "tc", "td")}
        lines = self._placeholder_run(Unsupported, plans)
        self.assertTrue(all(line["judged_by"] == "verifier" and line["placeholders"] == 2 for line in lines))

    def test_a_kata_whose_sandbox_will_not_open_is_not_played_again(self):
        opened = []

        @contextlib.contextmanager
        def broken(kata, options, status=None):
            opened.append(kata["trajectory_id"])
            raise ContractError("git clone failed")
            yield  # pragma: no cover

        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(verifier, "rebuild_status", return_value=self.STATUS), \
                mock.patch.object(verifier, "open_sandbox", broken):
            state = make_state(folder)
            first = Policy()
            report = bestofn.build(state, CLAN, student(first), n=1, judge="verifier")
            self.assertEqual(report["attempts"]["ran_now"], 4)
            self.assertEqual(len(first.requests), 16)
            lines = list(bestofn.read_attempts(folder_of(state) / bestofn.ATTEMPTS_FILE).values())
            self.assertTrue(all(not line["sandboxed"] and "git clone failed" in line["sandbox_error"]
                                for line in lines))
            again = Policy()
            report = bestofn.build(state, CLAN, student(again), n=1, judge="verifier")
            self.assertEqual(again.requests, [])
            self.assertEqual(report["attempts"]["ran_now"], 0)
            self.assertEqual(len(opened), 4)
            moved = {**self.STATUS, "commit": "b" * 40}  # a new starting commit is worth another try
            with mock.patch.object(verifier, "rebuild_status", return_value=moved):
                later = Policy()
                bestofn.build(state, CLAN, student(later), n=1, judge="verifier")
            self.assertEqual(len(later.requests), 16)
            self.assertEqual(len(opened), 8)

    def test_kata_that_cannot_be_rebuilt_are_played_from_the_recording(self):
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(verifier, "open_sandbox", side_effect=AssertionError("sandbox opened")):
            state = make_state(folder)  # the made-up kata recorded no workspace: replay-only
            report = bestofn.build(state, CLAN, student(Policy()), n=1, judge="verifier")
            lines = list(bestofn.read_attempts(folder_of(state) / bestofn.ATTEMPTS_FILE).values())
            self.assertTrue(all(not line["sandboxed"] and line["judged_by"] == "rules/v1" for line in lines))
            self.assertEqual(report["manifest"]["bestofn"]["kata_won"], 4)


GIT_ENV = {"GIT_AUTHOR_NAME": "Test Author", "GIT_AUTHOR_EMAIL": "author@example.invalid",
           "GIT_COMMITTER_NAME": "Test Author", "GIT_COMMITTER_EMAIL": "author@example.invalid",
           "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
CHECK = "python3 -m unittest -q test_calc"
ADD_TEST = ("import unittest\nfrom calc import add\n\n\nclass AddTest(unittest.TestCase):\n"
            "    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n")
SUB_TEST = ADD_TEST.replace("from calc import add", "from calc import add, sub") + (
    "\n    def test_sub(self):\n        self.assertEqual(sub(5, 3), 2)\n")
SUB = "\n\ndef sub(a, b):\n    return a - b\n"
ADD_SUB = {"path": "calc.py", "old": "a + b\n", "new": "a + b\n" + SUB}
NOOP_REPLY = "All done, sub() is added."
FIX_REPLY = "Added sub(); the tests pass."
TRIES = {"noop": [{"text": NOOP_REPLY}],
         "fix": [{"tool_calls": [{"name": "edit", "arguments": ADD_SUB}]},
                 {"tool_calls": [{"name": "bash", "arguments": {"command": CHECK}}]}, {"text": FIX_REPLY}]}


class Tries:
    """A scripted student: attempt k of kata `ta` plays the script named in `plan[k]`."""

    bounds_output = True

    def __init__(self, plan):
        self.scripts = {bestofn.attempt_seed(SEED, "ta", k): TRIES[name] for k, name in enumerate(plan)}

    def replay(self, request, case=None):
        turn = int(case["case_id"].rsplit(":", 1)[1])
        script = self.scripts[request.get("seed")]
        return {"text": "", "tool_calls": [], "error": None,
                "usage": {"input_tokens": 1000, "output_tokens": 50, "basis": "recorded"},
                **script[min(turn, len(script) - 1)]}


class NoOpStudentTests(unittest.TestCase):
    """The real Verifier sandbox, on this machine in a temp copy, over a made-up git repo."""

    def setUp(self):
        patcher = mock.patch.dict(os.environ, GIT_ENV)
        patcher.start()
        self.addCleanup(patcher.stop)
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.tmp = holder.name

    def git(self, repo, *args):
        return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True,
                              env={**os.environ, **GIT_ENV, "GIT_AUTHOR_DATE": "2026-01-01T00:00:00Z",
                                   "GIT_COMMITTER_DATE": "2026-01-01T00:00:00Z"}).stdout.strip()

    def run_build(self, tests):
        """Two tries at "add sub()": k=0 does nothing in one turn, k=1 adds it in three."""
        repo = Path(self.tmp) / "proj"
        repo.mkdir()
        self.git(repo, "init", "-q", "-b", "main")
        (repo / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
        (repo / "test_calc.py").write_text(tests, encoding="utf-8")
        self.git(repo, "add", "-A")
        self.git(repo, "commit", "-q", "-m", "calc")
        row = kata("ta", "s1", "Add sub() to calc.py")
        steps = [row["steps"][0], {**row["steps"][1], "timestamp": "2026-02-01T00:00:00Z"}]
        for number, (name, arguments, result) in enumerate((("bash", {"command": CHECK}, "OK"),
                                                            ("edit", ADD_SUB, "edited"),
                                                            ("bash", {"command": CHECK}, "OK"))):
            steps.append({"role": "assistant", "text": "", "model": "sensei-1",
                          "tool_calls": [call(name, arguments, f"ta-{number}")]})
            steps.append({"role": "tool", "text": result, "name": name, "tool_call_id": f"ta-{number}"})
        steps.append({"role": "assistant", "text": FIX_REPLY, "model": "sensei-1", "tool_calls": []})
        row.update(steps=steps, workspace={"cwd": str(repo), "branch": "main", "commit": self.git(repo, "rev-parse", "HEAD"),
                                           "repo_url": None})
        state = make_state(self.tmp, train=[row])
        with contextlib.redirect_stderr(io.StringIO()):
            report = bestofn.build(state, CLAN, student(Tries(["noop", "fix"])), n=2, judge="verifier",
                                   verifier_options={"allow_host": True})
        lines = {line["k"]: line for line in bestofn.read_attempts(folder_of(state) / bestofn.ATTEMPTS_FILE).values()}
        examples = read_jsonl(dataset(state) / "train.jsonl") + read_jsonl(dataset(state) / "validation.jsonl")
        self.assertEqual(self.git(repo, "status", "--porcelain"), "")
        return report, lines, examples

    def replies(self, examples):
        return [m["content"] for row in examples for m in row["messages"] if m["role"] == "assistant"]

    def test_a_check_green_at_the_start_does_not_pass_a_student_that_does_nothing(self):
        report, lines, examples = self.run_build(ADD_TEST)
        noop, fix = lines[0], lines[1]
        self.assertTrue(noop["sandboxed"] and fix["sandboxed"])
        self.assertEqual((noop["rollout"]["turns"], fix["rollout"]["turns"]), (1, 3))
        self.assertIsNone(noop["verified"]["passed"])
        self.assertEqual(noop["verified"]["diff"]["files"], 0)
        self.assertIsNone(fix["verified"]["passed"])  # its check was green before it too: proves nothing
        self.assertEqual((noop["judged_by"], fix["judged_by"]), ("rules/v1", "rules/v1"))
        self.assertFalse(noop["verdict"]["success"])
        self.assertEqual(report["manifest"]["bestofn"]["kata_won"], 1)
        self.assertNotIn(NOOP_REPLY, self.replies(examples))
        self.assertIn(FIX_REPLY, self.replies(examples))

    def test_a_check_red_at_the_start_lets_the_verifier_decide(self):
        report, lines, examples = self.run_build(SUB_TEST)
        noop, fix = lines[0], lines[1]
        self.assertFalse(noop["verified"]["passed"])
        self.assertTrue(fix["verified"]["passed"], fix["verified"]["checks"])
        self.assertEqual((noop["judged_by"], fix["judged_by"]), ("verifier", "verifier"))
        self.assertEqual((noop["verdict"]["success"], fix["verdict"]["success"]), (False, True))
        self.assertNotIn(NOOP_REPLY, self.replies(examples))
        self.assertIn(FIX_REPLY, self.replies(examples))

    def test_a_stale_or_empty_diff_pass_never_decides(self):
        good = {"verifier_version": verifier.VERIFIER_VERSION, "passed": True, "error": None,
                "diff": {"files": 1, "insertions": 3, "deletions": 0}}
        self.assertTrue(bestofn._verified_ok(good))
        self.assertTrue(bestofn._verified_ok({**good, "passed": False, "diff": {"files": 0}}))
        self.assertFalse(bestofn._verified_ok({**good, "diff": {"files": 0, "insertions": 0, "deletions": 0}}))
        self.assertFalse(bestofn._verified_ok({**good, "verifier_version": 1}))


class ApiTests(unittest.TestCase):
    def test_api_best_of_n_with_a_mock_student(self):
        with tempfile.TemporaryDirectory() as folder:
            state = make_state(folder)
            report = api.best_of_n(CLAN, "mock:mirror", state_dir=state, n=2)
            self.assertIsNone(report["stopped"])
            self.assertEqual(report["notes"], [])
            self.assertEqual(report["out"], str(dataset(state)))
            self.assertGreater(report["manifest"]["leakage_check"]["holdout_trajectories"], 0)
            self.assertEqual((report["manifest"]["bestofn"]["kata_won"], report["manifest"]["bestofn"]["kata_run"]),
                             (4, 4))
            self.assertNotIn("Fix the failing parser tests", json.dumps(report))  # counts and ids, never content
            manifest = forge.load_dataset(dataset(state))
            self.assertEqual(manifest["bestofn"]["student"], "mock:mirror")
            again = api.best_of_n(CLAN, "mock:mirror", state_dir=state, n=2, judge="verifier")
            self.assertIsNone(again["stopped"])
            self.assertEqual(len(again["notes"]), 1)  # no docker and allow_host off: commands refused in the sandbox
            on_host = api.best_of_n(CLAN, "mock:mirror", state_dir=state, n=2, judge="verifier",
                                    sandbox={"allow_host": True})
            self.assertEqual(on_host["notes"], [verifier.HOST_WARNING])  # the opt-in is said in the result too

    def test_a_live_student_needs_remote(self):
        with tempfile.TemporaryDirectory() as folder:
            state = make_state(folder)
            with self.assertRaises(api.ProviderError) as stopped:
                api.best_of_n(CLAN, "fireworks:some-model", state_dir=state)
            self.assertIn("remote=True", str(stopped.exception))
            self.assertFalse(folder_of(state).exists())


if __name__ == "__main__":
    unittest.main()
