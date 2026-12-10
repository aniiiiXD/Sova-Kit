"""Training rounds: made-up state, no launch, hand-made result files (offline, temp folders only)."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

from switchit import api, bench, bestofn, distill, forge, grading, rounds
from switchit.contracts import ContractError
from tests.test_bestofn import CLAN, PREPARE, Policy, make_state, student
from tests.test_distill import Scripted, teacher

needs_kit = unittest.skipUnless(PREPARE.is_file(), "needs the Sova-Kit checkout")


def dataset_of(state, method):
    return forge.forge_dir(state, CLAN) / rounds.DATASET_FOLDER[method]


def build_all(state):
    """An sft, a distill and a best-of-N dataset (with pairs) for the one clan, all from mock adapters."""
    forge.build_dataset(state, CLAN)
    distill.build(state, CLAN, teacher(Scripted()), max_tokens=1024)
    bestofn.build(state, CLAN, student(Policy({("ta", 1): "bad", ("tb", 1): "bad"})), n=2)


def results(repaired=15, regressed=0, stable=10, failing=20, regress_in_suite=False):
    """Base and candidate result files as dicts: stable passes form the regression suite."""
    base, candidate = {}, {}

    def add(name, count, before, after, suite):
        for index in range(count):
            case = f"{name}{index:03d}"
            base[case] = {"case_id": case, "passed": before, "suite": suite}
            candidate[case] = {"case_id": case, "passed": after, "suite": suite}

    add("stable", stable, True, True, "regression")
    add("repaired", repaired, False, True, "heldout")
    add("regressed", regressed, True, False, "regression" if regress_in_suite else "heldout")
    add("failing", failing, False, False, "heldout")
    return base, candidate


def write_results(folder, base, candidate):
    paths = []
    for name, data in (("base.json", base), ("candidate.json", candidate)):
        path = Path(folder) / name
        path.write_text(json.dumps(list(data.values())), encoding="utf-8")
        paths.append(str(path))
    return paths


def replay_lines(repaired=15, regressed=0, stable=10, failing=20):
    lines = []

    def add(name, count, before, after):
        for index in range(count):
            lines.append({"case_id": f"{name}{index:03d}",
                          "base": {"score": 1.0 if before else 0.0, "outcome": "matched" if before else "wrong_tool",
                                   "kind": "tool", "same_action": before, "latency_ms": 900},
                          "adapter": {"score": 1.0 if after else 0.0, "outcome": "matched" if after else "wrong_tool",
                                      "kind": "tool", "same_action": after, "latency_ms": 700}})

    add("stable", stable, True, True)
    add("repaired", repaired, False, True)
    add("regressed", regressed, True, False)
    add("failing", failing, False, False)
    return lines


def drill_replay(digests):
    """A replay over the round's real drill ids: the base misses every drill, the adapter gets every one."""
    return [{"case_id": case,
             "base": {"score": 0.0, "outcome": "wrong_tool", "kind": "tool", "same_action": False},
             "adapter": {"score": 1.0, "outcome": "matched", "kind": "tool", "same_action": True}}
            for case in sorted(digests)]


class RoundTestCase(unittest.TestCase):
    def setUp(self):
        self._folder = tempfile.TemporaryDirectory()
        self.addCleanup(self._folder.cleanup)
        self.folder = Path(self._folder.name)
        self.state = make_state(self.folder)
        # Nothing here may start a process: planning is local file work only.
        guard = mock.patch.object(subprocess, "run", side_effect=AssertionError("a round launched a process"))
        guard.start()
        self.addCleanup(guard.stop)
        popen = mock.patch.object(subprocess, "Popen", side_effect=AssertionError("a round launched a process"))
        popen.start()
        self.addCleanup(popen.stop)

    def new(self, method="sft", **options):
        # The Amazon runner, so these tests can check its cost bookkeeping; the portable default (no runner)
        # is checked in tests/test_endpoints.py (SpecTests).
        options.setdefault("runner", "sagemaker")
        return rounds.new_round(self.state, CLAN, method, **options)

    def record(self, round_id, base=None, candidate=None, **options):
        base, candidate = (base, candidate) if base is not None else results()
        return rounds.record_results(self.state, round_id, base, candidate, **options)


@needs_kit
class NewRoundTests(RoundTestCase):
    def setUp(self):
        super().setUp()
        build_all(self.state)

    def test_each_method_writes_its_three_files_and_launches_nothing(self):
        for method in ("sft", "distill", "bestofn"):
            made = self.new(method)
            folder, document, plan = made["folder"], made["round"], made["plan"]
            self.assertEqual(sorted(p.name for p in folder.iterdir()),
                             ["manifest.json", "plan.json", "round.json", "spec.json"])
            self.assertIs(plan["launched"], False)
            self.assertEqual(document["status"], "planned")
            self.assertTrue(document["plan"]["runnable"])
            self.assertEqual(document["plan"]["training_method"], "forge-sft")
            self.assertEqual(document["method"], method)
            self.assertEqual(document["dataset"]["method"], {"sft": "sft", "distill": "distill",
                                                            "bestofn": "bestofn"}[method])
            on_disk = json.loads((folder / "round.json").read_text())
            self.assertEqual(on_disk, document)
            self.assertEqual(json.loads((folder / "plan.json").read_text())["launched"], False)
            self.assertEqual(json.loads((folder / "manifest.json").read_text())["dataset_digest"],
                             document["dataset"]["digest"])
            for key in ("instance", "rate_usd_per_hour", "runtime_cap_seconds", "expected_cost_usd",
                        "cost_at_cap_usd", "command", "launch"):
                self.assertIn(key, document["plan"])

    def test_distill_and_bestofn_carry_their_data_spend_and_bestofn_has_pairs(self):
        distilled = self.new("distill")["round"]
        winners = self.new("bestofn")["round"]
        plain = self.new("sft")["round"]
        self.assertEqual(plain["data_spend_usd"], 0)
        self.assertEqual(distilled["data_spend_usd"], 0)  # mock teacher costs nothing
        self.assertEqual(winners["dataset"]["pairs"], bestofn_pairs(self.state))
        self.assertGreater(winners["dataset"]["pairs"]["train"] + winners["dataset"]["pairs"]["validation"], 0)

    def test_ids_increase_and_carry_slug_and_method(self):
        first, second, third = self.new("sft"), self.new("distill"), self.new("bestofn")
        slug = bench.category_slug(CLAN)
        self.assertEqual([m["round"]["round_id"] for m in (first, second, third)],
                         [f"r001-{slug}-sft", f"r002-{slug}-distill", f"r003-{slug}-bestofn"])
        self.assertEqual(first["round"]["slug"], slug)
        # a gap is never reused: the next number is one past the highest folder
        import shutil
        shutil.rmtree(second["folder"])
        self.assertEqual(self.new("sft")["round"]["round_id"], f"r004-{slug}-sft")

    def test_the_job_name_comes_from_the_round_unless_given(self):
        made = self.new("sft")
        self.assertIn(made["round"]["round_id"], made["plan"]["job_name"])
        self.assertLessEqual(len(made["plan"]["job_name"]), 63)
        self.assertEqual(self.new("sft", job_name="my-job")["plan"]["job_name"], "my-job")

    def test_parent_note_and_ledger_line(self):
        first = self.new("sft")["round"]
        second = self.new("distill", after=first["round_id"][:4], note="try the teacher")["round"]
        self.assertEqual(second["parent_round"], first["round_id"])
        self.assertEqual(second["note"], "try the teacher")
        line = rounds.read_ledger(self.state)[-1]
        self.assertEqual(set(line), {"time", "action", "round_id", "clan", "method", "expected_cost_usd",
                                     "cost_at_cap_usd", "estimate_gpu_hours", "cap_gpu_hours", "runner",
                                     "data_spend_usd"})
        self.assertGreater(line["estimate_gpu_hours"], 0)  # known even without a priced runner
        self.assertEqual((line["action"], line["round_id"]), ("new", second["round_id"]))
        self.assertEqual(line["expected_cost_usd"], second["plan"]["expected_cost_usd"])
        with self.assertRaises(ContractError):
            self.new("sft", after="r099")

    def test_a_dataset_of_the_wrong_method_is_refused_and_nothing_is_written(self):
        sft, distilled = dataset_of(self.state, "sft"), dataset_of(self.state, "distill")
        for method, folder, said in (("distill", sft, "'sft'"), ("sft", distilled, "'distill'"),
                                     ("bestofn", sft, "'sft'")):
            with self.assertRaises(ContractError) as caught:
                self.new(method, dataset=folder)
            self.assertIn(said, str(caught.exception))
        self.assertEqual(rounds._round_folders(self.state), [])
        self.assertEqual(rounds.read_ledger(self.state), [])

    def test_a_missing_dataset_says_how_to_build_it(self):
        with tempfile.TemporaryDirectory() as empty:
            with self.assertRaises(ContractError) as caught:
                self.new("distill", dataset=empty)
            self.assertIn("api.distill(category, teacher)", str(caught.exception))

    def test_dpo_is_refused_plainly_when_forge_has_no_dpo(self):
        with mock.patch.object(forge, "METHODS", tuple(m for m in forge.METHODS if m != "dpo")):
            with self.assertRaises(ContractError) as caught:
                self.new("dpo")
        self.assertIn("no dpo method", str(caught.exception))
        self.assertEqual(rounds._round_folders(self.state), [])

    def test_dpo_needs_pairs_and_a_bestofn_dataset(self):
        with mock.patch.object(forge, "METHODS", forge.METHODS + ("dpo",)):
            with self.assertRaises(ContractError):
                self.new("dpo", dataset=dataset_of(self.state, "sft"))
            # a best-of-N dataset whose pairs file is gone from the manifest is not a dpo dataset
            manifest = json.loads((dataset_of(self.state, "bestofn") / "manifest.json").read_text())
            with mock.patch.object(forge, "load_dataset",
                                   return_value={**manifest, "files": {k: v for k, v in manifest["files"].items()
                                                                       if k != "pairs.jsonl"}}):
                with self.assertRaises(ContractError) as caught:
                    self.new("dpo")
            self.assertIn("pairs.jsonl", str(caught.exception))

    def test_dpo_round_plans_with_the_dpo_method_on_the_bestofn_folder(self):
        seen = {}

        def fake_plan(state, clan, method, dataset_dir=None, job_name=None, root=None, **kwargs):
            seen.update(method=method, dataset_dir=Path(dataset_dir))
            return {"clan": clan, "method": method, "launched": False, "runnable": True,
                    "training_method": "forge-dpo", "instance": "ml.g5.xlarge", "rate_usd_per_hour": 1.408,
                    "runtime_cap_seconds": 3600, "expected_cost_usd": 0.5, "cost_at_cap_usd": 1.408,
                    "command": "python3 prepare.py", "launch": "bash launch.sh", "approval": "Approve first."}

        with mock.patch.object(forge, "METHODS", forge.METHODS + ("dpo",)), \
                mock.patch.object(forge, "build_plan", fake_plan):
            made = self.new("dpo")
        self.assertEqual(seen["method"], "dpo")
        self.assertEqual(seen["dataset_dir"], dataset_of(self.state, "bestofn"))
        self.assertEqual(made["round"]["plan"]["training_method"], "forge-dpo")
        self.assertTrue(made["round"]["dataset"]["pairs"])

    def test_a_plan_that_cannot_run_is_recorded_as_blocked_with_what_it_needs(self):
        blocked = {"clan": CLAN, "method": "distill", "launched": False, "runnable": False,
                   "instance": "ml.g5.xlarge", "rate_usd_per_hour": 1.408, "approval": "Approve first.",
                   "requires": ["a thing you still have to do"]}
        with mock.patch.object(forge, "build_plan", return_value=blocked):
            made = self.new("distill")
        self.assertEqual(made["round"]["status"], "blocked")
        self.assertEqual(made["round"]["plan"]["requires"], ["a thing you still have to do"])
        self.assertIsNone(made["round"]["plan"]["expected_cost_usd"])
        self.assertEqual(rounds.read_ledger(self.state)[-1]["expected_cost_usd"], None)

    def test_a_plan_the_forge_refuses_leaves_no_folder(self):
        with mock.patch.object(forge, "build_plan", side_effect=ContractError("too big")):
            with self.assertRaises(ContractError):
                self.new("sft")
        self.assertEqual(rounds._round_folders(self.state), [])
        self.assertEqual(rounds.read_ledger(self.state), [])

    def test_a_changed_dataset_is_refused(self):
        (dataset_of(self.state, "sft") / "validation.jsonl").write_text("")
        with self.assertRaises(ContractError):
            self.new("sft")


def bestofn_pairs(state):
    return json.loads((dataset_of(state, "bestofn") / "manifest.json").read_text())["counts"]["pairs"]


@needs_kit
class ResultsTests(RoundTestCase):
    def setUp(self):
        super().setUp()
        forge.build_dataset(self.state, CLAN)
        distill.build(self.state, CLAN, teacher(Scripted()), max_tokens=1024)
        self.made = self.new("distill", note="teacher run")["round"]
        self.round_id = self.made["round_id"]

    def test_a_clear_win_is_kept(self):
        out = self.record(self.round_id, actual_cost_usd=1.25)
        self.assertTrue(out["gate"]["passed"])
        document = json.loads((out["folder"] / "round.json").read_text())
        self.assertEqual((document["status"], document["actual_cost_usd"]), ("kept", 1.25))
        self.assertEqual(sorted(p.name for p in out["folder"].iterdir()),
                         ["gate.json", "manifest.json", "plan.json", "report.md", "round.json", "spec.json"])
        gate = json.loads((out["folder"] / "gate.json").read_text())
        self.assertEqual((gate["passed"], gate["verdict"]), (True, "keep"))
        self.assertIn("summary", gate["comparison"])
        self.assertEqual(document["result"]["paired_cases"], 45)

    def test_no_clear_gain_is_discarded_and_every_failed_check_is_listed(self):
        base, candidate = results(repaired=3, regressed=3)
        out = self.record(self.round_id, base, candidate)
        self.assertFalse(out["gate"]["passed"])
        self.assertEqual(json.loads((out["folder"] / "round.json").read_text())["status"], "discarded")
        report = out["report"]
        for check in out["comparison"]["checks"]:
            if not check["passed"]:
                self.assertIn(f"- {check['check']}: ", report)
        self.assertIn("DISCARD", report)

    def test_a_regression_in_the_regression_suite_discards_a_big_win(self):
        base, candidate = results(repaired=25, regressed=1, regress_in_suite=True)
        out = self.record(self.round_id, base, candidate)
        self.assertFalse(out["gate"]["passed"])
        failed = [c["check"] for c in out["comparison"]["checks"] if not c["passed"]]
        self.assertEqual(failed, ["regression_set_holds"])
        self.assertIn("1 of 11 regression-suite cases regressed", out["report"])
        # the same win with the regression elsewhere keeps
        base, candidate = results(repaired=25, regressed=1, regress_in_suite=False)
        self.assertTrue(self.record(self.round_id, base, candidate)["gate"]["passed"])

    def test_the_report_has_the_numbers_the_sources_and_the_verdict(self):
        out = self.record(self.round_id, actual_cost_usd=0.75)
        summary = out["comparison"]["summary"]
        report = (out["folder"] / "report.md").read_text()
        self.assertEqual(report, out["report"])
        for text in (self.round_id, "Verdict: KEEP", self.made["dataset"]["digest"], "Method: distill",
                     "Teacher: fake:teacher-1", "Note: teacher run", "Parent round: none",
                     f"Cases: {summary['paired_cases']} paired",
                     f"base {summary['base_pass_rate']:.3f}, candidate {summary['candidate_pass_rate']:.3f}",
                     f"95% range {summary['difference']['low']} to {summary['difference']['high']}",
                     f"McNemar p: {summary['mcnemar_p']}", f"Repaired {summary['repaired']}, regressed 0",
                     "Regression set: 0 of 10 regressed", "Failed checks", "- None",
                     f"Expected: ${self.made['plan']['expected_cost_usd']:,.2f}",
                     f"At the duration cap: ${self.made['plan']['cost_at_cap_usd']:,.2f}",
                     "Data spend: $0.00", "Actual: $0.75"):
            self.assertIn(text, report)
        self.assertLess(len(report.splitlines()), 60)

    def test_a_bestofn_report_names_the_student_and_the_judge_and_pairs(self):
        bestofn.build(self.state, CLAN, student(Policy({("ta", 1): "bad"})), n=2)
        made = self.new("bestofn", after=self.round_id)["round"]
        report = self.record(made["round_id"])["report"]
        self.assertIn("Student: mock:student-1", report)
        self.assertIn("Judge: ", report)
        self.assertIn("Pairs: train", report)
        self.assertIn(f"Parent round: {self.round_id}", report)

    def test_rerunning_overwrites_the_report_and_appends_a_ledger_line(self):
        self.record(self.round_id, actual_cost_usd=2.0)
        base, candidate = results(repaired=2, regressed=2)
        out = self.record(self.round_id, base, candidate)
        document = json.loads((out["folder"] / "round.json").read_text())
        self.assertEqual(document["status"], "discarded")
        self.assertEqual(document["actual_cost_usd"], 2.0)  # kept from the first run when not given again
        self.assertIn("DISCARD", (out["folder"] / "report.md").read_text())
        lines = [line for line in rounds.read_ledger(self.state) if line["action"] == "results"]
        self.assertEqual([(l["gate_passed"], l["verdict"], l["actual_cost_usd"]) for l in lines],
                         [(True, "keep", 2.0), (False, "discard", 2.0)])
        self.assertEqual(set(lines[0]), {"time", "action", "round_id", "clan", "method", "gate_passed", "verdict",
                                         "actual_cost_usd"})

    def test_noninferior_mode_and_training_digests_pass_through(self):
        base, candidate = results(repaired=0, regressed=0)
        out = self.record(self.round_id, base, candidate, mode="noninferior", min_cases=10)
        self.assertTrue(out["gate"]["passed"])
        self.assertEqual(out["gate"]["mode"] if "mode" in out["gate"] else out["comparison"]["gate"]["mode"],
                         "noninferior")
        base, candidate = results()
        for record in candidate.values():
            record["digest"] = "d-" + record["case_id"]
        out = self.record(self.round_id, base, candidate, train_digests=["d-repaired000"])
        self.assertFalse(out["gate"]["passed"])
        self.assertIn("no_training_case_in_evaluation", out["report"])

    def test_unknown_round_is_refused_and_a_short_id_finds_the_round(self):
        with self.assertRaises(ContractError):
            self.record("r042-nothing-sft")
        self.assertEqual(rounds.load_round(self.state, "r001")[1]["round_id"], self.round_id)
        with self.assertRaises(ContractError):
            self.record(self.round_id, actual_cost_usd=-1)

    def test_replay_is_split_into_the_two_result_sets(self):
        path = self.folder / "replay.json"
        path.write_text(json.dumps(replay_lines(regressed=2)), encoding="utf-8")
        base, candidate = rounds.read_replay(path)
        self.assertEqual(set(base), set(candidate))
        self.assertEqual(len(base), 47)
        self.assertEqual((base["stable000"]["passed"], candidate["stable000"]["passed"]), (True, True))
        self.assertEqual((base["repaired000"]["passed"], candidate["repaired000"]["passed"]), (False, True))
        self.assertEqual((base["regressed000"]["passed"], candidate["regressed000"]["passed"]), (True, False))
        self.assertEqual(base["stable000"]["suite"], "regression")  # what the base already did is the regression set
        self.assertEqual(candidate["repaired000"]["suite"], "improve")
        self.assertEqual(candidate["repaired000"]["latency_ms"], 700)
        # JSON lines work as well
        path.write_text("".join(json.dumps(line) + "\n" for line in replay_lines()), encoding="utf-8")
        self.assertEqual(len(rounds.read_replay(path)[0]), 45)

    def test_replay_with_a_regression_on_a_base_pass_is_discarded(self):
        path = self.folder / "replay.json"
        path.write_text(json.dumps(replay_lines(repaired=25, regressed=1)), encoding="utf-8")
        out = self.record(self.round_id, *rounds.read_replay(path))
        self.assertFalse(out["gate"]["passed"])
        path.write_text(json.dumps(replay_lines(repaired=25)), encoding="utf-8")
        self.assertTrue(self.record(self.round_id, *rounds.read_replay(path))["gate"]["passed"])

    def test_a_junk_text_reply_does_not_pass_a_text_drill(self):
        expected = "Refactor the parser into two modules"
        lines = []

        def text_side(reply):
            return bench.score_action({"kind": "text", "text": expected}, {"text": reply, "tool_calls": []})

        for index in range(40):  # every drill the base answered well, the adapter answers with junk
            lines.append({"case_id": f"t{index:03d}", "base": text_side(expected), "adapter": text_side("ok")})
        self.assertTrue(lines[0]["adapter"]["same_action"])  # the flag the old reading trusted
        path = self.folder / "replay.json"
        path.write_text(json.dumps(lines), encoding="utf-8")
        base, candidate = rounds.read_replay(path)
        self.assertEqual((base["t000"]["passed"], candidate["t000"]["passed"]), (True, False))
        out = self.record(self.round_id, base, candidate)
        self.assertEqual(out["comparison"]["summary"]["regressed"], 40)
        self.assertFalse(out["gate"]["passed"])
        # a base error followed by a junk reply is not a repair
        lines = [{"case_id": f"t{i:03d}", "base": {"score": 0.0, "outcome": "error", "kind": "text", "same_action": False},
                  "adapter": text_side("ok")} for i in range(40)]
        path.write_text(json.dumps(lines), encoding="utf-8")
        base, candidate = rounds.read_replay(path)
        self.assertFalse(candidate["t000"]["passed"])
        self.assertEqual(self.record(self.round_id, base, candidate)["comparison"]["summary"]["repaired"], 0)

    def test_the_replay_threshold_is_applied_to_the_text_reply_quality(self):
        side = {"score": 0.8, "outcome": "partial", "kind": "text", "same_action": True}  # similarity 0.6
        path = self.folder / "replay.json"
        path.write_text(json.dumps([{"case_id": "a", "base": side, "adapter": side}]), encoding="utf-8")
        self.assertTrue(rounds.read_replay(path)[1]["a"]["passed"])
        self.assertFalse(rounds.read_replay(path, pass_threshold=0.7)[1]["a"]["passed"])

    def test_a_falling_score_fails_the_gate_even_when_the_pass_counts_hold(self):
        base, candidate = results()
        for record in base.values():
            record["score"] = 1.0
        for record in candidate.values():
            record["score"] = 0.6
        out = self.record(self.round_id, base, candidate)
        self.assertFalse(out["gate"]["passed"])
        self.assertIn("score_difference_holds", out["comparison"]["gate"]["reasons"][-1])

    def test_a_replay_where_the_base_passed_nothing_keeps_a_clear_win(self):
        path = self.folder / "replay.json"
        path.write_text(json.dumps(replay_lines(repaired=96, stable=0, failing=0)), encoding="utf-8")
        out = self.record(self.round_id, *rounds.read_replay(path), replay=True)
        self.assertTrue(out["gate"]["passed"], out["gate"]["reason"])
        [present] = [c for c in out["comparison"]["checks"] if c["check"] == "regression_set_present"]
        self.assertEqual((present["passed"], present["not_applicable"]), (True, True))
        self.assertIn("Regression set: not applicable (the base passed none of the 96 drills", out["report"])
        # the other checks still decide: the same empty base with no gain is discarded
        path.write_text(json.dumps(replay_lines(repaired=0, stable=0, failing=40)), encoding="utf-8")
        out = self.record(self.round_id, *rounds.read_replay(path), replay=True)
        self.assertFalse(out["gate"]["passed"])
        self.assertNotIn("regression_set_present", " ".join(out["comparison"]["gate"]["reasons"]))
        # results that are not a replay keep the rule: no regression suite fails
        base, candidate = results(repaired=40, stable=0, failing=0)
        out = self.record(self.round_id, base, candidate)
        self.assertIn("regression_set_present", " ".join(out["comparison"]["gate"]["reasons"]))
        # and a replay where the base passed something always has its set
        path.write_text(json.dumps(replay_lines(repaired=40, stable=1, failing=0)), encoding="utf-8")
        out = self.record(self.round_id, *rounds.read_replay(path), replay=True)
        self.assertEqual(out["comparison"]["summary"]["regression_set"], {"cases": 1, "regressed": 0})

    def test_replay_records_carry_their_drills_digests(self):
        digests = rounds.drill_digests(self.state, self.round_id)
        _, _, drills = forge.resolve_clan(self.state, CLAN)
        self.assertEqual(sorted(digests), sorted(case["case_id"] for case in drills["cases"]))
        opening = next(m["content"] for m in drills["cases"][0]["messages"] if m["role"] == "user")
        self.assertEqual(digests[drills["cases"][0]["case_id"]], grading.digest(opening))
        path = self.folder / "replay.json"
        path.write_text(json.dumps(drill_replay(digests)), encoding="utf-8")
        base, candidate = rounds.read_replay(path, digests=digests)
        self.assertTrue(all(candidate[case]["digest"] == digests[case] == base[case]["digest"] for case in digests))
        lines = drill_replay(digests) + [dict(drill_replay(digests)[0], case_id="not-a-drill")]
        path.write_text(json.dumps(lines), encoding="utf-8")
        with self.assertRaises(ContractError):
            rounds.read_replay(path, digests=digests)

    def test_a_replay_line_without_both_sides_is_refused(self):
        path = self.folder / "replay.json"
        lines = replay_lines()
        lines[3]["adapter"] = None
        path.write_text(json.dumps(lines), encoding="utf-8")
        with self.assertRaises(ContractError):
            rounds.read_replay(path)


@needs_kit
class ListTests(RoundTestCase):
    def test_table_rows_and_totals(self):
        build_all(self.state)
        kept = self.new("sft")["round"]["round_id"]
        discarded = self.new("distill")["round"]["round_id"]
        self.new("bestofn")
        self.record(kept, actual_cost_usd=1.5)
        self.record(discarded, *results(repaired=2, regressed=2), actual_cost_usd=0.5)
        listing = rounds.list_rounds(self.state)
        self.assertEqual([r["status"] for r in listing["rounds"]], ["kept", "discarded", "planned"])
        self.assertEqual([r["actual_cost_usd"] for r in listing["rounds"]], [1.5, 0.5, None])
        self.assertGreater(listing["rounds"][0]["difference"], 0)
        self.assertIsNone(listing["rounds"][2]["difference"])
        totals = listing["totals"]
        self.assertEqual(totals["rounds"], 3)
        self.assertEqual(totals["actual_cost_usd"], 2.0)
        self.assertEqual(totals["expected_cost_usd"], round(sum(r["expected_cost_usd"] for r in listing["rounds"]), 4))
        self.assertEqual(rounds.list_rounds(self.state, "no such clan")["rounds"], [])
        self.assertEqual(len(rounds.list_rounds(self.state, bench.category_slug(CLAN))["rounds"]), 3)
        self.assertEqual([l["action"] for l in rounds.read_ledger(self.state)],
                         ["new", "new", "new", "results", "results"])


@needs_kit
class ApiTests(RoundTestCase):
    def test_new_results_and_list_through_the_api(self):
        forge.build_dataset(self.state, CLAN)
        made = api.new_round(CLAN, "sft", state_dir=self.state, note="first", runner="sagemaker")
        plan, round_id = made["plan"], made["round"]["round_id"]
        self.assertIs(plan["launched"], False)
        self.assertEqual((plan["runner"]["instance"], plan["runner"]["rate_usd_per_hour"]), ("ml.g5.xlarge", 1.408))
        self.assertGreater(plan["runner"]["cost_at_cap_usd"], 0)
        self.assertIn("Nothing was launched and no AWS API was called", plan["approval"])
        self.assertEqual(made["folder"], str(rounds.rounds_dir(self.state) / round_id))
        self.assertEqual(made["round"]["note"], "first")
        base, candidate = write_results(self.folder, *results())
        kept = api.round_results(round_id, state_dir=self.state, base=base, candidate=candidate, actual_cost_usd=0.9)
        self.assertIs(kept["passed"], True)
        self.assertEqual(kept["round"]["status"], "kept")
        self.assertIn("Verdict: KEEP", kept["report"])
        self.assertEqual(kept["folder"], made["folder"])
        replay = self.folder / "replay.json"
        replay.write_text(json.dumps(replay_lines(repaired=3, regressed=3)), encoding="utf-8")
        discarded = api.round_results(round_id, state_dir=self.state, replay=str(replay))
        self.assertIs(discarded["passed"], False)  # the CLI's exit 1
        self.assertIn("Verdict: DISCARD", discarded["report"])
        listing = api.list_rounds(state_dir=self.state)
        [row] = listing["rounds"]
        self.assertEqual((row["round_id"], row["status"], row["actual_cost_usd"]), (round_id, "discarded", 0.9))
        self.assertEqual(api.list_rounds(state_dir=self.state, category=CLAN)["totals"]["rounds"], 1)

    def test_replay_with_train_digests_can_pass_and_still_catches_a_leak(self):
        forge.build_dataset(self.state, CLAN)
        round_id = self.new("sft")["round"]["round_id"]
        digests = rounds.drill_digests(self.state, round_id)
        replay = self.folder / "replay.json"
        replay.write_text(json.dumps(drill_replay(digests)), encoding="utf-8")  # base 0 of 8, adapter 8 of 8
        train = self.folder / "train.json"
        train.write_text(json.dumps([grading.digest("an unrelated training request")]), encoding="utf-8")
        options = dict(state_dir=self.state, replay=str(replay), train_digests=str(train), min_cases=8)
        outcome = api.round_results(round_id, **options)
        self.assertIs(outcome["passed"], True, outcome["gate"])
        self.assertIn("Verdict: KEEP", outcome["report"])
        self.assertIn("Regression set: not applicable", outcome["report"])
        gate = json.loads((rounds.rounds_dir(self.state) / round_id / "gate.json").read_text())
        [leak] = [c for c in gate["comparison"]["checks"] if c["check"] == "no_training_case_in_evaluation"]
        self.assertEqual((leak["passed"], gate["comparison"]["summary"]["leakage"]["evaluation"]), (True, 2))
        # a drill's opening request in the training digests is a leak
        train.write_text(json.dumps([sorted(set(digests.values()))[0]]), encoding="utf-8")
        outcome = api.round_results(round_id, **options)
        self.assertIs(outcome["passed"], False)
        self.assertIn("no_training_case_in_evaluation: 1 of 2 evaluation digests are in the training set",
                      outcome["report"])
        # without the round's drills the digests cannot be given, and that is said up front
        _, path, _ = forge.resolve_clan(self.state, CLAN)
        Path(path).unlink()
        with self.assertRaises(ContractError) as stopped:
            api.round_results(round_id, **options)
        self.assertIn("cannot be given digests for train_digests", str(stopped.exception))

    def test_results_refuse_a_misspelled_mode_or_a_bad_gate_number(self):
        forge.build_dataset(self.state, CLAN)
        round_id = self.new("sft")["round"]["round_id"]
        base, candidate = write_results(self.folder, *results())
        for options, words in ((dict(mode="Improve"), "mode must be one of improve, noninferior"),
                               (dict(alpha="0.05"), "alpha must be a number"),
                               (dict(margin=2), "margin must be"),
                               (dict(pass_threshold="high"), "pass_threshold must be"),
                               (dict(min_cases=1.5), "min_cases must be a whole number")):
            with self.subTest(options=options):
                with self.assertRaisesRegex(ContractError, words):
                    api.round_results(round_id, state_dir=self.state, base=base, candidate=candidate, **options)
        folder = rounds.rounds_dir(self.state) / round_id
        self.assertFalse((folder / "gate.json").exists())  # nothing recorded for a refused call
        kept = api.round_results(round_id, state_dir=self.state, base=base, candidate=candidate, mode="improve")
        self.assertIs(kept["passed"], True, kept["gate"])

    def test_results_need_one_form_of_input_and_a_known_round(self):
        forge.build_dataset(self.state, CLAN)
        round_id = self.new("sft")["round"]["round_id"]
        base, candidate = write_results(self.folder, *results())
        with self.assertRaises(ContractError) as stopped:
            api.round_results(round_id, state_dir=self.state, base=base)
        self.assertIn("give base and candidate together (candidate is missing)", str(stopped.exception))
        with self.assertRaises(ContractError) as stopped:
            api.round_results(round_id, state_dir=self.state, candidate=candidate)
        self.assertIn("(base is missing)", str(stopped.exception))
        with self.assertRaises(ContractError) as stopped:
            api.round_results(round_id, state_dir=self.state)
        self.assertIn("give base and candidate, or replay, or evaluated=True", str(stopped.exception))
        with self.assertRaises(ContractError) as stopped:
            api.round_results(round_id, state_dir=self.state, base=base, candidate=candidate, replay=base)
        self.assertIn("either base and candidate, or replay", str(stopped.exception))
        with self.assertRaises(ContractError) as stopped:
            api.round_results(round_id, state_dir=self.state, evaluated=True, replay=base)
        self.assertIn("give no other results", str(stopped.exception))
        with self.assertRaises(ContractError) as stopped:
            api.round_results("r077-x-sft", state_dir=self.state, base=base, candidate=candidate)
        self.assertIn("no round 'r077-x-sft'", str(stopped.exception))
        with self.assertRaises(ContractError) as stopped:
            api.round_results(round_id, state_dir=self.state, replay=str(self.folder / "missing.json"))
        self.assertIn("round_results:", str(stopped.exception))
        self.assertEqual(rounds.load_round(self.state, round_id)[1]["status"], "planned")

    def test_list_with_no_rounds_is_empty(self):
        listing = api.list_rounds(state_dir=self.state)
        self.assertEqual(listing["rounds"], [])
        self.assertEqual(listing["totals"]["rounds"], 0)


class DpoRoundWithForgeTests(unittest.TestCase):
    """A dpo round through Forge's own dpo planner (no mocks): both parts are now in one branch."""

    def setUp(self):
        from tests import test_forge_dpo
        self.dpo = test_forge_dpo
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.state = test_forge_dpo.make_state(self.tmp.name)

    def test_too_few_pairs_is_recorded_as_blocked_with_what_it_needs(self):
        self.dpo.make_bestofn_dataset(self.state, forge.MIN_DPO_PAIRS - 15)
        made = rounds.new_round(self.state, self.dpo.CLAN, "dpo")
        self.assertEqual(made["round"]["status"], "blocked")
        self.assertIs(made["plan"]["launched"], False)
        self.assertEqual(made["round"]["plan"]["training_method"], "forge-dpo")
        self.assertIn("api.best_of_n(category, student)", made["round"]["plan"]["requires"][0])
        self.assertIsNone(made["round"]["plan"]["expected_cost_usd"])

    def test_enough_pairs_plan_a_dpo_run_named_after_the_round(self):
        self.dpo.make_bestofn_dataset(self.state, forge.MIN_DPO_PAIRS + 4, 3)
        made = rounds.new_round(self.state, self.dpo.CLAN, "dpo", runner="sagemaker")
        document, plan = made["round"], made["plan"]
        self.assertEqual(document["status"], "planned")
        self.assertIs(plan["launched"], False)
        self.assertEqual(document["dataset"]["pairs"], {"train": forge.MIN_DPO_PAIRS + 4, "validation": 3})
        self.assertEqual(document["plan"]["training_method"], "forge-dpo")
        self.assertIn("--method dpo", plan["runner"]["command"])
        self.assertIn(f"--job-name {rounds._job_name(document['round_id'])}", plan["runner"]["command"])
        self.assertIn(f"--forge {(made['folder'] / 'spec.json').resolve()}", plan["runner"]["command"])
        self.assertEqual(made["spec"]["method"], "dpo")
        self.assertEqual(plan["dataset"]["digest"], document["dataset"]["digest"])
        self.assertGreater(document["plan"]["expected_cost_usd"], 0)


if __name__ == "__main__":
    unittest.main()
