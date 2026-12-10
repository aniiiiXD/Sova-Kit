"""Labeling: scripted answers, resume, quit, EOF, blind cards, CSV export and import, and the labels
feeding Shinpan's calibration. Made-up rollouts in temp folders; nothing is contacted."""
import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from switchit import api, kumite, labeling, shinpan
from switchit.contracts import ContractError

CLAN = "pytest + failing + .py"


def made_rollout(rollout_id, student="mock:mirror", stop="final_reply", clan=CLAN, final="Fixed it.",
                 request="Fix the failing parser test", calls=()):
    """A made-up rollout line; `calls` are (name, arguments, matched) tuples in one step."""
    return {"kumite_version": kumite.KUMITE_VERSION, "rollout_id": rollout_id, "kata_id": "k-" + rollout_id,
            "category": clan, "student": student, "stop": stop, "error": None, "final_reply": final, "turns": 3,
            "task": {"request": request, "recorded_final": "All green.", "recorded_steps": 4,
                     "key_actions": [{"index": 0, "name": "bash", "arguments": {"command": "pytest"}}]},
            "reached": [0],
            "steps": [{"turn": 0, "text": "", "tool_calls": [{"name": n, "arguments": a, "matched": m}
                                                              for n, a, m in calls]}]}


class Keys:
    """Scripted answers; reading past the end raises EOFError like a closed stdin."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.prompts = 0

    def __call__(self, prompt=""):
        self.prompts += 1
        if not self.answers:
            raise EOFError
        return self.answers.pop(0)


class Screen:
    def __init__(self):
        self.lines = []

    def __call__(self, text=""):
        self.lines.append(str(text))

    @property
    def text(self):
        return "\n".join(self.lines)


class LabelFileCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        self.labels = self.dir / "shinpan" / "labels.jsonl"

    def stored(self):
        return [json.loads(line) for line in self.labels.read_text().splitlines()]

    def session(self, rollouts, *answers, verdicts=None, **options):
        screen = Screen()
        counts = labeling.label_session(rollouts, self.labels, verdicts or {}, read=Keys(*answers), write=screen, **options)
        return counts, screen


class SessionTests(LabelFileCase):
    def setUp(self):
        super().setUp()
        self.rollouts = [made_rollout(f"r{n}") for n in range(4)]

    def test_yes_no_skip_quit_write_the_right_lines(self):
        counts, _ = self.session(self.rollouts, "y", "n", "s", "q")
        self.assertEqual((counts["yes"], counts["no"], counts["skipped"], counts["remaining"], counts["quit"]),
                         (1, 1, 1, 1, True))
        lines = self.stored()
        self.assertEqual([(line["rollout_id"], line["label"], line["clan"]) for line in lines],
                         [("r0", "yes", CLAN), ("r1", "no", CLAN)])
        self.assertTrue(all(line["time"].endswith("Z") for line in lines))
        self.assertEqual(shinpan.read_labels(self.labels), {"r0": True, "r1": False})

    def test_resume_never_asks_again_but_asks_skipped_ones(self):
        self.session(self.rollouts, "y", "s", "n", "q")
        keys = Keys("y", "q")
        screen = Screen()
        counts = labeling.label_session(self.rollouts, self.labels, {}, read=keys, write=screen)
        self.assertEqual(counts["already"], 2)
        self.assertNotIn("rollout: r0", screen.text)
        self.assertNotIn("rollout: r2", screen.text)
        self.assertIn("rollout: r1", screen.text)  # skipped earlier, so asked again
        self.assertEqual({line["rollout_id"] for line in self.stored()}, {"r0", "r2", "r1"})

    def test_quit_midway_keeps_earlier_answers(self):
        self.session(self.rollouts, "y", "y", "q")
        self.assertEqual([line["rollout_id"] for line in self.stored()], ["r0", "r1"])

    def test_bad_key_asks_again_and_question_mark_helps(self):
        keys = Keys("x", "yes", "", "?", "Y", "q")
        screen = Screen()
        counts = labeling.label_session(self.rollouts, self.labels, {}, read=keys, write=screen)
        self.assertEqual(counts["yes"], 1)
        self.assertEqual(keys.prompts, 6)
        self.assertIn("Press y, n, s, q or ?", screen.text)
        self.assertIn("asked again next session", screen.text)
        self.assertEqual([line["rollout_id"] for line in self.stored()], ["r0"])

    def test_eof_is_quit(self):
        counts, _ = self.session(self.rollouts, "n")
        self.assertTrue(counts["quit"])
        self.assertEqual(counts["no"], 1)
        self.assertEqual(len(self.stored()), 1)

    def test_limit_counts_cards_shown(self):
        counts, screen = self.session(self.rollouts, "y", "s", "y", "y", limit=2)
        self.assertEqual((counts["shown"], counts["yes"], counts["skipped"], counts["remaining"]), (2, 1, 1, 2))
        self.assertNotIn("rollout: r2", screen.text)

    def test_label_added_to_a_file_without_a_final_newline(self):
        self.labels.parent.mkdir(parents=True)
        self.labels.write_text(json.dumps({"rollout_id": "r0", "label": "yes"}))
        self.session(self.rollouts, "n", "q")
        self.assertEqual(shinpan.read_labels(self.labels), {"r0": True, "r1": False})

    def test_a_broken_labels_file_is_refused(self):
        self.labels.parent.mkdir(parents=True)
        self.labels.write_text("not json\n")
        with self.assertRaises(ContractError):
            self.session(self.rollouts, "y")


class CardTests(LabelFileCase):
    def test_card_content(self):
        long_reply = "x" * 2000
        rollout = made_rollout("r1", final=long_reply, calls=(
            [("bash", {"command": f"echo {n}"}, None) for n in range(7)]
            + [("bash", {"command": "rm -rf build"}, None), ("bash", {"command": "pytest"}, 0)]))
        verdict = {"judge": "rules/v1", "rollout_id": "r1", "success": False, "reason": "off-script destructive call"}
        card = "\n".join(labeling.format_card(rollout, 3, 9, verdict))
        for expected in ("3/9", CLAN, "rollout: r1", "student: mock:mirror", "Fix the failing parser test",
                         "All green.", "stopped on final_reply after 3 turns", "off-script calls: 8",
                         "DESTRUCTIVE off-script calls: 1", "judge verdict: no", "off-script destructive call",
                         "... and 3 more"):
            self.assertIn(expected, card)
        self.assertNotIn("x" * 700, card)
        self.assertIn("[cut]", card)
        self.assertEqual(card.count("bash("), 5)

    def test_no_verdict_stored(self):
        self.assertIn("none stored", "\n".join(labeling.format_card(made_rollout("r1"), 1, 1, None)))

    def test_blind_hides_student_and_verdict(self):
        verdict = {"judge": "rules/v1", "rollout_id": "r0", "success": True, "reason": "looked fine"}
        _, plain = self.session([made_rollout("r0", student="secret-model")], "q", verdicts={"r0": verdict})
        _, blind = self.session([made_rollout("r0", student="secret-model")], "q", verdicts={"r0": verdict}, blind=True)
        self.assertIn("secret-model", plain.text)
        self.assertIn("looked fine", plain.text)
        self.assertNotIn("secret-model", blind.text)
        self.assertNotIn("looked fine", blind.text)
        self.assertNotIn("judge verdict", blind.text)


class PickTests(unittest.TestCase):
    def test_provider_errors_skipped_newest_wins_and_students_mixed(self):
        old = made_rollout("r1", final="old reply")
        new = made_rollout("r1", final="new reply")
        rollouts = [old, new, made_rollout("r2", stop="provider_error")]
        rollouts += [made_rollout(f"a{n}", student="mock:a") for n in range(10)]
        rollouts += [made_rollout(f"b{n}", student="mock:b") for n in range(10)]
        picked = labeling.pick_rollouts(rollouts, "seed-1")
        ids = [rollout["rollout_id"] for rollout in picked]
        self.assertNotIn("r2", ids)
        self.assertEqual(ids.count("r1"), 1)
        self.assertEqual(next(r for r in picked if r["rollout_id"] == "r1")["final_reply"], "new reply")
        students = [rollout["student"] for rollout in picked if rollout["rollout_id"][0] in "ab"]
        self.assertNotEqual(students, sorted(students))  # not one student after the other
        self.assertEqual(ids, [r["rollout_id"] for r in labeling.pick_rollouts(rollouts[::-1], "seed-1")])
        self.assertNotEqual(ids, [r["rollout_id"] for r in labeling.pick_rollouts(rollouts, "seed-2")])
        only = labeling.pick_rollouts(rollouts, "seed-1", students=["mock:b"])
        self.assertEqual({r["student"] for r in only}, {"mock:b"})

    def test_judge_ids_come_from_names_alone(self):
        self.assertEqual(labeling.judge_id_for("rules"), shinpan.RuleJudge.id)
        self.assertEqual(labeling.judge_id_for("mock:mirror"), "llm:mock:mock-mirror/r1")
        self.assertEqual(labeling.judge_id_for("fireworks:some-model"), "llm:fireworks:some-model/r1")
        with self.assertRaises(ContractError):
            labeling.judge_id_for("nonsense:thing")


class CsvTests(LabelFileCase):
    def setUp(self):
        super().setUp()
        self.rollouts = [made_rollout(f"r{n}", calls=[("bash", {"command": "rm -rf x"}, None)] if n == 0 else ())
                         for n in range(3)]
        self.csv = self.dir / "labels.csv"

    def rows(self):
        with self.csv.open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    def edit(self, **by_id):
        rows = self.rows()
        for row in rows:
            if row["rollout_id"] in by_id:
                row["label"] = by_id[row["rollout_id"]]
        with self.csv.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=labeling.CSV_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)

    def export(self, **options):
        return labeling.export_csv(self.csv, self.rollouts, labeling.read_existing(self.labels), {}, **options)

    def test_export_columns_and_existing_labels(self):
        self.session(self.rollouts, "y", "q")
        self.assertEqual(self.export(), 3)
        with self.csv.open(encoding="utf-8") as stream:
            self.assertEqual(next(csv.reader(stream)), list(labeling.CSV_COLUMNS))
        rows = self.rows()
        self.assertEqual({row["rollout_id"]: row["label"] for row in rows}, {"r0": "yes", "r1": "", "r2": ""})
        self.assertEqual((rows[0]["off_script"], rows[0]["destructive"], rows[0]["stop"]), ("1", "1", "final_reply"))

    def test_export_does_not_replace_an_existing_file_unless_told(self):
        self.export()
        self.edit(r0="yes")
        with self.assertRaises(ContractError) as refused:
            self.export()
        self.assertIn("already exists", str(refused.exception))
        self.assertEqual({row["rollout_id"]: row["label"] for row in self.rows()}["r0"], "yes")  # untouched
        self.assertEqual(self.export(overwrite=True), 3)
        self.assertEqual({row["rollout_id"]: row["label"] for row in self.rows()}["r0"], "")

    def test_export_refuses_a_git_work_tree_that_does_not_ignore_it(self):
        import shutil
        import subprocess
        import tempfile
        if shutil.which("git") is None:
            self.skipTest("git not available")
        with tempfile.TemporaryDirectory() as folder:
            repo = Path(folder)
            subprocess.run(["git", "init", "-q", str(repo)], check=True, capture_output=True)
            (repo / ".gitignore").write_text("kept/\n")
            with self.assertRaises(ContractError) as refused:
                labeling.export_csv(repo / "rollouts.csv", self.rollouts, {}, {})
            self.assertIn("git work tree", str(refused.exception))
            self.assertFalse((repo / "rollouts.csv").exists())
            self.assertEqual(labeling.export_csv(repo / "kept" / "rollouts.csv", self.rollouts, {}, {}), 3)

    def test_round_trip_export_edit_import(self):
        self.export()
        self.edit(r0="yes", r1="no", r2="")
        result = labeling.import_csv(self.csv, self.rollouts, self.labels)
        self.assertEqual((result["added"], result["changed"], result["unchanged"]), (2, 0, 0))
        self.assertEqual(shinpan.read_labels(self.labels), {"r0": True, "r1": False})
        self.assertEqual({line["clan"] for line in self.stored()}, {CLAN})
        again = labeling.import_csv(self.csv, self.rollouts, self.labels)  # same file again changes nothing
        self.assertEqual((again["added"], again["unchanged"]), (0, 2))
        self.assertEqual(len(self.stored()), 2)

    def test_import_accepts_what_shinpan_accepts(self):
        self.export()
        self.edit(r0="Pass", r1="FAIL", r2="1")
        labeling.import_csv(self.csv, self.rollouts, self.labels)
        self.assertEqual(shinpan.read_labels(self.labels), {"r0": True, "r1": False, "r2": True})

    def test_unknown_id_and_bad_value_name_their_rows_and_write_nothing(self):
        self.export()
        self.edit(r0="yes", r1="maybe")
        rows = self.rows()
        rows.append({**rows[0], "rollout_id": "ghost", "label": "no"})
        with self.csv.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=labeling.CSV_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        with self.assertRaises(ContractError) as refused:
            labeling.import_csv(self.csv, self.rollouts, self.labels)
        message = str(refused.exception)
        self.assertIn("row 3: label 'maybe'", message)
        self.assertIn("row 5: unknown rollout id 'ghost'", message)
        self.assertFalse(self.labels.exists())

    def test_conflict_refused_then_overwritten_atomically(self):
        self.session(self.rollouts, "y", "n", "q")
        before = self.labels.read_text()
        self.export()
        self.edit(r0="no", r2="yes")
        with self.assertRaises(ContractError) as refused:
            labeling.import_csv(self.csv, self.rollouts, self.labels)
        self.assertIn("row 2", str(refused.exception))
        self.assertIn("overwrite=True", str(refused.exception))
        self.assertEqual(self.labels.read_text(), before)  # the new r2 was not added either
        result = labeling.import_csv(self.csv, self.rollouts, self.labels, overwrite=True)
        self.assertEqual((result["added"], result["changed"]), (1, 1))
        self.assertEqual(shinpan.read_labels(self.labels), {"r0": False, "r1": False, "r2": True})
        self.assertEqual(len(self.stored()), 3)  # still one line per id
        self.assertEqual([path.name for path in self.labels.parent.iterdir()], ["labels.jsonl"])

    def test_same_label_again_is_not_a_conflict(self):
        self.session(self.rollouts, "y", "q")
        self.export()
        result = labeling.import_csv(self.csv, self.rollouts, self.labels)
        self.assertEqual((result["added"], result["changed"], result["unchanged"]), (0, 0, 1))

    def test_formula_cells_are_escaped_and_restored(self):
        rollouts = [made_rollout("r0", request="=HYPERLINK(\"http://x\")", final="+1 and more"),
                    made_rollout("r1", request="-2+3", final="@SUM(A1)"),
                    made_rollout("r2", request="plain", final="fine")]
        labeling.export_csv(self.csv, rollouts, {}, {})
        rows = self.rows()
        self.assertEqual(rows[0]["request"], "'=HYPERLINK(\"http://x\")")
        self.assertEqual((rows[0]["final_reply"], rows[1]["request"], rows[1]["final_reply"]),
                         ("'+1 and more", "'-2+3", "'@SUM(A1)"))
        self.assertEqual((rows[2]["request"], rows[2]["final_reply"]), ("plain", "fine"))
        for row in rows:
            for cell in row.values():
                self.assertFalse(cell.startswith(labeling.FORMULA_STARTS), cell)
        # a spreadsheet that kept the escape on the id and label cells still imports
        rows[0]["rollout_id"], rows[0]["label"] = "'=r0", "yes"
        known = [made_rollout("=r0")]
        with self.csv.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=labeling.CSV_COLUMNS)
            writer.writeheader()
            writer.writerow(rows[0])
        labeling.import_csv(self.csv, known, self.labels)
        self.assertEqual(shinpan.read_labels(self.labels), {"=r0": True})

    def test_blind_export_hides_student_and_verdict(self):
        verdict = {"judge": "rules/v1", "rollout_id": "r0", "success": True, "reason": "ok"}
        labeling.export_csv(self.csv, self.rollouts, {}, {"r0": verdict}, blind=True)
        self.assertEqual({row["student"] for row in self.rows()} | {row["judge_verdict"] for row in self.rows()}, {""})
        labeling.export_csv(self.csv, self.rollouts, {}, {"r0": verdict}, overwrite=True)
        row = self.rows()[0]
        self.assertEqual((row["student"], row["judge_verdict"]), ("mock:mirror", "yes"))

    def test_csv_without_the_needed_columns_is_refused(self):
        self.csv.write_text("a,b\n1,2\n")
        with self.assertRaises(ContractError):
            labeling.import_csv(self.csv, self.rollouts, self.labels)


class CalibrationTests(LabelFileCase):
    def test_labels_feed_calibrate(self):
        rollouts = []
        for n in range(24):
            good = n % 2 == 0
            rollouts.append(made_rollout(f"r{n:02d}", final="Fixed it." if good else "",
                                         stop="final_reply" if good else "turn_cap"))
        ordered = labeling.pick_rollouts(rollouts, "s")
        counts, _ = self.session(ordered, *["y" if rollout["final_reply"] else "n" for rollout in ordered])
        self.assertEqual((counts["yes"], counts["no"]), (12, 12))
        labels = shinpan.read_labels(self.labels)
        judge = shinpan.RuleJudge()
        verdicts = {rollout["rollout_id"]: judge.judge(rollout) for rollout in rollouts}
        report = shinpan.calibrate(judge.id, verdicts, labels)
        self.assertEqual(report["labels"], 24)
        self.assertEqual(report["agreement"], 1.0)
        self.assertTrue(report["calibrated"])


class ApiTests(unittest.TestCase):
    """Through switchit.api with the stored rollouts of a made-up clan and scripted answers."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.state = Path(folder.name)
        self.folder = kumite.kumite_dir(self.state, CLAN)
        self.folder.mkdir(parents=True)
        rollouts = [made_rollout("r0", student="mock:a"), made_rollout("r1", student="mock:b"),
                    made_rollout("r2", student="mock:a", stop="provider_error"),
                    made_rollout("r3", student="mock:b", calls=[("bash", {"command": "git push --force"}, None)])]
        (self.folder / kumite.ROLLOUTS_FILE).write_text("".join(json.dumps(r) + "\n" for r in rollouts))
        verdict = {"judge": "rules/v1", "rollout_id": "r0", "success": True, "score": 1.0, "reason": "stored reason",
                   "error": None}
        (self.folder / shinpan.VERDICTS_FILE).write_text(json.dumps(verdict) + "\n")
        self.labels = self.state / "shinpan" / "labels.jsonl"

    def interactive(self, *answers, **options):
        shown = []
        counts = api.label_interactively(Keys(*answers), show=shown.append, state_dir=self.state, **options)
        return counts, "\n".join(shown)

    def test_an_interactive_session(self):
        counts, shown = self.interactive("y", "n", "y")
        self.assertEqual(set(shinpan.read_labels(self.labels)), {"r0", "r1", "r3"})  # r2 is a provider error
        self.assertEqual((counts["yes"], counts["no"]), (2, 1))
        self.assertEqual(counts["labels_path"], str(self.labels))
        self.assertIn("stored reason", shown)
        self.assertIn("DESTRUCTIVE", shown)
        self.assertTrue(any("api.calibrate_judge(labels=" in line for line in counts["next"]))
        self.assertTrue(any(f"at least {shinpan.MIN_LABELS} labels" in line for line in counts["next"]))
        again, shown = self.interactive("q")
        self.assertEqual((again["yes"], again["no"], again["shown"]), (0, 0, 0))
        self.assertNotIn("rollout: r0", shown)

    def test_nothing_is_printed_without_a_show_callable(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            api.label_interactively(Keys("y", "q"), state_dir=self.state)
        self.assertEqual(out.getvalue(), "")
        self.assertEqual(len(shinpan.read_labels(self.labels)), 1)

    def test_blind_student_filter_and_limit(self):
        keys = Keys("s", "s")
        shown = []
        counts = api.label_interactively(keys, show=shown.append, state_dir=self.state, blind=True,
                                         candidates=["mock:b"], limit=1)
        text = "\n".join(shown)
        self.assertNotIn("mock:b", text)
        self.assertNotIn("stored reason", text)
        self.assertEqual((counts["shown"], counts["skipped"]), (1, 1))
        self.assertEqual(keys.prompts, 1)

    def test_label_cards_then_add_labels(self):
        cards = api.label_cards(state_dir=self.state)
        self.assertEqual({card["rollout_id"] for card in cards["cards"]}, {"r0", "r1", "r3"})
        self.assertEqual((cards["labelled"], cards["remaining"]), (0, 3))
        self.assertTrue(all(card["category"] == CLAN for card in cards["cards"]))
        self.assertTrue(any("stored reason" in "\n".join(card["lines"]) for card in cards["cards"]))
        blind = api.label_cards(state_dir=self.state, blind=True, limit=1)
        self.assertEqual(len(blind["cards"]), 1)
        self.assertNotIn("stored reason", "\n".join(blind["cards"][0]["lines"]))
        added = api.add_labels({"r0": "yes", "r1": False}, state_dir=self.state)
        self.assertEqual((added["added"], added["total"]), (2, 2))
        self.assertEqual(shinpan.read_labels(self.labels), {"r0": True, "r1": False})
        self.assertEqual({card["rollout_id"] for card in api.label_cards(state_dir=self.state)["cards"]}, {"r3"})
        for bad in ({"r0": "no"}, {"nope": "yes"}, {"r3": "maybe"}, {"r3": 1}):
            with self.subTest(labels=bad), self.assertRaises(ContractError):
                api.add_labels(bad, state_dir=self.state)
        self.assertEqual(shinpan.read_labels(self.labels), {"r0": True, "r1": False})  # refusals wrote nothing
        with self.assertRaises(ContractError):  # one bad label refuses the whole call
            api.add_labels({"r3": "yes", "r0": "no"}, state_dir=self.state)
        self.assertNotIn("r3", shinpan.read_labels(self.labels))

    def test_export_edit_import(self):
        target = self.state / "out.csv"
        self.assertEqual(api.export_labels(target, state_dir=self.state)["rows"], 3)
        with target.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        rows[0]["label"] = "yes"
        with target.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=labeling.CSV_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        imported = api.import_labels(target, state_dir=self.state)
        self.assertEqual((imported["added"], imported["total"]), (1, 1))
        self.assertEqual(len(shinpan.read_labels(self.labels)), 1)

    def test_a_named_model_judge_is_never_built_or_contacted(self):
        with (self.folder / shinpan.VERDICTS_FILE).open("a") as stream:
            for rollout_id in ("r0", "r1", "r3"):
                stream.write(json.dumps({"judge": "llm:fireworks:some-model/r1", "rollout_id": rollout_id,
                                         "success": False, "score": 0.0, "reason": "model said so",
                                         "error": None}) + "\n")
        with patch("switchit.trial.build_candidate", side_effect=AssertionError("built a candidate")), \
                patch("switchit.shinpan.build_judge", side_effect=AssertionError("built a judge")):
            counts, shown = self.interactive("q", judge="fireworks:some-model")
            cards = api.label_cards(state_dir=self.state, judge="fireworks:some-model")
        self.assertIn("model said so", shown)
        self.assertIn("model said so", "\n".join(cards["cards"][0]["lines"]))
        self.assertTrue(any("judge='fireworks:some-model'" in line for line in counts["next"]))

    def test_refusals(self):
        target = self.state / "again.csv"
        api.export_labels(target, state_dir=self.state)
        with self.assertRaises(ContractError) as exists:
            api.export_labels(target, state_dir=self.state)
        self.assertIn("already exists", str(exists.exception))
        self.assertEqual(api.export_labels(target, state_dir=self.state, overwrite=True)["rows"], 3)
        with self.assertRaises(ContractError):
            api.label_cards(state_dir=self.state, limit=0)
        with self.assertRaises(ContractError):
            api.label_interactively("not callable", state_dir=self.state)
        empty = self.state / "empty"
        for call in (lambda: api.label_cards(state_dir=empty), lambda: api.add_labels({}, state_dir=empty),
                     lambda: api.label_interactively(Keys(), state_dir=empty),
                     lambda: api.export_labels(self.state / "x.csv", state_dir=empty),
                     lambda: api.import_labels(target, state_dir=empty)):
            with self.assertRaises(api.NotReadyError) as nothing:
                call()
            self.assertIn("No stored rollouts", str(nothing.exception))

    def test_calibrate_still_works_alongside(self):
        self.interactive("y", "y", "n")
        calibration = api.calibrate_judge(self.labels, state_dir=self.state)
        self.assertEqual(calibration["report"]["judge"], "rules/v1")
        self.assertEqual(calibration["report"]["labels"], 3)


if __name__ == "__main__":
    unittest.main()
