"""Glide: choosing a model, accepting a route from evidence, rolling it back, and deciding per call."""
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest

from switchit import bar, roost, router, routelog
from switchit.contracts import ContractError

CATEGORY = "pytest + failing + .py"
OTHER = "readme + documentation + .md"
DIGEST = "d1g3st"
NOW = "2026-12-09T10:00:00Z"
LATER = "2026-12-10T10:00:00Z"
SECRET_WORD = "zanzibarquartz"


def route_entry(model="claude-small", provider="anthropic", previous=None):
    return {"model": model, "provider": provider, "candidate": f"{provider}:{model}", "accepted_at": NOW,
            "evidence": {}, "previous": previous}


def routes_doc(**by_category):
    return {"routes_version": 1, "routes": dict(by_category), "history": []}


def row(candidate="anthropic:claude-small", model="claude-small", provider="anthropic", **fields):
    base = {"candidate": candidate, "provider": provider, "model": model, "cases": 40, "errors": 0,
            "score": 0.93, "score_low": 0.91, "gap": 0.01, "gap_high": 0.03,
            "cost_usd": 0.0011, "cost_ratio": 0.21, "complete": True, "passed": True,
            "reasons": []}
    base.update(fields)
    return base


def results_doc(rows=None, pick="anthropic:claude-small", tests_file=None, **fields):
    doc = {"trial_version": 1, "category": CATEGORY, "slug": "pytest-failing-py-3fa91c",
           "tests": {"file": tests_file, "digest": DIGEST, "cases": 40},
           "candidates": [row()] if rows is None else rows, "pick": pick, "finished_at": NOW}
    doc.update(fields)
    return doc


def bar_doc(reviewed=True, **rule):
    document = {"bar_version": 1, "defaults": {}, "categories": {}}
    bar.set_rule(document, CATEGORY, reviewed=reviewed, **{"min_score": 0.9, "max_cost_ratio": 1.0, **rule})
    return document


class FakeClassifier:
    def __init__(self, category=CATEGORY, confidence=0.61, reason="matched", error=None):
        self.found = {"category": category, "confidence": confidence, "margin": 0.3,
                      "runner_up": None, "reason": reason}
        self.error = error
        self.seen = []

    def classify(self, messages):
        self.seen.append(messages)
        if self.error:
            raise self.error
        return dict(self.found)


class TempCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self.routes_path = self.dir / "routes.json"
        self.results_path = self.dir / "trials" / "slug" / "results.json"

    def write_json(self, path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")

    def write_results(self, doc=None):
        self.write_json(self.results_path, doc or results_doc())

    def read_routes(self):
        return json.loads(self.routes_path.read_text(encoding="utf-8"))


class LoadSaveTests(TempCase):
    def test_missing_file_is_an_empty_document(self):
        self.assertEqual(router.load_routes(self.routes_path),
                         {"routes_version": 1, "routes": {}, "history": []})

    def test_save_then_load_round_trips(self):
        doc = routes_doc(**{CATEGORY: route_entry()})
        router.save_routes(doc, self.routes_path)
        self.assertEqual(router.load_routes(self.routes_path), doc)

    def test_wrong_version_or_garbage_is_a_contract_error(self):
        self.write_json(self.routes_path, {"routes_version": 2, "routes": {}, "history": []})
        with self.assertRaises(ContractError):
            router.load_routes(self.routes_path)
        self.routes_path.write_text("{not json", encoding="utf-8")
        with self.assertRaises(ContractError):
            router.load_routes(self.routes_path)
        with self.assertRaises(ContractError):
            router.save_routes({"routes_version": 1, "routes": [], "history": []}, self.routes_path)


class ChooseTests(unittest.TestCase):
    routes = routes_doc(**{CATEGORY: route_entry()})

    def test_rule_1_no_category_keeps_the_original(self):
        found = router.choose(None, "claude-big", self.routes, "anthropic")
        self.assertEqual(found, {"model": "claude-big", "reason": "unsure", "routed": False, "route": None})

    def test_rule_2_unknown_category_keeps_the_original(self):
        found = router.choose("never seen", "claude-big", self.routes)
        self.assertEqual(found, {"model": "claude-big", "reason": "no_route", "routed": False, "route": None})
        self.assertEqual(router.choose(CATEGORY, "claude-big", routes_doc())["reason"], "no_route")

    def test_rule_3_a_route_for_another_provider_is_not_applied(self):
        found = router.choose(CATEGORY, "gpt-big", self.routes, "openai")
        self.assertEqual((found["model"], found["reason"], found["routed"]), ("gpt-big", "other_provider", False))
        self.assertEqual(found["route"]["model"], "claude-small")

    def test_rule_3_is_skipped_without_a_provider_or_a_route_provider(self):
        self.assertEqual(router.choose(CATEGORY, "claude-big", self.routes)["reason"], "route")
        anywhere = routes_doc(**{CATEGORY: route_entry(provider=None)})
        found = router.choose(CATEGORY, "gpt-big", anywhere, "openai")
        self.assertEqual((found["model"], found["reason"], found["routed"]), ("claude-small", "route", True))

    def test_rule_4_same_model(self):
        found = router.choose(CATEGORY, "claude-small", self.routes, "anthropic")
        self.assertEqual((found["model"], found["reason"], found["routed"]), ("claude-small", "same_model", False))

    def test_rule_5_route(self):
        found = router.choose(CATEGORY, "claude-big", self.routes, "anthropic")
        self.assertEqual((found["model"], found["reason"], found["routed"]), ("claude-small", "route", True))
        self.assertEqual(found["route"], self.routes["routes"][CATEGORY])

    def test_reasons_are_the_ones_the_spec_lists(self):
        self.assertEqual(router.REASONS, ("route", "no_route", "unsure", "same_model", "other_provider", "error"))

    def test_a_broken_route_entry_keeps_the_original(self):
        broken = routes_doc(**{CATEGORY: {"provider": "anthropic"}})
        self.assertEqual(router.choose(CATEGORY, "claude-big", broken)["reason"], "no_route")


class AcceptTests(TempCase):
    def accept(self, doc=None, bar_=None, **kwargs):
        self.write_results(doc)
        return router.route_accept(self.routes_path, self.results_path, bar_ or bar_doc(), now=NOW, **kwargs)

    def assert_refused(self, message_part, doc=None, bar_=None, **kwargs):
        before = self.routes_path.read_bytes() if self.routes_path.exists() else None
        with self.assertRaises(ContractError) as caught:
            self.accept(doc, bar_, **kwargs)
        self.assertIn(message_part, str(caught.exception))
        after = self.routes_path.read_bytes() if self.routes_path.exists() else None
        self.assertEqual(before, after)

    def test_happy_path_writes_the_route_with_its_evidence(self):
        entry = self.accept()
        self.assertEqual(entry["model"], "claude-small")
        self.assertEqual((entry["provider"], entry["candidate"]), ("anthropic", "anthropic:claude-small"))
        self.assertEqual((entry["accepted_at"], entry["previous"]), (NOW, None))
        evidence = entry["evidence"]
        self.assertEqual(evidence["results"], os.path.abspath(self.results_path))
        self.assertTrue(os.path.isabs(evidence["results"]))
        self.assertEqual({k: evidence[k] for k in ("tests_digest", "score", "cases", "cost_usd", "cost_ratio")},
                         {"tests_digest": DIGEST, "score": 0.93, "cases": 40, "cost_usd": 0.0011, "cost_ratio": 0.21})
        self.assertEqual(evidence["bar"], {"min_score": 0.9, "max_cost_usd": None, "max_cost_ratio": 1.0, "max_gap": 0.05, "min_cases": 30})
        saved = self.read_routes()
        self.assertEqual(saved["routes_version"], 1)
        self.assertEqual(saved["routes"][CATEGORY], entry)
        self.assertEqual(saved["history"], [{"time": NOW, "action": "accept", "category": CATEGORY,
                                             "model": "claude-small", "evidence": evidence["results"]}])

    def test_refuses_a_bar_that_is_still_a_draft(self):
        self.assert_refused("still a draft", bar_=bar_doc(reviewed=False))
        self.assert_refused("still a draft", bar_={"bar_version": 1, "defaults": {}, "categories": {}})

    def test_refuses_with_no_pick_and_no_candidate(self):
        self.assert_refused("no candidate passed", doc=results_doc(rows=[row(passed=False)], pick=None))

    def test_refuses_a_candidate_that_is_not_in_the_results(self):
        self.assert_refused("not in the trial results", candidate="openai:nothing")

    def test_refuses_a_candidate_that_did_not_pass(self):
        failing = row("groq:small", "small", "groq", passed=False, reasons=["score_below_bar"], score=0.4)
        self.assert_refused("did not pass", doc=results_doc(rows=[row(), failing]), candidate="groq:small")

    def test_refuses_a_candidate_that_is_not_complete(self):
        self.assert_refused("every case", doc=results_doc(rows=[row(complete=False)]))

    def test_refuses_a_trial_run_without_a_reference(self):
        self.assert_refused("no_reference", doc=results_doc(rows=[row(gap=None, gap_high=None)]))

    def test_refuses_a_candidate_too_far_below_the_reference(self):
        self.assert_refused("gap_above_bar", doc=results_doc(rows=[row(gap=0.2, gap_high=0.25)]))

    def test_refuses_the_reference_row_itself(self):
        reference = row("anthropic:claude-big (reference)", "claude-big", passed=False, reasons=["reference"],
                        reference=True)
        self.assert_refused("did not pass", doc=results_doc(rows=[reference, row()]),
                            candidate="anthropic:claude-big (reference)")

    def test_refuses_when_the_bar_was_raised_since_the_trial(self):
        self.assert_refused("score_below_bar", bar_=bar_doc(min_score=0.95))
        self.assert_refused("cost_ratio_above_bar", bar_=bar_doc(max_cost_ratio=0.1))

    def test_refuses_when_the_tests_file_has_another_digest(self):
        tests_file = self.dir / "bench" / "slug.json"
        self.write_json(tests_file, {"bench_version": 1, "digest": "something else"})
        self.assert_refused("tests changed", doc=results_doc(tests_file=str(tests_file)))

    def test_accepts_when_the_tests_file_matches_or_is_gone(self):
        tests_file = self.dir / "bench" / "slug.json"
        self.write_json(tests_file, {"bench_version": 1, "digest": DIGEST})
        self.accept(results_doc(tests_file=str(tests_file)))
        self.routes_path.unlink()
        self.accept(results_doc(tests_file=str(self.dir / "bench" / "gone.json")))
        self.assertIn(CATEGORY, self.read_routes()["routes"])

    def test_refuses_the_wrong_trial_version(self):
        self.assert_refused("trial version", doc=results_doc(trial_version=2))

    def test_refuses_a_missing_or_garbled_results_file(self):
        with self.assertRaises(ContractError):
            router.route_accept(self.routes_path, self.dir / "none.json", bar_doc(), now=NOW)
        self.results_path.parent.mkdir(parents=True)
        self.results_path.write_text("[1, 2", encoding="utf-8")
        with self.assertRaises(ContractError):
            router.route_accept(self.routes_path, self.results_path, bar_doc(), now=NOW)
        self.assertFalse(self.routes_path.exists())

    def test_a_named_candidate_other_than_the_pick_is_accepted_when_it_passed(self):
        other = row("groq:small", "small", "groq", cost_usd=0.002)
        entry = self.accept(results_doc(rows=[row(), other]), candidate="groq:small")
        self.assertEqual((entry["model"], entry["provider"], entry["candidate"]), ("small", "groq", "groq:small"))

    def test_a_row_without_a_provider_is_a_route_for_any_provider(self):
        entry = self.accept(results_doc(rows=[row(provider=None)]))
        self.assertIsNone(entry["provider"])
        self.assertEqual(router.choose(CATEGORY, "gpt-big", self.read_routes(), "openai")["reason"], "route")

    def test_a_trial_with_no_pick_still_needs_a_named_candidate(self):
        doc = results_doc(pick=None)
        self.assert_refused("no candidate passed", doc=doc)
        self.assertEqual(self.accept(doc, candidate="anthropic:claude-small")["model"], "claude-small")


class RollbackTests(TempCase):
    def accept(self, candidate, row_, now):
        self.write_results(results_doc(rows=[row_], pick=row_["candidate"]))
        return router.route_accept(self.routes_path, self.results_path, bar_doc(), now=now)

    def test_second_route_keeps_the_first_and_rollbacks_walk_back(self):
        first = self.accept("a", row(), NOW)
        second = self.accept("b", row("groq:small", "small", "groq"), LATER)
        self.assertEqual(second["previous"], first)
        self.assertEqual(self.read_routes()["routes"][CATEGORY]["model"], "small")

        restored = router.rollback(self.routes_path, CATEGORY, now="2026-12-11T10:00:00Z")
        self.assertEqual(restored, first)
        self.assertEqual(self.read_routes()["routes"][CATEGORY], first)

        self.assertIsNone(router.rollback(self.routes_path, CATEGORY, now="2026-12-12T10:00:00Z"))
        self.assertNotIn(CATEGORY, self.read_routes()["routes"])

        with self.assertRaises(ContractError):
            router.rollback(self.routes_path, CATEGORY)

        history = self.read_routes()["history"]
        self.assertEqual([(line["action"], line["model"]) for line in history],
                         [("accept", "claude-small"), ("accept", "small"),
                          ("rollback", "claude-small"), ("rollback", None)])
        self.assertEqual([line["category"] for line in history], [CATEGORY] * 4)

    def test_rollback_of_an_unrouted_category_writes_nothing(self):
        with self.assertRaises(ContractError):
            router.rollback(self.routes_path, CATEGORY)
        self.assertFalse(self.routes_path.exists())


class RouterTests(TempCase):
    def setUp(self):
        super().setUp()
        router.save_routes(routes_doc(**{CATEGORY: route_entry()}), self.routes_path)
        self.log_dir = self.dir / "routelog"
        self.log = routelog.RouteLog(self.log_dir)
        self.messages = [{"role": "user", "content": f"please fix {SECRET_WORD} now"}]

    def make(self, classifier=None, mode="watch", log="default"):
        return router.Router(classifier or FakeClassifier(), self.routes_path,
                             self.log if log == "default" else log, mode)

    def log_lines(self):
        return list(routelog.read(self.log_dir))

    def test_watch_mode_logs_the_choice_and_sends_the_original(self):
        decision = self.make().decide(self.messages, "claude-big", provider="anthropic", trace_id="proxy:ab12")
        self.assertEqual(decision, {"mode": "watch", "category": CATEGORY, "confidence": 0.61,
                                    "original_model": "claude-big", "chosen_model": "claude-small",
                                    "send_model": "claude-big", "reason": "route", "detail": "matched"})

    def test_live_mode_sends_the_chosen_model(self):
        decision = self.make(mode="live").decide(self.messages, "claude-big", provider="anthropic")
        self.assertEqual((decision["chosen_model"], decision["send_model"]), ("claude-small", "claude-small"))

    def test_unsure_and_no_route_keep_the_original_even_live(self):
        unsure = self.make(FakeClassifier(category=None, confidence=0.1, reason="low_similarity"), "live")
        decision = unsure.decide(self.messages, "claude-big")
        self.assertEqual((decision["reason"], decision["send_model"], decision["detail"]),
                         ("unsure", "claude-big", "low_similarity"))
        other = self.make(FakeClassifier(category=OTHER), "live").decide(self.messages, "claude-big")
        self.assertEqual((other["reason"], other["send_model"]), ("no_route", "claude-big"))

    def test_other_provider_and_same_model_keep_the_original(self):
        live = self.make(mode="live")
        self.assertEqual(live.decide(self.messages, "gpt-big", provider="openai")["send_model"], "gpt-big")
        self.assertEqual(live.decide(self.messages, "claude-small", provider="anthropic")["reason"], "same_model")

    def test_decisions_count_and_the_classifier_gets_the_messages(self):
        classifier = FakeClassifier()
        glide = self.make(classifier)
        self.assertEqual(glide.decisions, 0)
        for _ in range(3):
            glide.decide(self.messages, "claude-big")
        self.assertEqual(glide.decisions, 3)
        self.assertEqual(classifier.seen, [self.messages] * 3)

    def test_one_log_line_per_decision_and_never_message_text(self):
        glide = self.make()
        glide.decide(self.messages, "claude-big", provider="anthropic", trace_id="proxy:ab12")
        glide.decide(self.messages, "claude-small", provider="anthropic")
        lines = self.log_lines()
        self.assertEqual(len(lines), 2)
        first = lines[0]
        self.assertEqual({k: first[k] for k in ("mode", "category", "confidence", "original_model", "chosen_model",
                                                "reason", "detail", "provider", "trace_id")},
                         {"mode": "watch", "category": CATEGORY, "confidence": 0.61, "original_model": "claude-big",
                          "chosen_model": "claude-small", "reason": "route", "detail": "matched",
                          "provider": "anthropic", "trace_id": "proxy:ab12"})
        self.assertEqual(lines[1]["reason"], "same_model")
        self.assertNotIn("trace_id", lines[1])
        for path in self.log_dir.glob("*.jsonl"):
            self.assertNotIn(SECRET_WORD, path.read_text(encoding="utf-8"))

    def test_without_a_log_decide_still_works(self):
        self.assertEqual(self.make(log=None).decide(self.messages, "claude-big")["reason"], "route")

    def touch_forward(self):
        stat = self.routes_path.stat()
        os.utime(self.routes_path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))

    def test_picks_up_an_accepted_route_and_a_rollback_without_a_rebuild(self):
        router.save_routes(routes_doc(), self.routes_path)
        glide = self.make(mode="live")
        self.assertEqual(glide.decide(self.messages, "claude-big")["reason"], "no_route")
        router.save_routes(routes_doc(**{CATEGORY: route_entry("claude-tiny")}), self.routes_path)
        self.touch_forward()
        self.assertEqual(glide.decide(self.messages, "claude-big")["send_model"], "claude-tiny")
        router.save_routes(routes_doc(), self.routes_path)
        self.assertEqual(glide.decide(self.messages, "claude-big")["reason"], "no_route")

    def test_a_change_of_size_alone_is_seen(self):
        glide = self.make(mode="live")
        self.assertEqual(glide.decide(self.messages, "claude-big")["send_model"], "claude-small")
        stat = self.routes_path.stat()
        router.save_routes(routes_doc(**{CATEGORY: route_entry("claude-tiny-model")}), self.routes_path)
        os.utime(self.routes_path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        self.assertEqual(glide.decide(self.messages, "claude-big")["send_model"], "claude-tiny-model")

    def test_a_deleted_routes_file_means_no_routes(self):
        glide = self.make(mode="live")
        self.routes_path.unlink()
        self.assertEqual(glide.decide(self.messages, "claude-big")["reason"], "no_route")

    def test_a_classifier_that_raises_gives_error_and_the_original_model(self):
        glide = self.make(FakeClassifier(error=RuntimeError(f"boom {SECRET_WORD}")), "live")
        decision = glide.decide(self.messages, "claude-big", provider="anthropic")
        self.assertEqual((decision["reason"], decision["send_model"], decision["chosen_model"], decision["category"]),
                         ("error", "claude-big", "claude-big", None))
        self.assertEqual(glide.decisions, 1)
        lines = self.log_lines()
        self.assertEqual([line["reason"] for line in lines], ["error"])
        self.assertIsNone(lines[0]["category"])
        self.assertNotIn(SECRET_WORD, json.dumps(lines))

    def test_a_log_folder_that_cannot_be_written_is_ignored(self):
        blocker = self.dir / "blocked"
        blocker.write_text("a file where the log folder should be", encoding="utf-8")
        glide = self.make(log=routelog.RouteLog(blocker / "routelog"))
        self.assertEqual(glide.decide(self.messages, "claude-big")["reason"], "route")

    def test_an_empty_original_model_is_passed_through(self):
        decision = self.make().decide(self.messages, "")
        self.assertEqual((decision["original_model"], decision["send_model"]), ("", ""))
        self.assertEqual(self.make(log=None).decide(self.messages, None)["send_model"], None)

    def test_a_corrupt_routes_file_keeps_the_last_good_routes(self):
        glide = self.make(mode="live")
        self.assertEqual(glide.decide(self.messages, "claude-big")["send_model"], "claude-small")
        self.routes_path.write_text("{ this is not json", encoding="utf-8")
        self.touch_forward()
        self.assertEqual(glide.decide(self.messages, "claude-big")["send_model"], "claude-small")

    def test_a_corrupt_routes_file_at_start_means_no_routes(self):
        self.routes_path.write_text("nope", encoding="utf-8")
        self.assertEqual(self.make().decide(self.messages, "claude-big")["reason"], "no_route")

    def test_a_mode_outside_the_log_modes_is_refused(self):
        with self.assertRaises(ContractError):
            router.Router(FakeClassifier(), self.routes_path, None, "sideways")
        for mode in routelog.MODES:
            self.assertEqual(router.Router(FakeClassifier(), self.routes_path, None, mode).mode, mode)


class RealClassifierTests(TempCase):
    THEMES = {
        "tests": ("Fix the failing pytest suite in parser module", "bash", "pytest tests/test_parser.py"),
        "docs": ("Write the readme documentation section for install", "edit", "README.md"),
        "deploy": ("Deploy the service to railway and check health logs", "railway_deploy", "service"),
    }

    def trajectory(self, theme, index):
        request, tool, argument = self.THEMES[theme]
        return {"trajectory_id": f"codex:{theme}-{index:02d}", "agent": "codex", "session_id": f"{theme}-{index:02d}",
                "first_request": f"{request} #{index}", "counts": {"user_turns": 1, "replies": 1},
                "steps": [{"role": "user", "text": f"{request} #{index}"},
                          {"role": "assistant", "text": "", "tool_calls": [{"name": tool, "arguments": {"input": argument}}]},
                          {"role": "tool", "text": "ok"},
                          {"role": "assistant", "text": "Done.", "tool_calls": []}]}

    def test_accept_then_decide_with_a_real_roost_classifier(self):
        taxonomy = roost.build([self.trajectory(t, i) for t in self.THEMES for i in range(10)])
        classifier = roost.Classifier(taxonomy)
        names = {g["trajectory_ids"][0].split(":")[1].split("-")[0]: g["name"] for g in taxonomy["groups"]}
        category = names["tests"]

        self.write_results(results_doc(category=category))
        document = {"bar_version": 1, "defaults": {}, "categories": {}}
        bar.set_rule(document, category, min_score=0.9)
        router.route_accept(self.routes_path, self.results_path, document, now=NOW)

        log_dir = self.dir / "routelog"
        glide = router.Router(classifier, self.routes_path, routelog.RouteLog(log_dir), "live")
        asking = [{"role": "user", "content": f"Please fix the failing pytest suite {SECRET_WORD}"}]
        decision = glide.decide(asking, "claude-big", provider="anthropic")
        self.assertEqual((decision["category"], decision["reason"], decision["send_model"]),
                         (category, "route", "claude-small"))
        docs = glide.decide([{"role": "user", "content": "Write the readme documentation"}], "claude-big")
        self.assertEqual((docs["category"], docs["send_model"]), (names["docs"], "claude-big"))
        vague = glide.decide([{"role": "user", "content": "hello"}], "claude-big")
        self.assertEqual((vague["category"], vague["reason"], vague["send_model"]), (None, "unsure", "claude-big"))
        self.assertEqual(len(list(routelog.read(log_dir))), 3)
        for path in log_dir.glob("*.jsonl"):
            self.assertNotIn(SECRET_WORD, path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
