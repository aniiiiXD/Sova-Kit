"""The bar: drafting, validation, judging, picking and prices, on made-up data in temp folders."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from switchit import bar
from switchit.contracts import ContractError


def made_up_profile():
    return {
        "pytest + failing + .py": {
            "trajectories": 10, "median_tokens": 51000, "finished_rate": 0.9, "median_cost_usd": 0.12,
            "by_model": {"model-big": {"trajectories": 8}, "model-mid": {"trajectories": 2}},
        },
        "readme + docs + .md": {
            "trajectories": 3, "median_tokens": 4000, "finished_rate": 1.0,
            "by_model": {},
        },
    }


def good_bar():
    return bar.draft(made_up_profile())


def rule(**changes):
    return {**bar.DEFAULTS, "category": "c", "reviewed": False, **changes}


class DraftTests(unittest.TestCase):
    def test_every_draft_limits_cost_to_not_dearer_than_now(self):
        categories = good_bar()["categories"]
        self.assertEqual(categories["pytest + failing + .py"]["max_cost_ratio"], 1.0)
        self.assertEqual(categories["readme + docs + .md"]["max_cost_ratio"], 1.0)

    def test_drafted_from_fields(self):
        categories = good_bar()["categories"]
        self.assertEqual(categories["pytest + failing + .py"]["drafted_from"], {
            "trajectories": 10, "main_model": "model-big", "median_tokens": 51000,
            "median_cost_usd": 0.12, "finished_rate": 0.9})
        self.assertEqual(categories["readme + docs + .md"]["drafted_from"], {
            "trajectories": 3, "main_model": None, "median_tokens": 4000,
            "median_cost_usd": None, "finished_rate": 1.0})

    def test_shape_matches_the_file_format(self):
        drafted = good_bar()
        self.assertEqual(list(drafted), ["bar_version", "note", "defaults", "categories"])
        self.assertEqual(drafted["bar_version"], 1)
        self.assertEqual(drafted["defaults"], bar.DEFAULTS)
        self.assertEqual(list(drafted["categories"]["pytest + failing + .py"]),
                         ["min_score", "max_cost_ratio", "max_gap", "reviewed", "drafted_from"])

    def test_every_draft_is_unreviewed_with_the_default_score(self):
        for entry in good_bar()["categories"].values():
            self.assertIs(entry["reviewed"], False)
            self.assertEqual(entry["min_score"], 0.8)

    def test_reviewed_entry_survives_even_for_a_vanished_category(self):
        previous = good_bar()
        bar.set_rule(previous, "pytest + failing + .py", min_score=0.9)
        bar.set_rule(previous, "gone + category", min_cases=9)
        kept = copy.deepcopy(previous["categories"])
        again = bar.draft(made_up_profile(), previous)
        self.assertEqual(again["categories"]["pytest + failing + .py"], kept["pytest + failing + .py"])
        self.assertEqual(again["categories"]["gone + category"], kept["gone + category"])

    def test_unreviewed_entry_is_drafted_again(self):
        previous = good_bar()
        previous["categories"]["readme + docs + .md"]["min_score"] = 0.3
        again = bar.draft(made_up_profile(), previous)
        self.assertEqual(again["categories"]["readme + docs + .md"]["min_score"], 0.8)

    def test_unreviewed_entry_for_a_vanished_category_is_dropped(self):
        previous = good_bar()
        again = bar.draft({"readme + docs + .md": made_up_profile()["readme + docs + .md"]}, previous)
        self.assertEqual(list(again["categories"]), ["readme + docs + .md"])

    def test_edited_defaults_are_kept_and_feed_the_draft(self):
        previous = good_bar()
        previous["defaults"]["min_score"] = 0.6
        previous["defaults"]["min_cases"] = 12
        again = bar.draft(made_up_profile(), previous)
        self.assertEqual(again["defaults"]["min_cases"], 12)
        self.assertEqual(again["categories"]["pytest + failing + .py"]["min_score"], 0.6)

    def test_empty_profile_gives_a_valid_bar_with_no_categories(self):
        drafted = bar.draft({})
        self.assertEqual(drafted["categories"], {})
        self.assertIs(bar.validate(drafted), drafted)

    def test_previous_is_not_changed(self):
        previous = good_bar()
        before = copy.deepcopy(previous)
        bar.draft({}, previous)
        self.assertEqual(previous, before)

    def test_invalid_previous_is_refused(self):
        with self.assertRaises(ContractError):
            bar.draft({}, {"bar_version": 2})


class ValidateTests(unittest.TestCase):
    def assert_bad(self, change):
        broken = good_bar()
        change(broken)
        with self.assertRaises(ContractError):
            bar.validate(broken)

    def test_good_bar_passes(self):
        good = good_bar()
        self.assertIs(bar.validate(good), good)

    def test_bad_values_in_an_entry(self):
        entry = lambda b: b["categories"]["pytest + failing + .py"]
        for name, value in (("min_score", 1.5), ("min_score", -0.1), ("min_score", True), ("min_score", "0.8"),
                            ("max_cost_usd", -1), ("max_cost_usd", "1"),
                            ("max_cost_ratio", 0), ("max_cost_ratio", -1.0),
                            ("min_cases", 0), ("min_cases", 2.5), ("min_cases", 5.0), ("min_cases", True),
                            ("pick", "best"), ("reviewed", "yes"), ("reviewed", 1),
                            ("note", 3), ("drafted_from", [])):
            with self.subTest(name=name, value=value):
                self.assert_bad(lambda b, n=name, v=value: entry(b).__setitem__(n, v))

    def test_bad_values_in_defaults(self):
        for name, value in (("min_score", 2), ("max_cost_usd", -0.5), ("max_cost_ratio", 0),
                            ("min_cases", 0), ("pick", "fastest")):
            with self.subTest(name=name):
                self.assert_bad(lambda b, n=name, v=value: b["defaults"].__setitem__(n, v))

    def test_nan_and_infinity_are_refused(self):
        self.assert_bad(lambda b: b["defaults"].__setitem__("max_cost_usd", float("inf")))
        self.assert_bad(lambda b: b["defaults"].__setitem__("min_score", float("nan")))

    def test_reviewed_is_not_a_default(self):
        self.assert_bad(lambda b: b["defaults"].__setitem__("reviewed", False))

    def test_unknown_keys(self):
        self.assert_bad(lambda b: b["defaults"].__setitem__("min_scor", 0.5))
        self.assert_bad(lambda b: b["categories"]["pytest + failing + .py"].__setitem__("max_cost", 1))
        self.assert_bad(lambda b: b.__setitem__("default", {}))

    def test_wrong_version_or_shape(self):
        self.assert_bad(lambda b: b.__setitem__("bar_version", 2))
        self.assert_bad(lambda b: b.pop("bar_version"))
        self.assert_bad(lambda b: b.__setitem__("categories", []))
        self.assert_bad(lambda b: b["categories"].__setitem__("x", "not an entry"))
        with self.assertRaises(ContractError):
            bar.validate([])

    def test_a_minimal_bar_is_valid(self):
        bar.validate({"bar_version": 1})


class LoadSaveTests(unittest.TestCase):
    def test_load_returns_none_for_a_missing_file(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertIsNone(bar.load(Path(folder) / "bar.json"))

    def test_save_then_load_round_trips(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "state" / "bar.json"
            good = good_bar()
            bar.save(good, path)
            self.assertEqual(bar.load(path), good)

    def test_save_refuses_an_invalid_bar_and_leaves_no_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bar.json"
            broken = good_bar()
            broken["defaults"]["min_score"] = 9
            with self.assertRaises(ContractError):
                bar.save(broken, path)
            self.assertFalse(path.exists())
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_load_rejects_a_bad_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bar.json"
            path.write_text("{not json", encoding="utf-8")
            with self.assertRaises(ContractError):
                bar.load(path)
            path.write_text(json.dumps({"bar_version": 1, "defaults": {"min_cases": 0}}), encoding="utf-8")
            with self.assertRaises(ContractError):
                bar.load(path)


class ResolveTests(unittest.TestCase):
    def test_entry_overlays_defaults(self):
        bar_ = good_bar()
        bar_["defaults"]["min_cases"] = 7
        resolved = bar.resolve(bar_, "pytest + failing + .py")
        self.assertEqual(resolved, {"category": "pytest + failing + .py", "min_score": 0.8,
                                    "max_cost_usd": None, "max_cost_ratio": 1.0, "max_gap": 0.05, "min_cases": 7,
                                    "pick": "cheapest", "reviewed": False})

    def test_reviewed_flag_comes_from_the_entry(self):
        bar_ = bar.set_rule(good_bar(), "pytest + failing + .py", min_score=0.95)
        resolved = bar.resolve(bar_, "pytest + failing + .py")
        self.assertIs(resolved["reviewed"], True)
        self.assertEqual(resolved["min_score"], 0.95)

    def test_unknown_category_gets_the_defaults_unreviewed(self):
        resolved = bar.resolve(good_bar(), "never seen")
        self.assertEqual(resolved, {"category": "never seen", **bar.DEFAULTS, "reviewed": False})

    def test_partial_defaults_fall_back_to_the_built_in_ones(self):
        resolved = bar.resolve({"bar_version": 1, "defaults": {"min_score": 0.5}}, "x")
        self.assertEqual(resolved["min_score"], 0.5)
        self.assertEqual(resolved["min_cases"], 30)


class JudgeTests(unittest.TestCase):
    """Judging with the defaults: 30 cases, within 0.05 of the reference, not dearer than now."""

    GOOD = {"score": 0.9, "score_low": 0.85, "cases": 30, "gap_high": 0.02, "cost_ratio": 0.5}

    def judged(self, changes=None, **rule_changes):
        return bar.judge(rule(**rule_changes), {**self.GOOD, **(changes or {})})

    def test_passing(self):
        self.assertEqual(self.judged(), {"passed": True, "reasons": []})

    def test_defaults_are_strict(self):
        self.assertEqual((bar.DEFAULTS["min_cases"], bar.DEFAULTS["max_gap"], bar.DEFAULTS["max_cost_ratio"]),
                         (30, 0.05, 1.0))

    def test_each_reason_on_its_own(self):
        self.assertEqual(self.judged({"cases": 29})["reasons"], ["too_few_cases"])
        self.assertEqual(self.judged({"score_low": 0.79})["reasons"], ["score_below_bar"])
        self.assertEqual(self.judged({"gap_high": None})["reasons"], ["no_reference"])
        self.assertEqual(self.judged({"gap_high": 0.06})["reasons"], ["gap_above_bar"])
        self.assertEqual(self.judged(max_cost_ratio=None)["reasons"], ["no_cost_limit"])
        self.assertEqual(self.judged(max_cost_usd=0.01)["reasons"], ["cost_unknown"])
        self.assertEqual(self.judged({"cost_usd": 0.02}, max_cost_usd=0.01)["reasons"], ["cost_above_bar"])
        self.assertEqual(self.judged({"cost_ratio": None})["reasons"], ["cost_ratio_unknown"])
        self.assertEqual(self.judged({"cost_ratio": 1.2})["reasons"], ["cost_ratio_above_bar"])

    def test_several_at_once_in_spec_order(self):
        failed = bar.judge(rule(max_cost_usd=1.0), {"score": 0.1, "cases": 1, "cost_usd": 5.0, "cost_ratio": 3.0,
                                                    "gap_high": 0.5})
        self.assertEqual(failed["reasons"], ["too_few_cases", "score_below_bar", "gap_above_bar", "cost_above_bar",
                                             "cost_ratio_above_bar"])
        self.assertFalse(failed["passed"])
        unknown = bar.judge(rule(max_cost_usd=1.0), {"score": 0.1, "cases": 1})
        self.assertEqual(unknown["reasons"], ["too_few_cases", "score_below_bar", "no_reference", "cost_unknown",
                                              "cost_ratio_unknown"])
        self.assertEqual(list(bar.REASONS), ["too_few_cases", "score_below_bar", "no_reference", "gap_above_bar",
                                             "no_cost_limit", "cost_unknown", "cost_above_bar",
                                             "cost_ratio_unknown", "cost_ratio_above_bar"])

    def test_the_low_end_is_judged_not_the_average(self):
        self.assertEqual(self.judged({"score": 0.95, "score_low": 0.7})["reasons"], ["score_below_bar"])
        self.assertTrue(self.judged({"score": 0.8, "score_low": None})["passed"])

    def test_a_null_gap_limit_needs_no_reference(self):
        self.assertTrue(self.judged({"gap_high": None}, max_gap=None)["passed"])

    def test_one_cost_limit_is_enough(self):
        self.assertTrue(self.judged({"cost_usd": 0.01, "cost_ratio": None}, max_cost_ratio=None,
                                    max_cost_usd=0.01)["passed"])

    def test_equality_at_the_limit_passes(self):
        measured = {"score_low": 0.8, "cases": 30, "gap_high": 0.05, "cost_usd": 0.01, "cost_ratio": 1.0}
        self.assertTrue(self.judged(measured, max_cost_usd=0.01)["passed"])

    def test_reviewed_is_not_looked_at(self):
        self.assertEqual(self.judged(reviewed=False), self.judged(reviewed=True))

    def test_score_is_compared_at_four_places(self):
        self.assertTrue(self.judged({"score_low": 0.79999})["passed"])
        self.assertTrue(self.judged({"gap_high": 0.05001})["passed"])

    def test_missing_numbers_fail_instead_of_raising(self):
        self.assertEqual(bar.judge(rule(), {})["reasons"], ["too_few_cases", "score_below_bar", "no_reference",
                                                           "cost_ratio_unknown"])

class PickTests(unittest.TestCase):
    def row(self, name, cost, score=0.9, passed=True):
        return {"candidate": name, "cost_usd": cost, "score": score, "passed": passed}

    def test_cheapest_passing_wins(self):
        rows = [self.row("a", 0.03), self.row("b", 0.01), self.row("c", 0.001, passed=False)]
        self.assertEqual(bar.pick(rule(), rows), "b")

    def test_row_with_no_cost_loses_to_one_with_a_cost(self):
        rows = [self.row("a", None, score=1.0), self.row("b", 5.0)]
        self.assertEqual(bar.pick(rule(), rows), "b")

    def test_only_rows_without_cost_still_pick_one(self):
        rows = [self.row("a", None, score=0.85), self.row("b", None, score=0.95)]
        self.assertEqual(bar.pick(rule(), rows), "b")

    def test_ties_go_to_higher_score_then_smaller_name(self):
        rows = [self.row("z", 0.01, score=0.9), self.row("y", 0.01, score=0.95), self.row("x", 0.01, score=0.95)]
        self.assertEqual(bar.pick(rule(), rows), "x")
        self.assertEqual(bar.pick(rule(), rows[:2]), "y")

    def test_no_passing_row_gives_none(self):
        self.assertIsNone(bar.pick(rule(), [self.row("a", 0.01, passed=False)]))
        self.assertIsNone(bar.pick(rule(), []))

    def test_zero_cost_is_a_cost(self):
        self.assertEqual(bar.pick(rule(), [self.row("a", None), self.row("b", 0.0)]), "b")


class SetRuleTests(unittest.TestCase):
    def test_creates_an_entry_and_sets_reviewed(self):
        bar_ = bar.draft({})
        returned = bar.set_rule(bar_, "new category", min_score=0.9, max_cost_ratio=0.5)
        self.assertIs(returned, bar_)
        self.assertEqual(bar_["categories"]["new category"],
                         {"min_score": 0.9, "max_cost_ratio": 0.5, "reviewed": True})

    def test_keeps_the_rest_of_an_existing_entry(self):
        bar_ = good_bar()
        bar.set_rule(bar_, "pytest + failing + .py", min_cases=8, note="mine")
        entry = bar_["categories"]["pytest + failing + .py"]
        self.assertEqual((entry["min_cases"], entry["note"], entry["reviewed"]), (8, "mine", True))
        self.assertEqual(entry["drafted_from"]["main_model"], "model-big")

    def test_can_clear_a_limit_and_unreview(self):
        bar_ = good_bar()
        bar.set_rule(bar_, "pytest + failing + .py", reviewed=False, max_cost_ratio=None)
        entry = bar_["categories"]["pytest + failing + .py"]
        self.assertIsNone(entry["max_cost_ratio"])
        self.assertIs(entry["reviewed"], False)

    def test_result_is_a_valid_bar(self):
        bar_ = bar.draft({})
        bar.set_rule(bar_, "x", max_cost_usd=0.02)
        bar.validate(bar_)

    def test_rejects_fields_outside_the_allowed_set(self):
        for field in ({"pick": "cheapest"}, {"drafted_from": {}}, {"min_scor": 0.5}, {"reviewed_by": "me"}):
            with self.subTest(field=field):
                with self.assertRaises(ContractError):
                    bar.set_rule(bar.draft({}), "x", **field)

    def test_rejects_invalid_values_and_leaves_the_bar_unchanged(self):
        bar_ = good_bar()
        before = copy.deepcopy(bar_)
        for field in ({"min_score": 2}, {"max_cost_usd": -1}, {"max_cost_ratio": 0}, {"min_cases": 0},
                      {"min_cases": 1.5}):
            with self.subTest(field=field):
                with self.assertRaises(ContractError):
                    bar.set_rule(bar_, "pytest + failing + .py", **field)
                self.assertEqual(bar_, before)
        with self.assertRaises(ContractError):
            bar.set_rule(bar_, "x", reviewed="yes")
        with self.assertRaises(ContractError):
            bar.set_rule(bar_, "")
        self.assertEqual(bar_, before)


class PriceTests(unittest.TestCase):
    PRICES = {"model-a": {"input": 3.0, "output": 15.0}, "model": {"input": 1.0, "output": 2.0},
              "model-a-long": {"input": 9.0, "output": 9.0}}

    def test_price_for_exact_longest_prefix_and_none(self):
        self.assertEqual(bar.price_for("model-a", self.PRICES), {"input": 3.0, "output": 15.0})
        self.assertEqual(bar.price_for("model-a-long-2026", self.PRICES), {"input": 9.0, "output": 9.0})
        self.assertEqual(bar.price_for("model-a-2026", self.PRICES), {"input": 3.0, "output": 15.0})
        self.assertEqual(bar.price_for("model-b", self.PRICES), {"input": 1.0, "output": 2.0})
        self.assertIsNone(bar.price_for("other", self.PRICES))
        self.assertIsNone(bar.price_for(None, self.PRICES))
        self.assertIsNone(bar.price_for("model-a", None))
        self.assertIsNone(bar.price_for("model-a", {}))

    def test_cost_usd(self):
        price = {"input": 3.0, "output": 15.0}
        self.assertAlmostEqual(bar.cost_usd(1_000_000, 100_000, price), 3.0 + 1.5)
        self.assertAlmostEqual(bar.cost_usd(1000, 0, price), 0.003)

    def test_cost_usd_with_a_missing_side(self):
        price = {"input": 3.0, "output": 15.0}
        self.assertAlmostEqual(bar.cost_usd(None, 1_000_000, price), 15.0)
        self.assertAlmostEqual(bar.cost_usd(1_000_000, None, price), 3.0)
        self.assertAlmostEqual(bar.cost_usd(1_000_000, 1_000_000, {"input": 2.0}), 2.0)

    def test_cost_usd_none_cases(self):
        self.assertIsNone(bar.cost_usd(10, 10, None))
        self.assertIsNone(bar.cost_usd(None, None, {"input": 1.0, "output": 1.0}))

    def test_load_prices_accepts_the_documented_format(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "prices.json"
            path.write_text(json.dumps(self.PRICES), encoding="utf-8")
            self.assertEqual(bar.load_prices(path), self.PRICES)

    def test_load_prices_rejects_other_shapes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "prices.json"
            for text in ("[]", '{"m": 3}', '{"m": [1, 2]}', '{"m": {"input": "3"}}',
                         '{"m": {"output": -1}}', '{"m": {"input": true}}', "not json", '"text"'):
                with self.subTest(text=text):
                    path.write_text(text, encoding="utf-8")
                    with self.assertRaises(ContractError):
                        bar.load_prices(path)

    def test_load_prices_missing_file_is_a_contract_error(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ContractError):
                bar.load_prices(Path(folder) / "none.json")


if __name__ == "__main__":
    unittest.main()
