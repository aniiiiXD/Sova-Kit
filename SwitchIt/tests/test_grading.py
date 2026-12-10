"""Grading: metrics on hand-computed cases, planted clans recovered, stable, no leaks, paired retraining stats."""
import copy
import json
import math
from pathlib import Path
import tempfile
import unittest

from switchit import api, grading, storage
from switchit import trajectories as trajectories_module
from switchit.trajectories import build_trajectories, segregate


class MetricTests(unittest.TestCase):
    def test_purity(self):
        # cluster 0 holds a, a, b and cluster 1 holds b, b, a: 2 + 2 of 6 are with their cluster's majority
        self.assertAlmostEqual(grading.purity([0, 0, 0, 1, 1, 1], list("aabbba")), 4 / 6)
        self.assertEqual(grading.purity([0, 0, 1, 1], list("aabb")), 1.0)
        self.assertEqual(grading.purity([], []), 0.0)

    def test_adjusted_rand_on_hand_computed_cases(self):
        self.assertEqual(grading.adjusted_rand([0, 0, 1, 1], ["x", "x", "y", "y"]), 1.0)  # names do not matter
        # every cell holds one item: no pair agrees, expected 2/3, maximum 2 -> (0 - 2/3) / (2 - 2/3) = -1/2
        self.assertAlmostEqual(grading.adjusted_rand([0, 0, 1, 1], [0, 1, 0, 1]), -0.5)
        # cells 2,1,1; pairs 1; row pairs 1; column pairs 2; of 6 -> (1 - 1/3) / (3/2 - 1/3) = 4/7
        self.assertAlmostEqual(grading.adjusted_rand([0, 0, 1, 2], [0, 0, 1, 1]), 4 / 7)
        self.assertEqual(grading.adjusted_rand([0, 0, 0], [1, 1, 1]), 1.0)  # one group each, the same grouping

    def test_normalized_mutual_info(self):
        self.assertAlmostEqual(grading.normalized_mutual_info([0, 0, 1, 1], ["a", "a", "b", "b"]), 1.0)
        self.assertAlmostEqual(grading.normalized_mutual_info([0, 0, 1, 1], [0, 1, 0, 1]), 0.0)
        # I = 1/2 ln(4/3) + 1/4 ln(2/3) + 1/4 ln 2; H = ln 2 and H' = 3/4 ln(4/3) + 1/4 ln 4; I / mean(H, H')
        h_left, h_right = math.log(2), 0.75 * math.log(4 / 3) + 0.25 * math.log(4)
        information = 0.5 * math.log(4 / 3) + 0.25 * math.log(2 / 3) + 0.25 * math.log(2)
        self.assertAlmostEqual(grading.normalized_mutual_info([0, 0, 1, 1], [0, 0, 0, 1]),
                               information / ((h_left + h_right) / 2))
        self.assertAlmostEqual(grading.normalized_mutual_info([0, 0, 1, 1], [0, 0, 0, 1]), 0.3437, places=4)

    def test_per_clan_and_per_label_scores(self):
        predicted = [0, 0, 0, 1, 1, 2]
        truth = list("aabbba")
        clans = {row["clan"]: row for row in grading.per_clan_scores(predicted, truth)}
        self.assertEqual((clans[0]["label"], clans[0]["precision"], clans[0]["recall"]), ("a", 0.667, 0.667))
        self.assertEqual((clans[1]["label"], clans[1]["precision"], clans[1]["recall"]), ("b", 1.0, 0.667))
        labels = grading.per_label_scores(predicted, truth)
        self.assertEqual(labels["a"], {"items": 3, "clans": 2, "precision": 0.667, "recall": 0.667})
        self.assertEqual(labels["b"], {"items": 3, "clans": 2, "precision": 1.0, "recall": 0.667})
        self.assertEqual(grading.majority_map(predicted, truth), {0: "a", 1: "b", 2: "a"})

    def test_mcnemar_exact(self):
        self.assertEqual(grading.mcnemar_exact(0, 0), 1.0)
        self.assertEqual(grading.mcnemar_exact(5, 5), 1.0)
        self.assertAlmostEqual(grading.mcnemar_exact(8, 2), 2 * 56 / 1024)  # 2 * P(X <= 2), n = 10
        self.assertAlmostEqual(grading.mcnemar_exact(2, 8), 2 * 56 / 1024)  # symmetric
        self.assertAlmostEqual(grading.mcnemar_exact(9, 1), 2 * 11 / 1024)
        self.assertAlmostEqual(grading.mcnemar_exact(12, 2), 2 * (1 + 14 + 91) / 16384)
        self.assertEqual(grading.mcnemar_exact(5, 0), 2 / 32)  # five repaired, none regressed

    def test_paired_bootstrap(self):
        self.assertEqual(grading.paired_bootstrap([1] * 10)["low"], 1.0)
        self.assertEqual(grading.paired_bootstrap([0] * 10), {"mean": 0.0, "low": 0.0, "high": 0.0, "cases": 10})
        self.assertEqual(grading.paired_bootstrap([])["mean"], None)
        mixed = [1] * 12 + [-1] * 2 + [0] * 46
        first = grading.paired_bootstrap(mixed, "a")
        self.assertEqual(first, grading.paired_bootstrap(mixed, "a"))  # a fixed seed repeats the interval
        self.assertAlmostEqual(first["mean"], 10 / 60, places=4)
        self.assertLess(first["low"], first["mean"])
        self.assertGreater(first["high"], first["mean"])
        self.assertGreater(first["low"], 0)  # 12 repaired against 2 regressed in 60 clears zero


class PlantedCorpusTests(unittest.TestCase):
    def test_same_seed_same_corpus_and_other_seed_other_corpus(self):
        first, again = grading.planted_corpus(3, 8), grading.planted_corpus(3, 8)
        self.assertEqual(json.dumps(first["calls"], sort_keys=True), json.dumps(again["calls"], sort_keys=True))
        other = grading.planted_corpus(4, 8)
        self.assertNotEqual(json.dumps(first["calls"], sort_keys=True), json.dumps(other["calls"], sort_keys=True))
        self.assertEqual(set(first["truth"].values()), set(grading.KINDS))
        self.assertEqual(len(grading.planted_corpus(3, 8, drift=True)["kinds"]), 6)

    def test_corpus_has_noise_retries_and_forks(self):
        corpus = grading.planted_corpus(0, 30)
        sessions = {}
        for trace, session in corpus["session_of"].items():
            sessions.setdefault(session, []).append(trace)
        self.assertTrue(any(len(traces) > 1 for traces in sessions.values()), "a forked session")
        self.assertGreater(len(corpus["retry_pairs"]["exact"]), 0)
        self.assertGreater(len(corpus["retry_pairs"]["near"]), 0)

    def test_trajectories_match_the_answer_key_whatever_the_arrival_order(self):
        corpus = grading.planted_corpus(1, 10)
        for calls in (corpus["calls"], list(reversed(corpus["calls"])), sorted(corpus["calls"], key=lambda c: c["call_id"])):
            trajectories = build_trajectories(storage.build_store(calls))
            self.assertEqual(grading.check_against_key(trajectories, corpus),
                             {"traces": len(corpus["expected"]), "missing": 0, "unexpected": 0, "wrong_order": 0,
                              "unpaired_calls": 0, "wrong_session": 0})
            self.assertEqual(set(grading.check_trajectories(trajectories).values()) - {len(trajectories)}, {0})

    def test_forks_share_a_session_and_stay_separate_trajectories(self):
        corpus = grading.planted_corpus(0, 30)
        trajectories = {t["trajectory_id"]: t for t in build_trajectories(storage.build_store(corpus["calls"]))}
        forks = [t for t in trajectories if t.endswith("-fork")]
        self.assertTrue(forks)
        for fork in forks:
            root = fork[:-len("-fork")]
            self.assertEqual(trajectories[fork]["session_id"], trajectories[root]["session_id"])
            self.assertNotEqual(trajectories[fork]["steps"], trajectories[root]["steps"])

    def test_structural_faults_are_found(self):
        corpus = grading.planted_corpus(1, 6)
        trajectories = copy.deepcopy(build_trajectories(storage.build_store(corpus["calls"])))
        clean = grading.check_trajectories(trajectories)
        self.assertEqual(sum(v for k, v in clean.items() if k != "trajectories"), 0)
        broken = copy.deepcopy(trajectories[0])
        result = next(i for i, s in enumerate(broken["steps"]) if s["role"] == "tool")
        broken["steps"][result]["tool_call_id"] = "nobody-made-this"  # orphan result, and its call is unanswered
        found = grading.check_trajectories([broken])
        self.assertEqual((found["orphan_results"], found["unanswered_calls"]), (1, 1))
        backwards = copy.deepcopy(trajectories[1])
        backwards["steps"][1]["timestamp"], backwards["steps"][2]["timestamp"] = (
            backwards["steps"][2]["timestamp"], backwards["steps"][1]["timestamp"])
        self.assertGreaterEqual(grading.check_trajectories([backwards])["out_of_order"], 1)
        repeated = copy.deepcopy(trajectories[2])
        repeated["steps"].insert(1, dict(repeated["steps"][0]))
        found = grading.check_trajectories([repeated])
        self.assertEqual((found["repeated_steps"], found["count_mismatch"]), (1, 1))


class SplitLeakTests(unittest.TestCase):
    def trajectory(self, name, split, request, session=None, group=None):
        return {"trajectory_id": name, "split": split, "first_request": request, "session_id": session or name,
                "split_group": group or name}

    def test_counts_what_is_shared_across_the_two_sides(self):
        clean = [self.trajectory("a", "train", "Fix the parser tests"), self.trajectory("b", "holdout", "Write the readme")]
        self.assertEqual(grading.split_leaks(clean), {"session_id": 0, "split_group": 0, "first_request": 0,
                                                      "near_duplicate_pairs": 0, "near_duplicate_pairs_across": 0})
        leaky = [self.trajectory("a", "train", "Fix the parser tests", session="s"),
                 self.trajectory("b", "holdout", "fix  THE parser tests", session="s", group="g"),
                 self.trajectory("c", "train", "Fix the parser tests", group="g")]
        found = grading.split_leaks(leaky)
        self.assertEqual((found["session_id"], found["split_group"], found["first_request"]), (1, 1, 1))

    def test_near_duplicate_across_the_split_is_counted(self):
        same = "Debug the flaky parser fixture traceback in the module"
        trajectories = [self.trajectory("a", "train", same), self.trajectory("b", "holdout", same + " Thanks."),
                        self.trajectory("c", "train", "Write the readme overview"),
                        self.trajectory("d", "train", same + " Thanks.")]
        self.assertEqual(grading.near_duplicate_pairs(trajectories), [("a", "b"), ("a", "d"), ("b", "d")])
        found = grading.split_leaks(trajectories)
        self.assertEqual((found["near_duplicate_pairs"], found["near_duplicate_pairs_across"]), (3, 2))

    def test_grading_uses_the_split_detector(self):
        self.assertIs(grading.near_duplicate_pairs, trajectories_module.near_duplicate_pairs)
        self.assertEqual(grading.NEAR_DUPLICATE, trajectories_module.NEAR_DUPLICATE)
        self.assertEqual(grading.NEAR_DUPLICATE, 0.8)

    def test_digest_leakage(self):
        train = [grading.digest("Fix the   parser"), grading.digest("Write docs")]
        evaluation = [grading.digest("fix the parser"), grading.digest("Deploy it")]
        self.assertEqual(grading.digest_leakage(train, evaluation)["shared"], 1)  # case and spacing do not hide a copy
        self.assertEqual(grading.digest_leakage(train, [grading.digest("Other")])["shared"], 0)
        self.assertEqual(grading.digest({"a": 1, "b": 2}), grading.digest({"b": 2, "a": 1}))


class NearDuplicateSplitTests(unittest.TestCase):
    """The split on planted corpora: every seed 0..11 at every size the grading tests use."""

    SIZES = (6, 8, 10, 12, 16, 22, 30)

    def test_planted_near_retries_never_cross_the_split(self):
        short_tails = []
        for per_kind in self.SIZES:
            for seed in range(12):
                corpus = grading.planted_corpus(seed, per_kind)
                built = build_trajectories(storage.build_store(corpus["calls"]))
                result = segregate(built, holdout_fraction=0.2, seed=f"planted-{seed}", categories=corpus["truth"])
                usable = result["usable"]
                leaks = grading.split_leaks(usable)
                where = (per_kind, seed)
                self.assertEqual((leaks["session_id"], leaks["split_group"], leaks["first_request"]), (0, 0, 0), where)
                self.assertEqual(leaks["near_duplicate_pairs_across"], 0, where)
                planted = corpus["retry_pairs"]["near"]
                if planted:
                    self.assertGreater(leaks["near_duplicate_pairs"], 0, where)
                group = {t["trajectory_id"]: t["split_group"] for t in usable}
                tokens = {t["trajectory_id"]: grading.opening_tokens(t) for t in usable}
                for a, b in planted + corpus["retry_pairs"]["exact"]:
                    self.assertEqual(group[a], group[b], (where, a, b))
                    overlap = len(tokens[a] & tokens[b]) / len(tokens[a] | tokens[b])
                    if overlap < grading.NEAR_DUPLICATE:
                        short_tails.append(where)
                summary = result["summary"]["near_duplicates"]
                self.assertEqual(summary["pairs"], leaks["near_duplicate_pairs"], where)
                self.assertGreaterEqual(summary["largest_group"], 2 if planted else 1, where)
                held = result["summary"]["by_category"]
                self.assertTrue(all(row["holdout"] > 0 and row["train"] > 0 for row in held.values()), where)
        # A three-word request plus "Thanks." overlaps 3 of 4 words, under 0.8: the one-word-tail rule joins these.
        # The corpora above hold four of them, so this test does cover that rule.
        self.assertEqual(short_tails, [(12, 3), (12, 9), (22, 2), (22, 4)])

    def test_clans_planted_reports_no_near_duplicate_leak(self):
        split = api.grade_job_types(planted=True, seeds=1, resamples=1)["split"]
        self.assertGreater(split["leaks"]["near_duplicate_pairs"], 0)
        self.assertEqual(split["leaks"]["near_duplicate_pairs_across"], 0)
        self.assertEqual(split["planted_retries_across"], {"exact": 0, "near": 0})


class ClanRecoveryTests(unittest.TestCase):
    """Planted corpora of 30 sessions per kind (about 190 traces), three seeds.

    Thresholds sit under the worst of those runs, not at the best. Measured at this size: purity at least 0.989,
    NMI at least 0.968, ARI at least 0.971. At 16 sessions per kind Roost sometimes merges two kinds into
    one clan (purity near 0.8, three of six seeds); that is asserted below as the floor, not hidden."""

    @classmethod
    def setUpClass(cls):
        cls.reports = {seed: grading.grade_planted(seed, 30, stability_seeds=3, resamples=2) for seed in (0, 1, 2)}

    def test_planted_kinds_are_recovered(self):
        for seed, report in self.reports.items():
            recovery = report["recovery"]
            self.assertGreaterEqual(recovery["purity"], 0.95, seed)
            self.assertGreaterEqual(recovery["nmi"], 0.9, seed)
            self.assertGreaterEqual(recovery["ari"], 0.9, seed)
            self.assertEqual(report["clans"]["found"], 5, seed)
            for kind, row in recovery["per_kind"].items():
                self.assertGreaterEqual(row["precision"], 0.9, (seed, kind))
                self.assertGreaterEqual(row["recall"], 0.9, (seed, kind))
            self.assertEqual(report["naming"]["named_from_signature"], report["naming"]["clans"], seed)

    def test_small_corpus_floor(self):
        report = grading.grade_planted(0, 16, stability_seeds=2, resamples=1, sensitivity=False)
        self.assertGreaterEqual(report["recovery"]["purity"], 0.75)  # two kinds merged is the worst seen
        self.assertGreaterEqual(report["recovery"]["nmi"], 0.8)

    def test_stability_across_seeds_and_resamples(self):
        for seed, report in self.reports.items():
            stability = report["stability"]
            self.assertGreaterEqual(stability["seed_pair_ari_min"], 0.8, seed)
            self.assertGreaterEqual(stability["resample_ari_mean"], 0.7, seed)
            self.assertEqual(len(stability["ari_vs_truth_by_seed"]), 3)

    def test_choosing_five_clans_beats_forcing_two_or_ten(self):
        forced = self.reports[0]["k_sensitivity"]["forced"]
        self.assertGreater(forced[5]["ari"], 0.9)
        self.assertLess(forced[2]["ari"], 0.5)
        self.assertLess(forced[10]["ari"], forced[5]["ari"])
        self.assertEqual(self.reports[0]["k_sensitivity"]["chosen_k"], 5)

    def test_trajectories_of_the_corpus_are_correct(self):
        for report in self.reports.values():
            self.assertEqual(sum(v for k, v in report["trajectory_vs_key"].items() if k != "traces"), 0)
            self.assertEqual(sum(v for k, v in report["trajectory_checks"].items() if k != "trajectories"), 0)

    def test_split_shares_no_session_group_or_exact_opening(self):
        for seed, report in self.reports.items():
            leaks = report["split"]["leaks"]
            self.assertEqual((leaks["session_id"], leaks["split_group"], leaks["first_request"]), (0, 0, 0), seed)
            self.assertEqual(report["split"]["planted_retries_across"]["exact"], 0, seed)  # case and spacing retries stay together

    def test_near_duplicate_retries_are_found_and_reported(self):
        # The split joins exact repeats (case, spacing) and, with the same detector grading counts with, retries
        # whose opening shares at least 80% of its words. So the planted near retries are found and none crosses.
        corpus = grading.planted_corpus(0, 30)
        trajectories = build_trajectories(storage.build_store(corpus["calls"]))
        found = set(grading.near_duplicate_pairs(trajectories))
        planted = {tuple(sorted(pair)) for pair in corpus["retry_pairs"]["near"]}
        self.assertTrue(planted)
        self.assertTrue(planted <= {tuple(sorted(pair)) for pair in found})
        report = self.reports[0]["split"]
        self.assertEqual(report["planted_retries"]["near"], len(planted))
        for seed, each in self.reports.items():
            self.assertEqual(each["split"]["planted_retries_across"]["near"], 0, seed)
            self.assertEqual(each["split"]["leaks"]["near_duplicate_pairs_across"], 0, seed)

    def test_classifier_on_held_back_sessions(self):
        # The classifier is built from the train side only, so it inherits Roost's choice of k there. Near a
        # tie, k flips with tiny float differences (Python 3.12 made sum() of floats more exact), and two kinds
        # merge: accuracy drops for that seed. So: most seeds must meet the bar, and every seed a lower floor.
        good = 0
        for seed, report in self.reports.items():
            classifier = report["classifier"]
            self.assertTrue(classifier["enough_held_back"], seed)
            views = [classifier[view] for view in ("whole_session", "first_request")]
            for found in views:
                self.assertGreaterEqual(found["accuracy"], 0.6, seed)
            good += all(found["accuracy"] >= 0.85 and found["answered_accuracy"] >= 0.9
                        and found["unsure_rate"] <= 0.15 for found in views)
        self.assertGreaterEqual(good, len(self.reports) - 1)

    def test_drift_shows_as_unsure_work(self):
        # Same caveat as the classifier: a seed whose train-side clans merged refuses new work less often.
        good = 0
        for seed, report in self.reports.items():
            drift = report["drift"]
            self.assertLessEqual(drift["familiar_unsure_rate"], 0.15, seed)
            self.assertGreater(drift["novel_unsure_rate"], drift["familiar_unsure_rate"], seed)
            good += (drift["novel_unsure_rate"] >= 0.4  # a new kind is mostly refused, not guessed
                     and drift["novel_unsure_rate"] > 3 * drift["familiar_unsure_rate"])
        self.assertGreaterEqual(good, len(self.reports) - 1)

def results(passed, suite=None, extra=None):
    rows = []
    for index, ok in enumerate(passed):
        row = {"case_id": f"case-{index:03d}", "passed": ok}
        if suite and index in suite:
            row["suite"] = "regression"
        for key, values in (extra or {}).items():
            row[key] = values[index]
        rows.append(row)
    return {row["case_id"]: row for row in rows}


class RetrainGateTests(unittest.TestCase):
    def pair(self, repaired=12, regressed=2, kept=30, failing=16, regression_cases=range(0, 10)):
        """Base and candidate over the same cases: the regression suite is the first ten, all kept passing."""
        base = [True] * 10 + [True] * (kept - 10) + [True] * regressed + [False] * (repaired + failing)
        candidate = [True] * 10 + [True] * (kept - 10) + [False] * regressed + [True] * repaired + [False] * failing
        return (results(base, suite=set(regression_cases)), results(candidate, suite=set(regression_cases)))

    def test_clear_improvement_passes_with_its_numbers(self):
        base, candidate = self.pair()
        result = grading.compare_results(base, candidate)
        summary = result["summary"]
        self.assertEqual((summary["paired_cases"], summary["repaired"], summary["regressed"]), (60, 12, 2))
        self.assertAlmostEqual(summary["mcnemar_p"], 2 * 106 / 16384, places=5)
        self.assertGreater(summary["difference"]["low"], 0)
        self.assertEqual(summary["regression_set"], {"cases": 10, "regressed": 0})
        self.assertTrue(result["gate"]["passed"], result["gate"]["reasons"])
        self.assertEqual(result["gate"]["reasons"], [])

    def test_no_real_difference_fails_with_reasons(self):
        base, candidate = self.pair(repaired=6, regressed=5)
        result = grading.compare_results(base, candidate)
        self.assertFalse(result["gate"]["passed"])
        text = " ".join(result["gate"]["reasons"])
        self.assertIn("mcnemar_significant", text)
        self.assertIn("interval_above_zero", text)

    def test_more_regressed_than_repaired_fails(self):
        base, candidate = self.pair(repaired=2, regressed=12)
        self.assertIn("repaired_more_than_regressed", " ".join(grading.compare_results(base, candidate)["gate"]["reasons"]))

    def test_a_regression_in_the_regression_suite_fails_even_when_the_rest_improves(self):
        base, candidate = self.pair()
        candidate["case-003"]["passed"] = False  # case 3 is in the regression suite
        result = grading.compare_results(base, candidate)
        self.assertFalse(result["gate"]["passed"])
        self.assertIn("regression_set_holds", " ".join(result["gate"]["reasons"]))
        self.assertTrue(grading.compare_results(base, candidate, max_regression_set_regressions=1)["gate"]["passed"])

    def test_no_regression_suite_is_a_failure(self):
        base, candidate = self.pair(regression_cases=())
        self.assertIn("regression_set_present", " ".join(grading.compare_results(base, candidate)["gate"]["reasons"]))

    def test_different_cases_too_few_cases_and_unanswered_cases_fail(self):
        base, candidate = self.pair()
        candidate.pop("case-059")
        self.assertIn("same_cases", " ".join(grading.compare_results(base, candidate)["gate"]["reasons"]))
        small_base, small_candidate = self.pair(repaired=8, regressed=0, kept=12, failing=4)
        self.assertEqual(small_base.__len__(), 24)
        self.assertIn("enough_cases", " ".join(grading.compare_results(small_base, small_candidate)["gate"]["reasons"]))
        base, candidate = self.pair()
        del candidate["case-020"]["passed"]
        self.assertIn("every_case_answered", " ".join(grading.compare_results(base, candidate)["gate"]["reasons"]))

    def test_scores_stand_in_for_pass_when_only_a_score_is_given(self):
        base, candidate = self.pair()
        for table in (base, candidate):
            for row in table.values():
                row["score"] = 0.9 if row.pop("passed") else 0.1
        result = grading.compare_results(base, candidate)
        self.assertEqual((result["summary"]["repaired"], result["summary"]["regressed"]), (12, 2))
        self.assertAlmostEqual(result["summary"]["score_difference"]["mean"], 0.8 * 10 / 60, places=3)
        self.assertTrue(result["gate"]["passed"])

    def test_noninferior_mode_accepts_a_candidate_that_is_no_worse(self):
        base, candidate = self.pair(repaired=1, regressed=1)
        self.assertFalse(grading.compare_results(base, candidate, mode="improve")["gate"]["passed"])
        self.assertTrue(grading.compare_results(base, candidate, mode="noninferior", margin=0.1)["gate"]["passed"])
        base, candidate = self.pair(repaired=4, regressed=4)  # same mean, but 8 changes in 54 cases is too noisy to call
        self.assertFalse(grading.compare_results(base, candidate, mode="noninferior", margin=0.1)["gate"]["passed"])
        base, candidate = self.pair(repaired=0, regressed=12)
        worse = grading.compare_results(base, candidate, mode="noninferior", margin=0.1)
        self.assertIn("interval_above_margin", " ".join(worse["gate"]["reasons"]))

    def test_cost_and_latency_limits(self):
        base, candidate = self.pair()
        for table, cost in ((base, 0.02), (candidate, 0.01)):
            for row in table.values():
                row["cost_usd"], row["latency_ms"] = cost, 1000 if table is base else 3000
        result = grading.compare_results(base, candidate, max_cost_ratio=0.6, max_latency_ratio=2.0)
        self.assertEqual(result["summary"]["cost_ratio"], {"ratio": 0.5, "cases": 60})
        self.assertEqual([c["check"] for c in result["checks"] if not c["passed"]], ["latency_within_limit"])
        self.assertFalse(result["gate"]["passed"])

    def test_training_digests_in_the_evaluation_fail_the_gate(self):
        base, candidate = self.pair()
        for index, row in enumerate(candidate.values()):
            row["digest"] = grading.digest(f"evaluation question {index}")
        clean = grading.compare_results(base, candidate, [grading.digest("something else")])
        self.assertTrue(clean["gate"]["passed"], clean["gate"]["reasons"])
        self.assertEqual(clean["summary"]["leakage"]["shared"], 0)
        leaked = grading.compare_results(base, candidate, [grading.digest("Evaluation  QUESTION 7")])
        self.assertFalse(leaked["gate"]["passed"])
        self.assertEqual(leaked["summary"]["leakage"]["shared"], 1)
        no_digests = grading.compare_results(*self.pair(), [grading.digest("x")])
        self.assertIn("no case digests", " ".join(no_digests["gate"]["reasons"]))  # nothing to check is not a pass

    def test_result_files_in_several_shapes(self):
        rows = [{"case_id": "a", "passed": True}, {"id": "b", "verdict": "fail"}, {"case_id": "c", "score": 0.7}]
        with tempfile.TemporaryDirectory() as folder:
            shapes = {"list.json": json.dumps(rows), "wrapped.json": json.dumps({"cases": rows}),
                      "lines.jsonl": "\n".join(json.dumps(r) for r in rows),
                      "mapping.json": json.dumps({"a": True, "b": {"verdict": "fail"}, "c": {"score": 0.7}})}
            for name, text in shapes.items():
                (Path(folder) / name).write_text(text)
                found = grading.read_results(Path(folder) / name)
                self.assertEqual(sorted(found), ["a", "b", "c"], name)
            (Path(folder) / "twice.json").write_text(json.dumps(rows + rows[:1]))
            with self.assertRaisesRegex(ValueError, "twice"):
                grading.read_results(Path(folder) / "twice.json")


class ApiTests(unittest.TestCase):
    def test_retrain_gate_verdicts(self):
        gate = RetrainGateTests()
        good_base, good_candidate = gate.pair()
        bad_base, bad_candidate = gate.pair(repaired=6, regressed=5)
        with tempfile.TemporaryDirectory() as folder:
            paths = {}
            for name, table in (("good-base", good_base), ("good-cand", good_candidate), ("bad-base", bad_base),
                                ("bad-cand", bad_candidate)):
                paths[name] = Path(folder) / f"{name}.json"
                paths[name].write_text(json.dumps(list(table.values())))
            good = api.retrain_gate(paths["good-base"], paths["good-cand"])
            self.assertIs(good["gate"]["passed"], True)
            self.assertEqual(good["summary"]["repaired"], 12)
            out = Path(folder) / "verdict.json"
            bad = api.retrain_gate(paths["bad-base"], paths["bad-cand"], out=out)
            self.assertIs(bad["gate"]["passed"], False)  # the CLI's exit 1
            self.assertTrue(any(reason.startswith("mcnemar_significant") for reason in bad["gate"]["reasons"]))
            self.assertEqual(json.loads(out.read_text()), json.loads(json.dumps(bad)))
            with self.assertRaisesRegex(api.ContractError, "retrain gate:"):
                api.retrain_gate(Path(folder) / "missing.json", paths["good-cand"])

    def test_a_misspelled_mode_or_bad_number_is_refused_never_the_weaker_gate(self):
        """Identical results fail the strict gate; a typo in mode must not turn it into non-inferiority."""
        same = results([index % 2 == 0 for index in range(40)], suite={0, 2, 4, 6})
        with tempfile.TemporaryDirectory() as folder:
            base, candidate = Path(folder) / "base.json", Path(folder) / "cand.json"
            for path in (base, candidate):
                path.write_text(json.dumps(list(same.values())))
            self.assertIs(api.retrain_gate(base, candidate)["gate"]["passed"], False)
            self.assertIs(api.retrain_gate(base, candidate, mode="improve")["gate"]["passed"], False)
            self.assertIs(api.retrain_gate(base, candidate, mode="noninferior")["gate"]["passed"], True)
            out = Path(folder) / "verdict.json"
            for options, words in ((dict(mode="Improve"), "mode must be one of improve, noninferior"),
                                   (dict(mode="improvement"), "mode must be"), (dict(mode="strict"), "mode must be"),
                                   (dict(alpha="0.05"), "alpha must be a number"), (dict(alpha=0), "alpha"),
                                   (dict(margin=-0.1), "margin must be"), (dict(margin=True), "margin must be"),
                                   (dict(pass_threshold=1.5), "pass_threshold must be"),
                                   (dict(pass_threshold="0.5"), "pass_threshold must be"),
                                   (dict(min_cases=2.5), "min_cases must be a whole number"),
                                   (dict(min_cases="30"), "min_cases must be"), (dict(min_cases=0), "min_cases"),
                                   (dict(max_regression_set_regressions=-1), "max_regression_set_regressions"),
                                   (dict(max_cost_ratio="cheap"), "max_cost_ratio must be"),
                                   (dict(max_latency_ratio=float("nan")), "max_latency_ratio must be")):
                with self.subTest(options=options):
                    with self.assertRaisesRegex(api.ContractError, words):
                        api.retrain_gate(base, candidate, out=out, **options)
                    with self.assertRaisesRegex(api.ContractError, words):
                        grading.compare_results(same, same, **options)
            self.assertFalse(out.exists())  # refused before anything is written
        with self.assertRaisesRegex(api.ContractError, "unknown gate settings: modee"):
            grading.compare_results(same, same, modee="improve")

    def test_retrain_with_training_digests_file(self):
        gate = RetrainGateTests()
        base, candidate = gate.pair()
        for index, row in enumerate(candidate.values()):
            row["digest"] = grading.digest(f"question {index}")
        with tempfile.TemporaryDirectory() as folder:
            for name, table in (("base", base), ("cand", candidate)):
                (Path(folder) / f"{name}.json").write_text(json.dumps(list(table.values())))
            (Path(folder) / "train.json").write_text(json.dumps([grading.digest("question 3")]))
            result = api.retrain_gate(Path(folder) / "base.json", Path(folder) / "cand.json",
                                      train_digests=Path(folder) / "train.json")
            self.assertIs(result["gate"]["passed"], False)
            self.assertTrue(any(reason.startswith("no_training_case_in_evaluation")
                                for reason in result["gate"]["reasons"]))

    def test_grade_job_types_planted_has_every_score(self):
        report = api.grade_job_types(planted=True, per_kind=12, seeds=2, resamples=1)
        for part in ("recovery", "stability", "split", "classifier", "drift"):
            self.assertIn(part, report)

    def test_grade_job_types_on_a_store_gives_counts_and_scores_never_content(self):
        corpus = grading.planted_corpus(2, 22)
        with tempfile.TemporaryDirectory() as folder:
            storage.save_store(storage.build_store(corpus["calls"]), Path(folder) / storage.STORE_FILE)
            out = Path(folder) / "grading.json"
            report = api.grade_job_types(state_dir=folder, seeds=2, resamples=1, out=out)
            self.assertEqual(json.loads(out.read_text()), json.loads(json.dumps(report)))
            self.assertNotIn("recovery", report)  # no answer key for real data
            self.assertIn("unsure_rate", report["drift"])
            self.assertGreater(report["classifier"]["held_back"], 0)
            forbidden = [word for spec in grading.KINDS.values() for word in spec["words"]]
            forbidden += list(corpus["truth"])[:20] + ["codex", "claude-code", "planted", "src/", "pytest"]
            shown = json.dumps(report)
            for word in forbidden:
                self.assertNotIn(word, shown)

    def test_grade_job_types_without_a_store_says_what_to_do(self):
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(api.NotReadyError) as stop:
            api.grade_job_types(state_dir=folder)
        self.assertIn("planted=True", str(stop.exception))
        self.assertIsInstance(stop.exception, FileNotFoundError)


if __name__ == "__main__":
    unittest.main()
