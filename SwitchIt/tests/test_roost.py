"""Roost: a taxonomy found in the trajectories, kept names, a split balanced by category, and live sorting."""
import contextlib
import copy
import io
import json
import math
from pathlib import Path
import tempfile
import time
import unittest

from switchit import cli, roost, storage
from switchit.normalization import make_call
from switchit.trajectories import check_separation, segregate

THEMES = {
    "tests": ("Fix the failing pytest suite in parser module", "bash", "pytest tests/test_parser.py"),
    "docs": ("Write the readme documentation section for install", "edit", "README.md"),
    "deploy": ("Deploy the service to railway and check health logs", "railway_deploy", "service"),
}


def trajectory(theme, index, agent="codex"):
    request, tool, argument = THEMES[theme]
    request = f"{request} {theme}{index:02d}"  # a word of its own, or ten copies would be one near-duplicate ask
    return {
        "trajectory_id": f"{agent}:{theme}-{index:02d}", "agent": agent, "session_id": f"{theme}-{index:02d}",
        "first_request": f"{request} #{index}",
        "counts": {"user_turns": 1, "replies": 1},
        "steps": [
            {"role": "user", "text": f"<environment_context>cwd shell zsh</environment_context> {request} #{index}"},
            {"role": "assistant", "text": "", "tool_calls": [{"name": tool, "arguments": {"input": argument}}]},
            {"role": "tool", "text": "ok"},
            {"role": "assistant", "text": "Done.", "tool_calls": []},
        ],
    }


def themed(count=10):
    return [trajectory(theme, i) for theme in THEMES for i in range(count)]


def theme_of(trajectory_id):
    return trajectory_id.split(":", 1)[1].split("-", 1)[0]


class FeatureTests(unittest.TestCase):
    def test_words_tools_and_file_types_without_tagged_context(self):
        found = roost.features(trajectory("tests", 1))
        self.assertIn("w:pytest", found)
        self.assertIn("t:shell", found)
        self.assertIn("x:py", found)
        self.assertNotIn("w:cwd", found)  # inside <environment_context>, so not something the user asked
        self.assertNotIn("w:zsh", found)


class BuildTests(unittest.TestCase):
    def test_finds_the_themes_and_names_them_by_what_sets_them_apart(self):
        taxonomy = roost.build(themed())
        self.assertEqual(len(taxonomy["groups"]), 3)
        for group in taxonomy["groups"]:
            self.assertEqual(len({theme_of(t) for t in group["trajectory_ids"]}), 1, group["name"])
            self.assertEqual(group["size"], 10)
            self.assertEqual(group["name"], group["auto_name"])
            self.assertEqual(len(group["terms"]), 3)
        names = {theme_of(g["trajectory_ids"][0]): g["name"] for g in taxonomy["groups"]}
        self.assertTrue({"pytest", "bash", "failing", "parser", "suite", ".py"} & set(names["tests"].split(" + ")))
        self.assertTrue({"readme", "documentation", "edit", ".md", "install"} & set(names["docs"].split(" + ")))

    def test_same_input_same_taxonomy(self):
        self.assertEqual(roost.build(themed()), roost.build(list(reversed(themed()))))

    def test_too_few_trajectories_make_one_group(self):
        taxonomy = roost.build(themed(2))
        self.assertEqual(len(taxonomy["groups"]), 1)
        self.assertEqual(taxonomy["groups"][0]["size"], 6)
        self.assertEqual(roost.build([])["groups"], [])

    def test_a_rename_is_kept_and_a_shared_name_merges(self):
        first = roost.build(themed())
        by_theme = {theme_of(g["trajectory_ids"][0]): g for g in first["groups"]}
        by_theme["tests"]["name"] = "test fixing"
        by_theme["docs"]["name"] = "writing"
        by_theme["deploy"]["name"] = "writing"
        again = roost.build(themed() + [trajectory("tests", 99)], previous=first)
        found = roost.categories(again)
        self.assertEqual(found["codex:tests-99"], "test fixing")
        self.assertEqual(found["codex:docs-01"], found["codex:deploy-01"])
        self.assertEqual(len(set(found.values())), 2)


class StratifiedSplitTests(unittest.TestCase):
    def test_every_category_gives_holdout_its_share(self):
        trajectories = themed()
        categories = {t["trajectory_id"]: theme_of(t["trajectory_id"]) for t in trajectories}
        result = segregate(trajectories, holdout_fraction=0.2, categories=categories)
        self.assertEqual(result["summary"]["by_category"],
                         {theme: {"train": 8, "holdout": 2} for theme in sorted(THEMES)})
        self.assertTrue(all(t["category"] == categories[t["trajectory_id"]] for t in result["usable"]))
        check_separation(result["usable"])

    def test_small_categories_still_add_up_to_the_fraction(self):
        trajectories = [trajectory("tests", i) for i in range(7)] + [trajectory("docs", i) for i in range(3)]
        categories = {t["trajectory_id"]: theme_of(t["trajectory_id"]) for t in trajectories}
        result = segregate(trajectories, holdout_fraction=0.3, categories=categories)
        self.assertEqual(result["summary"]["trajectories"], {"train": 7, "holdout": 3})
        self.assertEqual(result["summary"]["by_category"]["tests"]["holdout"], 2)
        self.assertEqual(result["summary"]["by_category"]["docs"]["holdout"], 1)

    def test_without_categories_the_split_is_unchanged(self):
        plain = segregate(themed(), holdout_fraction=0.2)
        self.assertNotIn("by_category", plain["summary"])
        self.assertTrue(all("category" not in t for t in plain["usable"]))


def asking(text):
    return [{"role": "system", "content": "You are a coding agent."}, {"role": "user", "content": text}]


REQUESTS = {
    "tests": "Please fix the failing pytest suite",
    "docs": "Write the readme documentation",
    "deploy": "Deploy the service to railway",
}


class ClassifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.taxonomy = roost.build(themed())
        cls.classifier = roost.Classifier(cls.taxonomy)
        cls.names = {theme_of(g["trajectory_ids"][0]): g["name"] for g in cls.taxonomy["groups"]}

    def renamed(self, **names):
        taxonomy = copy.deepcopy(self.taxonomy)
        for group in taxonomy["groups"]:
            group["name"] = names.get(theme_of(group["trajectory_ids"][0]), group["name"])
        return taxonomy

    def test_build_saves_a_centre_per_group_and_the_shared_idf(self):
        block = self.taxonomy["classifier"]
        self.assertEqual(block["classifier_version"], roost.CLASSIFIER_VERSION)
        self.assertEqual(block["documents"], 30)
        self.assertEqual((block["min_similarity"], block["min_margin"]), (roost.MIN_SIMILARITY, roost.MIN_MARGIN))
        self.assertEqual(set(block["centres"]), {g["group_id"] for g in self.taxonomy["groups"]})
        for centre in block["centres"].values():
            self.assertLessEqual(len(centre), roost.CENTRE_FEATURES)
            self.assertAlmostEqual(math.sqrt(sum(v * v for v in centre.values())), 1.0, places=4)
        self.assertEqual(block["idf"]["w:pytest"], round(math.log(31 / 11) + 1, 5))
        self.assertNotIn("classifier", roost.build([]))

    def test_idf_holds_only_features_seen_twice(self):
        odd = trajectory("tests", 50)
        odd["steps"][0]["text"] += " zanzibar"
        block = roost.build(themed() + [odd])["classifier"]
        self.assertNotIn("w:zanzibar", block["idf"])
        self.assertIn("w:pytest", block["idf"])
        self.assertTrue(all(f[0] in "wtx" and f[1] == ":" for f in block["idf"]))

    def test_centres_are_cut_to_the_heaviest_features(self):
        trajectories = []
        for index in range(12):
            words = " ".join(f"word{chr(97 + a)}{chr(97 + b)}" for a in range(26) for b in range(index % 2, 26, 2))
            trajectories.append({"trajectory_id": f"w:{index:02d}", "agent": "codex",
                                 "steps": [{"role": "user", "text": words}]})
        block = roost.build(trajectories)["classifier"]
        self.assertTrue(all(len(c) <= roost.CENTRE_FEATURES for c in block["centres"].values()))
        self.assertTrue(any(len(c) == roost.CENTRE_FEATURES for c in block["centres"].values()))

    def test_a_request_near_a_theme_gets_its_category(self):
        self.assertTrue(self.classifier.ready)
        self.assertEqual(self.classifier.categories, sorted(self.names.values()))
        for theme, text in REQUESTS.items():
            with self.subTest(theme=theme):
                found = self.classifier.classify(asking(text))
                self.assertEqual(found["category"], self.names[theme])
                self.assertEqual(found["reason"], "matched")
                self.assertGreater(found["confidence"], self.taxonomy["classifier"]["min_similarity"])
                self.assertLessEqual(found["confidence"], 1.0)
                self.assertIn(found["runner_up"], set(self.names.values()) - {self.names[theme]})
                self.assertEqual(set(found), {"category", "confidence", "margin", "runner_up", "reason"})

    def test_words_inside_tagged_blocks_do_not_count(self):
        tagged = "<environment_context>pytest failing suite parser</environment_context> hello there"
        self.assertNotIn("w:pytest", roost.request_features(asking(tagged)))
        self.assertEqual(self.classifier.classify(asking(tagged))["reason"], "no_known_features")

    def test_request_features_read_like_trajectory_features(self):
        steps = trajectory("tests", 1)["steps"]
        messages = [{"role": s["role"], "content": s["text"], "tool_calls": s.get("tool_calls")} for s in steps]
        self.assertEqual(roost.request_features(messages), roost.features(trajectory("tests", 1)))
        many = [{"role": "user", "content": f"turn{index} words"} for index in range(6)]
        found = roost.request_features(many)
        self.assertEqual(sorted(f for f in found if f.startswith("w:turn")), ["w:turn0", "w:turn1", "w:turn2"])
        calls = [{"role": "assistant", "content": "", "tool_calls": [{"name": "Bash", "arguments": {"cmd": "a.py"}}]}
                 for _ in range(80)]
        found = roost.request_features(calls)
        self.assertEqual((found["t:shell"], found["x:py"]), (roost.CLASSIFY_TOOL_CALLS, roost.CLASSIFY_TOOL_CALLS))

    def test_tool_calls_and_file_names_help_sort(self):
        messages = asking("Write the readme documentation section") + [
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "name": "Edit", "arguments": {"file_path": "docs/README.md", "new_string": "Install"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        ]
        found = self.classifier.classify(messages)
        self.assertEqual((found["category"], found["reason"]), (self.names["docs"], "matched"))
        tests = asking("Look at this please") + [{"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "name": "exec_command", "arguments": {"cmd": "pytest tests/test_parser.py"}}]}]
        self.assertEqual(self.classifier.classify(tests)["category"], self.names["tests"])

    def test_nothing_known_gives_no_category(self):
        found = self.classifier.classify(asking("zebra quantum lollipop"))
        self.assertEqual(found, {"category": None, "confidence": 0.0, "margin": 0.0, "runner_up": None,
                                 "reason": "no_known_features"})

    def test_without_a_classifier_nothing_is_sorted(self):
        plain = {key: value for key, value in self.taxonomy.items() if key != "classifier"}
        for taxonomy in (plain, {}, None, [], {"classifier": "x"}, {"classifier": {"centres": {}}},
                         {"classifier": {"centres": {"g1": "bad"}, "idf": 3}, "groups": "bad"},
                         {"classifier": {"centres": {"g1": {"w:a": 1.0}}}, "groups": [{"group_id": ["odd"]}]}):
            with self.subTest(taxonomy=taxonomy):
                classifier = roost.Classifier(taxonomy)
                self.assertFalse(classifier.ready)
                self.assertEqual(classifier.categories, [])
                found = classifier.classify(asking(REQUESTS["tests"]))
                self.assertEqual((found["category"], found["confidence"], found["reason"]), (None, 0.0, "no_classifier"))

    def test_thresholds_in_the_block_are_used(self):
        strict = copy.deepcopy(self.taxonomy)
        strict["classifier"]["min_similarity"] = 0.99
        found = roost.classify(asking(REQUESTS["tests"]), strict)
        self.assertEqual((found["category"], found["reason"]), (None, "low_similarity"))
        self.assertGreater(found["confidence"], 0.2)
        self.assertEqual(found["runner_up"], self.names["docs"])
        picky = copy.deepcopy(self.taxonomy)
        picky["classifier"]["min_margin"] = 0.99
        self.assertEqual(roost.classify(asking(REQUESTS["tests"]), picky)["reason"], "ambiguous")
        odd = copy.deepcopy(self.taxonomy)
        odd["classifier"]["min_similarity"] = "high"
        self.assertEqual(roost.Classifier(odd).min_similarity, roost.MIN_SIMILARITY)

    def test_a_request_split_between_two_themes_is_ambiguous(self):
        found = self.classifier.classify(asking("pytest failing parser railway service deploy"))
        self.assertEqual((found["category"], found["reason"]), (None, "ambiguous"))
        self.assertLess(found["margin"], roost.MIN_MARGIN)
        self.assertIn(found["runner_up"], {self.names["tests"], self.names["deploy"]})

    def test_names_come_from_the_groups_without_a_rebuild(self):
        renamed = roost.Classifier(self.renamed(tests="test fixing"))
        self.assertEqual(renamed.classify(asking(REQUESTS["tests"]))["category"], "test fixing")
        merged = roost.Classifier(self.renamed(docs="writing", deploy="writing"))
        self.assertEqual(merged.categories, sorted(["writing", self.names["tests"]]))
        self.assertEqual(merged.classify(asking(REQUESTS["docs"]))["category"], "writing")
        found = merged.classify(asking(REQUESTS["deploy"]))
        self.assertEqual((found["category"], found["runner_up"]), ("writing", self.names["tests"]))

    def test_one_category_has_no_runner_up(self):
        taxonomy = roost.build([trajectory("tests", i) for i in range(5)])
        found = roost.classify(asking(REQUESTS["tests"]), taxonomy)
        self.assertEqual((found["reason"], found["runner_up"]), ("matched", None))
        self.assertEqual(found["margin"], found["confidence"])

    def test_odd_messages_never_raise(self):
        odd_inputs = [
            [], None, "text", {"role": "user"}, [None, 1, "x", []],
            [{"role": "user", "content": None}, {"role": "user"}, {"content": "no role"}],
            [{"role": "user", "content": [{"type": "text", "text": "fix the failing pytest"}, "suite", 5, None,
                                          {"type": "image"}]}],
            [{"role": "user", "content": {"text": "pytest"}}],
            [{"role": "assistant", "tool_calls": "not a list"},
             {"role": "assistant", "content": None, "tool_calls": [None, "x", {}, {"name": "bash"},
                                                                   {"name": 5, "arguments": None},
                                                                   {"name": "edit", "arguments": {"a": object()}},
                                                                   {"name": "edit", "arguments": [["deep.md"]]}]}],
            [{"role": 7, "content": 8, "tool_calls": 9}],
        ]
        for messages in odd_inputs:
            with self.subTest(messages=messages):
                found = self.classifier.classify(messages)
                self.assertIn(found["reason"], {"matched", "no_known_features", "low_similarity", "ambiguous"})
                roost.request_features(messages)
        listed = self.classifier.classify(odd_inputs[6])
        self.assertEqual(listed["category"], self.names["tests"])

    def test_module_level_classify_is_the_classifier(self):
        for text in list(REQUESTS.values()) + ["zebra", "pytest railway"]:
            self.assertEqual(roost.classify(asking(text), self.taxonomy), self.classifier.classify(asking(text)))

    def test_a_saved_taxonomy_sorts_the_same(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "taxonomy.json"
            roost.save(self.taxonomy, path)
            loaded = roost.Classifier(roost.load(path))
        for text in REQUESTS.values():
            self.assertEqual(loaded.classify(asking(text)), self.classifier.classify(asking(text)))

    def test_a_long_request_is_quick(self):
        messages = asking("Fix the failing pytest suite in parser module " + "context " * 5000)
        for index in range(149):
            messages.append({"role": "assistant", "content": "Looking.", "tool_calls": [
                {"id": f"c{index}", "name": "exec_command",
                 "arguments": {"cmd": f"pytest tests/test_{index}.py", "patch": "x = 1\n" * 2000}}]})
            messages.append({"role": "tool", "tool_call_id": f"c{index}", "content": "ok " * 500})
        self.assertGreaterEqual(len(messages), 300)
        started = time.perf_counter()
        for _ in range(200):
            found = self.classifier.classify(messages)
        self.assertLess(time.perf_counter() - started, 5.0)
        self.assertEqual(found["category"], self.names["tests"])


def worked(model, tokens, failed=False, finished=True, seconds=60, follow_ups=0):
    steps = [{"role": "user", "text": "Do it", "timestamp": "2026-12-01T10:00:00Z"}]
    steps += [{"role": "user", "text": "And this"} for _ in range(follow_ups)]
    steps += [
        {"role": "assistant", "text": "", "model": model, "usage": {"input_tokens": tokens, "output_tokens": 10},
         "tool_calls": [{"id": "c1", "name": "bash", "arguments": {}}, {"id": "c2", "name": "bash", "arguments": {}}]},
        {"role": "tool", "text": "Exit code: 1\nboom" if failed else "Exit code: 0\nok", "tool_call_id": "c1"},
        {"role": "assistant", "text": "Done." if finished else "", "model": model,
         "timestamp": f"2026-12-01T10:{seconds // 60:02d}:{seconds % 60:02d}Z"},
    ]
    return {"steps": steps}


class ProfileTests(unittest.TestCase):
    def test_measures_read_cost_and_outcome_from_the_steps(self):
        found = roost.measures(worked("gpt-x", 1000, failed=True, follow_ups=2, seconds=90))
        self.assertEqual(found["model"], "gpt-x")
        self.assertEqual(found["tokens"], {"gpt-x": [1000, 10]})
        self.assertEqual(found["replies_without_usage"], 1)
        self.assertEqual(found["seconds"], 90.0)
        self.assertTrue(found["finished"])
        self.assertEqual((found["tool_results"], found["tool_failures"]), (1, 1))
        self.assertEqual(found["unanswered_tool_calls"], 1)
        self.assertEqual(found["follow_ups"], 2)
        self.assertFalse(roost.measures(worked("gpt-x", 5, finished=False))["finished"])
        self.assertEqual(roost.measures(worked("gpt-x", 5, seconds=59 * 60))["seconds"], 600.0)  # an hour away is idle

    def test_profile_per_category_and_per_model(self):
        summaries = [{"trajectory_id": f"a{i}", "measures": roost.measures(worked("big", 1000))} for i in range(3)]
        summaries += [{"trajectory_id": "b0", "measures": roost.measures(worked("small", 100, failed=True))},
                      {"trajectory_id": "c0", "measures": roost.measures(worked("small", 100, finished=False))}]
        found = roost.profile(summaries, {"a0": "fix", "a1": "fix", "a2": "fix", "b0": "fix", "c0": "docs"})
        fix = found["fix"]
        self.assertEqual(list(found), ["fix", "docs"])
        self.assertEqual((fix["trajectories"], fix["median_tokens"], fix["total_tokens"]), (4, 1010, 3140))
        self.assertEqual((fix["finished_rate"], fix["tool_failure_rate"]), (1.0, 0.25))
        self.assertEqual(fix["median_seconds"], 60.0)
        self.assertEqual(fix["by_model"]["big"]["tool_failure_rate"], 0.0)
        self.assertEqual(fix["by_model"]["small"]["tool_failure_rate"], 1.0)
        self.assertEqual(found["docs"]["finished_rate"], 0.0)
        self.assertNotIn("median_cost_usd", fix)

    def test_dollars_only_where_every_model_has_a_price(self):
        summaries = [{"trajectory_id": "a", "measures": roost.measures(worked("claude-x-2026", 1_000_000))},
                     {"trajectory_id": "b", "measures": roost.measures(worked("unpriced", 10))}]
        found = roost.profile(summaries, {"a": "fix", "b": "fix"}, prices={"claude-x": {"input": 3, "output": 15}})
        self.assertEqual(found["fix"]["median_cost_usd"], 3.0002)  # 1M in at $3, 10 out at $15/M
        self.assertEqual(found["fix"]["trajectories_without_price"], 1)


def logged(trace, request, tool):
    def call(index, model, request_=None, response=None):
        raw = {"trace_id": trace, "call_id": f"{trace}:{index}", "call_index": index, "model": model,
               "session_id": trace.split(":", 1)[1], "request": request_ or {"messages": []}, "response": response}
        return make_call(raw, "agents", "agent-sessions")
    return [call(0, "user-turn", {"messages": [{"role": "user", "content": request}]}),
            call(1, "claude-x", None, {"text": "", "tool_calls": [{"id": "t", "name": tool, "arguments": {}}]}),
            call(2, "claude-x", None, {"text": "Done."})]


class CommandTests(unittest.TestCase):
    def test_trajectories_writes_categories_and_roost_shows_them(self):
        calls = []
        for theme, (request, tool, _argument) in THEMES.items():
            for index in range(10):
                calls += logged(f"codex:{theme}-{index:02d}", f"{request} {theme}{index:02d} #{index}", tool)
        with tempfile.TemporaryDirectory() as folder:
            storage.save_store(storage.build_store(calls), Path(folder) / "store.db")
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                self.assertEqual(cli.main(["trajectories", "--state-dir", folder]), 0)
            self.assertIn("3 categories found", printed.getvalue())
            taxonomy = json.loads((Path(folder) / "taxonomy.json").read_text())
            self.assertEqual(sorted(g["size"] for g in taxonomy["groups"]), [10, 10, 10])
            self.assertEqual(set(taxonomy["classifier"]["centres"]), {g["group_id"] for g in taxonomy["groups"]})
            self.assertTrue(roost.Classifier(taxonomy).ready)
            rows = [json.loads(line) for split in ("train", "holdout")
                    for line in (Path(folder) / "trajectories" / f"{split}.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 30)
            self.assertEqual(len({r["category"] for r in rows}), 3)
            self.assertEqual(sum(r["split"] == "holdout" for r in rows), 6)
            with contextlib.redirect_stdout(io.StringIO()) as shown:
                self.assertEqual(cli.main(["roost", "--state-dir", folder]), 0)
            self.assertIn("3 groups", shown.getvalue())
            self.assertIn("Cost and outcomes per category", shown.getvalue())
            self.assertEqual(sorted(e["trajectories"] for e in taxonomy["categories"].values()), [10, 10, 10])
            prices = Path(folder) / "prices.json"
            prices.write_text(json.dumps({"claude": {"input": 3, "output": 15}}))
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["trajectories", "--state-dir", folder, "--prices", str(prices)]), 0)
            priced = json.loads((Path(folder) / "taxonomy.json").read_text())["categories"]
            self.assertTrue(all("total_cost_usd" in e for e in priced.values()))
            prices.write_text("[1, 2]")
            with self.assertRaises(SystemExit), contextlib.redirect_stdout(io.StringIO()):
                cli.main(["trajectories", "--state-dir", folder, "--prices", str(prices)])
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["trajectories", "--state-dir", folder, "--no-taxonomy",
                                           "--out", str(Path(folder) / "plain")]), 0)
            self.assertNotIn('"category"', (Path(folder) / "plain" / "train.jsonl").read_text())


if __name__ == "__main__":
    unittest.main()
