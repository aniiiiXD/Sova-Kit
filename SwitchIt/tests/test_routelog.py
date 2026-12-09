"""The Glide log: one line per routing choice, written safely, read back and summarised."""
import json
import tempfile
import threading
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from switchit import routelog
from switchit.contracts import ContractError
from switchit.routelog import RouteLog, default_dir, entry, read, summarize

BASE = dict(mode="watch", category="alpha + failing + .py", confidence=0.61,
            original_model="model-big", chosen_model="model-small", reason="route")
ALLOWED = {"v", "time", "mode", "category", "confidence", "original_model", "chosen_model",
           "reason", "detail", "provider", "trace_id"}


def make(**changes):
    return {**BASE, **changes}


class EntryTests(unittest.TestCase):
    def test_required_keys_and_absent_optionals(self):
        line = entry(**BASE)
        self.assertEqual(set(line), {"v", "time", "mode", "category", "confidence",
                                     "original_model", "chosen_model", "reason"})
        self.assertEqual(line["v"], 1)
        self.assertEqual(line["mode"], "watch")
        self.assertEqual(line["confidence"], 0.61)

    def test_optional_keys_kept_when_given(self):
        line = entry(**BASE, detail="matched", provider="acme", trace_id="proxy:ab12")
        self.assertEqual((line["detail"], line["provider"], line["trace_id"]), ("matched", "acme", "proxy:ab12"))

    def test_null_category_and_confidence_are_kept_as_null(self):
        line = entry(**make(category=None, confidence=None, reason="unsure"))
        self.assertIsNone(line["category"])
        self.assertIsNone(line["confidence"])

    def test_given_time_is_kept(self):
        line = entry(**BASE, time="2026-12-09T10:00:00.123456+00:00")
        self.assertEqual(line["time"], "2026-12-09T10:00:00.123456+00:00")

    def test_default_time_is_utc_and_now(self):
        before = datetime.now(timezone.utc)
        line = entry(**BASE)
        moment = datetime.fromisoformat(line["time"])
        self.assertTrue(line["time"].endswith("+00:00"))
        self.assertEqual(moment.utcoffset(), timedelta(0))
        self.assertLessEqual(before, moment)
        self.assertLessEqual(moment, datetime.now(timezone.utc))

    def test_bad_mode_raises(self):
        with self.assertRaises(ContractError):
            entry(**make(mode="shadow"))

    def test_bad_values_raise(self):
        for changes in ({"time": "yesterday"}, {"confidence": "high"}, {"confidence": True},
                        {"confidence": float("nan")}, {"original_model": None}, {"reason": 7}, {"category": 3}):
            with self.subTest(changes=changes), self.assertRaises(ContractError):
                entry(**make(**changes))

    def test_long_strings_are_cut_to_200(self):
        line = entry(**make(category="c" * 500, original_model="o" * 500, chosen_model="m" * 500,
                            reason="r" * 500), detail="d" * 500, provider="p" * 500, trace_id="t" * 500)
        for key in ("category", "original_model", "chosen_model", "reason", "detail", "provider", "trace_id"):
            self.assertEqual(len(line[key]), 200, key)

    def test_unknown_keyword_raises_so_content_cannot_be_smuggled_in(self):
        with self.assertRaises(TypeError):
            entry(**BASE, messages=[{"role": "user", "content": "secret"}])
        with self.assertRaises(TypeError):
            RouteLog(tempfile.gettempdir()).write(**BASE, extras={"a": 1})

    def test_default_dir(self):
        self.assertEqual(default_dir("/tmp/state"), Path("/tmp/state/routelog"))


class WriteTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name) / "state" / "routelog"

    def test_nothing_is_created_until_the_first_write(self):
        RouteLog(self.dir)
        self.assertFalse(self.dir.exists())

    def test_appends_lines_and_creates_folder(self):
        log = RouteLog(self.dir)
        first = log.write(**BASE, time="2026-12-09T10:00:00+00:00")
        path = log.path("2026-12-09")
        before = path.read_text(encoding="utf-8")
        second = log.write(**make(reason="no_route"), time="2026-12-09T11:00:00+00:00")
        text = path.read_text(encoding="utf-8")
        self.assertTrue(text.startswith(before))
        lines = text.splitlines()
        self.assertEqual(len(lines), 2)
        self.assertEqual(json.loads(lines[0]), first)
        self.assertEqual(json.loads(lines[1]), second)
        self.assertEqual(log.written, 2)

    def test_each_line_is_one_json_object(self):
        log = RouteLog(self.dir)
        log.write(**make(category="line\nbreak"), detail="tab\there")
        raw = log.path().read_text(encoding="utf-8")
        self.assertEqual(raw.count("\n"), 1)
        self.assertTrue(raw.endswith("\n"))
        self.assertIsInstance(json.loads(raw), dict)

    def test_path_defaults_to_today_utc(self):
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        self.assertEqual(RouteLog(self.dir).path(), self.dir / f"{today}.jsonl")
        self.assertEqual(RouteLog(self.dir).path("2026-01-02"), self.dir / "2026-01-02.jsonl")

    def test_path_rejects_a_day_that_is_not_a_day(self):
        with self.assertRaises(ContractError):
            RouteLog(self.dir).path("../escape")

    def test_files_are_named_by_utc_day(self):
        log = RouteLog(self.dir)
        log.write(**BASE, time="2026-12-08T23:59:59+00:00")
        log.write(**BASE, time="2026-12-09T00:00:00Z")
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), ["2026-12-08.jsonl", "2026-12-09.jsonl"])

    def test_late_evening_in_another_offset_lands_in_the_utc_day(self):
        log = RouteLog(self.dir)
        log.write(**BASE, time="2026-12-08T23:30:00-05:00")
        log.write(**BASE, time="2026-12-09T01:00:00+05:30")
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), ["2026-12-08.jsonl", "2026-12-09.jsonl"])
        self.assertEqual(len(list(read(self.dir, day="2026-12-09"))), 1)

    def test_a_failed_entry_writes_nothing(self):
        log = RouteLog(self.dir)
        with self.assertRaises(ContractError):
            log.write(**make(mode="nope"))
        self.assertFalse(self.dir.exists())
        self.assertEqual(log.written, 0)

    def test_threads_write_whole_lines(self):
        log = RouteLog(self.dir)

        def work(number):
            for index in range(50):
                log.write(**make(reason=f"t{number}"), trace_id=f"{number}:{index}", time="2026-12-09T10:00:00+00:00")

        threads = [threading.Thread(target=work, args=(n,)) for n in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        lines = log.path("2026-12-09").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 400)
        self.assertEqual(len({json.loads(line)["trace_id"] for line in lines}), 400)
        self.assertEqual(log.written, 400)

    def test_only_documented_keys_reach_the_file(self):
        log = RouteLog(self.dir)
        log.write(**BASE)
        log.write(**BASE, detail="matched", provider="acme", trace_id="proxy:1")
        log.write(**make(category=None, confidence=None, reason="unsure"))
        keys = set()
        for record in read(self.dir):
            keys |= set(record)
        self.assertTrue(keys <= ALLOWED, keys - ALLOWED)
        self.assertTrue({"v", "time", "mode", "category", "confidence", "original_model",
                         "chosen_model", "reason"} <= keys)


class ReadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name) / "routelog"
        self.log = RouteLog(self.dir)

    def day(self, back):
        return (datetime.now(timezone.utc) - timedelta(days=back)).replace(microsecond=0)

    def test_one_day(self):
        self.log.write(**BASE, trace_id="a", time="2026-12-08T10:00:00+00:00")
        self.log.write(**BASE, trace_id="b", time="2026-12-09T10:00:00+00:00")
        self.assertEqual([e["trace_id"] for e in read(self.dir, day="2026-12-09")], ["b"])

    def test_default_is_today(self):
        self.log.write(**BASE, trace_id="today", time=self.day(0).isoformat())
        self.log.write(**BASE, trace_id="old", time=self.day(3).isoformat())
        self.assertEqual([e["trace_id"] for e in read(self.dir)], ["today"])

    def test_several_days_oldest_first_and_missing_day_skipped(self):
        self.log.write(**BASE, trace_id="today", time=self.day(0).isoformat())
        self.log.write(**BASE, trace_id="two-ago", time=self.day(2).isoformat())
        self.log.write(**BASE, trace_id="today-2", time=self.day(0).isoformat())
        self.log.write(**BASE, trace_id="long-ago", time=self.day(9).isoformat())
        found = [e["trace_id"] for e in read(self.dir, days=3)]
        self.assertEqual(found, ["two-ago", "today", "today-2"])

    def test_missing_folder_reads_nothing(self):
        self.assertEqual(list(read(Path(self.tmp.name) / "none", days=5)), [])

    def test_skips_blank_garbage_and_non_object_lines(self):
        self.log.write(**BASE, trace_id="a", time="2026-12-09T10:00:00+00:00")
        with open(self.log.path("2026-12-09"), "a", encoding="utf-8") as stream:
            stream.write("\n   \nnot json at all\n[1, 2, 3]\n\"text\"\n42\n{\"cut\": \n")
        self.log.write(**BASE, trace_id="b", time="2026-12-09T11:00:00+00:00")
        self.assertEqual([e["trace_id"] for e in read(self.dir, day="2026-12-09")], ["a", "b"])

    def test_bad_arguments_raise(self):
        for kwargs in ({"day": "09-12-2026"}, {"days": 0}, {"days": "2"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ContractError):
                list(read(self.dir, **kwargs))


class SummarizeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name) / "routelog"

    def test_made_up_mix_gives_the_exact_dictionary(self):
        log = RouteLog(self.dir)
        day = "2026-12-09"
        rows = [
            dict(mode="watch", category="alpha", confidence=0.5, original_model="big", chosen_model="small",
                 reason="route", time=f"{day}T10:00:00+00:00"),
            dict(mode="watch", category="alpha", confidence=0.25, original_model="big", chosen_model="small",
                 reason="route", time=f"{day}T10:01:00+00:00"),
            dict(mode="watch", category="alpha", confidence=None, original_model="big", chosen_model="big",
                 reason="no_route", time=f"{day}T10:02:00+00:00"),
            dict(mode="live", category="beta", confidence=0.9, original_model="big", chosen_model="big",
                 reason="no_route", time=f"{day}T10:03:00+00:00"),
            dict(mode="live", category=None, confidence=None, original_model="big", chosen_model="big",
                 reason="unsure", time=f"{day}T10:04:00+00:00"),
        ]
        for row in rows:
            log.write(**row)
        self.assertEqual(summarize(self.dir, day=day), {
            "dir": str(self.dir), "days": [day], "calls": 5,
            "by_mode": {"watch": 3, "live": 2}, "routed": 2, "kept": 3, "unknown_category": 1,
            "by_reason": {"route": 2, "no_route": 2, "unsure": 1},
            "by_category": {
                "alpha": {"calls": 3, "routed": 2, "mean_confidence": 0.375, "chosen": {"small": 2, "big": 1}},
                "beta": {"calls": 1, "routed": 0, "mean_confidence": 0.9, "chosen": {"big": 1}},
            },
            "last": {"time": f"{day}T10:04:00+00:00", "mode": "live", "category": None,
                     "original_model": "big", "chosen_model": "big", "reason": "unsure"},
        })

    def test_mean_confidence_is_null_without_numbers_and_rounded_to_four(self):
        log = RouteLog(self.dir)
        for confidence in (None, None):
            log.write(**make(category="none-sure", confidence=confidence), time="2026-12-09T10:00:00+00:00")
        for confidence in (0.1, 0.2, 0.2):
            log.write(**make(category="rounded", confidence=confidence), time="2026-12-09T10:00:00+00:00")
        by_category = summarize(self.dir, day="2026-12-09")["by_category"]
        self.assertIsNone(by_category["none-sure"]["mean_confidence"])
        self.assertEqual(by_category["rounded"]["mean_confidence"], 0.1667)

    def test_empty_and_missing_folders(self):
        for out_dir in (self.dir, Path(self.tmp.name) / "never-made"):
            self.dir.mkdir(parents=True, exist_ok=True)
            result = summarize(out_dir)
            self.assertEqual(result["calls"], 0)
            self.assertIsNone(result["last"])
            self.assertEqual((result["routed"], result["kept"], result["unknown_category"]), (0, 0, 0))
            self.assertEqual((result["by_mode"], result["by_reason"], result["by_category"]), ({}, {}, {}))
            self.assertEqual(len(result["days"]), 1)

    def test_several_days_and_days_listed_oldest_first(self):
        log = RouteLog(self.dir)
        now = datetime.now(timezone.utc)
        log.write(**BASE, time=(now - timedelta(days=1)).isoformat())
        log.write(**BASE, time=now.isoformat())
        result = summarize(self.dir, days=3)
        self.assertEqual(result["calls"], 2)
        self.assertEqual(len(result["days"]), 3)
        self.assertEqual(result["days"], sorted(result["days"]))
        self.assertEqual(result["last"]["time"], now.isoformat())

    def test_hand_edited_lines_do_not_break_the_summary(self):
        self.dir.mkdir(parents=True)
        with open(self.dir / "2026-12-09.jsonl", "w", encoding="utf-8") as stream:
            stream.write(json.dumps({"category": ["x"], "confidence": "high", "mode": 3}) + "\n")
            stream.write(json.dumps({"category": "alpha", "confidence": True, "chosen_model": ["m"]}) + "\n")
        result = summarize(self.dir, day="2026-12-09")
        self.assertEqual(result["calls"], 2)
        self.assertEqual(result["unknown_category"], 1)
        self.assertEqual(result["by_category"]["alpha"]["chosen"], {})
        self.assertIsNone(result["by_category"]["alpha"]["mean_confidence"])
        json.dumps(result)

    def test_module_exposes_the_spec_names(self):
        self.assertEqual(routelog.ROUTELOG_VERSION, 1)
        self.assertEqual(routelog.MODES, ("watch", "live"))


if __name__ == "__main__":
    unittest.main()
