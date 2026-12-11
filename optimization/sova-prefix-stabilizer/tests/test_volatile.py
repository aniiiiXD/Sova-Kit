import unittest

from sova_prefix_stabilizer import find_movable_fragments, find_volatile_spans


def kinds(text):
    return [(span.kind, span.text) for span in find_volatile_spans(text)]


class VolatileSpanTests(unittest.TestCase):
    def test_each_kind_is_found(self):
        cases = {
            "timestamp": "at 2026-12-12T10:00:03Z we",
            "date": "on 2026-12-12 we",
            "uuid": "id 3f2a8c1e-9b7d-4e2f-8a1b-2c3d4e5f6a7b ok",
            "hex_id": "trace 9f86d081884c7d659a2feaa0 ok",
            "temp_path": "cwd /tmp/agent-1a2b/repo ok",
            "duration": "finished in 1.42s",
            "counter": "Turn 12 of the run",
            "git_status": "abc1234 Fix cache trim",
        }
        for kind, text in cases.items():
            with self.subTest(kind=kind):
                self.assertIn(kind, [found for found, _ in kinds(text)])

    def test_longest_match_wins_at_the_same_start(self):
        self.assertEqual(kinds("2026-12-12T10:00:03Z"), [("timestamp", "2026-12-12T10:00:03Z")])

    def test_porcelain_lines_and_month_dates(self):
        found = kinds(" M src/cache.py\n?? notes.txt\nToday is Tuesday, December 12, 2026")
        self.assertEqual([kind for kind, _ in found], ["git_status", "git_status", "date"])

    def test_plain_prose_has_no_spans(self):
        self.assertEqual(kinds("Read files before you edit them.\nRun the tests you touched."), [])
        self.assertEqual(kinds(""), [])
        self.assertEqual(kinds(None), [])

    def test_temp_path_stops_at_json_quotes(self):
        self.assertEqual(kinds('{"cwd":"/tmp/x/repo","a":1}'), [("temp_path", "/tmp/x/repo")])


class MovableFragmentTests(unittest.TestCase):
    def fragments(self, text, **kwargs):
        return [(kind, text[start:end].strip("\n")) for start, end, kind in find_movable_fragments(text, **kwargs)]

    def test_labelled_line_needs_a_time_like_value(self):
        text = "Time: be concise.\nCurrent date: 2026-12-12\nDate: Tuesday\nStay safe."
        self.assertEqual(self.fragments(text), [("labelled_line", "Current date: 2026-12-12"),
                                                ("labelled_line", "Date: Tuesday")])

    def test_date_sentences(self):
        self.assertEqual(self.fragments("Today's date is 2026-12-12.\nToday is a good day."),
                         [("date_sentence", "Today's date is 2026-12-12.")])

    def test_env_tag_moves_only_when_it_owns_its_lines(self):
        owned = "Intro.\n<env>\ncwd: /tmp/x\n</env>\nOutro."
        self.assertEqual(self.fragments(owned), [("env_block", "<env>\ncwd: /tmp/x\n</env>")])
        inline = "Your setup is <env>cwd /tmp/x</env> for now."
        self.assertEqual(self.fragments(inline), [])

    def test_git_block_follows_continuation_headers(self):
        text = ("Intro.\n\ngitStatus: snapshot\nCurrent branch: main\n\nMain branch (for PRs): main\n\n"
                "Status:\n M a.py\n\nRecent commits:\nabc1234 Fix\n\nAfter the block.")
        found = self.fragments(text)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0][0], "git_status")
        self.assertTrue(found[0][1].startswith("gitStatus:"))
        self.assertTrue(found[0][1].endswith("abc1234 Fix"))

    def test_status_alone_does_not_start_a_block(self):
        self.assertEqual(self.fragments("Status:\nall good"), [])

    def test_rules_can_be_turned_off_and_caller_patterns_added(self):
        text = "Current date: 2026-12-12\nBuild 4411 ready."
        self.assertEqual(self.fragments(text, line_labels=()), [])
        self.assertEqual(self.fragments(text, line_labels=(), patterns=(r"Build \d+",)),
                         [("pattern", "Build 4411")])


if __name__ == "__main__":
    unittest.main()
