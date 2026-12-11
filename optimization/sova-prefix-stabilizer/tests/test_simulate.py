import json
import tempfile
import unittest
from pathlib import Path

from sova_prefix_stabilizer.simulate import LABEL, generate_sessions, run_simulation, session_pairs


class SimulationTests(unittest.TestCase):
    def test_sessions_are_reproducible(self):
        first = generate_sessions(seed=11, sessions=2)
        second = generate_sessions(seed=11, sessions=2)
        self.assertEqual(json.dumps(first), json.dumps(second))
        self.assertNotEqual(json.dumps(first), json.dumps(generate_sessions(seed=12, sessions=2)))

    def test_shape(self):
        calls = generate_sessions(seed=11, sessions=3)
        sessions = {}
        for call in calls:
            sessions.setdefault(call["session"], 0)
            sessions[call["session"]] += 1
        orchestrators = [n for key, n in sessions.items() if key.endswith("orchestrator")]
        self.assertEqual(len(orchestrators), 3)
        self.assertTrue(all(20 <= n <= 50 for n in orchestrators))
        self.assertTrue(any(not key.endswith("orchestrator") for key in sessions))
        self.assertEqual(len(session_pairs(calls)), len(calls) - len(sessions))

    def test_control_keeps_the_same_conversations(self):
        noisy = generate_sessions(seed=11, sessions=2)
        control = generate_sessions(seed=11, sessions=2, volatile=False)
        self.assertEqual([c["messages"] for c in noisy], [c["messages"] for c in control])
        self.assertNotIn("Current date", control[0]["system"])

    def test_small_run_and_report(self):
        with tempfile.TemporaryDirectory() as folder:
            summary = run_simulation(seed=11, sessions=1, tokenizer=None, out_dir=folder)
            results = (Path(folder) / "RESULTS.md").read_text()
            saved = json.loads((Path(folder) / "summary.json").read_text())
        self.assertIn(LABEL, results)
        self.assertEqual(saved["label"], LABEL)
        for provider, data in summary["providers"].items():
            with self.subTest(provider=provider):
                before = data["before"]["chars"]["pooled"]["fraction"]
                after = data["after_latest_user"]["chars"]["pooled"]["fraction"]
                ceiling = data["no_volatile_control"]["chars"]["pooled"]["fraction"]
                self.assertLess(before, after)
                self.assertLessEqual(after, ceiling)
                checks = data["checks"]
                self.assertEqual(checks["idempotent"], checks["requests"])
                self.assertEqual(checks["lost_text"], 0)
                self.assertEqual(checks["volatile_left_in_system"], 0)


if __name__ == "__main__":
    unittest.main()
