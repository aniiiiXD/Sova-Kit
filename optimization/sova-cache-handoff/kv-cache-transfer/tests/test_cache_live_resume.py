"""Restart safety of the live Cache Handoff bench: unit files, resume, runtime budget, merge."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from cloud import cache_live_collect as collect
from cloud import cache_live_worker as worker

CONFIG = {"model": {"repo": "Qwen/Qwen3-8B", "revision": "r1"}, "max_tokens": 64, "warmup_reps": 3,
          "timed_reps": 20, "fallback_checks": True, "units": ["cold", "handoff", "apc", "fresh_pair"],
          "prefix_tokens": [8192, 16384]}
IDENTITY = {"sha256": "a" * 64}


class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(ch) % 200 for ch in text][:40000] or [1]


def fake_complete(server, tokens, **kwargs):
    sova = kwargs.get("sova")
    status = {"status": "hit"} if sova and sova.get("op") == "load" else None
    return {"ttft_ms": 10.0, "total_ms": 20.0, "token_ids": [1, 2, 3], "margins": [1.0, 1.0, 1.0],
            "cached_tokens": 0, "prompt_tokens": len(tokens), "sova": status}


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.patches = [patch.object(worker, "CONFIG", dict(CONFIG)), patch.object(worker, "CKPT", self.root),
                        patch.object(worker, "RUN", self.root / "run"),
                        patch.object(worker, "complete", fake_complete)]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)
        worker.STOP.clear()
        self.addCleanup(worker.STOP.clear)
        self.fp = worker.protocol_fingerprint(CONFIG, IDENTITY, "c" * 64)

    def attempt(self, name):
        out = self.root / name
        out.mkdir(parents=True, exist_ok=True)
        return patch.object(worker, "OUT", out)

    def bench(self, deadline=None):
        (self.root / "run" / "kv").mkdir(parents=True, exist_ok=True, mode=0o700)
        return worker.Bench("layered", Tokenizer(), IDENTITY, "c" * 64, "S", "R", lengths=[64, 128],
                            deadline=deadline)

    def test_fingerprint_covers_model_revision_and_protocol(self):
        other = dict(CONFIG, model={"repo": "Qwen/Qwen3-8B", "revision": "r2"})
        self.assertNotEqual(self.fp, worker.protocol_fingerprint(other, IDENTITY, "c" * 64))
        self.assertNotEqual(self.fp, worker.protocol_fingerprint(dict(CONFIG, timed_reps=30), IDENTITY, "c" * 64))
        self.assertNotEqual(self.fp, worker.protocol_fingerprint(CONFIG, {"sha256": "b" * 64}, "c" * 64))
        # Context order and max_model_len may change between attempts.
        self.assertEqual(self.fp, worker.protocol_fingerprint(dict(CONFIG, prefix_tokens=[64]), IDENTITY, "c" * 64))

    def test_load_units_prefers_most_progress_and_ignores_other_runs(self):
        def put(attempt, timed, *, complete=False, fp=None, name="layered-8192"):
            unit = dict(worker.new_unit("layered", 8192, fp or self.fp), name=name, timed_done=timed,
                        complete=complete)
            worker.save_unit(unit, self.root / attempt)

        put("attempt-1", 12)
        put("attempt-2", 5)
        put("attempt-3", 20, fp="other")
        (self.root / "attempt-3" / "units" / "broken.json").write_text("{")
        stored, rejected = worker.load_units(self.root, self.fp)
        self.assertEqual(stored["layered-8192"]["timed_done"], 12)
        self.assertEqual(len(rejected), 2)
        put("attempt-4", 20, complete=True)
        stored, _ = worker.load_units(self.root, self.fp)
        self.assertTrue(stored["layered-8192"]["complete"])

    def test_runtime_budget_counts_earlier_attempts(self):
        worker.record_runtime(self.root, "attempt-1", 1000.0)
        worker.record_runtime(self.root, "attempt-2", 50.0)  # this attempt, so far
        self.assertEqual(worker.prior_runtime(self.root, "attempt-2"), 1000.0 + worker.ATTEMPT_OVERHEAD_S)
        deadline = worker.work_deadline(self.root, "attempt-2", 0.0, 3600, 420)
        self.assertEqual(deadline, 3600 - 1000 - 2 * worker.ATTEMPT_OVERHEAD_S - 420)

    def test_interrupted_timing_resumes_from_the_saved_rep(self):
        with self.attempt("attempt-1"):
            bench = self.bench()
            unit = worker.new_unit("layered", 64, self.fp)
            bench.unit = unit
            calls = []

            def stop_after_rep_8(**fields):
                calls.append(fields.get("rep"))
                if fields.get("rep") == 7:
                    worker.STOP.set()

            with patch.object(worker, "status", stop_after_rep_8):
                with self.assertRaises(worker.Stopped):
                    bench.timing(64, bench.corpus[:64], "warm", done=0)
            self.assertEqual(unit["timed_done"], 5)
        stored, _ = worker.load_units(self.root, self.fp)
        self.assertEqual(stored["layered-64"]["timed_done"], 5)
        worker.STOP.clear()

        with self.attempt("attempt-2"), patch.object(worker, "status", lambda **fields: None):
            unit = stored["layered-64"]
            bench = self.bench()
            bench.unit = unit
            bench.timing(64, bench.corpus[:64], "warm", done=unit["timed_done"])
        self.assertEqual(unit["timed_done"], 20)
        timed = sorted({row["rep"] for row in unit["rows"] if not row["warmup"]})
        self.assertEqual(timed, list(range(3, 23)))
        second = [row for row in unit["rows"] if row["attempt"] == "attempt-2"]
        self.assertEqual(sorted({row["rep"] for row in second if row["warmup"]}), [0, 1, 2])
        self.assertEqual(min(row["rep"] for row in second if not row["warmup"]), 8)
        cold = [row for row in unit["rows"] if row["arm"] == "cold" and not row["warmup"]]
        self.assertEqual(len(cold), 20)

    def test_deadline_stops_before_a_new_rep(self):
        with self.attempt("attempt-1"), patch.object(worker, "status", lambda **fields: None):
            bench = self.bench(deadline=0.0)
            bench.unit = worker.new_unit("layered", 64, self.fp)
            with self.assertRaises(worker.Stopped):
                bench.timing(64, bench.corpus[:64], "warm")
            self.assertEqual(bench.unit["rows"], [])

    def test_complete_units_are_skipped(self):
        unit = dict(worker.new_unit("layered", 8192, self.fp), complete=True, timed_done=20)
        with self.attempt("attempt-2"), patch.object(worker, "start_servers") as start:
            result = worker.run_phase({"name": "layered", "transfer": "layered", "prefix_tokens": [8192]},
                                      Tokenizer(), IDENTITY, "c" * 64, 1e12, {"layered-8192": unit}, self.fp)
        start.assert_not_called()
        self.assertEqual(result["skipped"], "complete")


class ChatTokenizer:
    """Character-level stand-in for a chat tokenizer."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        return "<|user|>" + messages[0]["content"] + "<|assistant|>"

    def encode(self, text, add_special_tokens=False):
        return [ord(ch) for ch in text]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids)


class AccuracyTests(unittest.TestCase):
    EXAMPLE = {"id": "q1", "context": "x" * 300, "question": "Which?", "answer": "B",
               "choices": {"A": "one", "B": "two", "C": "three", "D": "four"}}

    def test_prompt_prefix_is_block_aligned_and_stops_before_the_question(self):
        tokens, prefix = worker.quality_prompt(ChatTokenizer(), self.EXAMPLE)
        text = "".join(chr(t) for t in tokens)
        self.assertEqual(prefix % worker.BLOCK, 0)
        self.assertLess(prefix, text.index("Question:"))
        self.assertGreater(prefix, text.index("x" * 300))

    def test_accuracy_scores_cold_and_handoff_on_the_same_question(self):
        root = Path(tempfile.mkdtemp())
        (root / "run" / "kv").mkdir(parents=True, mode=0o700)
        config = dict(CONFIG, accuracy={"n": 1, "max_tokens": 8})
        answers = {"cold": [ord("B")], "load": [ord("C")]}

        def answer(server, tokens, **kwargs):
            op = (kwargs.get("sova") or {}).get("op")
            result = fake_complete(server, tokens, **kwargs)
            result.update(token_ids=answers["load" if op == "load" else "cold"], finish_reason="stop")
            return result

        with patch.object(worker, "CONFIG", config), patch.object(worker, "CKPT", root), \
                patch.object(worker, "RUN", root / "run"), patch.object(worker, "OUT", root / "attempt-1"), \
                patch.object(worker, "complete", answer), patch.object(worker, "status", lambda **fields: None):
            bench = worker.Bench("layered", ChatTokenizer(), IDENTITY, "c" * 64, "S", "R", lengths=[64])
            unit = dict(worker.new_unit("layered", 0, "f"), name="layered-accuracy", kind="accuracy")
            bench.unit = unit
            worker.run_accuracy(bench, unit, [self.EXAMPLE], 16384)
            # A resumed attempt does not ask the same question again.
            worker.run_accuracy(bench, unit, [self.EXAMPLE], 16384)
        rows = {row["arm"]: row for row in unit["rows"]}
        self.assertEqual(len(unit["rows"]), 2)
        self.assertTrue(rows["acc_cold"]["correct"])
        self.assertFalse(rows["acc_handoff"]["correct"])
        self.assertFalse(rows["acc_handoff"]["same_as_cold"])
        summary = collect.accuracy_summary(unit["rows"])
        self.assertEqual((summary["cold_accuracy_pct"], summary["handoff_accuracy_pct"]), (100.0, 0.0))
        self.assertEqual((summary["cold_only_correct"], summary["handoff_hits"]), (1, 1))

    def test_tps_counts_decode_tokens_after_the_first(self):
        self.assertEqual(collect.tps({"token_ids": list(range(64)), "ttft_ms": 100.0, "total_ms": 4300.0}), 15.0)
        self.assertIsNone(collect.tps({"token_ids": [1], "ttft_ms": 1.0, "total_ms": 2.0}))


class MergeTests(unittest.TestCase):
    def test_collector_merges_units_from_every_attempt(self):
        raw = Path(tempfile.mkdtemp())

        def rows(length, reps, attempt):
            return [{"phase": "layered", "length": length, "arm": arm, "rep": rep, "warmup": False,
                     "attempt": attempt, "ttft_ms": 100.0 if arm == "cold" else 10.0, "total_ms": 200.0,
                     "token_ids": [1, 2], "margins": [1.0, 1.0], "cached_tokens": length if arm == "apc" else 0,
                     "sova": {"status": "hit"} if arm == "handoff" else None}
                    for rep in reps for arm in ("cold", "handoff", "apc")]

        def unit(length, timed, complete, attempts, unit_rows):
            return {"name": f"layered-{length}", "phase": "layered", "length": length, "fingerprint": "f",
                    "complete": complete, "timed_done": timed, "checks": [{"case": "valid_hit", "passed": True}],
                    "rows": unit_rows, "artifact_bytes": length * 1000, "microbench": None, "attempts": attempts,
                    "max_model_len": 33280, "updated": 1.0,
                    "logs": {a: {"receiver_log": {"transfers": [{"op": "loaded", "tokens": length,
                                                                 "transfer": "layered", "ms": 50.0,
                                                                 "hash_ms": 5.0, "handoff_id": "warm-x"}],
                                                  "failures": 0, "misses_logged": 1}} for a in attempts}}

        first, second = raw / "attempt-1", raw / "attempt-2"
        for folder in (first, second):
            (folder / "units").mkdir(parents=True)
            (folder / "environment.json").write_text(json.dumps({"nvidia_smi": "x\nL4", "instance": "i"}))
        # 8K finished in attempt 1; 16K was cut at 7 reps and finished in attempt 2.
        (first / "units" / "layered-8192.json").write_text(json.dumps(
            unit(8192, 20, True, ["attempt-1"], rows(8192, range(3, 23), "attempt-1"))))
        (first / "units" / "layered-16384.json").write_text(json.dumps(
            unit(16384, 7, False, ["attempt-1"], rows(16384, range(3, 10), "attempt-1"))))
        (second / "units" / "layered-16384.json").write_text(json.dumps(
            unit(16384, 20, True, ["attempt-1", "attempt-2"],
                 rows(16384, range(3, 10), "attempt-1") + rows(16384, range(10, 23), "attempt-2"))))
        (first / "phase-layered.json").write_text(json.dumps({"transfer": "layered", "eager": True,
                                                              "notes": ["first"], "stopped": "SIGTERM"}))
        summary = collect.summarize(raw)
        self.assertEqual(summary["attempts"], ["attempt-1", "attempt-2"])
        self.assertTrue(summary["phases"]["layered"]["ok"])
        self.assertEqual(summary["phases"]["layered"]["timed_reps"], {"8192": 20, "16384": 20})
        self.assertEqual(summary["speed"]["layered"]["16384"]["cold"]["ttft_ms"]["n"], 20)
        self.assertEqual(summary["output_identity"]["layered"]["16384"]["handoff_vs_cold"]["pairs"], 20)
        self.assertEqual(summary["headline"]["layered"]["8192"]["speedup_median_ratio"], 10.0)
        receiver = summary["transfer_logs"]["layered"]["receiver_log"]
        self.assertEqual(receiver["ms"]["loaded_16384_warm"]["n"], 2)
        self.assertEqual(set(summary["fallback_checks"]["layered"]), {"8192", "16384"})
        self.assertIn("Headline", collect.markdown("job", summary, {}))

    def test_collector_still_reads_runs_without_units(self):
        raw = Path(tempfile.mkdtemp())
        attempt = raw / "attempt-1"
        attempt.mkdir()
        (attempt / "environment.json").write_text(json.dumps({"nvidia_smi": "x\nL4"}))
        row = {"phase": "pinned", "length": 8192, "arm": "cold", "rep": 3, "warmup": False, "ttft_ms": 5.0,
               "total_ms": 9.0, "token_ids": [1], "margins": [1.0]}
        (attempt / "traces-pinned.jsonl").write_text(json.dumps(row) + "\n")
        (attempt / "phase-pinned.json").write_text(json.dumps({"ok": True}))
        summary = collect.summarize(raw)
        self.assertEqual(summary["speed"]["pinned"]["8192"]["cold"]["ttft_ms"]["n"], 1)


if __name__ == "__main__":
    unittest.main()
