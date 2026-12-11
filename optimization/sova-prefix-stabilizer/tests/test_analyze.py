import random
import unittest

from helpers import anthropic_request, openai_request, with_date
from sova_prefix_stabilizer import analyze, common_prefix_len, load_tokenizer, pooled_prefix_lengths


class PrefixMathTests(unittest.TestCase):
    def test_common_prefix_len(self):
        self.assertEqual(common_prefix_len("abcdef", "abcxyz"), 3)
        self.assertEqual(common_prefix_len("abc", "abc"), 3)
        self.assertEqual(common_prefix_len("abc", "abcdef"), 3)
        self.assertEqual(common_prefix_len("", "abc"), 0)
        self.assertEqual(common_prefix_len((1, 2, 3), (1, 2, 4)), 2)

    def test_pooled_matches_brute_force(self):
        rng = random.Random(3)
        items = ["".join(rng.choice("ab") for _ in range(rng.randint(0, 12))) for _ in range(200)]
        expected = [max((common_prefix_len(item, earlier) for earlier in items[:i]), default=0)
                    for i, item in enumerate(items)]
        self.assertEqual(pooled_prefix_lengths(items), expected)


class FakeTokenizer:
    """Splits on spaces and newlines; stands in for a real tokenizer in tests."""

    def __init__(self):
        self.ids = {}

    def __call__(self, text):
        return [self.ids.setdefault(word, len(self.ids)) for word in text.replace("\n", " \n ").split(" ")]


class AnalyzeTests(unittest.TestCase):
    def test_causes_before_and_after(self):
        cases = [
            ("timestamp", lambda: [openai_request(), with_date(openai_request(), "2026-12-12T10:05:00Z", "openai")]),
            ("tool_order", lambda: [anthropic_request(), anthropic_request(tools=("grep", "read_file", "run_shell"))]),
            ("json_key_order", lambda: [anthropic_request(), anthropic_request(reverse=("read_file",))]),
        ]
        for cause, build in cases:
            provider = "anthropic" if cause in ("tool_order", "json_key_order") else "openai"
            with self.subTest(cause=cause):
                result = analyze(build(), provider=provider)
                self.assertEqual(result["pair_details"][0]["before"]["cause"], cause)
                self.assertGreaterEqual(result["after"]["chars"]["pairwise"]["fraction"],
                                        result["before"]["chars"]["pairwise"]["fraction"])

    def test_moving_unchanged_context_can_cost_reuse(self):
        # Same date in both calls, and the second adds a user turn. Unstabilized, the
        # second call extends the first. Stabilized, the block moves with the latest
        # user turn, so the calls part where the first one held it.
        requests = [openai_request(), openai_request(last="user")]
        result = analyze(requests, provider="openai")
        self.assertEqual(result["pair_details"][0]["before"]["cause"], "append")
        self.assertEqual(result["pair_details"][0]["after"]["cause"], "context_update")
        self.assertLess(result["after"]["chars"]["pairwise"]["fraction"],
                        result["before"]["chars"]["pairwise"]["fraction"])
        tail = analyze(requests, provider="openai", rules={"placement": "tail"})
        self.assertGreater(tail["after"]["chars"]["pairwise"]["fraction"],
                           result["after"]["chars"]["pairwise"]["fraction"])

    def test_whitespace_cause(self):
        request = openai_request(system="Rules.\nBe brief.")
        churned = openai_request(system="Rules.  \nBe brief.")
        result = analyze([request, churned], provider="openai")
        self.assertEqual(result["pair_details"][0]["before"]["cause"], "whitespace")
        self.assertEqual(result["pair_details"][0]["after"]["cause"], "identical")

    def test_stabilizing_raises_reuse(self):
        requests = [with_date(anthropic_request(tools=order), f"2026-12-12T10:0{i}:00Z", "anthropic")
                    for i, order in enumerate([("read_file", "grep"), ("grep", "read_file"), ("read_file", "grep")])]
        result = analyze(requests, provider="anthropic")
        self.assertLess(result["before"]["chars"]["pooled"]["fraction"], 0.2)
        self.assertGreater(result["after"]["chars"]["pooled"]["fraction"], 0.5)
        self.assertEqual(result["volatile_spans"]["after"]["system_and_tools"], {})
        self.assertIn("timestamp", result["volatile_spans"]["before"]["system_and_tools"])

    def test_tokens_when_a_tokenizer_is_given(self):
        requests = [openai_request(), with_date(openai_request(), "2026-12-12T10:05:00Z", "openai")]
        result = analyze(requests, provider="openai", tokenizer=FakeTokenizer())
        self.assertEqual(result["tokenizer"], "FakeTokenizer")
        self.assertIn("tokens", result["before"])
        self.assertIn("diverge_token", result["pair_details"][0]["before"])
        self.assertGreater(result["after"]["tokens"]["pairwise"]["fraction"],
                           result["before"]["tokens"]["pairwise"]["fraction"])
        plain = analyze(requests, provider="openai")
        self.assertIsNone(plain["tokenizer"])
        self.assertNotIn("tokens", plain["before"])

    def test_pairs_and_compare_options(self):
        requests = [openai_request(), openai_request(), openai_request(last="user")]
        result = analyze(requests, provider="openai", pairs=[(0, 2)], compare=False)
        self.assertEqual(result["pairs"], 1)
        self.assertNotIn("after", result)
        self.assertEqual(result["pair_details"][0]["before"]["cause"], "append")
        with self.assertRaises(IndexError):
            analyze(requests, provider="openai", pairs=[(0, 5)])
        self.assertIsNone(analyze([], provider="openai")["before"]["chars"]["pooled"]["fraction"])

    def test_load_tokenizer_never_raises(self):
        found = load_tokenizer()
        self.assertTrue(found is None or callable(found[0]))
        self.assertIsNone(load_tokenizer("no/such-local-tokenizer"))


if __name__ == "__main__":
    unittest.main()
