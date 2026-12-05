"""Offline tests for the checks used by the two-worker identity probe."""
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from examples.vllm_handoff import Endpoint, verify_identity


class Worker:
    def __init__(self, log, prefix, cache_hits):
        self.log = log
        self.prefix = prefix
        self.cache_hits = cache_hits

    def first_token(self, tokens, scope, *, handoff_id=None, op=None, prefix_tokens=None):
        if op == "load" and self.cache_hits and tuple(tokens[:prefix_tokens]) == self.prefix:
            with self.log.open("a") as stream:
                stream.write(f"INFO SOVA loaded {prefix_tokens} external KV tokens handoff_id={handoff_id}\n")
        return {"token_id": tokens[0], "logprobs": {"token_logprobs": [-0.25]}, "ttft_ms": 2.0}


class IdentityProbeTests(unittest.TestCase):
    def test_probe_requires_a_confirmed_load_alongside_output_parity(self):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "target.log"
            log.touch()
            prefix = (1, 2, 3, 4)
            source = Worker(log, prefix, cache_hits=False)
            for cache_hits in (False, True):
                with self.subTest(cache_hits=cache_hits):
                    target = Worker(log, prefix, cache_hits=cache_hits)
                    result = verify_identity(source, target, folder, "scope", prefix, [5], [6], target_log=log)
                    self.assertEqual(result["passed"], cache_hits)
                    self.assertEqual(result["checks"]["confirmed_exact_load"], cache_hits)
                    self.assertTrue(result["checks"]["changed_prefix_missed"])
                    self.assertTrue(result["checks"]["hit_matches_native"])
                    self.assertTrue(result["checks"]["miss_matches_native"])

    def test_stream_records_token_id_even_when_its_text_is_empty(self):
        response = BytesIO(
            b'data: {"choices":[{"text":"","token_ids":[42],"logprobs":{"token_logprobs":[-0.3]}}]}\n'
            b'data: [DONE]\n'
        )
        with patch("examples.vllm_handoff.urlopen", return_value=response) as open_request:
            result = Endpoint("http://127.0.0.1:8000/v1", "source").first_token(
                [1, 2, 3, 4, 5], "tenant-a", handoff_id="fixture", op="export", prefix_tokens=4,
            )
        self.assertEqual(result["token_id"], 42)
        body = json.loads(open_request.call_args.args[0].data)
        self.assertIs(body["return_token_ids"], True)
        self.assertEqual(body["kv_transfer_params"]["sova"]["prefix_tokens"], 4)
