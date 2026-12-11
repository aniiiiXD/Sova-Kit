"""Client example for two local vLLM workers, using actual prompt token IDs."""
from dataclasses import dataclass
import argparse
import json
from math import isfinite
from pathlib import Path
import re
from time import perf_counter
from urllib.request import Request, urlopen
from uuid import uuid4

from kvverify.vllm_handoff import CacheStore


@dataclass(frozen=True)
class Endpoint:
    url: str
    model: str
    api_key: str | None = None

    def first_token(self, tokens, scope, *, handoff_id=None, op=None, prefix_tokens=None):
        body = {"model": self.model, "prompt": list(tokens), "max_tokens": 1, "temperature": 0,
                "add_special_tokens": False, "logprobs": 5, "return_token_ids": True,
                "stream": True, "cache_salt": scope}
        if op is not None:
            body["kv_transfer_params"] = {"sova": {"op": op, "id": handoff_id,
                                                     "prefix_tokens": prefix_tokens}}
        headers = {"Content-Type": "application/json"}
        if self.api_key is not None:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(self.url.rstrip("/") + "/completions",
                          data=json.dumps(body).encode(), headers=headers)
        start = perf_counter()
        result = None
        with urlopen(request, timeout=180) as stream:
            for raw_line in stream:
                elapsed_ms = (perf_counter() - start) * 1_000
                line = raw_line.decode().strip()
                if not line.startswith("data:"):
                    continue
                event = line.partition(":")[2].strip()
                if not event:
                    continue
                if event == "[DONE]":
                    break
                chunk = json.loads(event)
                if "error" in chunk:
                    raise RuntimeError(f"vLLM completion failed: {chunk['error']}")
                for choice in chunk.get("choices", []):
                    probabilities = choice.get("logprobs") or {}
                    token_ids = choice.get("token_ids") or []
                    if result is None and token_ids:
                        result = {"text": choice.get("text"), "token_id": token_ids[0],
                                  "logprobs": probabilities, "ttft_ms": elapsed_ms}
        if result is None:
            raise RuntimeError("vLLM returned no token")
        return result


def compare(source, target, cache_directory, scope, prefix, source_suffix, target_suffix, *, mapper=None):
    """Compare a handoff and native prefill. Use mapper=None for the identity control."""
    prefix, source_suffix, target_suffix = tuple(prefix), tuple(source_suffix), tuple(target_suffix)
    if not prefix or not source_suffix or not target_suffix:
        raise ValueError("The prefix and both suffixes must contain tokens")
    handoff_id = uuid4().hex
    common = {"handoff_id": handoff_id}
    target_tokens = prefix + target_suffix
    started = perf_counter()
    source_result = source.first_token(prefix + source_suffix, scope, op="export",
                                       prefix_tokens=len(prefix), **common)
    if mapper is not None:
        head = mapper.native_head_tokens
        if head:
            target.first_token(prefix[:head + 1], scope, op="export", prefix_tokens=head, **common)
        mapper.prepare(CacheStore(cache_directory), scope, handoff_id, prefix)
    prepared_ms = (perf_counter() - started) * 1_000
    handoff = target.first_token(target_tokens, scope, op="load", prefix_tokens=len(prefix), **common)
    native = target.first_token(target_tokens, scope)
    # vLLM's worker log confirms whether the load was served or recomputed.
    return {"handoff_id": handoff_id, "source": source_result, "handoff": handoff,
            "native": native, "preparation_ms": prepared_ms}


def _loaded_token_counts(log_path, handoff_id):
    match = re.compile(r"SOVA loaded (\d+) external KV tokens (?:\S+ )*handoff_id="
                       + re.escape(handoff_id) + r"\s*$")
    with Path(log_path).open(errors="replace") as stream:
        return [int(result[1]) for line in stream if (result := match.search(line))]


def _check_parity(observed, expected, max_logprob_delta):
    def first_logprob(output):
        values = output["logprobs"].get("token_logprobs") or ()
        return values[0] if values else None

    observed_logprob, expected_logprob = first_logprob(observed), first_logprob(expected)
    delta = None
    if (isinstance(observed_logprob, (int, float)) and isinstance(expected_logprob, (int, float))
            and isfinite(observed_logprob) and isfinite(expected_logprob)):
        delta = abs(observed_logprob - expected_logprob)
    same_token = (type(observed.get("token_id")) is int and type(expected.get("token_id")) is int
                  and observed["token_id"] == expected["token_id"])
    return {"same_token": same_token, "logprob_delta": delta,
            "passed": same_token and delta is not None and delta <= max_logprob_delta}


def verify_identity(source, target, cache_directory, scope, prefix, source_suffix, target_suffix,
                    *, target_log, max_logprob_delta=0.05):
    """Require an actual cache hit and prove a changed prefix takes the cold path."""
    if not isfinite(max_logprob_delta) or max_logprob_delta < 0:
        raise ValueError("The logprob tolerance must be finite and nonnegative")
    if not Path(target_log).is_file():
        raise ValueError("The receiver's local log file is required to confirm a hit")
    prefix, target_suffix = tuple(prefix), tuple(target_suffix)
    if not prefix:
        raise ValueError("The identity check needs a shared prefix")
    replacement = next((token for token in prefix[1:] + target_suffix if token != prefix[0]), None)
    if replacement is None:
        raise ValueError("Supply at least two distinct token IDs for the miss control")

    report = compare(source, target, cache_directory, scope, prefix, source_suffix, target_suffix)
    handoff_id = report["handoff_id"]
    initial_loads = _loaded_token_counts(target_log, handoff_id)
    changed_prompt = (replacement,) + prefix[1:] + target_suffix
    changed_handoff = target.first_token(changed_prompt, scope, op="load", handoff_id=handoff_id,
                                         prefix_tokens=len(prefix))
    changed_native = target.first_token(changed_prompt, scope)
    hit_parity = _check_parity(report["handoff"], report["native"], max_logprob_delta)
    miss_parity = _check_parity(changed_handoff, changed_native, max_logprob_delta)
    final_loads = _loaded_token_counts(target_log, handoff_id)
    checks = {"confirmed_exact_load": initial_loads == [len(prefix)],
              "changed_prefix_missed": final_loads == initial_loads,
              "hit_matches_native": hit_parity["passed"], "miss_matches_native": miss_parity["passed"]}
    return {**report, "passed": all(checks.values()), "checks": checks, "prefix_tokens": len(prefix),
            "max_logprob_delta": max_logprob_delta, "confirmed_loads": final_loads,
            "hit_parity": hit_parity, "miss_parity": miss_parity,
            "changed_prefix": {"handoff": changed_handoff, "native": changed_native}}


def sample_inputs(checkpoint, block_size=16):
    """Tokenize two fixture prompts and return a block-aligned shared prefix."""
    from transformers import AutoTokenizer

    if type(block_size) is not int or block_size <= 0:
        raise ValueError("Block size must be positive")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    context = "Release context\n" + "The deployment passed checks and the API is healthy.\n" * 64
    source = tokenizer.encode(context + "\nTask: summarize this release.", add_special_tokens=False)
    target = tokenizer.encode(context + "\nTask: list the verification steps.", add_special_tokens=False)
    shared = 0
    for left, right in zip(source, target):
        if left != right:
            break
        shared += 1
    count = min(shared, len(source) - 1, len(target) - 1) // block_size * block_size
    if count <= 0:
        raise ValueError("The fixture prompts do not share a complete cache block")
    return source[:count], source[count:], target[count:]


def main():
    parser = argparse.ArgumentParser(description="Verify a native KV handoff between two live vLLM workers.")
    parser.add_argument("--source-checkpoint", required=True, help="Local checkpoint with tokenizer files")
    parser.add_argument("--run-dir", type=Path, required=True, help="Directory holding kv/ and target.log")
    parser.add_argument("--scope", required=True, help="Scope configured on both workers")
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--max-logprob-delta", type=float, default=0.05)
    args = parser.parse_args()
    prefix, source_suffix, target_suffix = sample_inputs(args.source_checkpoint, args.block_size)
    report = verify_identity(Endpoint("http://127.0.0.1:8000/v1", "source"),
                             Endpoint("http://127.0.0.1:8001/v1", "target"),
                             args.run_dir / "kv", args.scope, prefix, source_suffix, target_suffix,
                             target_log=args.run_dir / "target.log", max_logprob_delta=args.max_logprob_delta)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
