"""Live same-model Cache Handoff benchmark on one GPU (runs inside a SageMaker job).

Two vLLM 0.34.0 servers share the GPU and serve the same pinned checkpoint:
  S (port 8000): kv_producer, automatic prefix caching (APC) on.
  R (port 8001): kv_consumer, APC off, as the connector requires.

Arms per prefix length, one request at a time, arm order rotated per rep:
  cold          R, full prompt, nothing reused
  handoff       R loads the prefix S exported earlier (warm artifact)
  apc           S, vLLM's own prefix cache already holds the prefix
  source_plain  S, a fresh prefix, no export (cost of the first worker)
  source_export S, a fresh prefix, exported (first worker publishing)
  handoff_fresh R loads the artifact source_export just wrote

Each phase runs with one connector transfer mode, so the baseline copy path
and the pinned path are measured with the same protocol on the same machine.
"""
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kvverify.data import checkpoint_identity, json_digest  # noqa: E402
from kvverify.vllm_handoff import CacheGeometry, CacheKey, CacheStore  # noqa: E402

_CONFIG_PATH = ROOT / "cloud" / "cache-live-config.json"
CONFIG = json.loads(_CONFIG_PATH.read_text()) if _CONFIG_PATH.is_file() else {}
SCOPE = "sova-live"
BLOCK = 16
OUT = Path(os.environ.get("SOVA_OUT", "/opt/ml/checkpoints")) / f"attempt-{int(time.time())}"
MODEL_DIR = Path("/opt/ml/sova-model")
RUN = Path("/opt/ml/sova-run")
TASKS = [
    "Summarize what the code above does in two sentences.",
    "Name three functions defined above and say what each returns.",
    "Which error conditions does this code check? List them.",
    "Describe the data format written to disk.",
    "What would break if the block size changed?",
    "Suggest one test that is missing for this code.",
    "Explain how a cache key is derived from tokens.",
    "List every class defined above.",
    "What does the code do when an artifact has expired?",
    "Write a one-line docstring for the last function shown.",
    "Which parts of this code touch the GPU?",
    "Explain the role of the scope string.",
    "What are the security assumptions of this module?",
    "Give a short code review of the most recent function.",
    "Which values are hashed, and with which algorithm?",
    "How would you add a size limit to the cache?",
    "Explain the difference between export and load.",
    "What inputs are validated, and where?",
    "Name a performance risk in this code.",
    "Describe the threading model, if any.",
    "Which dependencies does the code import?",
    "What happens on a cache miss?",
    "Write release notes for this module in three bullets.",
    "Explain what the tests should cover first.",
    "List the configuration options the code reads.",
    "Which function would you refactor first, and why?",
]


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def status(**fields):
    write_json(OUT / "status.json", {"time": time.time(), **fields})


def environment():
    def run(*command):
        try:
            return subprocess.run(command, capture_output=True, text=True, timeout=60).stdout.strip()
        except Exception as error:  # noqa: BLE001
            return f"unavailable: {error}"

    import importlib.metadata as metadata

    versions = {}
    for package in ("vllm", "torch", "transformers", "safetensors", "huggingface-hub"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return {"nvidia_smi": run("nvidia-smi", "--query-gpu=name,driver_version,memory.total,pcie.link.gen.max,"
                                            "pcie.link.width.max", "--format=csv"),
            "cpu_count": os.cpu_count(), "meminfo": run("head", "-3", "/proc/meminfo"),
            "python": sys.version, "packages": versions,
            "cuda_compat": os.environ.get("VLLM_ENABLE_CUDA_COMPATIBILITY"),
            "instance": os.environ.get("SOVA_INSTANCE"), "config": CONFIG}


def download_model():
    from huggingface_hub import snapshot_download

    model = CONFIG["model"]
    snapshot_download(repo_id=model["repo"], revision=model["revision"], local_dir=MODEL_DIR,
                      allow_patterns=["*.json", "*.safetensors", "merges.txt", "vocab.json", "LICENSE"])
    identity = checkpoint_identity(MODEL_DIR)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True, trust_remote_code=False)
    fingerprint = json_digest({"vocab": tokenizer.get_vocab(), "special_tokens": tokenizer.special_tokens_map})
    return tokenizer, identity, fingerprint


def connector_config(role, identity, fingerprint, transfer):
    return {"kv_connector": "SovaKVConnector", "kv_connector_module_path": "kvverify.vllm_connector",
            "kv_role": role, "kv_load_failure_policy": "recompute",
            "kv_connector_extra_config": {
                "cache_directory": str(RUN / "kv"), "scope": SCOPE, "checkpoint": str(MODEL_DIR.resolve()),
                "model_sha256": identity["sha256"], "tokenizer_sha256": fingerprint, "mapper_sha256": "",
                "max_prefix_tokens": max(CONFIG["prefix_tokens"]), "transfer": transfer, "timing": True,
                "ttl_seconds": 7200}}


class Server:
    def __init__(self, name, port, apc, memory, kv_config, log_path):
        self.name, self.port, self.log_path = name, port, log_path
        command = [shutil.which("vllm") or "vllm", "serve", str(MODEL_DIR), "--served-model-name", "qwen",
                   "--host", "127.0.0.1", "--port", str(port), "--dtype", "bfloat16",
                   "--block-size", str(BLOCK), "--attention-backend", "FLASH_ATTN", "--enforce-eager",
                   "--no-async-scheduling", "--max-model-len", str(CONFIG["max_model_len"]),
                   "--max-num-batched-tokens", "2048", "--gpu-memory-utilization", str(memory),
                   "--enable-prompt-tokens-details", "--seed", "0",
                   "--enable-prefix-caching" if apc else "--no-enable-prefix-caching",
                   "--kv-transfer-config", json.dumps(kv_config)]
        environment = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
        self.command = command
        self._log = open(log_path, "w")
        self.process = subprocess.Popen(command, stdout=self._log, stderr=subprocess.STDOUT, env=environment,
                                        start_new_session=True)
        self.url = f"http://127.0.0.1:{port}"

    def wait(self, timeout=900):
        started = time.time()
        while time.time() - started < timeout:
            if self.process.poll() is not None:
                raise RuntimeError(f"{self.name} exited with {self.process.returncode}:\n{tail(self.log_path)}")
            try:
                with urlopen(self.url + "/health", timeout=5) as response:
                    if response.status == 200:
                        return time.time() - started
            except OSError:
                pass
            time.sleep(3)
        raise RuntimeError(f"{self.name} did not become healthy:\n{tail(self.log_path)}")

    def stop(self):
        if self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGTERM)
            try:
                self.process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait()
        self._log.close()


def tail(path, lines=60):
    try:
        return "\n".join(Path(path).read_text(errors="replace").splitlines()[-lines:])
    except OSError:
        return ""


def complete(server, tokens, *, salt=SCOPE, sova=None, max_tokens=None):
    body = {"model": "qwen", "prompt": list(tokens), "max_tokens": max_tokens or CONFIG["max_tokens"],
            "temperature": 0, "ignore_eos": True, "add_special_tokens": False, "logprobs": 2,
            "return_token_ids": True, "stream": True, "stream_options": {"include_usage": True},
            "cache_salt": salt}
    if sova is not None:
        body["kv_transfer_params"] = {"sova": sova}
    request = Request(server.url + "/v1/completions", data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
    token_ids, margins, first_ms, usage, transfer = [], [], None, None, None
    start = time.perf_counter()
    with urlopen(request, timeout=300) as stream:
        for raw in stream:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            event = line.partition(":")[2].strip()
            if event == "[DONE]":
                break
            chunk = json.loads(event)
            if "error" in chunk:
                raise RuntimeError(f"vLLM error: {chunk['error']}")
            if chunk.get("kv_transfer_params") is not None:
                transfer = chunk["kv_transfer_params"]
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices", []):
                if choice.get("kv_transfer_params") is not None:
                    transfer = choice["kv_transfer_params"]
                new = choice.get("token_ids") or []
                if new and first_ms is None:
                    first_ms = (time.perf_counter() - start) * 1000
                token_ids.extend(new)
                for top in ((choice.get("logprobs") or {}).get("top_logprobs") or []):
                    values = sorted((v for v in (top or {}).values() if v is not None), reverse=True)
                    margins.append(values[0] - values[1] if len(values) > 1 else None)
    total_ms = (time.perf_counter() - start) * 1000
    if first_ms is None:
        raise RuntimeError("No token returned")
    details = (usage or {}).get("prompt_tokens_details") or {}
    return {"ttft_ms": first_ms, "total_ms": total_ms, "token_ids": token_ids, "margins": margins,
            "cached_tokens": details.get("cached_tokens"), "prompt_tokens": (usage or {}).get("prompt_tokens"),
            "sova": (transfer or {}).get("sova") if isinstance(transfer, dict) else None}


def corpus_tokens(tokenizer):
    parts = ["Repository context for the workers follows.\n"]
    for path in sorted((ROOT / "kvverify").glob("*.py")):
        parts.append(f"\n### File: kvverify/{path.name}\n```python\n{path.read_text()}\n```\n")
    return tokenizer.encode("".join(parts), add_special_tokens=False)


def suffix_tokens(tokenizer, index):
    return tokenizer.encode(f"\n\n### Worker {index} task\n{TASKS[index % len(TASKS)]}\n### Answer\n",
                            add_special_tokens=False)


def first_divergence(left, right):
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return index
    return None if len(left) == len(right) else min(len(left), len(right))


class Bench:
    def __init__(self, phase, tokenizer, identity, fingerprint, source, receiver):
        self.phase, self.tokenizer = phase, tokenizer
        self.source, self.receiver = source, receiver
        self.identity, self.fingerprint = identity, fingerprint
        self.store = CacheStore(RUN / "kv", ttl_seconds=7200)
        self.corpus = corpus_tokens(tokenizer)
        self.traces = (OUT / f"traces-{phase}.jsonl").open("a")
        self.checks = []

    def key(self, handoff_id, prefix):
        return CacheKey.from_tokens(SCOPE, handoff_id, prefix, self.identity["sha256"], self.fingerprint)

    def record(self, **row):
        row.update(phase=self.phase, time=time.time())
        self.traces.write(json.dumps(row) + "\n")
        self.traces.flush()
        return row

    def run_arm(self, arm, length, rep, prefix, suffix, *, warmup, **kwargs):
        server = self.source if arm in ("apc", "source_plain", "source_export") else self.receiver
        result = complete(server, prefix + suffix, **kwargs)
        return self.record(arm=arm, length=length, rep=rep, warmup=warmup, **result)

    def variant(self, length, index):
        # Distinct starts per (length, index), so no fresh prefix shares a first block with another.
        offset = 1 + 97 * (index + 50 * CONFIG["prefix_tokens"].index(length))
        if offset + length > len(self.corpus):
            raise ValueError("Corpus too short for fresh prefixes")
        return self.corpus[offset:offset + length]

    def prime(self, length, prefix):
        warm_id = f"warm-{self.phase}-{length}"
        primed = complete(self.source, prefix + suffix_tokens(self.tokenizer, 999),
                          sova={"op": "export", "id": warm_id, "prefix_tokens": length})
        if not self.store.available(self.key(warm_id, prefix), self.geometry()):
            raise RuntimeError(f"Warm export for {length} tokens is missing")
        return warm_id, primed

    def geometry(self):
        config = json.loads((MODEL_DIR / "config.json").read_text())
        return CacheGeometry(config["num_key_value_heads"], config.get("head_dim") or
                             config["hidden_size"] // config["num_attention_heads"],
                             config["num_hidden_layers"], "bfloat16")

    def correctness(self, length, prefix, warm_id):
        """Fallback checks: every bad request must miss explicitly and match cold output."""
        suffix = suffix_tokens(self.tokenizer, 0)
        cold = complete(self.receiver, prefix + suffix)
        cases = []

        def case(name, tokens, expected_reason, sova, salt=SCOPE, reference=None):
            result = complete(self.receiver, tokens, salt=salt, sova=sova)
            reference = reference or cold
            status_ok = ((result["sova"] or {}).get("status") == "miss"
                         and (result["sova"] or {}).get("reason") == expected_reason)
            same = result["token_ids"] == reference["token_ids"]
            cases.append({"case": name, "sova": result["sova"], "expected_reason": expected_reason,
                          "explicit_miss": status_ok, "matches_cold": same,
                          "first_divergence": first_divergence(result["token_ids"], reference["token_ids"]),
                          "passed": status_ok and same})
            self.record(arm=f"check_{name}", length=length, rep=0, warmup=False, **result)

        load = {"op": "load", "id": warm_id, "prefix_tokens": length}
        case("wrong_scope", prefix + suffix, "scope", load, salt="sova-other")
        changed = list(prefix)
        changed[length // 2] = prefix[length // 2 + 1] if prefix[length // 2 + 1] != prefix[length // 2] else 11
        changed_cold = complete(self.receiver, changed + suffix)
        case("wrong_hash", changed + suffix, "no_artifact", load, reference=changed_cold)
        case("unknown_id", prefix + suffix, "no_artifact", {**load, "id": "does-not-exist"})
        case("unaligned_prefix", prefix + suffix, "prefix_length", {**load, "prefix_tokens": length - 1})

        # A truncated artifact must be rejected before vLLM skips any tokens.
        trunc_id = f"trunc-{self.phase}-{length}"
        complete(self.source, prefix + suffix, sova={"op": "export", "id": trunc_id, "prefix_tokens": length},
                 max_tokens=1)
        path = self.store.path(self.key(trunc_id, prefix))
        with open(path, "r+b") as stream:
            stream.truncate(path.stat().st_size - 4096)
        case("truncated_artifact", prefix + suffix, "no_artifact", {**load, "id": trunc_id})
        path.unlink(missing_ok=True)

        # Integrity gap: a valid header with altered tensor bytes is not detected.
        corrupt_id = f"corrupt-{self.phase}-{length}"
        complete(self.source, prefix + suffix, sova={"op": "export", "id": corrupt_id,
                                                      "prefix_tokens": length}, max_tokens=1)
        path = self.store.path(self.key(corrupt_id, prefix))
        layout = self.store.layout(self.key(corrupt_id, prefix), self.geometry())
        begin, nbytes = layout.spans[0]
        with open(path, "r+b") as stream:
            stream.seek(layout.data_start + begin)
            stream.write(b"\0" * nbytes)
        corrupt = complete(self.receiver, prefix + suffix, sova={**load, "id": corrupt_id})
        cases.append({"case": "zeroed_layer0_artifact", "sova": corrupt["sova"],
                      "loaded_silently": (corrupt["sova"] or {}).get("status") == "hit",
                      "matches_cold": corrupt["token_ids"] == cold["token_ids"],
                      "first_divergence": first_divergence(corrupt["token_ids"], cold["token_ids"]),
                      "note": "documents the missing content checksum; not a pass/fail check"})
        path.unlink(missing_ok=True)
        hit = complete(self.receiver, prefix + suffix, sova=load)
        cases.append({"case": "valid_hit", "sova": hit["sova"],
                      "loaded": (hit["sova"] or {}).get("status") == "hit",
                      "matches_cold": hit["token_ids"] == cold["token_ids"],
                      "first_divergence": first_divergence(hit["token_ids"], cold["token_ids"]),
                      "passed": (hit["sova"] or {}).get("status") == "hit"})
        return cases

    def timing(self, length, prefix, warm_id):
        units = ["cold", "handoff", "apc", "source_plain", "fresh_pair"]
        warmups, reps = CONFIG["warmup_reps"], CONFIG["timed_reps"]
        load = {"op": "load", "id": warm_id, "prefix_tokens": length}
        for rep in range(warmups + reps):
            warmup = rep < warmups
            suffix = suffix_tokens(self.tokenizer, rep)
            order = units[rep % len(units):] + units[:rep % len(units)]
            for unit in order:
                if unit == "cold":
                    self.run_arm("cold", length, rep, prefix, suffix, warmup=warmup)
                elif unit == "handoff":
                    self.run_arm("handoff", length, rep, prefix, suffix, warmup=warmup, sova=load)
                elif unit == "apc":
                    self.run_arm("apc", length, rep, prefix, suffix, warmup=warmup)
                elif unit == "source_plain":
                    self.run_arm("source_plain", length, rep, self.variant(length, 2 * rep + 1), suffix,
                                 warmup=warmup)
                else:
                    fresh = self.variant(length, 2 * rep + 2)
                    fresh_id = f"fresh-{self.phase}-{length}-{rep}"
                    started = time.perf_counter()
                    self.run_arm("source_export", length, rep, fresh, suffix, warmup=warmup,
                                 sova={"op": "export", "id": fresh_id, "prefix_tokens": length})
                    row = self.run_arm("handoff_fresh", length, rep, fresh, suffix, warmup=warmup,
                                       sova={"op": "load", "id": fresh_id, "prefix_tokens": length})
                    self.record(arm="pair_wall", length=length, rep=rep, warmup=warmup,
                                pair_ms=(time.perf_counter() - started) * 1000,
                                handoff_ttft_ms=row["ttft_ms"])
                    self.store.path(self.key(fresh_id, fresh)).unlink(missing_ok=True)
            status(phase=self.phase, stage="timing", length=length, rep=rep)


def transfer_logs(path):
    pattern = re.compile(r"SOVA (loaded|exported) (\d+) \S+ KV tokens transfer=(\S+) ms=([\d.]+) handoff_id=(\S+)")
    rows, failures, misses = [], 0, 0
    for line in Path(path).read_text(errors="replace").splitlines():
        if match := pattern.search(line):
            rows.append({"op": match[1], "tokens": int(match[2]), "transfer": match[3],
                         "ms": float(match[4]), "handoff_id": match[5]})
        failures += "SOVA cache load failed" in line or "SOVA cache export failed" in line
        misses += "SOVA load miss" in line
    return {"transfers": rows, "failures": failures, "misses_logged": misses}


def wait_for_free_gpu(timeout=120):
    started = time.time()
    while time.time() - started < timeout:
        try:
            used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True, timeout=30).stdout.split()
            if used and int(used[0]) < 1024:
                return
        except (OSError, ValueError, subprocess.SubprocessError):
            return
        time.sleep(3)


def run_phase(transfer, tokenizer, identity, fingerprint):
    phase = transfer
    status(phase=phase, stage="starting servers")
    wait_for_free_gpu()
    shutil.rmtree(RUN / "kv", ignore_errors=True)
    (RUN / "kv").mkdir(mode=0o700, parents=True)
    source = Server("source", 8000, True, CONFIG["source_memory"],
                    connector_config("kv_producer", identity, fingerprint, transfer), OUT / f"source-{phase}.log")
    receiver = None
    result = {"phase": phase}
    try:
        result["source_startup_s"] = source.wait()
        receiver = Server("receiver", 8001, False, CONFIG["receiver_memory"],
                          connector_config("kv_consumer", identity, fingerprint, transfer),
                          OUT / f"receiver-{phase}.log")
        result["receiver_startup_s"] = receiver.wait()
        log(f"{phase}: servers ready")
        bench = Bench(phase, tokenizer, identity, fingerprint, source, receiver)
        result["corpus_tokens"] = len(bench.corpus)
        result["checks"] = {}
        for length in CONFIG["prefix_tokens"]:
            prefix = bench.corpus[:length]
            warm_id, primed = bench.prime(length, prefix)
            status(phase=phase, stage="correctness", length=length)
            if CONFIG["fallback_checks"]:
                result["checks"][str(length)] = bench.correctness(length, prefix, warm_id)
            log(f"{phase}: {length} checks done")
            bench.timing(length, prefix, warm_id)
            log(f"{phase}: {length} timing done")
        result["ok"] = True
    except Exception as error:  # noqa: BLE001
        result.update(ok=False, error=f"{type(error).__name__}: {error}")
        log(f"{phase} failed: {error}")
    finally:
        for server in (receiver, source):
            if server is not None:
                server.stop()
        result["source_log"] = transfer_logs(OUT / f"source-{phase}.log")
        result["receiver_log"] = transfer_logs(OUT / f"receiver-{phase}.log")
        write_json(OUT / f"phase-{phase}.json", result)
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    status(stage="environment")
    write_json(OUT / "environment.json", environment())
    log("downloading model")
    tokenizer, identity, fingerprint = download_model()
    write_json(OUT / "checkpoint.json", {"identity": identity, "tokenizer_sha256": fingerprint})
    phases = []
    for transfer in CONFIG["transfers"]:
        if time.time() - started > CONFIG["phase_deadline_seconds"]:
            log(f"skipping {transfer}: past the phase deadline")
            phases.append({"phase": transfer, "skipped": "deadline"})
            continue
        phases.append(run_phase(transfer, tokenizer, identity, fingerprint))
    write_json(OUT / "done.json", {"elapsed_s": time.time() - started,
                                   "phases": [{k: p.get(k) for k in ("phase", "ok", "error", "skipped")}
                                              for p in phases]})
    status(stage="done")
    log("done")


if __name__ == "__main__":
    main()
