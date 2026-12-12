"""Live same-model Cache Handoff benchmark (runs inside a SageMaker job).

vLLM 0.34.0 servers serve the same pinned checkpoint. With one GPU, S and R
share it. With several GPUs each server has its own GPU, set by "gpus":
  S (port 8000): kv_producer, automatic prefix caching (APC) on.
  R (port 8001): kv_consumer, APC off, as the connector requires.
  E (port 8002, optional): a second kv_producer with APC on that writes the
    fresh artifacts, so S's prefix cache only ever holds the warm prefix.

Arms per prefix length, one request at a time, arm order rotated per rep:
  cold          R, full prompt, nothing reused
  handoff       R loads the prefix S exported earlier (warm artifact)
  apc           S, vLLM's own prefix cache already holds the prefix
  source_plain  S, a fresh prefix, no export (optional unit)
  source_export E (or S), a fresh prefix, exported (first worker publishing)
  handoff_fresh R loads the artifact source_export just wrote

Each phase runs with one connector transfer mode and one CUDA graph setting.
"""
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import threading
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
# The checkpoint directory is synced to S3 and restored on a spot restart. Files upload once
# closed, so every unit result is rewritten atomically as it grows.
CKPT = Path(os.environ.get("SOVA_OUT", "/opt/ml/checkpoints"))
OUT = CKPT / f"attempt-{int(time.time())}"
STOP = threading.Event()
STARTED = time.time()
# Container start, model download and shutdown of each attempt count toward MaxRuntime too.
ATTEMPT_OVERHEAD_S = 240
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
    record_runtime(CKPT, OUT.name, time.time() - STARTED)


class Stopped(Exception):
    """SIGTERM arrived or the runtime budget ran out; finish the current unit's files and exit."""


def record_runtime(root, attempt, elapsed):
    path = Path(root) / "runtime" / f"{attempt}.json"
    write_json(path, {"attempt": attempt, "elapsed_s": round(elapsed, 1), "time": time.time()})


def prior_runtime(root, attempt):
    """Seconds used by earlier attempts, each plus the container overhead it did not log."""
    total = 0.0
    for path in sorted((Path(root) / "runtime").glob("attempt-*.json")):
        if path.stem == attempt:
            continue
        try:
            total += json.loads(path.read_text())["elapsed_s"] + ATTEMPT_OVERHEAD_S
        except (OSError, ValueError, KeyError):
            total += ATTEMPT_OVERHEAD_S
    return total


def work_deadline(root, attempt, started, max_runtime, reserve):
    """Wall-clock time after which no new rep starts, given MaxRuntime used across attempts."""
    return started + max_runtime - prior_runtime(root, attempt) - ATTEMPT_OVERHEAD_S - reserve


def protocol_fingerprint(config, identity, tokenizer_sha):
    """What must match before a stored unit can be reused."""
    protocol = {key: config.get(key) for key in ("model", "max_tokens", "warmup_reps", "timed_reps",
                                                  "fallback_checks", "units", "gpus", "source_memory",
                                                  "receiver_memory", "microbench_gpu", "accuracy")}
    return json_digest({"protocol": protocol, "checkpoint_sha256": identity["sha256"],
                        "tokenizer_sha256": tokenizer_sha})


def unit_name(phase, length):
    return f"{phase}-{length}"


def load_units(root, fingerprint):
    """Best stored copy of each unit across attempts: the one with most timed reps, then newest.

    Units with another fingerprint (model, revision, tokenizer or protocol) are ignored.
    """
    best, rejected = {}, []
    for path in sorted(Path(root).glob("attempt-*/units/*.json")):
        try:
            unit = json.loads(path.read_text())
        except (OSError, ValueError):
            rejected.append(str(path))
            continue
        if unit.get("fingerprint") != fingerprint:
            rejected.append(str(path))
            continue
        name = unit["name"]
        rank = (unit.get("complete", False), unit.get("timed_done", 0), unit.get("checks") is not None,
                unit.get("updated", 0))
        if name not in best or rank > best[name][0]:
            best[name] = (rank, unit)
    return {name: unit for name, (_, unit) in best.items()}, rejected


def new_unit(phase, length, fingerprint):
    return {"name": unit_name(phase, length), "phase": phase, "length": length, "fingerprint": fingerprint,
            "complete": False, "checks": None, "rows": [], "timed_done": 0, "artifact_bytes": None,
            "microbench": None, "logs": {}, "attempts": [], "updated": time.time()}


def save_unit(unit, out=None):
    unit["updated"] = time.time()
    write_json((out or OUT) / "units" / f"{unit['name']}.json", unit)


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
            "gpu_topology": run("nvidia-smi", "topo", "-m"),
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


def connector_config(role, identity, fingerprint, transfer, max_prefix):
    return {"kv_connector": "SovaKVConnector", "kv_connector_module_path": "kvverify.vllm_connector",
            "kv_role": role, "kv_load_failure_policy": "recompute",
            "kv_connector_extra_config": {
                "cache_directory": str(RUN / "kv"), "scope": SCOPE, "checkpoint": str(MODEL_DIR.resolve()),
                "model_sha256": identity["sha256"], "tokenizer_sha256": fingerprint, "mapper_sha256": "",
                "max_prefix_tokens": max_prefix, "transfer": transfer, "timing": True,
                "ttl_seconds": 7200}}


class Server:
    def __init__(self, name, port, apc, memory, kv_config, log_path, *, gpu=None, eager=True,
                 max_model_len=None):
        self.name, self.port, self.log_path = name, port, log_path
        command = [shutil.which("vllm") or "vllm", "serve", str(MODEL_DIR), "--served-model-name", "qwen",
                   "--host", "127.0.0.1", "--port", str(port), "--dtype", "bfloat16",
                   "--block-size", str(BLOCK), "--attention-backend", "FLASH_ATTN",
                   *(["--enforce-eager"] if eager else []),
                   "--no-async-scheduling", "--max-model-len", str(max_model_len or CONFIG["max_model_len"]),
                   "--max-num-batched-tokens", "2048", "--gpu-memory-utilization", str(memory),
                   "--enable-prompt-tokens-details", "--seed", "0",
                   "--enable-prefix-caching" if apc else "--no-enable-prefix-caching",
                   "--kv-transfer-config", json.dumps(kv_config)]
        environment = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
        if gpu is not None:
            environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
        self.command = command
        self._log = open(log_path, "w")
        self.process = subprocess.Popen(command, stdout=self._log, stderr=subprocess.STDOUT, env=environment,
                                        start_new_session=True)
        self.url = f"http://127.0.0.1:{port}"

    def wait(self, timeout=1200):
        started = time.time()
        while time.time() - started < timeout:
            if STOP.is_set():
                raise Stopped("SIGTERM during startup")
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


def complete(server, tokens, *, salt=SCOPE, sova=None, max_tokens=None, ignore_eos=True):
    body = {"model": "qwen", "prompt": list(tokens), "max_tokens": max_tokens or CONFIG["max_tokens"],
            "temperature": 0, "ignore_eos": ignore_eos, "add_special_tokens": False, "logprobs": 2,
            "return_token_ids": True, "stream": True, "stream_options": {"include_usage": True},
            "cache_salt": salt}
    if sova is not None:
        body["kv_transfer_params"] = {"sova": sova}
    request = Request(server.url + "/v1/completions", data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
    token_ids, margins, first_ms, usage, transfer, finish = [], [], None, None, None, None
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
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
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
            "sova": (transfer or {}).get("sova") if isinstance(transfer, dict) else None,
            "finish_reason": finish}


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
    def __init__(self, phase, tokenizer, identity, fingerprint, source, receiver, exporter=None,
                 lengths=None, deadline=None):
        self.phase, self.tokenizer = phase, tokenizer
        self.source, self.receiver = source, receiver
        self.exporter = exporter or source
        self.lengths = lengths or CONFIG["prefix_tokens"]
        self.deadline = deadline
        self.identity, self.fingerprint = identity, fingerprint
        self.store = CacheStore(RUN / "kv", ttl_seconds=7200)
        self.corpus = corpus_tokens(tokenizer)
        self.unit = None

    def key(self, handoff_id, prefix):
        return CacheKey.from_tokens(SCOPE, handoff_id, prefix, self.identity["sha256"], self.fingerprint)

    def record(self, **row):
        row.update(phase=self.phase, time=time.time(), attempt=OUT.name)
        if self.unit is not None:
            self.unit["rows"].append(row)
            save_unit(self.unit)
        return row

    def check_stop(self):
        if STOP.is_set():
            raise Stopped("SIGTERM")
        if self.deadline is not None and time.time() > self.deadline:
            raise Stopped("deadline")

    def run_arm(self, arm, length, rep, prefix, suffix, *, warmup, **kwargs):
        server = (self.exporter if arm == "source_export" else
                  self.source if arm in ("apc", "source_plain") else self.receiver)
        result = complete(server, prefix + suffix, **kwargs)
        return self.record(arm=arm, length=length, rep=rep, warmup=warmup, **result)

    def variant(self, length, index):
        # Distinct starts per (length, index), so no fresh prefix shares a first block with another.
        offset = 1 + 97 * (index + 50 * self.lengths.index(length))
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
        self.check_stop()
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
        case("truncated_artifact", prefix + suffix, "incomplete", {**load, "id": trunc_id})
        path.unlink(missing_ok=True)

        # Valid headers with altered tensor bytes: refused by the per-layer checksum while
        # loading; vLLM recomputes and the client sees an explicit miss.
        geometry = self.geometry()
        last = geometry.layers - 1
        for name, layer, damage in (("zeroed_layer0_artifact", 0, "zero"),
                                    (f"flipped_byte_layer{last}_artifact", last, "flip")):
            corrupt_id = f"{damage}-{self.phase}-{length}"
            complete(self.source, prefix + suffix, sova={"op": "export", "id": corrupt_id,
                                                          "prefix_tokens": length}, max_tokens=1)
            key = self.key(corrupt_id, prefix)
            layout = self.store.layout(key, geometry)
            begin, nbytes = layout.spans[layer]
            with open(layout.path, "r+b") as stream:
                if damage == "zero":
                    stream.seek(layout.data_start + begin)
                    stream.write(b"\0" * nbytes)
                else:
                    stream.seek(layout.data_start + begin + nbytes // 2)
                    byte = stream.read(1)
                    stream.seek(layout.data_start + begin + nbytes // 2)
                    stream.write(bytes([byte[0] ^ 0x01]))
            case(name, prefix + suffix, "checksum", {**load, "id": corrupt_id})
            cases[-1]["fallback"] = (cases[-1]["sova"] or {}).get("fallback")
            self.store.path(key).unlink(missing_ok=True)

        if length == self.lengths[0]:
            # An artifact in the old sova-kv-v1 format (no checksums) is refused before loading.
            old_id = f"v1-{self.phase}-{length}"
            complete(self.source, prefix + suffix, sova={"op": "export", "id": old_id,
                                                          "prefix_tokens": length}, max_tokens=1)
            rewrite_as_v1(self.store.path(self.key(old_id, prefix)))
            case("old_v1_artifact", prefix + suffix, "format", {**load, "id": old_id})
            self.store.path(self.key(old_id, prefix)).unlink(missing_ok=True)
        hit = complete(self.receiver, prefix + suffix, sova=load)
        cases.append({"case": "valid_hit", "sova": hit["sova"],
                      "loaded": (hit["sova"] or {}).get("status") == "hit",
                      "matches_cold": hit["token_ids"] == cold["token_ids"],
                      "first_divergence": first_divergence(hit["token_ids"], cold["token_ids"]),
                      "passed": (hit["sova"] or {}).get("status") == "hit"})
        return cases

    def timing(self, length, prefix, warm_id, done=0):
        """Warmups, then timed reps from `done` on. A resumed unit warms the new servers again."""
        units = CONFIG.get("units") or ["cold", "handoff", "apc", "source_plain", "fresh_pair"]
        warmups, reps = CONFIG["warmup_reps"], CONFIG["timed_reps"]
        load = {"op": "load", "id": warm_id, "prefix_tokens": length}
        for rep in [*range(warmups), *range(warmups + done, warmups + reps)]:
            self.check_stop()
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
            if not warmup and self.unit is not None:
                self.unit["timed_done"] = rep - warmups + 1
                save_unit(self.unit)
            status(phase=self.phase, stage="timing", length=length, rep=rep)
        return reps


def transfer_logs(path, offset=0):
    pattern = re.compile(r"SOVA (loaded|exported) (\d+) \S+ KV tokens transfer=(\S+) ms=([\d.]+)"
                         r"(?: hash_ms=([\d.]+))? handoff_id=(\S+)")
    rows, failures, misses = [], 0, 0
    with open(path, "rb") as stream:
        stream.seek(offset)
        text = stream.read().decode(errors="replace")
    for line in text.splitlines():
        if match := pattern.search(line):
            rows.append({"op": match[1], "tokens": int(match[2]), "transfer": match[3],
                         "ms": float(match[4]), "hash_ms": float(match[5]) if match[5] else None,
                         "handoff_id": match[6]})
        failures += "SOVA cache load failed" in line or "SOVA cache export failed" in line
        misses += "SOVA load miss" in line
    return {"transfers": rows, "failures": failures, "misses_logged": misses}


def rewrite_as_v1(path):
    """Rewrite an artifact's header in the old sova-kv-v1 form (no checksums)."""
    import struct

    data = Path(path).read_bytes()
    (length,) = struct.unpack("<Q", data[:8])
    header = json.loads(data[8:8 + length])
    metadata = header["__metadata__"]
    metadata["format"] = "sova-kv-v1"
    metadata.pop("checksum", None)
    metadata.pop("checksums", None)
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-(8 + len(encoded)) % 8)
    Path(path).write_bytes(struct.pack("<Q", len(encoded)) + encoded + data[8 + length:])


def gpu_count():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout.split()
        return len(out)
    except (OSError, subprocess.SubprocessError):
        return 0


def wait_for_free_gpu(gpus=None, timeout=120):
    started = time.time()
    while time.time() - started < timeout:
        try:
            used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True, timeout=30).stdout.split()
            values = [int(value) for value in used]
            if gpus is not None:
                values = [values[i] for i in gpus if i < len(values)]
            if all(value < 1024 for value in values):
                return
        except (OSError, ValueError, subprocess.SubprocessError):
            return
        time.sleep(3)


def microbench(bench, device_index, reps=8, lengths=None):
    """Transfer-level costs on one idle GPU, using the warm artifacts left by the phase.

    For each context: pread into pinned memory only, pread plus checksum,
    pinned host-to-device copy only, and the full pinned load with and
    without checksum verification. Page cache is warm (the files were just
    written), as in the timed arms.
    """
    from contextlib import nullcontext

    import torch

    from kvverify.vllm_handoff import PinnedTransfer, _full_pread, layer_digest

    geometry = bench.geometry()
    device = torch.device("cuda", device_index) if device_index is not None else torch.device("cpu")
    cuda = device.type == "cuda"
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    results = {}
    for length in lengths or bench.lengths:
        key = bench.key(f"warm-{bench.phase}-{length}", bench.corpus[:length])
        try:
            layout = bench.store.layout(key, geometry)
        except Exception as error:  # noqa: BLE001
            results[str(length)] = {"error": f"{type(error).__name__}: {error}"}
            continue
        total = sum(nbytes for _, nbytes in layout.spans)
        slot = max(nbytes for _, nbytes in layout.spans)
        blocks = length // BLOCK
        layers = [torch.zeros((blocks, geometry.heads, BLOCK, 2 * geometry.head_dim), dtype=torch.bfloat16,
                              device=device) for _ in range(geometry.layers)]
        block_ids = list(range(blocks))
        pinned = PinnedTransfer(slot, device)
        host = torch.empty(slot, dtype=torch.uint8, pin_memory=cuda)
        gpu = torch.empty(slot, dtype=torch.uint8, device=device)
        rows = {name: [] for name in ("pread", "pread_hash", "h2d", "load_verify", "load_noverify")}
        fd = os.open(layout.path, os.O_RDONLY)
        try:
            with torch.cuda.device(device) if cuda else nullcontext():
                for rep in range(reps + 1):
                    started = time.perf_counter()
                    for begin, nbytes in layout.spans:
                        _full_pread(fd, memoryview(host.numpy())[:nbytes], layout.data_start + begin)
                    pread = time.perf_counter() - started
                    started = time.perf_counter()
                    for index, (begin, nbytes) in enumerate(layout.spans):
                        view = memoryview(host.numpy())[:nbytes]
                        _full_pread(fd, view, layout.data_start + begin)
                        if layer_digest(layout.checksum, view) != layout.digests[index]:
                            raise RuntimeError("Warm artifact failed its checksum in the microbench")
                    pread_hash = time.perf_counter() - started
                    sync()
                    started = time.perf_counter()
                    for _ in layout.spans:
                        gpu.copy_(host, non_blocking=True)
                    sync()
                    h2d = time.perf_counter() - started
                    timings = {}
                    for verify in ((True, False) if rep % 2 == 0 else (False, True)):
                        sync()
                        started = time.perf_counter()
                        pinned.load(layout, layers, block_ids, geometry, length, verify=verify)
                        sync()
                        timings[verify] = time.perf_counter() - started
                    if rep == 0:
                        continue  # warmup
                    rows["pread"].append(pread * 1000)
                    rows["pread_hash"].append(pread_hash * 1000)
                    rows["h2d"].append(h2d * 1000)
                    rows["load_verify"].append(timings[True] * 1000)
                    rows["load_noverify"].append(timings[False] * 1000)
        finally:
            os.close(fd)
            pinned.close()
        medians = {name: sorted(values)[len(values) // 2] for name, values in rows.items()}
        results[str(length)] = {
            "bytes": total, "file_bytes": layout.path.stat().st_size, "checksum": layout.checksum,
            "reps": reps, "ms": rows, "median_ms": medians,
            "median_gb_per_s": {name: total / (value / 1000) / 1e9 for name, value in medians.items()},
            "checksum_overhead_ms": medians["load_verify"] - medians["load_noverify"]}
        del layers, gpu, host
        if cuda:
            torch.cuda.empty_cache()
        log(f"microbench {length}: {results[str(length)]['median_ms']}")
    return results


def start_servers(phase, identity, fingerprint, transfer, eager, lengths, max_model_len):
    gpus = CONFIG.get("gpus") or {}
    roles = [("source", 8000, True, CONFIG["source_memory"], "kv_producer")]
    roles.append(("receiver", 8001, False, CONFIG["receiver_memory"], "kv_consumer"))
    if "exporter" in gpus:
        roles.append(("exporter", 8002, True, CONFIG["source_memory"], "kv_producer"))
    servers, startups = {}, {}
    try:
        if gpus:
            # One GPU each: start all at once.
            for name, port, apc, memory, role in roles:
                servers[name] = Server(name, port, apc, memory,
                                       connector_config(role, identity, fingerprint, transfer, max([*lengths, 16384])),
                                       OUT / f"{name}-{phase}.log", gpu=gpus[name], eager=eager,
                                       max_model_len=max_model_len)
            for name in servers:
                startups[f"{name}_startup_s"] = servers[name].wait()
        else:
            # A shared GPU: start one after another so memory profiling sees the first server.
            for name, port, apc, memory, role in roles:
                servers[name] = Server(name, port, apc, memory,
                                       connector_config(role, identity, fingerprint, transfer, max([*lengths, 16384])),
                                       OUT / f"{name}-{phase}.log", eager=eager, max_model_len=max_model_len)
                startups[f"{name}_startup_s"] = servers[name].wait()
    except BaseException:
        for server in servers.values():
            server.stop()
        raise
    return servers, startups


QUALITY_FILE = ROOT / "cloud" / "quality-dev-100.jsonl"


def quality_prompt(tokenizer, example):
    """Chat prompt tokens and the block-aligned prefix that ends inside or at the article.

    The shared prefix is the instruction and the article; the question and options follow it,
    like a worker task appended to shared context.
    """
    letters = sorted(example["choices"])
    head = f"Read the article, then answer the question.\n\n{example['context'].strip()}\n\n"
    tail = (f"Question: {example['question'].strip()}\n"
            + "".join(f"{letter}. {example['choices'][letter].strip()}\n" for letter in letters)
            + f"Answer with one letter ({', '.join(letters)}) and nothing else.")

    def render(content):
        return tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)

    full = render(head + tail)
    tokens = tokenizer.encode(full, add_special_tokens=False)
    shared = tokenizer.encode(full[:full.index(head) + len(head)], add_special_tokens=False)
    common = next((i for i, (a, b) in enumerate(zip(shared, tokens)) if a != b), min(len(shared), len(tokens)))
    return tokens, common // BLOCK * BLOCK


def run_accuracy(bench, unit, examples, max_prefix):
    """Answer each question cold and through a fresh handoff on the receiver; score both.

    Greedy decoding, up to `max_tokens` tokens, stopping at end of sequence. A strict answer is
    exactly one option letter (kvverify.quality.generation_metrics).
    """
    from kvverify.quality import generation_metrics

    settings = CONFIG["accuracy"]
    done = {row["question_id"] for row in unit["rows"] if row.get("arm") == "acc_handoff"}
    for index, example in enumerate(examples):
        if example["id"] in done:
            continue
        bench.check_stop()
        tokens, prefix = quality_prompt(bench.tokenizer, example)
        if not 0 < prefix <= max_prefix:
            bench.record(arm="acc_skipped", length=0, rep=index, warmup=False, question_id=example["id"],
                         reason=f"prefix {prefix} outside 1..{max_prefix}")
            continue
        handoff_id = f"acc-{bench.phase}-{index}"
        common = dict(max_tokens=settings["max_tokens"], ignore_eos=False)
        cold = complete(bench.receiver, tokens, **common)
        complete(bench.exporter, tokens, sova={"op": "export", "id": handoff_id, "prefix_tokens": prefix},
                 max_tokens=1)
        handoff = complete(bench.receiver, tokens, sova={"op": "load", "id": handoff_id, "prefix_tokens": prefix},
                           **common)
        bench.store.path(bench.key(handoff_id, tokens[:prefix])).unlink(missing_ok=True)
        for arm, result in (("acc_cold", cold), ("acc_handoff", handoff)):
            text = bench.tokenizer.decode(result["token_ids"], skip_special_tokens=True)
            finish = {"stop": "eos", "length": "length"}.get(result.get("finish_reason"), "unknown")
            metrics = generation_metrics(text, example["answer"], list(example["choices"]), finish)
            bench.record(arm=arm, length=0, rep=index, warmup=False, question_id=example["id"],
                         prefix_tokens=prefix, prompt_len=len(tokens), text=text, gold=example["answer"],
                         correct=metrics["free_generation_strict_correct"],
                         format_valid=metrics["free_generation_format_valid"],
                         same_as_cold=result["token_ids"] == cold["token_ids"], **result)
        unit["timed_done"] = len(done) + 1
        done.add(example["id"])
        save_unit(unit)
        status(phase=bench.phase, stage="accuracy", question=index)


def server_log_offsets(phase):
    offsets = {}
    for name in ("source", "receiver", "exporter"):
        path = OUT / f"{name}-{phase}.log"
        if path.exists():
            offsets[name] = path.stat().st_size
    return offsets


def unit_logs(phase, offsets):
    return {f"{name}_log": transfer_logs(OUT / f"{name}-{phase}.log", offset)
            for name, offset in offsets.items()}


def run_unit(bench, unit, length):
    """Prime, checks, timed reps and microbench for one context, resuming what a unit already has."""
    phase = bench.phase
    unit["attempts"] = sorted(set(unit["attempts"]) | {OUT.name})
    offsets = server_log_offsets(phase)
    bench.unit = unit
    try:
        bench.check_stop()
        prefix = bench.corpus[:length]
        warm_id, _ = bench.prime(length, prefix)
        unit["artifact_bytes"] = bench.store.path(bench.key(warm_id, prefix)).stat().st_size
        save_unit(unit)
        if CONFIG["fallback_checks"] and unit["checks"] is None:
            status(phase=phase, stage="correctness", length=length)
            bench.check_stop()
            unit["checks"] = bench.correctness(length, prefix, warm_id)
            save_unit(unit)
            log(f"{phase}: {length} checks done")
        if unit["timed_done"] < CONFIG["timed_reps"]:
            if unit["timed_done"]:
                log(f"{phase}: {length} resuming after {unit['timed_done']} timed reps")
            bench.timing(length, prefix, warm_id, done=unit["timed_done"])
            log(f"{phase}: {length} timing done")
        if CONFIG.get("microbench_gpu") is not None and unit["microbench"] is None:
            bench.check_stop()
            status(phase=phase, stage="microbench", length=length)
            try:
                unit["microbench"] = microbench(bench, CONFIG["microbench_gpu"], lengths=[length])
            except Exception as error:  # noqa: BLE001
                unit["microbench"] = {str(length): {"error": f"{type(error).__name__}: {error}"}}
                log(f"microbench failed: {error}")
        unit["complete"] = True
    finally:
        bench.unit = None
        unit["logs"][OUT.name] = unit_logs(phase, offsets)
        save_unit(unit)


def run_phase(spec, tokenizer, identity, fingerprint, deadline, stored, protocol):
    phase, transfer, eager = spec["name"], spec["transfer"], spec.get("eager", True)
    lengths = list(spec.get("prefix_tokens") or CONFIG["prefix_tokens"])
    result = {"phase": phase, "transfer": transfer, "eager": eager, "notes": []}
    units = {length: stored.get(unit_name(phase, length)) or new_unit(phase, length, protocol)
             for length in lengths}
    todo = [length for length in lengths if not units[length]["complete"]]
    accuracy = None
    if CONFIG.get("accuracy"):
        accuracy = stored.get(f"{phase}-accuracy") or dict(new_unit(phase, 0, protocol),
                                                           name=f"{phase}-accuracy", kind="accuracy")
    result["resumed"] = {str(length): units[length]["timed_done"] for length in lengths
                         if unit_name(phase, length) in stored}
    if not todo and (accuracy is None or accuracy["complete"]):
        log(f"{phase}: all units already complete")
        result.update(ok=True, skipped="complete")
        write_json(OUT / f"phase-{phase}.json", result)
        return result
    status(phase=phase, stage="starting servers")
    gpus = CONFIG.get("gpus") or {}
    wait_for_free_gpu(sorted(set(gpus.values())) or None)
    shutil.rmtree(RUN / "kv", ignore_errors=True)
    (RUN / "kv").mkdir(mode=0o700, parents=True)
    servers = {}
    try:
        attempts = spec.get("max_model_len") or CONFIG.get("max_model_lens") or [CONFIG["max_model_len"]]
        for attempt, max_model_len in enumerate(attempts):
            fits = [length for length in todo if length + 512 <= max_model_len]
            try:
                servers, startups = start_servers(phase, identity, fingerprint, transfer, eager, fits,
                                                  max_model_len)
            except RuntimeError as error:
                note = f"max_model_len {max_model_len} failed to start: {str(error)[-1500:]}"
                result["notes"].append(note)
                log(note[:400])
                if attempt + 1 == len(attempts) or STOP.is_set():
                    raise
                wait_for_free_gpu(sorted(set(gpus.values())) or None)
                continue
            dropped = sorted(set(todo) - set(fits))
            if dropped:
                result["notes"].append(f"contexts {dropped} dropped: max_model_len {max_model_len}")
            todo = fits
            result.update(startups, max_model_len=max_model_len, prefix_tokens=todo)
            break
        log(f"{phase}: servers ready ({todo}, max_model_len {result['max_model_len']})")
        bench = Bench(phase, tokenizer, identity, fingerprint, servers["source"], servers["receiver"],
                      servers.get("exporter"), lengths=lengths, deadline=deadline)
        result["corpus_tokens"] = len(bench.corpus)
        if accuracy is not None and not accuracy["complete"]:
            examples = [json.loads(line) for line in QUALITY_FILE.read_text().splitlines()
                        if line.strip()][:CONFIG["accuracy"]["n"]]
            offsets = server_log_offsets(phase)
            accuracy["attempts"] = sorted(set(accuracy["attempts"]) | {OUT.name})
            bench.unit = accuracy
            try:
                status(phase=phase, stage="accuracy")
                run_accuracy(bench, accuracy, examples, max([*todo, *lengths, 16384]))
                accuracy["complete"] = True
                log(f"{phase}: accuracy done")
            finally:
                bench.unit = None
                accuracy["logs"][OUT.name] = unit_logs(phase, offsets)
                save_unit(accuracy)
        for length in todo:
            units[length]["max_model_len"] = result["max_model_len"]
            run_unit(bench, units[length], length)
        result["ok"] = True
    except Stopped as reason:
        result.update(ok=False, stopped=str(reason))
        log(f"{phase} stopped: {reason}")
    except Exception as error:  # noqa: BLE001
        result.update(ok=False, error=f"{type(error).__name__}: {error}")
        log(f"{phase} failed: {error}")
    finally:
        for server in servers.values():
            server.stop()
        result["units"] = {str(length): {"complete": units[length]["complete"],
                                         "timed_done": units[length]["timed_done"]} for length in lengths}
        write_json(OUT / f"phase-{phase}.json", result)
    return result


def on_sigterm(signum, frame):  # noqa: ARG001
    log("SIGTERM: stopping after the current request")
    STOP.set()


def main():
    signal.signal(signal.SIGTERM, on_sigterm)
    OUT.mkdir(parents=True, exist_ok=True)
    max_runtime = int(os.environ.get("SOVA_MAX_RUNTIME", "3600"))
    reserve = CONFIG.get("deadline_reserve_seconds", 420)
    deadline = work_deadline(CKPT, OUT.name, STARTED, max_runtime, reserve)
    log(f"attempt {OUT.name}: earlier attempts used {prior_runtime(CKPT, OUT.name):.0f}s; "
        f"{deadline - STARTED:.0f}s of work left")
    status(stage="environment")
    write_json(OUT / "environment.json", {**environment(), "gpu_count": gpu_count()})
    log("downloading model")
    tokenizer, identity, fingerprint = download_model()
    log(f"model ready after {time.time() - STARTED:.0f}s")
    write_json(OUT / "checkpoint.json", {"identity": identity, "tokenizer_sha256": fingerprint})
    protocol = protocol_fingerprint(CONFIG, identity, fingerprint)
    stored, rejected = load_units(CKPT, protocol)
    if stored or rejected:
        log(f"stored units: {sorted(stored)}; ignored (other run or unreadable): {len(rejected)}")
    specs = CONFIG.get("phases") or [{"name": t, "transfer": t} for t in CONFIG["transfers"]]
    phases = []
    for spec in specs:
        if STOP.is_set() or time.time() > deadline:
            phases.append({"phase": spec["name"], "skipped": "stopped" if STOP.is_set() else "deadline"})
            continue
        phases.append(run_phase(spec, tokenizer, identity, fingerprint, deadline, stored, protocol))
    write_json(OUT / "done.json", {"elapsed_s": time.time() - STARTED,
                                   "phases": [{k: p.get(k) for k in ("phase", "ok", "error", "skipped",
                                                                     "stopped", "units")}
                                              for p in phases]})
    status(stage="done")
    log("done")


if __name__ == "__main__":
    main()
