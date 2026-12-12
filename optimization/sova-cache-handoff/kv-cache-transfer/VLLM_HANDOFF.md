# SOVA Cache Handoff for vLLM

Run one shared prefix through a source model, then reuse its KV state when a receiver handles a follow-up. The connector exports native KV blocks, the mapper prepares blocks in the receiver's layout when the models differ, and vLLM loads the prepared prefix before processing the receiver's suffix.

**Status.** The same-checkpoint handoff was validated on a GPU on 2026-12-11. See [Live same-model results](#live-same-model-results). The cross-model mapper path has passed only the local CPU suite. The first implementation targets vLLM 0.34.0, dense full-attention Qwen3 models, matching tokenizers, and FP16 or BF16 KV. Each model runs with one CUDA worker on the same host. [vLLM connector interface](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/distributed/kv_transfer/kv_connector/v1/base.py)

## How a handoff works

![vLLM cache handoff diagram showing source export, optional mapping, exact-prefix verification, receiver load, and normal prefill on a miss](visuals/sova-vllm-handoff.svg)

The source exports a prefix once the scheduled forward has computed all its blocks. With the same checkpoint on both workers, the receiver can load that native artifact directly. Across checkpoints, `VllmCacheMapper.prepare()` reads the source artifact and writes a separate receiver artifact. It can splice in an already computed native receiver head, such as the 256-token head used in our earlier Qwen3 experiments.

The receiver checks compatibility before telling vLLM to skip tokens. If a selected artifact disappears or fails validation later, the worker reports invalid blocks to vLLM. With `kv_load_failure_policy="recompute"`, vLLM discards the affected step and recomputes the prefix. The receiver's automatic prefix cache is disabled for this prototype so translated state stays out of its native cache pool.

## Request and artifact contract

Requests go through `POST /v1/completions` with actual `prompt` token IDs. Set `add_special_tokens` to `false`. The caller renders and tokenizes both complete prompts, then selects the same leading tokens in both. The worker-specific instructions come after that boundary.

| Field | Type | Meaning |
| --- | --- | --- |
| `prompt` | `list[int]` | Full input, including at least one token after the shared prefix |
| `cache_salt` | `str` | Authorized scope set by the gateway and matched to the server configuration |
| `kv_transfer_params.sova.op` | `"export"` or `"load"` | Export from the source or load on the receiver |
| `kv_transfer_params.sova.id` | `str` | Caller-generated handoff ID shared by the two requests |
| `kv_transfer_params.sova.prefix_tokens` | `int` | Positive count divisible by the engine block size. Default server cap is 8,192 tokens. |

The artifact binds scope, handoff ID, exact prefix token digest and count, checkpoint, tokenizer, and mapper revision. Each layer is stored in Safetensors with shape `[2, tokens, kv_heads, head_dim]`. The leading axis holds keys and values. The connector gathers and scatters those tensors using the server's own allocated block IDs. A native artifact has an empty mapper digest. The receiver's configured `mapper_sha256` selects the mapped namespace for cross-model requests.

Artifacts use format `sova-kv-v2`. The header stores a digest of each layer's bytes (BLAKE3, which vLLM already depends on, or SHA-256 if BLAKE3 is missing). The scheduler checks only the header and the file size, so a miss costs no data read. Each layer is checked on a reader thread before it is copied to the GPU. A layer that does not match its digest stops the load. vLLM then recomputes the prefix (`kv_load_failure_policy: "recompute"`), and the response reports the miss.

| `kv_transfer_params.sova.reason` | When |
| --- | --- |
| `no_artifact`, `expired` | No file for this exact key, or it is older than the TTL |
| `format` | An older `sova-kv-v1` file, which has no checksums. Re-export it. |
| `identity`, `incomplete` | Header for another key or geometry; a truncated or unreadable file |
| `checksum` | Digests missing or malformed in the header, or layer bytes changed after export. The response also carries `"fallback": "recompute"`. |
| `scope`, `prefix_length`, `invalid_id`, `unsupported_request` | The request itself cannot use a handoff |

Checksums detect damaged or partially written files. They do not authenticate the writer: anyone who can write the cache directory can also write a matching digest, so the directory must still be private to the serving user.

Use a private directory owned by the serving user. The files hold model state derived from the prompt. The default 15-minute TTL limits reuse eligibility. Disk cleanup is handled by the operator. For a local pilot, use loopback endpoints and a unique directory. For a gateway, derive the scope and handoff metadata from the authenticated request.

## Run the same-model control

This is the first GPU check. Use two workers serving the same immutable checkpoint and compare a confirmed native import against full prefill.

### 1. Set up the environments

From the `kv-cache-transfer/` folder on a Linux CUDA host, choose a local snapshot directory. The serving and mapper environments are separate because the mapper uses the project's pinned Transformers version.

~~~sh
export SOVA_CODE_DIR="$(pwd -P)"
export SOVA_RUN_DIR="$(mktemp -d)"
export SOVA_SOURCE_MODEL_DIR="/models/qwen3-source"
export SOVA_TARGET_MODEL_DIR="$SOVA_SOURCE_MODEL_DIR"
export SOVA_SCOPE="sova-identity"

mkdir -m 700 "$SOVA_RUN_DIR/kv"
python3.11 -m venv "$SOVA_RUN_DIR/serve"
python3.11 -m venv "$SOVA_RUN_DIR/map"
"$SOVA_RUN_DIR/serve/bin/python" -m pip install '.[vllm]'
"$SOVA_RUN_DIR/map/bin/python" -m pip install '.[hf]'
~~~

### 2. Generate the worker configs

~~~sh
"$SOVA_RUN_DIR/map/bin/python" - <<'PY'
import json
import os
from pathlib import Path

from kvverify.vllm_map import Checkpoint

run = Path(os.environ["SOVA_RUN_DIR"])
scope = os.environ["SOVA_SCOPE"]
checkpoint = Checkpoint.from_local(os.environ["SOVA_SOURCE_MODEL_DIR"], "bfloat16")
for name, role in (("source", "kv_producer"), ("target", "kv_consumer")):
    config = checkpoint.connector_config(run / "kv", scope, role=role)
    (run / f"{name}.json").write_text(json.dumps(config, indent=2) + "\n")
PY
~~~

### 3. Start the servers

Run both commands from the setup shell so they inherit its paths. The example assigns device 0 to the source and device 1 to the receiver. Keep the same shell open for the client.

~~~sh
CUDA_VISIBLE_DEVICES=0 "$SOVA_RUN_DIR/serve/bin/vllm" serve "$SOVA_SOURCE_MODEL_DIR" \
  --served-model-name source --port 8000 --host 127.0.0.1 \
  --dtype bfloat16 --block-size 16 --attention-backend FLASH_ATTN \
  --enforce-eager --no-async-scheduling --no-enable-prefix-caching \
  --kv-transfer-config "$(cat "$SOVA_RUN_DIR/source.json")" \
  >"$SOVA_RUN_DIR/source.log" 2>&1 &
SOVA_SOURCE_PID=$!
~~~

~~~sh
CUDA_VISIBLE_DEVICES=1 "$SOVA_RUN_DIR/serve/bin/vllm" serve "$SOVA_TARGET_MODEL_DIR" \
  --served-model-name target --port 8001 --host 127.0.0.1 \
  --dtype bfloat16 --block-size 16 --attention-backend FLASH_ATTN \
  --enforce-eager --no-async-scheduling --no-enable-prefix-caching \
  --kv-transfer-config "$(cat "$SOVA_RUN_DIR/target.json")" \
  >"$SOVA_RUN_DIR/target.log" 2>&1 &
SOVA_TARGET_PID=$!
~~~

Check both endpoints before running the client. Startup may take a few minutes.

~~~sh
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8001/health
~~~

### 4. Compare cached and cold requests

Run this from `$SOVA_CODE_DIR`. The probe selects a block-aligned prefix shared by two tokenized prompts, requests the handoff, and repeats the receiver request with full prefill.

~~~sh
cd "$SOVA_CODE_DIR"
"$SOVA_RUN_DIR/map/bin/python" -m examples.vllm_handoff \
  --source-checkpoint "$SOVA_SOURCE_MODEL_DIR" \
  --run-dir "$SOVA_RUN_DIR" --scope "$SOVA_SCOPE" \
  > "$SOVA_RUN_DIR/identity.json"
~~~

The probe writes the first token IDs, log probabilities, TTFT, and four pass/fail checks. A pass requires exactly one load for this handoff ID in `target.log`, parity of the first token ID and its log probability, and a changed-prefix request that matches its cold baseline without loading the cache. The command exits with status 1 if a check fails. The default allowed first-token log probability delta is 0.05, adjustable with `--max-logprob-delta`.

## Run a cross-model handoff

Use the exact source and target checkpoint directories that the directional mapper was trained on. The tested research recipe uses a Qwen3 1.7B source, a Qwen3 8B receiver, an all-head affine bundle, an optional multi-donor residual, and a 256-token native receiver head. Every mapper bundle needs its original `manifest.json` and `weights.safetensors`.

In the mapper environment, set `SOVA_SOURCE_MODEL_DIR` and `SOVA_TARGET_MODEL_DIR` to the matching model snapshots. Set `SOVA_AFFINE_DIR` and, when using the residual, `SOVA_RESIDUAL_DIR` to the matching bundles. Generate new configs with this block. Use a fresh scope for the cross-model run.

~~~python
import json
import os
from pathlib import Path

from kvverify.vllm_map import Checkpoint, VllmCacheMapper

run = Path(os.environ["SOVA_RUN_DIR"])
scope = os.environ["SOVA_SCOPE"]
source_checkpoint = Checkpoint.from_local(os.environ["SOVA_SOURCE_MODEL_DIR"], "bfloat16")
target_checkpoint = Checkpoint.from_local(os.environ["SOVA_TARGET_MODEL_DIR"], "bfloat16")
residual = os.environ.get("SOVA_RESIDUAL_DIR")
mapper = VllmCacheMapper(source_checkpoint, target_checkpoint, os.environ["SOVA_AFFINE_DIR"],
                         residual_dir=residual, native_head_tokens=256 if residual else 0)
source_config = source_checkpoint.connector_config(run / "kv", scope, role="kv_producer")
target_config = target_checkpoint.connector_config(
    run / "kv", scope, role="kv_both" if mapper.native_head_tokens else "kv_consumer",
    mapper_sha256=mapper.sha256,
)
for name, config in (("source", source_config), ("target", target_config)):
    (run / f"{name}.json").write_text(json.dumps(config, indent=2) + "\n")
~~~

Stop the identity workers with `kill "$SOVA_SOURCE_PID" "$SOVA_TARGET_PID"` from the setup shell. Start the new workers with their respective model directories and configs. In the mapper environment, build `mapper` from the same checkpoint paths, bundles, and native-head setting, then run the comparison below. The shared prefix must extend beyond the native head.

~~~python
from examples.vllm_handoff import Endpoint, compare, sample_inputs

source = Endpoint("http://127.0.0.1:8000/v1", "source")
target = Endpoint("http://127.0.0.1:8001/v1", "target")
inputs = sample_inputs(source_checkpoint.path)
report = compare(source, target, run / "kv", scope, *inputs, mapper=mapper)
print(json.dumps(report, indent=2))
~~~

The client exports the source prefix and optional native receiver head, prepares the mapped artifact, and sends the receiver's load request. Confirm the handoff ID in the receiver log. The `preparation_ms` field includes the export requests and mapper preparation. Target `ttft_ms` starts at the receiver request.

## Live same-model results

Two runs on `ml.g6.xlarge` (one NVIDIA L4, 4 vCPUs, 16 GiB RAM, PCIe Gen4 x16) ran vLLM 0.34.0 with Qwen3-1.7B at revision `70d244cc` in BF16, using `--enforce-eager` and `--max-num-batched-tokens 2048`. Two servers shared the GPU. The source S ran with prefix caching enabled. The receiver R ran with prefix caching disabled. The shared prefix was 8,192 or 16,384 tokens of this repository's source code. Each of the 23 worker tasks used its own suffix. Every request generated 64 greedy tokens, with `ignore_eos` set. Each arm ran 20 timed reps after 3 warmups, and the arm order rotated each rep. Times are measured at the client over local HTTP streaming.

**Correctness.** Every comparison of 64 tokens was token-identical: 160 of 160 handoffs against cold full-prompt output, 160 of 160 prefix-cache requests against cold output, 160 of 160 freshly exported handoffs against the exporting server's own output, and 80 of 80 cold outputs across server restarts. No BF16 near-ties appeared. Each misdirected load came back as an explicit miss in `kv_transfer_params.sova` and matched the cold output: a wrong scope (`scope`), a changed prefix token (`no_artifact`), an unknown ID (`no_artifact`), an unaligned prefix (`prefix_length`) and a truncated artifact (`no_artifact`). An artifact with intact metadata but zeroed layer-0 tensors was loaded silently and changed the output. Artifacts carry no content checksum, so the private cache directory must be trusted.

**Speed.** The table shows TTFT in milliseconds, median and p90, from run 2 (`sova-cache-live-20261211-201050-9c06`). Total time adds about 1.33 s of decoding in every arm.

| Arm | 8K | 16K |
| --- | --- | --- |
| Cold full prefill on R | 734 / 745 | 1,729 / 1,747 |
| Handoff into R, `layered` (default) | 113 / 115 | 216 / 221 |
| Handoff into R, `pinned` | 133 / 137 | 240 / 244 |
| vLLM prefix cache on S, hits only | 37 / 39 | 52 / 55 |
| Handoff into R right after export, `layered` | 113 / 115 | 219 / 222 |

Within one engine, vLLM's prefix cache beats the handoff by 75 ms at 8K and 163 ms at 16K, which is the cost of copying the prefix's KV state. The handoff pays off when the next worker runs in another engine or process: there it is 6.5 times faster than cold prefill at 8K and 8.0 times faster at 16K. At 16K the prefix cache on S missed 4 of 20 requests in every phase, because the fresh-prefix arms evicted the prefix from the shared GPU's cache. An exported artifact is a file and is not evicted by GPU memory pressure.

Publishing has a cost on the source. With `pinned` or `layered` transfer, an export adds about 90 ms to the source request at 8K and about 0.8 s at 16K. The original copy path added 0.65 s and 2.4 s.

**Transfer paths.** Choose one with `transfer` in `kv_connector_extra_config`.

| `transfer` | Load 16K, ms | Export 16K, ms | Notes |
| --- | --- | --- | --- |
| `baseline` | 206 (artifact in page cache); about 2,000 right after export | 2,495 | `safetensors` read and write with pageable copies |
| `pinned` | 188 | 985–1,058 | Page-locked slots, overlapped `pread` and `pwrite`, asynchronous copies |
| `layered` | 189 | 1,085 | `pinned`, loaded on a side stream with each attention layer waiting only for its own layer. This hid the suffix forward in these runs. Since the 8B run below, loads are asynchronous and `layered` behaves like `pinned` on a side stream. |

A 16K load moves 1.8 GiB, about 9.6 GB/s, and is limited by the host reading the file. A load right after a 16K export varied between runs, with a median of 368 ms for `pinned` in run 2 and 187 ms in run 1. A host with more memory, or a direct GPU-to-GPU path, should remove that variation. Neither has been tested.

**Receives are asynchronous (since 2026-12-12).** The receiver tells vLLM the prefix will arrive asynchronously. The request waits in `WAITING_FOR_REMOTE_KVS` while a background thread reads, verifies and copies every layer. It runs only after the whole prefix is in place. The 8B run below showed why the load must not be synchronous. When a synchronous load fails after its forward, vLLM 0.34 rolls the request back on the scheduler only. The GPU model runner keeps its advanced `num_computed_tokens`, so the recomputation uses wrong positions and returns its partial-prefill samples as output tokens. At 32K the same stale count ran past the block table and crashed the engine with an illegal memory access. On the async path, vLLM resets a failed request before the worker has any state for it. This removes the layer-by-layer overlap, so expect TTFT to rise by roughly the suffix forward. That cost has not been measured yet.

`max_cache_bytes` deletes expired artifacts and then the oldest artifacts after each export. The `timing` setting logs synchronized transfer durations.

Full tables: [run 1, baseline against pinned](reports/sova-cache-live-20261211-131810-7eaa/RESULTS.md) and [run 2, pinned against layered](reports/sova-cache-live-20261211-201050-9c06/RESULTS.md). The benchmark job is in `cloud/cache_live_submit.py`, `cloud/cache_live_worker.py` and `cloud/cache_live_collect.py`.

### Qwen3-8B on separate GPUs (`sova-cache-live-20261211-224641-fe55`)

`ml.g6.12xlarge` (4× L4). The source, the receiver and a separate exporter each ran on their own GPU, and the handoff moved between GPUs through host files. Qwen3-8B revision `b968826d`, BF16, eager, 64 greedy tokens, 3 warmups and 20 timed reps. Loads were still synchronous and layered.

| Context | Cold TTFT ms (median / p90) | Handoff TTFT ms | Speed-up | Prefix cache on S, ms | Cold TPS | Handoff TPS | Identical to cold | Artifact |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 8K | 2,626 / 2,644 | 148 / 150 | 17.7× | 92 (20 of 20 hits) | 14.9 | 14.9 | 20/20 | 1.21 GB |
| 16K | 5,952 / 5,967 | 278 / 280 | 21.4× | 106 (20 of 20 hits) | 13.9 | 13.9 | 20/20 | 2.42 GB |

- **Fresh handoffs** right after an export took the same time: 148 ms and 279 ms.
- **Transfer.** A verified load of a whole artifact took 122 ms at 8K and 234 ms at 16K, about 10 GB/s, so the handoff TTFT is mostly the transfer. The host read (about 12.5 GB/s) and the host-to-device copy (about 13.5 GB/s) run at similar speeds and overlap.
- **Checksum cost.** Verifying added 5.6 ms at 8K and 4.3 ms at 16K to a load, because hashing runs on the reader threads alongside the copies.
- **Fallbacks.** Every refusal decided before loading produced an explicit miss with output equal to cold: `scope`, `no_artifact`, `prefix_length`, `incomplete` and `format`.
- **Damaged artifacts were detected, but the fallback was wrong.** A zeroed layer and a flipped byte were reported as `checksum` misses, yet the answer differed from cold, which is the synchronous-load problem described above. At 32K the same path crashed the receiver, so no 32K timings exist.
- **32K itself fits.** Cold 32K prefills and the explicit misses ran normally with `max_model_len` 33,280 on one L4.
- **Not yet verified on a GPU.** The fix (asynchronous loads) and the QuALITY accuracy arm.

## Verify changes and measure them

| Check | Evidence to collect |
| --- | --- |
| Local connector | Chunked export, different destination block IDs, exact prefix and scope checks, and invalid blocks reported on a failed load |
| Local mapper | Target geometry and preservation of the optional native receiver head for both affine and residual paths |
| Live identity | Receiver log confirms the expected hit. Cached and native outputs agree for the same model and prompt. |
| Live cross-model | Score the same held-out agent tasks with normal prefill, native prefix caching, and mapped handoff. Record the fraction of eligible requests that actually hit. |

The local suite passed 290 tests, including the connector lifecycle with a vLLM interface double, the mapper on tiny CPU tensors, and the identity probe's ability to reject a silent cache miss. From the mapper environment, run the targeted tests offline.

~~~sh
KVVERIFY_TORCH_SMOKE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  "$SOVA_RUN_DIR/map/bin/python" -m unittest discover -s tests -p 'test_vllm*.py' -v
~~~

The earlier 32-question PyTorch run on an L40S measured 324 ms median TTFT with a warm source cache and 10/32 correct for the fast mapper. Native 8B scored 13/32 with 2,147 ms cold and 99 ms with its own cache warm. Use those as research evidence for the next benchmark. The vLLM comparison should measure target TTFT, full workflow time including cache preparation, peak memory, task success, and GPU-seconds per completed task. [Earlier PyTorch results](reports/mapper-accuracy-l40s-v1/result.json)

## Code map

| File | Role |
| --- | --- |
| [kvverify/vllm_connector.py](kvverify/vllm_connector.py) | vLLM V1 scheduling and paged-cache hooks |
| [kvverify/vllm_handoff.py](kvverify/vllm_handoff.py) | Cache identities, Safetensors storage, and block gather and scatter |
| [kvverify/vllm_map.py](kvverify/vllm_map.py) | Checkpoint validation and preparation of receiver cache artifacts |
| [examples/vllm_handoff.py](examples/vllm_handoff.py) | Two-worker client, identity probe, and timing example |
| [tests/test_vllm_handoff.py](tests/test_vllm_handoff.py) | Offline connector and mapper tests |
| [tests/test_vllm_identity_probe.py](tests/test_vllm_identity_probe.py) | Regression checks for silent misses and streaming token IDs |
