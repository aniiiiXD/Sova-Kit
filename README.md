# Sova-Kit

Infrastructure for running LLM agents: trace what an agent did, test a change on fixed cases before it ships, and cut the cost of agents that read the same long context.

Everything here is a Python library (no CLI) or a small Node tool. Results below are measured on real GPUs unless marked as a simulation. Each one links to its raw report.

## Results

### Cache Handoff: one engine reads the context, another reuses it

One vLLM engine reads a long prompt and saves its KV cache. A second, separate engine loads that cache and continues instead of re-reading. Outputs are checked token for token against a cold read.

Setup: Qwen3-8B (BF16), vLLM 0.34.0, eager mode, 1× NVIDIA L4 per engine on an AWS ml.g6.12xlarge. Median of 20 timed runs after 3 warmups, 64 greedy tokens. Run [`03df`](optimization/sova-cache-handoff/kv-cache-transfer/reports/sova-cache-live-20261212-071912-03df/RESULTS.md).

| Context | TTFT cold | TTFT with handoff | Speed-up | TPS cold / handoff | Output identical to cold |
|---|---|---|---|---|---|
| 8K tokens | 2,578 ms | 218 ms | 11.8× | 14.9 / 14.9 | 20/20 |
| 32K tokens | 14,678 ms | 613 ms | 24.0× | 12.2 / 12.2 | 20/20 |

Task accuracy, QuALITY dev set, 30 long-article questions, strict single-letter scoring:

| | Accuracy | Median TTFT |
|---|---|---|
| Engine reads the article itself | 23/30 (76.7%) | 2,020 ms |
| Engine loads the cache another engine saved | 23/30 (76.7%), same answer on 30/30 | 209 ms |

Integrity: each saved cache carries per-layer checksums. Zeroed, bit-flipped, truncated, mismatched and old-format caches are refused and the request is recomputed. On the GPU, 17 of 17 such checks passed, and every recomputed answer matched a cold read. Checksum cost: about 3–5 ms per load.

Earlier runs: Qwen3-1.7B on one L4, 6.5× (8K) and 8.0× (16K), 80/80 identical ([`9c06`](optimization/sova-cache-handoff/kv-cache-transfer/reports/sova-cache-live-20261211-201050-9c06/RESULTS.md)). Qwen3-8B at 16K, 21.4×, 20/20 identical ([`fe55`](optimization/sova-cache-handoff/kv-cache-transfer/reports/sova-cache-live-20261211-224641-fe55/RESULTS.md)).

Limits:
- If the same engine already holds the context, vLLM's own prefix cache is faster (92 ms at 8K, 137 ms at 32K). The handoff is for a different engine or machine.
- Synchronous loads were replaced by asynchronous ones to make failure recovery correct. That raised 8K handoff TTFT from 148 ms to 218 ms.
- CUDA graphs, models above 8B, and transfer between machines are not measured yet.

### Small model reads, large model answers: does not pass yet

Qwen3-0.6B reads the document, a learned mapper converts its cache, and Qwen3-1.7B answers. 1× NVIDIA A10G, QuALITY dev 100 ([`5de7`](optimization/sova-cache-handoff/kv-cache-transfer/reports/sova-kvb-repair-20261211-203737-5de7/RESULTS.md)).

| Setup | Accuracy | Speed vs large model alone |
|---|---|---|
| Large model alone | 59% | 1.00× |
| Small model reads, mapper, large model answers | 54% | 1.19× |
| Small model alone | 46% | 1.81× |

The bar was at most 3 points below the large model. It is 5 points below (95% interval −12 to +2), so this path is research, not a feature.

### Prefix Stabilizer (simulation)

Reorders a chat request so stable parts come first and changing parts (timestamps, IDs, git status) move to the end, without dropping text. On 355 synthetic agent requests, the share of each request reusable from a prefix cache went from 0.7% to 91.6% (OpenAI format, `tail` placement) and from 15.6% to 91.7% (Anthropic format). Character counts on synthetic sessions, not real traffic. Effect on model output not measured. [Report](optimization/sova-prefix-stabilizer/reports/sim-2026-12-12/RESULTS.md)

## Components

| Path | What it does | State |
|---|---|---|
| [`SwitchIt/`](SwitchIt/README.md) | Turns agent runs into traces: request, model and tool steps, verifiable outcomes. | 0.3.0. Standard library only. |
| [`SwitchUp/`](SwitchUp/README.md) | Proposes one instruction change from a reviewed correction, replays old and new on the same pinned cases, activates or rolls back. | Works locally. LoRA training code exists; no GPU training run yet. |
| [`optimization/sova-cache-handoff/`](optimization/sova-cache-handoff/README.md) | KV cache export/import between vLLM engines, with checksums and fallback. | Measured on GPU (above). Developer preview. |
| [`optimization/sova-prefix-stabilizer/`](optimization/sova-prefix-stabilizer/README.md) | Makes request prefixes stable for prefix caching. | Simulation only. |
| [`video-harness/`](video-harness/README.md) | Builds editable product walkthrough videos from a JSON timeline. | Early release. Node.js 22+. |

## Quick start

Python 3.10+. No other packages are needed for these.

```sh
python -m pip install ./SwitchIt
python -c "from switchit import api; print(api.run_pipeline(demo=True, state_dir='/tmp/switchit-demo')['report']['html'])"

python -m pip install ./optimization/sova-cache-handoff
python -m sova_cache_handoff.demo
```

The cache demo runs offline on synthetic state. The GPU benchmarks need vLLM and an NVIDIA GPU. See [`VLLM_HANDOFF.md`](optimization/sova-cache-handoff/kv-cache-transfer/VLLM_HANDOFF.md) for the connector, the artifact format and how to launch a run. Each report records its own setup.

API docs: [SwitchIt API reference](SwitchIt/docs/api-reference.md).

## Tests

CI runs each component's tests on every push ([`verify.yml`](.github/workflows/verify.yml)).

```sh
cd optimization/sova-cache-handoff/kv-cache-transfer && python -m unittest discover -s tests
cd optimization/sova-prefix-stabilizer && python -m unittest discover -s tests
```

GPU-only paths are skipped without torch/vLLM and are covered by the live runs above.

## Data

Generated traces, runs and workspaces go to the sibling directory `Sova-Kit-data/` (override with `SOVA_KIT_DATA_DIR`), never into this repo.

## Architecture

![How captured events become reviewed evidence, how SwitchUp replays a change, and where trace and run data are stored.](docs/sova-kit-modules.svg)
