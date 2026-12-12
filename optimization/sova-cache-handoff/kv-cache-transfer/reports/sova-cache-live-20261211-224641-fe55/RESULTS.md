# Live Cache Handoff run sova-cache-live-20261211-224641-fe55

- Instance: ml.g6.12xlarge; GPU: NVIDIA L4, 595.112.13, 23034 MiB, 4, 16
- Packages: {"vllm": "0.34.0", "torch": "2.14.0", "transformers": "5.22.2", "safetensors": "0.8.0", "huggingface-hub": "2.4.0"}
- Billing: {"status": "Completed", "secondary": "Completed", "billable_seconds": 1694, "training_seconds": 2179, "failure": null}

- Phase `layered`: ok=False transfer=layered eager=True max_model_len={'8192': 33280, '16384': 33280, '32768': 33280} contexts=[8192, 16384, 32768] timed_reps={"8192": 20, "16384": 20, "32768": 0}
  - error: RuntimeError: vLLM error: {'message': 'The server had an error while processing your request.', 'type': 'InternalServerError', 'param': None, 'code': 500}

## Accuracy, TTFT, TPS `layered`

TTFT and TPS are median / p90 over the timed reps. TPS = (generated tokens - 1) / (total time - TTFT), 64 greedy tokens with ignore_eos. Identity is the 64-token output of the handoff compared with cold on the same prompt.

| Context | Cold TTFT ms | Handoff TTFT ms | Cold TPS | Handoff TPS | Identical to cold |
|---|---|---|---|---|---|
| 8192 | 2625.74 / 2643.58 | 147.92 / 149.74 | 14.86 / 14.87 | 14.86 / 14.87 | 20/20 |
| 16384 | 5952.32 / 5967.21 | 277.51 / 279.6 | 13.86 / 13.87 | 13.86 / 13.87 | 20/20 |

Task accuracy: not measured in this run (no accuracy arm).

## Headline `layered`

| Context | Cold TTFT | Handoff TTFT | Saved | Speed-up (paired) | APC TTFT (hits/requests, hit-only median) | Fresh handoff | Source export | Cold total | Handoff total | Artifact |
|---|---|---|---|---|---|---|---|---|---|---|
| 8192 | 2625.74 | 147.92 | 94.4% | 17.75x (17.7x) | 91.74 (20/20, 91.74) | 148.37 | 3289.7 | 6865.23 | 4388.73 | 1.21 GB |
| 16384 | 5952.32 | 277.51 | 95.3% | 21.45x (21.42x) | 106.33 (20/20, 106.33) | 278.91 | 7258.92 | 10498.72 | 4823.41 | 2.42 GB |

## Transfer microbench `layered` (one idle GPU, warm page cache, median ms / GB/s)

| Context | Bytes | pread | pread+checksum | H2D only | load verified | load unverified | checksum cost |
|---|---|---|---|---|---|---|---|
| 8192 | 1207959552 | 95.2 / 12.7 | 185.1 / 6.5 | 89.8 / 13.4 | 122.0 / 9.9 | 116.4 / 10.4 | 5.6 ms |
| 16384 | 2415919104 | 201.4 / 12.0 | 380.3 / 6.4 | 179.5 / 13.5 | 234.2 / 10.3 | 229.9 / 10.5 | 4.3 ms |

## Phase `layered`

| Prefix | Arm | n | TTFT median ms | TTFT p90 ms | Total median ms | Total p90 ms | TPS median | TPS p90 | SOVA status |
|---|---|---|---|---|---|---|---|---|---|
| 8192 | cold | 20 | 2625.74 | 2643.58 | 6865.23 | 6889.14 | 14.86 | 14.87 | {"none": 20} |
| 8192 | handoff | 20 | 147.92 | 149.74 | 4388.73 | 4398.46 | 14.86 | 14.87 | {"hit": 20} |
| 8192 | apc | 20 | 91.74 | 92.04 | 4321.42 | 4323.88 | 14.89 | 14.91 | {"none": 20} |
| 8192 | source_export | 20 | 3289.7 | 3304.59 | 7518.56 | 7533.17 | 14.9 | 14.92 | {"scheduled": 20} |
| 8192 | handoff_fresh | 20 | 148.37 | 151.12 | 4385.42 | 4392.33 | 14.87 | 14.89 | {"hit": 20} |
| 16384 | cold | 20 | 5952.32 | 5967.21 | 10498.72 | 10513.46 | 13.86 | 13.87 | {"none": 20} |
| 16384 | handoff | 20 | 277.51 | 279.6 | 4823.41 | 4826.96 | 13.86 | 13.87 | {"hit": 20} |
| 16384 | apc | 20 | 106.33 | 106.9 | 4644.0 | 4647.32 | 13.88 | 13.9 | {"none": 20} |
| 16384 | source_export | 20 | 7258.92 | 7269.87 | 11794.35 | 11804.98 | 13.89 | 13.9 | {"scheduled": 20} |
| 16384 | handoff_fresh | 20 | 278.91 | 280.52 | 4821.61 | 4824.91 | 13.87 | 13.88 | {"hit": 20} |

Paired per rep:

- 8192: handoff_minus_cold_ttft median -2478.54, p90 -2444.41
- 8192: cold_over_handoff_ttft median 17.7, p90 18.05
- 8192: handoff_minus_apc_ttft median 56.5, p90 58.32
- 16384: handoff_minus_cold_ttft median -5674.64, p90 -5641.54
- 16384: cold_over_handoff_ttft median 21.42, p90 21.66
- 16384: handoff_minus_apc_ttft median 171.22, p90 173.28

Output identity (64 greedy tokens):

- 8192: handoff_vs_cold 20/20 identical
- 8192: apc_vs_cold 20/20 identical
- 8192: handoff_fresh_vs_source_export 20/20 identical
- 16384: handoff_vs_cold 20/20 identical
- 16384: apc_vs_cold 20/20 identical
- 16384: handoff_fresh_vs_source_export 20/20 identical

## Fallback checks

- layered 8192 wrong_scope: sova={"op": "load", "status": "miss", "reason": "scope"} passed=True matches_cold=True
- layered 8192 wrong_hash: sova={"op": "load", "status": "miss", "reason": "no_artifact"} passed=True matches_cold=True
- layered 8192 unknown_id: sova={"op": "load", "status": "miss", "reason": "no_artifact"} passed=True matches_cold=True
- layered 8192 unaligned_prefix: sova={"op": "load", "status": "miss", "reason": "prefix_length"} passed=True matches_cold=True
- layered 8192 truncated_artifact: sova={"op": "load", "status": "miss", "reason": "incomplete"} passed=True matches_cold=True
- layered 8192 zeroed_layer0_artifact: sova={"op": "load", "status": "miss", "reason": "checksum", "fallback": "recompute"} passed=False matches_cold=False
- layered 8192 flipped_byte_layer35_artifact: sova={"op": "load", "status": "miss", "reason": "checksum", "fallback": "recompute"} passed=False matches_cold=False
- layered 8192 old_v1_artifact: sova={"op": "load", "status": "miss", "reason": "format"} passed=True matches_cold=True
- layered 8192 valid_hit: sova={"op": "load", "status": "hit", "tokens": 8192} passed=True matches_cold=True
- layered 16384 wrong_scope: sova={"op": "load", "status": "miss", "reason": "scope"} passed=True matches_cold=True
- layered 16384 wrong_hash: sova={"op": "load", "status": "miss", "reason": "no_artifact"} passed=True matches_cold=True
- layered 16384 unknown_id: sova={"op": "load", "status": "miss", "reason": "no_artifact"} passed=True matches_cold=True
- layered 16384 unaligned_prefix: sova={"op": "load", "status": "miss", "reason": "prefix_length"} passed=True matches_cold=True
- layered 16384 truncated_artifact: sova={"op": "load", "status": "miss", "reason": "incomplete"} passed=True matches_cold=True
- layered 16384 zeroed_layer0_artifact: sova={"op": "load", "status": "miss", "reason": "checksum", "fallback": "recompute"} passed=False matches_cold=False
- layered 16384 flipped_byte_layer35_artifact: sova={"op": "load", "status": "miss", "reason": "checksum", "fallback": "recompute"} passed=False matches_cold=False
- layered 16384 valid_hit: sova={"op": "load", "status": "hit", "tokens": 16384} passed=True matches_cold=True

## Connector transfer times (from server logs, CUDA-synchronized)

- layered source_log exported_16384_check: median 1530.72 ms, p90 1538.02 ms (n=3), 1.58 GB/s, checksum thread time median 53.79 ms
- layered source_log exported_16384_warm: median 2390.13 ms, p90 2390.13 ms (n=1), 1.01 GB/s, checksum thread time median 53.83 ms
- layered source_log exported_32768_check: median 3024.59 ms, p90 3028.21 ms (n=2), 1.6 GB/s, checksum thread time median 82.7 ms
- layered source_log exported_32768_warm: median 4425.93 ms, p90 4425.93 ms (n=1), 1.09 GB/s, checksum thread time median 85.53 ms
- layered source_log exported_8192_check: median 795.37 ms, p90 798.37 ms (n=4), 1.52 GB/s, checksum thread time median 37.23 ms
- layered source_log exported_8192_warm: median 1433.39 ms, p90 1433.39 ms (n=1), 0.84 GB/s, checksum thread time median 39.76 ms
- layered source_log: failures=0 misses_logged=0
- layered receiver_log loaded_16384_fresh: median 247.23 ms, p90 249.06 ms (n=23), 9.77 GB/s, checksum thread time median 74.44 ms
- layered receiver_log loaded_16384_warm: median 246.6 ms, p90 249.5 ms (n=24), 9.8 GB/s, checksum thread time median 76.12 ms
- layered receiver_log loaded_8192_fresh: median 125.41 ms, p90 127.33 ms (n=23), 9.63 GB/s, checksum thread time median 49.21 ms
- layered receiver_log loaded_8192_warm: median 124.75 ms, p90 126.94 ms (n=24), 9.68 GB/s, checksum thread time median 49.3 ms
- layered receiver_log: failures=5 misses_logged=21
- layered exporter_log exported_16384_fresh: median 2327.48 ms, p90 2333.7 ms (n=23), 1.04 GB/s, checksum thread time median 55.48 ms
- layered exporter_log exported_8192_fresh: median 1416.04 ms, p90 1428.61 ms (n=23), 0.85 GB/s, checksum thread time median 42.69 ms
- layered exporter_log: failures=0 misses_logged=0
