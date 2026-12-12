# Live Cache Handoff run sova-cache-live-20261212-071912-03df

- Instance: ml.g6.12xlarge; GPU: NVIDIA L4, 595.112.13, 23034 MiB, 4, 16
- Packages: {"vllm": "0.34.0", "torch": "2.14.0", "transformers": "5.22.2", "safetensors": "0.8.0", "huggingface-hub": "2.4.0"}
- Billing: {"status": "Completed", "secondary": "Completed", "billable_seconds": 2162, "training_seconds": 2786, "failure": null}

- Phase `layered`: ok=True transfer=layered eager=True max_model_len={'8192': 33280, '32768': 33280} contexts=[8192, 32768] timed_reps={"8192": 20, "32768": 20}

## Accuracy, TTFT, TPS `layered`

TTFT and TPS are median / p90 over the timed reps. TPS = (generated tokens - 1) / (total time - TTFT), 64 greedy tokens with ignore_eos. Identity is the 64-token output of the handoff compared with cold on the same prompt.

| Context | Cold TTFT ms | Handoff TTFT ms | Cold TPS | Handoff TPS | Identical to cold |
|---|---|---|---|---|---|
| 8192 | 2577.72 / 2601.46 | 218.13 / 221.16 | 14.87 / 14.88 | 14.88 / 14.9 | 20/20 |
| 32768 | 14677.96 / 14776.7 | 612.74 / 619.65 | 12.24 / 12.26 | 12.25 / 12.27 | 20/20 |

Task accuracy (QuALITY dev, strict single-letter answer, greedy, same 30 questions): cold 23/30 (76.7%), handoff 23/30 (76.7%); handoff hits 30/30, identical answers 30/30, cold-only correct 0, handoff-only correct 0; median shared prefix 6728.0 tokens.

## Headline `layered`

| Context | Cold TTFT | Handoff TTFT | Saved | Speed-up (paired) | APC TTFT (hits/requests, hit-only median) | Fresh handoff | Source export | Cold total | Handoff total | Artifact |
|---|---|---|---|---|---|---|---|---|---|---|
| 8192 | 2577.72 | 218.13 | 91.5% | 11.82x (11.8x) | 91.64 (20/20, 91.64) | 218.07 | 3301.6 | 6817.89 | 4452.14 | 1.21 GB |
| 32768 | 14677.96 | 612.74 | 95.8% | 23.95x (23.88x) | 136.79 (20/20, 136.79) | 614.07 | 17693.13 | 19822.15 | 5757.78 | 4.83 GB |

## Transfer microbench `layered` (one idle GPU, warm page cache, median ms / GB/s)

| Context | Bytes | pread | pread+checksum | H2D only | load verified | load unverified | checksum cost |
|---|---|---|---|---|---|---|---|
| 8192 | 1207959552 | 101.6 / 11.9 | 191.0 / 6.3 | 89.8 / 13.5 | 119.1 / 10.1 | 116.3 / 10.4 | 2.8 ms |
| 32768 | 4831838208 | 408.2 / 11.8 | 684.4 / 7.1 | 358.8 / 13.5 | 464.7 / 10.4 | 459.5 / 10.5 | 5.3 ms |

## Phase `layered`

| Prefix | Arm | n | TTFT median ms | TTFT p90 ms | Total median ms | Total p90 ms | TPS median | TPS p90 | SOVA status |
|---|---|---|---|---|---|---|---|---|---|
| 8192 | cold | 20 | 2577.72 | 2601.46 | 6817.89 | 6847.37 | 14.87 | 14.88 | {"none": 20} |
| 8192 | handoff | 20 | 218.13 | 221.16 | 4452.14 | 4460.99 | 14.88 | 14.9 | {"hit": 20} |
| 8192 | apc | 20 | 91.64 | 92.22 | 4313.15 | 4316.86 | 14.92 | 14.93 | {"none": 20} |
| 8192 | source_export | 20 | 3301.6 | 3329.53 | 7532.58 | 7562.07 | 14.89 | 14.92 | {"scheduled": 20} |
| 8192 | handoff_fresh | 20 | 218.07 | 220.7 | 4452.07 | 4456.19 | 14.88 | 14.91 | {"hit": 20} |
| 32768 | cold | 20 | 14677.96 | 14776.7 | 19822.15 | 19921.86 | 12.24 | 12.26 | {"none": 20} |
| 32768 | handoff | 20 | 612.74 | 619.65 | 5757.78 | 5763.27 | 12.25 | 12.27 | {"hit": 20} |
| 32768 | apc | 20 | 136.79 | 137.53 | 5263.81 | 5272.21 | 12.28 | 12.3 | {"none": 20} |
| 32768 | source_export | 20 | 17693.13 | 17763.42 | 22829.44 | 22898.68 | 12.26 | 12.28 | {"scheduled": 20} |
| 32768 | handoff_fresh | 20 | 614.07 | 618.11 | 5752.22 | 5758.63 | 12.26 | 12.27 | {"hit": 20} |

Paired per rep:

- 8192: handoff_minus_cold_ttft median -2361.05, p90 -2334.67
- 8192: cold_over_handoff_ttft median 11.8, p90 11.95
- 8192: handoff_minus_apc_ttft median 126.5, p90 130.81
- 32768: handoff_minus_cold_ttft median -14068.14, p90 -13931.51
- 32768: cold_over_handoff_ttft median 23.88, p90 24.2
- 32768: handoff_minus_apc_ttft median 476.74, p90 482.85

Output identity (64 greedy tokens):

- 8192: handoff_vs_cold 20/20 identical
- 8192: apc_vs_cold 20/20 identical
- 8192: handoff_fresh_vs_source_export 20/20 identical
- 32768: handoff_vs_cold 20/20 identical
- 32768: apc_vs_cold 20/20 identical
- 32768: handoff_fresh_vs_source_export 20/20 identical

## Fallback checks

- layered 8192 wrong_scope: sova={"op": "load", "status": "miss", "reason": "scope"} passed=True matches_cold=True
- layered 8192 wrong_hash: sova={"op": "load", "status": "miss", "reason": "no_artifact"} passed=True matches_cold=True
- layered 8192 unknown_id: sova={"op": "load", "status": "miss", "reason": "no_artifact"} passed=True matches_cold=True
- layered 8192 unaligned_prefix: sova={"op": "load", "status": "miss", "reason": "prefix_length"} passed=True matches_cold=True
- layered 8192 truncated_artifact: sova={"op": "load", "status": "miss", "reason": "incomplete"} passed=True matches_cold=True
- layered 8192 zeroed_layer0_artifact: sova={"op": "load", "status": "miss", "reason": "checksum", "fallback": "recompute"} passed=True matches_cold=True
- layered 8192 flipped_byte_layer35_artifact: sova={"op": "load", "status": "miss", "reason": "checksum", "fallback": "recompute"} passed=True matches_cold=True
- layered 8192 old_v1_artifact: sova={"op": "load", "status": "miss", "reason": "format"} passed=True matches_cold=True
- layered 8192 valid_hit: sova={"op": "load", "status": "hit", "tokens": 8192} passed=True matches_cold=True
- layered 32768 wrong_scope: sova={"op": "load", "status": "miss", "reason": "scope"} passed=True matches_cold=True
- layered 32768 wrong_hash: sova={"op": "load", "status": "miss", "reason": "no_artifact"} passed=True matches_cold=True
- layered 32768 unknown_id: sova={"op": "load", "status": "miss", "reason": "no_artifact"} passed=True matches_cold=True
- layered 32768 unaligned_prefix: sova={"op": "load", "status": "miss", "reason": "prefix_length"} passed=True matches_cold=True
- layered 32768 truncated_artifact: sova={"op": "load", "status": "miss", "reason": "incomplete"} passed=True matches_cold=True
- layered 32768 zeroed_layer0_artifact: sova={"op": "load", "status": "miss", "reason": "checksum", "fallback": "recompute"} passed=True matches_cold=True
- layered 32768 flipped_byte_layer35_artifact: sova={"op": "load", "status": "miss", "reason": "checksum", "fallback": "recompute"} passed=True matches_cold=True
- layered 32768 valid_hit: sova={"op": "load", "status": "hit", "tokens": 32768} passed=True matches_cold=True

## Connector transfer times (from server logs, CUDA-synchronized)

- layered source_log exported_32768_check: median 2955.48 ms, p90 3153.31 ms (n=3), 1.63 GB/s, checksum thread time median 85.54 ms
- layered source_log exported_32768_warm: median 4087.37 ms, p90 4087.37 ms (n=1), 1.18 GB/s, checksum thread time median 90.09 ms
- layered source_log exported_8192_check: median 776.66 ms, p90 780.5 ms (n=4), 1.56 GB/s, checksum thread time median 37.64 ms
- layered source_log exported_8192_warm: median 1406.99 ms, p90 1406.99 ms (n=1), 0.86 GB/s, checksum thread time median 41.04 ms
- layered source_log: failures=0 misses_logged=0
- layered receiver_log loaded_32768_fresh: median 467.58 ms, p90 470.43 ms (n=23), 10.33 GB/s, checksum thread time median 117.63 ms
- layered receiver_log loaded_32768_warm: median 468.01 ms, p90 471.17 ms (n=24), 10.32 GB/s, checksum thread time median 118.35 ms
- layered receiver_log loaded_8192_fresh: median 121.55 ms, p90 124.11 ms (n=23), 9.94 GB/s, checksum thread time median 58.03 ms
- layered receiver_log loaded_8192_warm: median 122.12 ms, p90 124.36 ms (n=24), 9.89 GB/s, checksum thread time median 58.0 ms
- layered receiver_log: failures=4 misses_logged=15
- layered exporter_log exported_32768_fresh: median 4129.12 ms, p90 4376.84 ms (n=23), 1.17 GB/s, checksum thread time median 85.76 ms
- layered exporter_log exported_8192_fresh: median 1407.32 ms, p90 1429.39 ms (n=23), 0.86 GB/s, checksum thread time median 42.73 ms
- layered exporter_log: failures=0 misses_logged=0
