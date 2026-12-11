# Live Cache Handoff run sova-cache-live-20261211-201050-9c06

- Instance: ml.g6.xlarge; GPU: NVIDIA L4, 595.112.13, 23034 MiB, 4, 16
- Packages: {"vllm": "0.34.0", "torch": "2.14.0", "transformers": "5.22.2", "safetensors": "0.8.0", "huggingface-hub": "2.4.0"}
- Billing: {"status": "Completed", "secondary": "Completed", "billable_seconds": 1620, "training_seconds": 1793, "failure": null}

## Phase `layered`

| Prefix | Arm | n | TTFT median ms | TTFT p90 ms | Total median ms | Total p90 ms | SOVA status |
|---|---|---|---|---|---|---|---|
| 8192 | cold | 20 | 734.01 | 745.38 | 2041.16 | 2084.9 | {"none": 20} |
| 8192 | handoff | 20 | 112.75 | 115.09 | 1428.15 | 1443.92 | {"hit": 20} |
| 8192 | apc | 20 | 37.11 | 38.8 | 1369.05 | 1411.16 | {"none": 20} |
| 8192 | source_plain | 20 | 742.25 | 754.03 | 2073.51 | 2115.43 | {"none": 20} |
| 8192 | source_export | 20 | 836.02 | 846.21 | 2181.61 | 2278.74 | {"scheduled": 20} |
| 8192 | handoff_fresh | 20 | 113.01 | 115.03 | 1422.64 | 1437.12 | {"hit": 20} |
| 16384 | cold | 20 | 1728.61 | 1747.23 | 3262.75 | 3289.59 | {"none": 20} |
| 16384 | handoff | 20 | 216.36 | 220.94 | 1757.69 | 1770.4 | {"hit": 20} |
| 16384 | apc | 20 | 54.31 | 1710.46 | 1596.41 | 3248.38 | {"none": 20} |
| 16384 | source_plain | 20 | 1728.42 | 1758.23 | 3267.67 | 3309.02 | {"none": 20} |
| 16384 | source_export | 20 | 2552.74 | 2851.22 | 4096.45 | 4393.82 | {"scheduled": 20} |
| 16384 | handoff_fresh | 20 | 218.77 | 222.47 | 1755.96 | 1763.26 | {"hit": 20} |

Paired per rep:

- 8192: handoff_minus_cold_ttft median -622.9, p90 -607.65
- 8192: cold_over_handoff_ttft median 6.51, p90 6.68
- 8192: handoff_minus_apc_ttft median 75.01, p90 78.34
- 16384: handoff_minus_cold_ttft median -1512.42, p90 -1470.75
- 16384: cold_over_handoff_ttft median 7.97, p90 8.11
- 16384: handoff_minus_apc_ttft median 163.25, p90 169.46

Output identity (64 greedy tokens):

- 8192: handoff_vs_cold 20/20 identical
- 8192: apc_vs_cold 20/20 identical
- 8192: handoff_fresh_vs_source_export 20/20 identical
- 16384: handoff_vs_cold 20/20 identical
- 16384: apc_vs_cold 20/20 identical
- 16384: handoff_fresh_vs_source_export 20/20 identical

## Phase `pinned`

| Prefix | Arm | n | TTFT median ms | TTFT p90 ms | Total median ms | Total p90 ms | SOVA status |
|---|---|---|---|---|---|---|---|
| 8192 | cold | 20 | 732.24 | 746.07 | 2089.59 | 2111.73 | {"none": 20} |
| 8192 | handoff | 20 | 132.75 | 136.64 | 1469.02 | 1518.54 | {"hit": 20} |
| 8192 | apc | 20 | 37.77 | 38.94 | 1387.83 | 1411.49 | {"none": 20} |
| 8192 | source_plain | 20 | 745.27 | 755.88 | 2085.92 | 2118.3 | {"none": 20} |
| 8192 | source_export | 20 | 834.37 | 848.24 | 2198.08 | 2253.93 | {"scheduled": 20} |
| 8192 | handoff_fresh | 20 | 133.01 | 134.89 | 1482.96 | 1510.66 | {"hit": 20} |
| 16384 | cold | 20 | 1702.68 | 1751.11 | 3227.61 | 3293.01 | {"none": 20} |
| 16384 | handoff | 20 | 239.9 | 243.93 | 1755.16 | 1783.94 | {"hit": 20} |
| 16384 | apc | 20 | 51.7 | 1712.38 | 1572.13 | 3251.64 | {"none": 20} |
| 16384 | source_plain | 20 | 1708.44 | 1748.61 | 3225.25 | 3291.18 | {"none": 20} |
| 16384 | source_export | 20 | 2522.65 | 2885.76 | 4112.35 | 4525.77 | {"scheduled": 20} |
| 16384 | handoff_fresh | 20 | 415.49 | 599.55 | 1943.54 | 2107.44 | {"hit": 20} |

Paired per rep:

- 8192: handoff_minus_cold_ttft median -599.29, p90 -577.61
- 8192: cold_over_handoff_ttft median 5.53, p90 5.68
- 8192: handoff_minus_apc_ttft median 95.48, p90 98.68
- 16384: handoff_minus_cold_ttft median -1461.08, p90 -1407.11
- 16384: cold_over_handoff_ttft median 7.09, p90 7.27
- 16384: handoff_minus_apc_ttft median 188.16, p90 191.01

Output identity (64 greedy tokens):

- 8192: handoff_vs_cold 20/20 identical
- 8192: apc_vs_cold 20/20 identical
- 8192: handoff_fresh_vs_source_export 20/20 identical
- 16384: handoff_vs_cold 20/20 identical
- 16384: apc_vs_cold 20/20 identical
- 16384: handoff_fresh_vs_source_export 20/20 identical

Cold output across server restarts:

- 8192: 20/20 identical
- 16384: 20/20 identical

## Fallback checks

- layered 8192 wrong_scope: sova={"op": "load", "status": "miss", "reason": "scope"} passed=True matches_cold=True
- layered 8192 wrong_hash: sova={"op": "load", "status": "miss", "reason": "no_artifact"} passed=True matches_cold=True
- layered 8192 unknown_id: sova={"op": "load", "status": "miss", "reason": "no_artifact"} passed=True matches_cold=True
- layered 8192 unaligned_prefix: sova={"op": "load", "status": "miss", "reason": "prefix_length"} passed=True matches_cold=True
- layered 8192 truncated_artifact: sova={"op": "load", "status": "miss", "reason": "no_artifact"} passed=True matches_cold=True
- layered 8192 zeroed_layer0_artifact: sova={"op": "load", "status": "hit", "tokens": 8192} passed=None matches_cold=False
- layered 8192 valid_hit: sova={"op": "load", "status": "hit", "tokens": 8192} passed=True matches_cold=True
- layered 16384 wrong_scope: sova={"op": "load", "status": "miss", "reason": "scope"} passed=True matches_cold=True
- layered 16384 wrong_hash: sova={"op": "load", "status": "miss", "reason": "no_artifact"} passed=True matches_cold=True
- layered 16384 unknown_id: sova={"op": "load", "status": "miss", "reason": "no_artifact"} passed=True matches_cold=True
- layered 16384 unaligned_prefix: sova={"op": "load", "status": "miss", "reason": "prefix_length"} passed=True matches_cold=True
- layered 16384 truncated_artifact: sova={"op": "load", "status": "miss", "reason": "no_artifact"} passed=True matches_cold=True
- layered 16384 zeroed_layer0_artifact: sova={"op": "load", "status": "hit", "tokens": 16384} passed=None matches_cold=False
- layered 16384 valid_hit: sova={"op": "load", "status": "hit", "tokens": 16384} passed=True matches_cold=True
- pinned 8192 wrong_scope: sova={"op": "load", "status": "miss", "reason": "scope"} passed=True matches_cold=True
- pinned 8192 wrong_hash: sova={"op": "load", "status": "miss", "reason": "no_artifact"} passed=True matches_cold=True
- pinned 8192 unknown_id: sova={"op": "load", "status": "miss", "reason": "no_artifact"} passed=True matches_cold=True
- pinned 8192 unaligned_prefix: sova={"op": "load", "status": "miss", "reason": "prefix_length"} passed=True matches_cold=True
- pinned 8192 truncated_artifact: sova={"op": "load", "status": "miss", "reason": "no_artifact"} passed=True matches_cold=True
- pinned 8192 zeroed_layer0_artifact: sova={"op": "load", "status": "hit", "tokens": 8192} passed=None matches_cold=False
- pinned 8192 valid_hit: sova={"op": "load", "status": "hit", "tokens": 8192} passed=True matches_cold=True
- pinned 16384 wrong_scope: sova={"op": "load", "status": "miss", "reason": "scope"} passed=True matches_cold=True
- pinned 16384 wrong_hash: sova={"op": "load", "status": "miss", "reason": "no_artifact"} passed=True matches_cold=True
- pinned 16384 unknown_id: sova={"op": "load", "status": "miss", "reason": "no_artifact"} passed=True matches_cold=True
- pinned 16384 unaligned_prefix: sova={"op": "load", "status": "miss", "reason": "prefix_length"} passed=True matches_cold=True
- pinned 16384 truncated_artifact: sova={"op": "load", "status": "miss", "reason": "no_artifact"} passed=True matches_cold=True
- pinned 16384 zeroed_layer0_artifact: sova={"op": "load", "status": "hit", "tokens": 16384} passed=None matches_cold=False
- pinned 16384 valid_hit: sova={"op": "load", "status": "hit", "tokens": 16384} passed=True matches_cold=True

## Connector transfer times (from server logs, CUDA-synchronized)

- layered source_log exported_16384_check: median 858.59 ms, p90 873.72 ms (n=2)
- layered source_log exported_16384_fresh: median 1085.39 ms, p90 1413.7 ms (n=23)
- layered source_log exported_16384_warm: median 1064.07 ms, p90 1064.07 ms (n=1)
- layered source_log exported_8192_check: median 155.27 ms, p90 196.25 ms (n=2)
- layered source_log exported_8192_fresh: median 286.95 ms, p90 288.58 ms (n=23)
- layered source_log exported_8192_warm: median 511.14 ms, p90 511.14 ms (n=1)
- layered source_log: failures=0 misses_logged=0
- layered receiver_log loaded_16384_check: median 1101.08 ms, p90 1101.08 ms (n=1)
- layered receiver_log loaded_16384_fresh: median 189.48 ms, p90 578.3 ms (n=23)
- layered receiver_log loaded_16384_warm: median 189.4 ms, p90 191.17 ms (n=24)
- layered receiver_log loaded_8192_check: median 96.04 ms, p90 96.04 ms (n=1)
- layered receiver_log loaded_8192_fresh: median 94.03 ms, p90 94.9 ms (n=23)
- layered receiver_log loaded_8192_warm: median 94.03 ms, p90 94.79 ms (n=24)
- layered receiver_log: failures=0 misses_logged=10
- pinned source_log exported_16384_check: median 954.47 ms, p90 1085.56 ms (n=2)
- pinned source_log exported_16384_fresh: median 1058.23 ms, p90 1410.12 ms (n=23)
- pinned source_log exported_16384_warm: median 1150.5 ms, p90 1150.5 ms (n=1)
- pinned source_log exported_8192_check: median 171.36 ms, p90 222.09 ms (n=2)
- pinned source_log exported_8192_fresh: median 284.91 ms, p90 292.72 ms (n=23)
- pinned source_log exported_8192_warm: median 833.84 ms, p90 833.84 ms (n=1)
- pinned source_log: failures=0 misses_logged=0
- pinned receiver_log loaded_16384_check: median 2748.93 ms, p90 2748.93 ms (n=1)
- pinned receiver_log loaded_16384_fresh: median 368.24 ms, p90 588.4 ms (n=23)
- pinned receiver_log loaded_16384_warm: median 187.88 ms, p90 188.35 ms (n=24)
- pinned receiver_log loaded_8192_check: median 100.9 ms, p90 100.9 ms (n=1)
- pinned receiver_log loaded_8192_fresh: median 93.69 ms, p90 96.04 ms (n=23)
- pinned receiver_log loaded_8192_warm: median 94.03 ms, p90 97.19 ms (n=24)
- pinned receiver_log: failures=0 misses_logged=10
