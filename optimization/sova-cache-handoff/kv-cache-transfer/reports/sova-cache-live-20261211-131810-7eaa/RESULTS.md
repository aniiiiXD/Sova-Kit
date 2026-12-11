# Live Cache Handoff run sova-cache-live-20261211-131810-7eaa

- Instance: ml.g6.xlarge; GPU: NVIDIA L4, 595.112.13, 23034 MiB, 4, 16
- Packages: {"vllm": "0.34.0", "torch": "2.14.0", "transformers": "5.22.2", "safetensors": "0.8.0", "huggingface-hub": "2.4.0"}
- Billing: {"status": "Completed", "secondary": "Completed", "billable_seconds": 1679, "training_seconds": 1858, "failure": null}

## Phase `baseline`

| Prefix | Arm | n | TTFT median ms | TTFT p90 ms | Total median ms | Total p90 ms | SOVA status |
|---|---|---|---|---|---|---|---|
| 8192 | cold | 20 | 688.33 | 693.23 | 1985.36 | 1995.71 | {"none": 20} |
| 8192 | handoff | 20 | 150.91 | 152.78 | 1447.45 | 1460.47 | {"hit": 20} |
| 8192 | apc | 20 | 37.01 | 38.71 | 1375.51 | 1394.73 | {"none": 20} |
| 8192 | source_plain | 20 | 694.9 | 704.33 | 2033.6 | 2064.39 | {"none": 20} |
| 8192 | source_export | 20 | 1349.56 | 1420.92 | 2700.27 | 2774.52 | {"scheduled": 20} |
| 8192 | handoff_fresh | 20 | 137.65 | 139.17 | 1436.94 | 1442.98 | {"hit": 20} |
| 16384 | cold | 20 | 1646.19 | 1659.9 | 3177.03 | 3198.17 | {"none": 20} |
| 16384 | handoff | 20 | 280.41 | 283.03 | 1812.36 | 1815.97 | {"hit": 20} |
| 16384 | apc | 20 | 51.92 | 1659.21 | 1585.13 | 3189.17 | {"none": 20} |
| 16384 | source_plain | 20 | 1663.1 | 1670.99 | 3196.88 | 3204.32 | {"none": 20} |
| 16384 | source_export | 20 | 4022.57 | 4086.63 | 5554.52 | 5617.32 | {"scheduled": 20} |
| 16384 | handoff_fresh | 20 | 1843.23 | 2449.01 | 3373.92 | 3971.93 | {"hit": 20} |

Paired per rep:

- 8192: handoff_minus_cold_ttft median -536.2, p90 -523.45
- 8192: cold_over_handoff_ttft median 4.53, p90 4.61
- 8192: handoff_minus_apc_ttft median 114.09, p90 115.55
- 16384: handoff_minus_cold_ttft median -1366.99, p90 -1357.97
- 16384: cold_over_handoff_ttft median 5.88, p90 5.91
- 16384: handoff_minus_apc_ttft median 229.26, p90 232.73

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
| 8192 | cold | 20 | 692.99 | 698.46 | 2002.75 | 2017.62 | {"none": 20} |
| 8192 | handoff | 20 | 131.02 | 131.5 | 1443.68 | 1452.77 | {"hit": 20} |
| 8192 | apc | 20 | 36.75 | 38.4 | 1361.15 | 1369.09 | {"none": 20} |
| 8192 | source_plain | 20 | 702.66 | 716.39 | 2029.83 | 2043.38 | {"none": 20} |
| 8192 | source_export | 20 | 794.66 | 801.34 | 2131.4 | 2214.47 | {"scheduled": 20} |
| 8192 | handoff_fresh | 20 | 131.76 | 133.04 | 1445.9 | 1449.8 | {"hit": 20} |
| 16384 | cold | 20 | 1686.49 | 1704.34 | 3221.14 | 3238.29 | {"none": 20} |
| 16384 | handoff | 20 | 239.12 | 241.2 | 1770.53 | 1777.21 | {"hit": 20} |
| 16384 | apc | 20 | 50.9 | 1677.77 | 1587.61 | 3219.62 | {"none": 20} |
| 16384 | source_plain | 20 | 1687.42 | 1703.84 | 3221.43 | 3242.35 | {"none": 20} |
| 16384 | source_export | 20 | 2431.19 | 2503.21 | 3971.03 | 4042.54 | {"scheduled": 20} |
| 16384 | handoff_fresh | 20 | 240.34 | 243.5 | 1772.44 | 1778.63 | {"hit": 20} |

Paired per rep:

- 8192: handoff_minus_cold_ttft median -561.91, p90 -556.18
- 8192: cold_over_handoff_ttft median 5.29, p90 5.36
- 8192: handoff_minus_apc_ttft median 94.22, p90 95.07
- 16384: handoff_minus_cold_ttft median -1448.19, p90 -1410.16
- 16384: cold_over_handoff_ttft median 7.05, p90 7.16
- 16384: handoff_minus_apc_ttft median 188.1, p90 190.32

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
- baseline 8192 wrong_scope: sova={"op": "load", "status": "miss", "reason": "scope"} passed=True matches_cold=True
- baseline 8192 wrong_hash: sova={"op": "load", "status": "miss", "reason": "no_artifact"} passed=True matches_cold=True
- baseline 8192 unknown_id: sova={"op": "load", "status": "miss", "reason": "no_artifact"} passed=True matches_cold=True
- baseline 8192 unaligned_prefix: sova={"op": "load", "status": "miss", "reason": "prefix_length"} passed=True matches_cold=True
- baseline 8192 truncated_artifact: sova={"op": "load", "status": "miss", "reason": "no_artifact"} passed=True matches_cold=True
- baseline 8192 zeroed_layer0_artifact: sova={"op": "load", "status": "hit", "tokens": 8192} passed=None matches_cold=False
- baseline 8192 valid_hit: sova={"op": "load", "status": "hit", "tokens": 8192} passed=True matches_cold=True
- baseline 16384 wrong_scope: sova={"op": "load", "status": "miss", "reason": "scope"} passed=True matches_cold=True
- baseline 16384 wrong_hash: sova={"op": "load", "status": "miss", "reason": "no_artifact"} passed=True matches_cold=True
- baseline 16384 unknown_id: sova={"op": "load", "status": "miss", "reason": "no_artifact"} passed=True matches_cold=True
- baseline 16384 unaligned_prefix: sova={"op": "load", "status": "miss", "reason": "prefix_length"} passed=True matches_cold=True
- baseline 16384 truncated_artifact: sova={"op": "load", "status": "miss", "reason": "no_artifact"} passed=True matches_cold=True
- baseline 16384 zeroed_layer0_artifact: sova={"op": "load", "status": "hit", "tokens": 16384} passed=None matches_cold=False
- baseline 16384 valid_hit: sova={"op": "load", "status": "hit", "tokens": 16384} passed=True matches_cold=True

## Connector transfer times (from server logs, CUDA-synchronized)

- pinned source_log exported_16384_check: median 1403.2 ms, p90 1846.24 ms (n=2)
- pinned source_log exported_16384_fresh: median 984.5 ms, p90 1133.06 ms (n=23)
- pinned source_log exported_16384_warm: median 995.1 ms, p90 995.1 ms (n=1)
- pinned source_log exported_8192_check: median 203.11 ms, p90 278.59 ms (n=2)
- pinned source_log exported_8192_fresh: median 273.93 ms, p90 277.28 ms (n=23)
- pinned source_log exported_8192_warm: median 444.84 ms, p90 444.84 ms (n=1)
- pinned source_log: failures=0 misses_logged=0
- pinned receiver_log loaded_16384_check: median 2591.27 ms, p90 2591.27 ms (n=1)
- pinned receiver_log loaded_16384_fresh: median 187.03 ms, p90 187.21 ms (n=23)
- pinned receiver_log loaded_16384_warm: median 187.27 ms, p90 187.44 ms (n=24)
- pinned receiver_log loaded_8192_check: median 97.64 ms, p90 97.64 ms (n=1)
- pinned receiver_log loaded_8192_fresh: median 93.35 ms, p90 93.62 ms (n=23)
- pinned receiver_log loaded_8192_warm: median 93.41 ms, p90 93.61 ms (n=24)
- pinned receiver_log: failures=0 misses_logged=10
- baseline source_log exported_16384_check: median 2509.15 ms, p90 2605.03 ms (n=2)
- baseline source_log exported_16384_fresh: median 2495.24 ms, p90 2555.19 ms (n=23)
- baseline source_log exported_16384_warm: median 2901.48 ms, p90 2901.48 ms (n=1)
- baseline source_log exported_8192_check: median 866.99 ms, p90 1011.54 ms (n=2)
- baseline source_log exported_8192_fresh: median 776.57 ms, p90 862.51 ms (n=23)
- baseline source_log exported_8192_warm: median 1142.64 ms, p90 1142.64 ms (n=1)
- baseline source_log: failures=0 misses_logged=0
- baseline receiver_log loaded_16384_check: median 2213.84 ms, p90 2213.84 ms (n=1)
- baseline receiver_log loaded_16384_fresh: median 1994.21 ms, p90 2552.33 ms (n=23)
- baseline receiver_log loaded_16384_warm: median 205.76 ms, p90 208.01 ms (n=24)
- baseline receiver_log loaded_8192_check: median 97.12 ms, p90 97.12 ms (n=1)
- baseline receiver_log loaded_8192_fresh: median 96.02 ms, p90 98.07 ms (n=23)
- baseline receiver_log loaded_8192_warm: median 103.38 ms, p90 104.13 ms (n=24)
- baseline receiver_log: failures=0 misses_logged=10
