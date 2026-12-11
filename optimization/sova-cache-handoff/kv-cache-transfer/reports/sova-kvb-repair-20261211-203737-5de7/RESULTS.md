# Steps 2–5: question-diverse, boundary-aligned repair on QuALITY (track B)

**Verdict: FAIL, on quality only.** The new mapper is faster than the native target (median paired cold speedup **1.19×**), but it loses **−5 pp** on QuALITY dev-100 (95% CI −12 to +2). The bar was fixed before any dev inference: −3 pp or better.

## The run

- **Job:** `sova-kvb-repair-20261211-203737-5de7`, SageMaker training job, ml.g5.2xlarge, managed spot, us-east-1. **3,293 billable seconds**, about $1.39 at the $1.515/h on-demand rate (spot billing is lower). Worker time was 3,773 s. Peak GPU memory was 12.0 GB.
- **Earlier attempts:**
  - [Job 1](../sova-kvb-repair-20261211-132552-5d0e/FAILURE.md) ran out of memory; fixed in 4a47b7b.
  - [Job 2](../sova-kvb-repair-20261211-201135-a2a0/STOPPED.md) was stopped at step 73.
- **Models and precision:** Qwen3-0.6B reader → Qwen3-1.7B target, pinned revisions. Inference ran in bf16 with SDPA.
- **Protocol:** `track-b-doc-transfer-native-query-v1`. The source model reads the whole document. The target cache holds native K/V for the first 256 document positions and mapped K/V for the rest. The target reads the whole question suffix natively.
- **Same boundary everywhere:** this boundary is used for ridge fitting, distillation, selection, evaluation and timing.

## Selection and training (no dev data)

- **Data split:**
  - Training: 120 QuALITY-train articles.
  - Validation: 30 held-out train articles, 58 questions.
  - Document-disjoint from dev-100 and ContractNLI, asserted in the job.
- **Ridge:**
  - Centered, all-head affine with predictive source-layer choice.
  - α 0.001 selected by validation answer KL.
  - Predictive layer choice moved 2 of 28 layers and changed nothing measurable; the aligned-only ablation scores the same.
- **New mapper:**
  - Starts from the ridge and fine-tunes the full affine weights.
  - Loss is full-vocabulary KL against the native target over every native question position, plus the answer position.
  - Adam, lr 1e-5, 4 questions from one article per step, 400 updates.
  - Questions were spread out: 1,441 distinct questions from 119 articles, no question used more than 3 times. The old recipe used only `nda-1`.
  - 48 draws were excluded as over 8,192 tokens.
- **Selection:** declared rule, lowest mean validation answer KL including step 0. It picked step 400: mean KL 2.43 → 0.75, native agreement 76% → 72%, validation accuracy 41% → 45%.
- **Frozen before dev inference:** the selection was recorded in `frozen-selection.json` before any dev item was run. New mapper SHA-256 `be60cf43…`, ridge `332cae46…`.

## Native sanity gate (passed)

Native accuracy is 59% (gate: at least 40%). The native split path (cache plus native query) agrees with the native first token on 97% of items (gate: at least 95%).

## QuALITY dev-100 (100 questions, 100 distinct articles; constrained A–D decision)

CIs are 95% cluster bootstrap by article, 10,000 resamples. TTFT is the cold, end-to-end median: per item, the median of 3 rotated repeats after warmup.

| Arm | Accuracy (95% CI) | Minus native, pp (95% CI) | Native decision agreement | Median native KL | Median cold TTFT | Median paired speedup |
|---|---:|---:|---:|---:|---:|---:|
| native target | 59% (49–69) | — | — | — | 565 ms | 1.00× |
| source only (0.6B) | 46% (36–56) | −13 (−23 to −3) | 60% | 0.82 | 313 ms | 1.81× |
| old ridge (same-head, 18 Nov) | 21% (13–29) | −38 (−50 to −26) | 23% | 12.9 | — | — |
| old neural (18 Nov recipe, repro) | 30% (21–39) | −29 (−42 to −15) | 30% | 4.41 | 525 ms | 1.07× |
| **new ridge** (all-head) | 44% (35–54) | −15 (−25 to −5) | 62% | 0.24 | 467 ms | 1.19× |
| **new mapper** | **54% (44–64)** | **−5 (−12 to +2)** | 79% | 0.13 | **466 ms** | **1.19×** |

**Where the new mapper's TTFT goes** (medians): source prefill 308 ms, mapping 85 ms, native 256-token prefix 32 ms, target query and first token 42 ms. The new mapper is faster than native on 98/100 items; the 10th–90th percentile speedup is 1.07–1.21×. The old ridge was not timed, by declaration.

Quality, paired:
- The new mapper beats the new ridge by +10 pp (+1 to +20) and source-only by +8 pp (−2 to +18).
- Against native, the new mapper wins 4 items and loses 9.
- The old neural mapper answers C on all 100 questions; the old ridge answers A on 98.

Free generation (32 tokens) was a secondary metric. Native output is in the strict one-letter format only 6% of the time, so this metric does not discriminate here; the constrained choice is the declared primary metric.

## ContractNLI regression (1,037 dev decisions, 61 contracts)

| Arm | Accuracy (95% CI) | Minus native, pp (95% CI) | Native agreement |
|---|---:|---:|---:|
| native | 59.0% (55.7–62.4) | — | — |
| **new mapper** | **56.1% (52.5–59.7)** | **−2.9 (−4.9 to −0.9)** | 87.8% |
| new ridge | 48.5% (44.3–52.8) | −10.5 (−13.1 to −7.9) | 79.4% |
| old ridge | 50.0% (45.8–54.2) | −9.0 (−16.0 to −2.2) | 29.8% |
| old neural | 40.9% (36.6–45.1) | −18.1 (−20.9 to −15.2) | 68.1% |
| source only | 40.9% (36.5–45.4) | −18.1 (−20.9 to −15.2) | 70.1% |

Source-only and old neural tie by coincidence. Both answer almost always C ("not mentioned"); they differ on 44 items but each gets 424 right. On ContractNLI, the new mapper is +7.6 pp over the new ridge (+5.3 to +10.0) and +15.2 pp over source-only.

## Reading

- **The repair moved quality a lot, but not far enough.** The old recipe loses 29–38 pp on QuALITY. With an aligned boundary and an all-head ridge, the loss is 15 pp; after question-diverse distillation, 5 pp. On ContractNLI the new mapper is 2.9 pp behind native. That is inside the 3-point margin by point estimate, but the CI does not exclude a larger loss.
- **Speed is real but capped by this model pair.** The 0.6B reader's prefill alone is 54% of native TTFT, so even a free mapping would give at most about 1.5× at these lengths (median about 6.6K tokens). Mapping costs 85 ms of FP32 matmuls and is the only part left to optimize.
- **What validation showed.** Lower answer KL tracked better decisions only loosely: 58 validation questions are too few to pick reliably between checkpoints. This matches the probe's finding: what remains is how faithfully the mapper reproduces the cache, concentrated in a minority of decisions.
- **Limits.** QuALITY dev-100 is development-grade evidence: earlier runs had already scored these items. Its 100 items give a ±10 pp CI. A pass would need a larger, untouched slice.
