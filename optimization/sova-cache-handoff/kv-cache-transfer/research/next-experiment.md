# Next experiment: repair the comparison before scaling

18 November 2026 plan; results of the 11 December 2026 track B run are added below each step they answer.

## Decision

Keep the completed ContractNLI result as a negative development result. Add **QuALITY** as the vendor-style long-document reference and **HellaSwag continuation likelihood** as the paper-style mechanism reference. Test the handoff mismatch on the saved mapper before retraining. Then compare a stronger cross-head ridge baseline and a repaired question-conditioned training protocol.

The vendor already reports ContractNLI alongside QuALITY, so the dataset name does not explain our failure by itself. Its generic, task-specific and newer hybrid campaigns use different model pairs, datasets and scoring settings. Our frozen samples are independent reference slices, not the vendor's unpublished exact items. See the [primary-source protocol audit](original-benchmark-protocol.md).

## Evidence motivating this order

- On 1,037 development questions, neural accuracy is 50.82%, native 59.11% and always-A 50.05%. Neural predicts A 929 times; all 17 questions receive A on 42/61 contracts. This is substantial behavior loss.
- Saved mapper registries contain only `nda-1` across all 64 training and 16 selection documents. Preparing 1,088 training QA records did not mean all those questions were consumed.
- Training recomputed eight target suffix tokens; deployed transfer recomputed one. The pinned-tokenizer audit confirms the last eight input tokens are fixed assistant/thinking-template framing. The first seven ending-window prediction positions supervise more framing; only the final one predicts the first answer token. This is not per-position loss attribution, and it does not establish the mismatch's causal size.
- The ridge is a same-head, depth-aligned approximation; the published reference mixes source heads and selects source layers predictively. The nonlinear rank-16 branch is not a faithful replacement for that reference.
- The completed cold contract timing result is 0.953× median paired speedup; synthetic actual lengths of 7,193, 14,564 and 29,315 tokens gain only about 6–7%. Quality-preserving acceleration is unestablished.

Detailed evidence: [failure analysis](failure-analysis-v2.md), [architecture audit](architecture-recovery-plan.md), [completed results](../reports/sova-kv-full-20261118-132341-7daf/RESULTS.md), [exact tokenizer suffix](../reports/sova-kv-full-20261118-132341-7daf/collected/tokenizer-audit/audit.json).

## Ready now

### Frozen reference data

[Dataset manifest and instructions](../datasets/reference-benchmarks-v1/README.md):

| Reference | Prepared data | Prospective evaluation |
|---|---|---|
| QuALITY v1.0.1 | Official train: 2,523 questions / 150 articles; dev: 2,086 / 115 | Seed 19: 100 questions from 100 distinct dev articles, 43 difficult |
| HellaSwag | Official validation: 10,042 examples | Seed 19: 1,000 examples; preserve complete endings and pinned likelihood scoring |

Source revisions, content hashes, sample IDs, per-article licensing and uncertainty are recorded. Official test files were not read. Fourteen artifact-hash checks and three preparation tests passed. No model scores exist on these newly prepared references.

QuALITY should use a declared question/answer protocol and sufficient output budget; distinguish native/mapped/source and free-generation versus constrained-choice metrics. HellaSwag must score every ending token under the pinned lm-evaluation-harness protocol and report `acc_norm`; generating an option letter is not equivalent.

### Saved-mapper handoff probe

[`kvverify/boundary_probe.py`](../kvverify/boundary_probe.py) is implemented; **nine tiny/offline tests passed**. Its `tail-boundary-v1` protocol freezes up to 16 distinct documents before model outputs and compares the same saved mapper with native suffix lengths 1, 8 and 32. It logs prompt/token/checkpoint hashes, imported/recomputed positions, raw full-vocabulary first logits, target agreement, native-to-mapped KL, option probability mass and complete cold timing. Failures remain in the ledger, with no hidden recomputation.

The probe is an API callable for a separately configured GPU worker; it does not itself download models or launch SageMaker. Its timing has no warmup/repetition protocol and must not be used as a production speed headline. The new files require a new integrated test/hash freeze before any later submission.

## Step 1 result (11 December 2026): the boundary is not the main loss

Run [`sova-kvb-probe-20261211-130700-559d`](../reports/sova-kvb-probe-20261211-130700-559d/RESULTS.md). It used ml.g5.2xlarge spot for 833 billed seconds and ran in FP32. The sample was 3 seeds × 16 distinct ContractNLI dev documents, 48 prompts. The interpretation rule was [declared before results](../reports/sova-kvb-probe-20261211-130700-559d/declared-interpretation.json).

- **Oracle:** all 144 native-cache controls (suffixes 1, 8 and 32) reproduce the full native prompt. The import plumbing is correct.
- **Mappers:** the 18 November recipe, retrained in the job from the exact saved ridge (best validation loss 0.445 at step 350, against 0.455 originally). The original step-200 weights no longer exist.
- **Effect of the suffix:** going from 1 to 8 tokens lowers native KL on 35/48 prompts (median 0.56 → 0.09 nats) and lifts option-letter mass from 0.73 to 1.00. Native-decision agreement stays at **34/48** at every suffix length.
- **Other mappers:** the surviving step-50 checkpoint recovers mass (0.06 → 0.70) but only 2 of 16 decision disagreements. The old same-head ridge is broken at every suffix.

By the declared rule, the training/deployment suffix mismatch explains format and probability mass, not the decision loss. The remaining loss is representation fidelity. Aligning the boundary is still required for a fair comparison, so steps 2–5 use one boundary everywhere: the document is mapped, its first 256 positions are native, and the target reads the whole query natively.

## Steps 2–5 result (11 December 2026): quality fails narrowly, speed passes

Run [`sova-kvb-repair-20261211-203737-5de7`](../reports/sova-kvb-repair-20261211-203737-5de7/RESULTS.md): ml.g5.2xlarge spot, 3,293 billed seconds. The bar was fixed before any dev inference: within 3 points of native on QuALITY, and a cold end-to-end TTFT speedup above 1.0×. Two earlier attempts are kept as records: [job 1](../reports/sova-kvb-repair-20261211-132552-5d0e/FAILURE.md) ran out of memory and was fixed; [job 2](../reports/sova-kvb-repair-20261211-201135-a2a0/STOPPED.md) was stopped.

| Arm (QuALITY dev-100) | Accuracy | Minus native, pp (95% CI) | Median cold TTFT | Speedup |
|---|---:|---:|---:|---:|
| native 1.7B | 59% | — | 565 ms | 1.00× |
| source-only 0.6B | 46% | −13 (−23 to −3) | 313 ms | 1.81× |
| old neural recipe | 30% | −29 (−42 to −15) | 525 ms | 1.07× |
| new all-head ridge (step 4) | 44% | −15 (−25 to −5) | 467 ms | 1.19× |
| **new mapper (steps 2+3)** | **54%** | **−5 (−12 to +2)** | **466 ms** | **1.19×** |

On the ContractNLI regression check, the new mapper scores 56.1% against 59.0% native (−2.9 pp, CI −4.9 to −0.9). The new ridge is 10.5 pp behind native.

What we learned:
- **Restored question diversity plus an aligned boundary is the largest gain.** The new mapper is +10 pp over its own ridge initializer on QuALITY and +7.6 pp on ContractNLI. It used 1,441 distinct training questions; the old recipe used only `nda-1`.
- **The stronger linear reference alone is not competitive.** The all-head ridge is no better than running the 0.6B source by itself, and predictive layer choice changed nothing.
- **Speed is capped by the pair.** The 0.6B prefill is 54% of native TTFT, so with free mapping the ceiling is about 1.5× at roughly 6.6K tokens. Mapping costs 85 ms.
- **Selection is noisy.** Lower validation answer KL tracked decisions only loosely on 58 validation questions.

### Recommended next step

Trace a quality/speed curve with no retraining before any new training. Evaluate the saved new mapper (`be60cf43…`) while moving more of the document to the native target: native prefix lengths of 256, 1K, 2K and 4K tokens. Also test a native window of the last K document tokens before the question. Measure quality and cold TTFT for each point, alongside source-only and native.

- **Sample:** use a larger set of QuALITY dev questions that this campaign has not scored, from the 2,086-question dev pool. Dev-100 is now development-grade evidence, and its ±10 pp CI cannot resolve a 3-point bar.
- **Why first:** it is evaluation-only and cheap. It shows directly whether any operating point clears −3 pp while staying above 1.0×. Each extra 1K native tokens costs about 85 ms of target prefill against the current 99 ms margin, so the curve may well be short.
- **Training changes only if no point works:**
  - Retrain with heavier answer-position weighting.
  - Use a larger validation set (several hundred questions), so checkpoint selection follows decisions rather than mean KL noise.
  - Separately, move mapping to fused bf16 to recover part of the 85 ms.
- **If the pair stays capped:** below about 1.5×, the product case needs a pair with a larger size ratio (for example 1.7B → 8B), where source prefill is a smaller share of TTFT.

## Controlled repair sequence

1. **Check the oracle, then probe the boundary.** At representative lengths, the target's own prefix cache plus suffix must reproduce its full-prompt result. Then compare current learned-cache suffix lengths 1, 8 and 32. A large recovery at 8 supports aligning the training/deployment handoff; no recovery redirects attention to representation fidelity.
2. **Restore question diversity.** Deduplicate document storage and covariance statistics, but keep each document's complete question pool for functional training/selection. Record actual question-type consumption.
3. **Align task supervision.** Use full-context answer-boundary/teacher-answer distillation with the same native suffix policy that inference will use. The vendor publicly describes task-answer distillation; our cropped next-text objective is a different experiment. Mapping only the shared document prefix and allowing the target to read the fresh query is a separate measured alternative.
4. **Establish a stronger linear reference.** Compare same-head versus all-head features, predictive layer choice and explicit regularization units. Isolate key-RMS normalization rather than changing it together with the mapper and loss.
5. **Run the frozen benchmark protocol.** Verify a sensible native baseline first. Evaluate the chosen method on the same frozen items and preserve every error. Keep current ContractNLI results as a separate regression test. Model pair, prompt, reasoning mode and scoring must be stated before comparing to published numbers.
6. **Optimize only a behavior-preserving candidate.** Profile mapper/import/kernel overhead and choose a production connector after quality passes; a faster degenerate answer is not the product target.

This ordering is intended to learn which intervention matters. It does not guarantee a positive result or justify selecting whichever benchmark looks best afterward.
