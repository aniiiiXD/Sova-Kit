# Step 1: oracle and saved-mapper boundary probe (track B)

Job `sova-kvb-probe-20261211-130700-559d`: SageMaker training job, ml.g5.2xlarge, managed spot, us-east-1. Completed. **833 billable seconds**, about $0.35 at the $1.515/h on-demand rate (spot billing is lower). Protocol `tail-boundary-v1` ([kvverify/boundary_probe.py](../../kvverify/boundary_probe.py)), run in FP32 with TF32 off. Sample: three seeds (19, 20, 21), each drawing 16 distinct ContractNLI dev documents with one question per document, so 48 prompts. Every arm used the same prompts. The interpretation rule was written before results ([declared-interpretation.json](declared-interpretation.json)).

## Mappers probed

- **old_neural_repro:** the 18 November recipe, retrained in this job in FP16 from the exact saved ridge initializer. The recipe is nda-1 questions only, with 8-token tail windows. It ran 400 updates; validation selected step 350 at objective 0.4452. The original run selected step 200 at 0.4550. Weights SHA-256 `19884cba…a588`. The original step-200 weights no longer exist: the us-east-2 `kv-transfer/` S3 prefix is empty.
- **old_neural_saved:** the only surviving saved neural checkpoint of that recipe, step 50 of the failed run `131018-22a9` (`f975a635…`).
- **old_ridge:** the exact saved same-head ridge from the 18 November run (`ba033921…`, identical hash to the completed run's ridge).

## Oracle

All **144/144** native-cache controls match the full native prompt. These are the target's own prefix cache followed by suffixes of 1, 8 and 32 tokens, all with the same top token, and every KL ≤ 0.01. No mapped arm was blocked. The import, RoPE and position plumbing is correct at real contract lengths.

## Boundary probe

Native target: 27/48 correct.

| Mapper | Target suffix | Correct | Native decision agreement | Native first-token agreement | Median native KL (nats) | Median option mass |
|---|---:|---:|---:|---:|---:|---:|
| old_neural_repro | 1 | 22/48 | 34/48 | 31/48 | 0.558 | 0.728 |
| old_neural_repro | 8 | 22/48 | 34/48 | 34/48 | 0.091 | 0.997 |
| old_neural_repro | 32 | 22/48 | 34/48 | 34/48 | 0.071 | 0.992 |
| old_neural_saved | 1 | 29/48 | 32/48 | 5/48 | 3.628 | 0.059 |
| old_neural_saved | 8 | 22/48 | 34/48 | 32/48 | 0.620 | 0.700 |
| old_neural_saved | 32 | 18/48 | 30/48 | 19/48 | 1.729 | 0.379 |
| old_ridge | 1 | 21/48 | 14/48 | 0/48 | 9.511 | 0.001 |
| old_ridge | 8 | 21/48 | 14/48 | 0/48 | 13.926 | 0.000 |
| old_ridge | 32 | 21/48 | 14/48 | 0/48 | 10.926 | 0.001 |

Paired over the 48 prompts, suffix 8 has lower KL than suffix 1 on 35/48 prompts for the reproduction, 42/48 for the saved step-50 checkpoint, and 2/48 for the ridge.

## Verdict against the declared rule

The suffix mismatch does **not** explain much of the decision loss.

- Criterion (a) holds for both neural mappers: suffix 8 lowers KL on at least two thirds of pairs.
- Criterion (b) fails: suffix 8 recovers none of the reproduction's native-agreement gap (14 disagreements at suffix 1, 8 and 32) and 2 of 16 for the step-50 checkpoint.

What the mismatch does explain is **format/probability mass**. At suffix 1 the under-trained checkpoint puts 6% of its probability on option letters and its first token rarely matches native. With the 8 template tokens it saw in training, mass returns to 70% and first-token agreement to 32/48. The fully trained reproduction already matches the native distribution closely in KL (median 0.09 at suffix 8). Yet it still picks a different option than the native target on 14/48 prompts, and those disagreements do not move with the boundary. The remaining loss is **representation fidelity**, not the handoff boundary. The ridge is broken at every suffix (option mass about 0), so extra native tokens alone do not rescue a bad cache.

Caveat: this is 48 prompts. The decision counts are small, and accuracy differences of a few prompts are noise. The KL/agreement pattern is the informative part.
