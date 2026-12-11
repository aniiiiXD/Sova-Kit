# Repair job 1: CUDA out of memory in the first distillation steps (kept as a failure)

Job `sova-kvb-repair-20261211-132552-5d0e`: ml.g5.2xlarge, managed spot, us-east-1. **Failed after 451 billable seconds**, about $0.19 at the on-demand rate. FailureReason: `AlgorithmError: , exit code: 1`. The CloudWatch log ends in `torch.OutOfMemoryError: CUDA out of memory` (22.06 GiB card; 19.81 GiB allocated by PyTorch). The error was raised inside `doc_repair.train_step` → target `forward` with grad, while cache rows were being concatenated.

What finished before the crash:
- The declared protocol was written.
- 30 held-out QuALITY-train articles were split off for validation (58 questions).
- Ridge moments were collected on 120 training articles.
- All three α candidates were solved and scored.
- The ridge was saved.

**Ridge selection (validation only; no dev item was touched):**

| α | Layers moved from aligned | Held-out K/V error (aligned → selected) | Mean answer KL | Median answer KL | Native agreement | Accuracy |
|---:|---:|---|---:|---:|---:|---:|
| 0.001 (selected) | 2 | 0.6281 → 0.6271 | 2.430 | 0.267 | 44/58 | 24/58 |
| 0.01 | 2 | 0.6412 → 0.6402 | 2.612 | 0.424 | 44/58 | 24/58 |
| 0.1 | 4 | 0.6869 → 0.6812 | 3.184 | 0.484 | 41/58 | 23/58 |

An aligned-only ablation at α 0.001 gave the same result (mean KL 2.427, agreement 44/58). Predictive layer choice changes almost nothing for this pair.

Three distillation updates completed before the out-of-memory error.

**Cause:** the backward pass in one step held the graph for the whole mapping: 28 layers of FP32 un-rotate, affine and re-rotate intermediates over about 8K positions. It also held graphs for four question forwards. In addition, the base models were not explicitly frozen, so the backward pass also allocated gradients for the 1.7B target.

**Fix (commit after 172ff2d):**
- `doc_repair.accumulate_gradient` computes the exact same gradient in two stages. Stage 1 maps without grad, runs a forward/backward for each question against the cache rows as leaf tensors, and accumulates the row gradients. Stage 2 recomputes the mapping one layer at a time and backpropagates the stored row gradients into the mapper.
- Both base models are frozen.
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is set.
- A tiny-model test checks that the staged gradient equals the one-graph gradient (rtol 1e-4).
