# Repair job 2: stopped by the agent at distillation step 73 (no dev results)

Job `sova-kvb-repair-20261211-201135-a2a0`: ml.g5.2xlarge, managed spot, us-east-1. Before starting, it waited 11 minutes for spot capacity (not billed). It was **stopped deliberately at distillation step 73 of 400** because the agent session had to end and the rules allowed no job of ours to be left InProgress. **665 billable seconds**, about $0.28 at the on-demand rate. It produced no QuALITY dev or ContractNLI inference and no timing.

It confirms the out-of-memory fix from 4a47b7b. Distillation ran with a peak of 11.7 GB of GPU memory; job 1 crashed at 22 GB.

The ridge selection reproduced job 1 exactly: α 0.001, mean answer KL 2.43, 44/58 native agreement.

Validation at distillation step 50 (58 held-out QuALITY-train questions):
- mean answer KL 1.276, down from 2.430 at step 0 (the ridge);
- median answer KL 0.654, up from 0.267;
- native decision agreement 39/58, down from 44/58;
- accuracy 23/58, down from 24/58.

This is an early, single checkpoint. Lower mean KL has not yet improved decisions. Selection uses the declared rule, lowest mean KL, which would pick step 50 here. That is reported, not changed.
