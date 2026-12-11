# Sova-Kit launch film

**Astra cut · 2:00 · Horizontal 1920 × 1080 · 30 fps · 120 BPM instrumental**

| Time | Picture and explanation |
| --- | --- |
| 00:00–00:05 | Define Sova-Kit as a toolkit for tracing an agent’s actions, testing changes, and moving between models. Preview the stages on one animated path. |
| 00:05–00:16 | Introduce the illustrative order. A customer asks for cancellation. Approval is pending. Show the premature tool call turn the open order into a cancelled order. Explain the expected action in plain words. Ask for confirmation and leave the order open. |
| 00:16–00:31 | SwitchIt groups events into one run. Join the request, agent decision, cancellation call, receipt, and resulting state by their matching IDs. Connect the aligned record ports into a single grouping spine. Mark the decision that broke the approval rule and pass the trace and reviewed correction forward. |
| 00:31–00:54 | Dream turns the reviewed correction into a proposed instruction. Fork the same case, starting state, and tool fixtures into isolated active and candidate runs. Show the candidate’s possible reply while the live agent is idle. Compare it with the active cancellation. Hold the outcome checks and operator activation gate. |
| 00:54–01:13 | The Training Runs shows the optional path for owned weights. Stage the synthetic corrections and fixtures, train a rank-8 adapter on a frozen base in the prepared SageMaker pilot, then save and reload it. Feed both versions the same held-out and regression cases. Pause on the planned report and the decision it would support. |
| 01:13–01:42 | Route the same workflow through active and candidate model branches. Use the same replay checks before a route change and carry the order and conversation context with the request. Show native KV reuse as a second demonstration with two compatible same-model workers. Show model prefill produce and store key and value state for the prefix. Each compatible worker receives a copy of the 53-token state and advances its private suffix. A different model has a separate cache scope. |
| 01:42–01:51 | Show why the workflow is more reliable. The same simulated order fails under active instructions and passes the confirmation check under the candidate. Required checks and operator review precede changes to what runs. Show the same-model fixture processing 76 cold tokens and 23 warm tokens by reusing 53 prefix tokens. |
| 01:51–01:56 | Resolve on Sova-Kit and its GitHub address. |
| 01:56–02:00 | Hold the silent credit **Made with Astra using Sova Video Harness**. |

## Evidence

- The order is an illustrative support case with the same starting state in both replays. [Project example](../README.md) · [Paired replay](../SwitchUp/docs/improvement-paths.svg)
- The trace sequence connects actions to their outcomes. [SwitchIt](../SwitchIt/README.md)
- The adapter example is a prepared pilot. [Training setup](../SwitchUp/LoRA-Route/README.md)
- The provider switch uses fixed workflow checks. KV counts come from a synthetic same-model fixture. [Migration and replay](../SwitchIt/README.md#migration-and-replay) · [Shared prefix](../optimization/sova-cache-handoff/docs/shared-prefix.svg)
