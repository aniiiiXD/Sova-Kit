<h1><img src="docs/banner.svg" alt="SwitchUp" width="100%"></h1>

SwitchUp is Sova-Kit's improvement module. Start with a reviewed correction, then compare the active and proposed behavior on the same cases. An instruction change becomes eligible for activation after it repairs an observed failure and passes every required check. [SwitchUp guide](docs/switchup.md)

![SwitchUp replays one illustrative order case with identical starting state, compares the resulting order states, and shows the activation checks and LoRA pilot.](docs/improvement-paths.svg)

[Connected runtime architecture](docs/switchup-architecture.svg)

## Use cases

- **Make a support agent ask for approval.** Use the original cancellation trace to explain the error. Replay the active and proposed instructions on confirmed and unconfirmed requests. Check the agent's decision and the resulting order state. [Replay guide](docs/switchup.md#replay-tool-effects)
- **Train from hindsight.** Deep Dream turns recorded outcomes into practice cases, distills them into a small adapter, and replays the candidate against the cycle-start weights. The SageMaker bundle stages the training inputs separately from the fixed evaluation cases and saves the adapter and report to S3 when run. [Deep Dream](LoRA-Route/README.md#deep-dream-from-traces)

## Inside SwitchUp

| Folder | Files and responsibility |
| --- | --- |
| [Loop](Loop/) | Project state, CLI handlers, review rounds, and release history |
| [Dream](Dream/) | Proposes instruction changes from evidence and compares them with the active version |
| [Retraining](Retraining/) | On-policy distillation, supervised pilot, and paired replay of weight changes |
| [LoRA Route](LoRA-Route/README.md) | SageMaker bundle preparation and S3 artifacts for both training paths |

SwitchIt collects traces into `Sova-Kit-data/traces/`. The task state tracks the work to turn them into verified corrections and fresh evaluation cases. Live adapter serving is pending. [Traces](../SwitchIt/Traces/README.md) · [Python API](../SwitchIt/docs/python-modules.md) · [Task state](TASK_STATE.md)
