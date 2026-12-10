<h1><img src="docs/banner.svg" alt="SwitchUp" width="100%"></h1>

SwitchUp is Sova-Kit's improvement module. Start with a reviewed correction, then compare the active and proposed behavior on the same cases. An instruction change becomes eligible for activation after it repairs an observed failure and passes every required check. [SwitchUp guide](docs/switchup.md)

![SwitchUp replays one illustrative order case with identical starting state, compares the resulting order states, and shows the activation checks and LoRA pilot.](docs/improvement-paths.svg)

[Connected runtime architecture](docs/switchup-architecture.svg)

## Use cases

- **Make a support agent ask for approval.** Use the original cancellation trace to explain the error. Replay the active and proposed instructions on confirmed and unconfirmed requests. Check the agent's decision and the resulting order state. [Replay guide](docs/switchup.md#replay-tool-effects)
- **Train from hindsight.** Deep Dream turns recorded outcomes into practice cases, distills them into a small adapter, and replays the candidate against the cycle-start weights. The SageMaker bundle stages the training inputs separately from the fixed evaluation cases and saves the adapter and report to S3 when run. [Deep Dream](LoRA-Route/README.md#deep-dream-from-traces)

## Use it from Python

SwitchUp has no command line. Call it through `switchit.api` (every function: [API reference](../SwitchIt/docs/api-reference.md)):

```python
from switchit import api

api.create_project("support", {"kind": "openai", "model": "MODEL", "base_url": "http://127.0.0.1:8000/v1"},
                   checks=[{"type": "output_contains", "text": "CONFIRMATION_REQUIRED"}], reviewer="you")
api.ingest_evidence("support", "events.json")
api.add_feedback("support", "TRACE_ID", "Ask for confirmation before cancelling an order.")
api.pin_cases("support", holdout=["HOLDOUT_TRACE_ID"], expected_generation=0)
cycle = api.run_update_cycle("support", "optimizer.json", live=True)   # calls models only with live=True
if cycle["passed"]:
    api.activate_update("support", cycle["id"], expected_generation=cycle["generation"])
```

## Inside SwitchUp

| Folder | Files and responsibility |
| --- | --- |
| [Loop](Loop/) | Project state, review rounds, and release history; driven through `switchit.api` |
| [Dream](Dream/) | Proposes instruction changes from evidence and compares them with the active version |
| [Retraining](Retraining/) | On-policy distillation, supervised pilot, and paired replay of weight changes |
| [LoRA Route](LoRA-Route/README.md) | SageMaker bundle preparation and S3 artifacts for both training paths |

SwitchIt collects traces into `Sova-Kit-data/traces/`. The task state tracks the work to turn them into verified corrections and fresh evaluation cases. Live adapter serving is pending. [Traces](../SwitchIt/Traces/README.md) · [Python API](../SwitchIt/docs/api-reference.md) · [Task state](TASK_STATE.md)
