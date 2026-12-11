<h1 align="center">
  <img src="docs/brand/hero.svg" alt="Sova-Kit. From recorded agent work to a change you can verify and ship." width="100%">
</h1>

Sova-Kit is a toolkit for teams building agents. Inspect how an agent handled a task, verify a change against the outcomes that matter, reuse model context across workers, and make editable films that show the product in action.

## The loop

<img src="docs/brand/loop.svg" alt="The Sova-Kit loop. A run is traced by SwitchIt. SwitchUp proposes one change from a reviewed correction, replays the active and proposed versions on the same pinned cases, and you activate it. The next run carries the new version." width="100%">

A change has to earn its place. It must repair a failure you observed and pass every required check, on cases that were pinned before the change was written. You decide when it goes live, and `api.rollback_update` takes it back.

## Modules

<a href="SwitchIt/README.md"><img src="SwitchIt/docs/banner.svg" alt="SwitchIt. Follow an agent run from the request to its outcome." width="100%"></a>

**Use it when** you need to understand an agent run or prepare to switch providers. **You get** a trace with the request, model and tool steps, and the outcomes the source can verify. [SwitchIt guide](SwitchIt/README.md)

<a href="SwitchUp/README.md"><img src="SwitchUp/docs/banner.svg" alt="SwitchUp. Replay a change on the same cases before it ships." width="100%"></a>

**Use it when** you have a failed decision and a reviewed correction to try. **You get** a comparison on fixed cases, versioned instruction changes, and a separate LoRA training pilot. [SwitchUp guide](SwitchUp/README.md)

<a href="video-harness/README.md"><img src="video-harness/docs/banner.svg" alt="Video Harness. Editable product films, built with your agent." width="100%"></a>

**Use it when** you need to show a real workflow for a launch, onboarding, or a design review. **You get** an editable film project, a local preview, and an MP4 export. [Video Harness guide](video-harness/README.md)

<a href="optimization/sova-cache-handoff/README.md"><img src="optimization/sova-cache-handoff/docs/banner.svg" alt="Cache Handoff. Reuse the context your workers share." width="100%"></a>

**Use it when** workers using the same model start from a common block of context. **You get** native KV state that the engine can copy and reuse for a matching token prefix. [Cache Handoff guide](optimization/sova-cache-handoff/README.md)

**Prefix Stabilizer** puts the stable parts of a chat request first and moves timestamps, git status and other changing lines to the end, so prefix caches can reuse more. [Prefix Stabilizer guide](optimization/sova-prefix-stabilizer/README.md)

## Try it

These need Python 3.10 or later and no other packages. Run them from the kit root.

```sh
python -m pip install ./SwitchIt
```

SwitchIt and SwitchUp are a Python library with no command line; coding agents call `switchit.api`, and a UI will build on the same functions. This runs the whole SwitchIt pipeline offline on synthetic data:

```python
from switchit import api

result = api.run_pipeline(demo=True, state_dir="/tmp/switchit-demo")
print(result["report"]["html"])
```

[API reference](SwitchIt/docs/api-reference.md) · [From the old commands](SwitchIt/docs/api-migration.md)

```sh
python -m pip install ./optimization/sova-cache-handoff
python -m sova_cache_handoff.demo
```

The cache demo runs offline on synthetic data and processes 76 tokens cold. With a shared prefix of 53 tokens it processes the remaining 23.

Video Harness needs Node.js 22 or later. Its guide goes from `vh init` to an MP4. [Video Harness setup](video-harness/README.md#install-and-try)

## From a trace to an improvement

If a support agent cancels an order before checking approval, use SwitchIt to find the request, the cancellation call, and its effect. Give SwitchUp the reviewed correction and compare the active and proposed instructions on the same cases. After verifying the change, use Video Harness to show the approval step in a product walkthrough. [Trace guide](SwitchIt/Traces/README.md) · [Improvement guide](SwitchUp/docs/switchup.md) · [Film workflow](video-harness/README.md)

## Where it stands

| Part | State |
| --- | --- |
| SwitchIt | Version 0.3.0. The core runs on the Python standard library alone. |
| SwitchUp, instruction changes | Works locally: prepare a round, propose, replay, activate and roll back. |
| SwitchUp, weight changes | The training code and launch bundle are in the kit. Daydream, a laptop rehearsal with a small random model, passes. No GPU training run has happened yet. [Deep Dream setup](SwitchUp/LoRA-Route/README.md#deep-dream-from-traces) |
| Video Harness | Early developer release. There is no hosted service. |
| Cache Handoff | Developer preview. It runs inside one Python process, and the offline demo uses synthetic state. |

## Data directory

SwitchIt and SwitchUp store generated data in the sibling `Sova-Kit-data/` directory. `traces/` holds the recorded evidence and audits. `runs/sagemaker/` holds the input bundle for each training job. `workspace/` holds local captures and improvement rounds. Set `SOVA_KIT_DATA_DIR` to use a different data root.

## Architecture

![Sova-Kit architecture showing how captured events become reviewed evidence, how SwitchUp replays a change, and where trace and run data are stored.](docs/sova-kit-modules.svg)
