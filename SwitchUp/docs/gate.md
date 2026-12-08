# The replay gate

SwitchUp only activates a revised prompt or adapter after it has replayed a pinned suite and done better than the active version. The modules in [`SwitchUp/Gate/`](../Gate) do that replay and check. They are importable as `switchit.switchup.<module>` through the symlinks in `SwitchIt/switchit/switchup/`. SwitchIt itself does not use them: it captures traces and builds trajectories.

The modules use versioned JSON dictionaries. Invalid versions, conflicting identities, dependency cycles, incompatible runtime versions and changed workflow revisions are rejected explicitly.

## Ownership, APIs, and tests

| Responsibility | Module and public entry points | Focused tests |
| --- | --- | --- |
| Captured evidence | [`events.py`](../Gate/events.py): `normalize_event`, `events_from_calls`, `tool_pairs` | `tests.test_switchup_events` |
| Workflow specification | [`workflow_builder.py`](../Gate/workflow_builder.py): `validate_workflow`, `workflow_revision` | `tests.test_gate_specs` |
| Simulated tool state | [`tool_simulation.py`](../Gate/tool_simulation.py): `validate_tool_simulation`, `apply_tool_operation` | `tests.test_workflow_runtime` |
| Exact tool fixtures | [`switchit/fixtures.py`](../../SwitchIt/switchit/fixtures.py): `FixtureSession` | `tests.test_gate_specs` |
| Runtime adapters | [`runtime_adapters.py`](../Gate/runtime_adapters.py): `FixtureRuntime`, `ProviderRuntime`, `RuntimeRegistry`, `model_request` | `tests.test_workflow_runtime` |
| Controlled execution | [`workflow_runner.py`](../Gate/workflow_runner.py): `run_workflow` | `tests.test_workflow_runtime` |
| Independent evaluation | [`workflow_evaluation.py`](../Gate/workflow_evaluation.py): `evaluate_workflow`, `case_checks` | `tests.test_workflow_runtime` |
| Immutable recipes | [`recipes.py`](../Gate/recipes.py): `make_recipe`, `validate_recipe` | `tests.test_composer` |
| Trials | [`composer.py`](../Gate/composer.py): `validate_suite`, `evaluate_candidates`, `compare_trial` | `tests.test_composer` |
| Selection check | [`promotions.py`](../Gate/promotions.py): `validate_selection` | `tests.test_composer` |

The tests live in `SwitchIt/tests/` and run with the rest of the suite: `cd SwitchIt && python3 -m unittest discover -s tests`. The workflow and suite they use are frozen in `tests/fixtures/gate-workflow.json`.

## Workflow contract

A workflow is a reviewed specification: steps with dependencies, inputs and outputs, allowed tools and required success checks. Use `{"$ref": "inputs.account"}` to bind step arguments to case inputs. A condition is `{"path": "inputs.enabled", "equals": true}`; unknown condition inputs make the run uncertain. This is a bounded declarative format, not arbitrary executable branch code. Changing a specification changes its revision, which invalidates cases and recipes pinned to the old one. SwitchUp's `chat_workflow` writes a one-step workflow for a chat project; a multi-step workflow is written and reviewed by hand.

A suite holds cases split into train and holdout. `validate_suite` refuses a trace or session that appears on both sides, and refuses cases that change the fixed checks. Fixtures match tool name, exact arguments and occurrence within a trace. Missing, ambiguous, failed or truncated results are not manufactured.

## Runtime and evaluation contract

A runtime implements `capabilities`, `execute` and optionally `snapshot_state`. Registry entries must match their pinned identity and version, and factories build a fresh instance for each trial.

- `FixtureRuntime` executes only explicit recorded outputs and tool fixtures.
- `ProviderRuntime` uses the SwitchIt model adapters and fixture-backed tool steps. Supported recipe settings are a system prompt, allowed tools, `max_attempts` (1–3), `context_policy` (`full` or `last_user`) and `include_step_outputs`. Retry usage is accumulated.

The runner uses a fresh temporary workspace, validates artifact paths, resolves input bindings, enforces tool scope, and checks model proposals against the approved tool step before consuming fixtures. Unconsumed proposals remain uncertain. Step, time and token budgets stop later work; an in-flight provider call may exceed a soft budget, so this is not a hard billing ceiling. A temporary working directory is not an OS sandbox.

The evaluator owns checks separately from recipe selection. It supports output and usage checks plus exact ordered tool sequences, step ordering, allowed tools, captured artifacts, observed or simulated state, and reported cost. Missing state or cost evidence stays unknown. A failed, incomplete, budget-exceeded or unevaluable run cannot become a passing configuration.

## Selection

`evaluate_candidates` runs fixed checks against every case, enforces candidate and trial limits, requires independent train and holdout groups by default, and chooses among passing candidates by mean reported cost or latency. Missing measurements disqualify a candidate. This is empirical selection among supplied recipes, not proof of a globally optimal setup.

`validate_selection` re-checks an experiment before anything is activated: its fingerprint, coverage of every case, the pinned recipe identity, and recomputed evaluations. SwitchUp's workspace records activation and rollback with generation checks. Rollback restores configuration; it cannot undo external business effects. Evidence hashes detect changed artifacts but are not signed attestations against a caller with write access.

## Validation limits

The suite covers these contracts with synthetic fixtures. No live provider calls, real-agent executions, paid model runs or production tool effects are part of it. The Daydream tests in `tests.test_deep_dream` need torch, transformers and safetensors and are skipped without them.
