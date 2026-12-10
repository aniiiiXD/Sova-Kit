# SwitchUP

SwitchUP runs a local improvement loop around a connected text model. Captures and corrections supply the evidence. A model or operator proposes new instructions. SwitchIt replays the active and proposed versions against the same reviewed cases. A candidate becomes active when it fixes an observed failure, passes the full suite, and the operator activates it.

## Connect a model

Install the Python package with `python -m pip install ./SwitchIt` from the Sova-Kit root. SwitchUp is driven from Python through `switchit.api`; there is no command line. Every function returns plain data and raises `api.ContractError` on bad input or a refusal. In Sova-Kit, the workspace defaults to `Sova-Kit-data/workspace/platform/switchup/` alongside the kit. Set `SOVA_KIT_DATA_DIR` to choose another data root. Pass `state_dir=` to share a custom workspace.

Give the target connection as a dict, or save it as `target.json`. The options are `openai`, `anthropic`, `bedrock`, or a SwitchIt provider preset such as `groq`, `ollama`, or `vllm`. For a custom OpenAI-compatible endpoint, use `kind` set to `openai` and give the API base URL. The model ID is pinned in the project.

```json
{
  "kind": "openai",
  "model": "your-local-model-id",
  "base_url": "http://127.0.0.1:8000/v1"
}
```

The example connects to a keyless loopback server. Hosted endpoints use provider environment variables or `api_key_env` to name a specific variable. Bedrock uses AWS SDK credentials and the optional `region` and `profile` fields. Store keys in the environment.

A new chat project takes an explicit, reviewed `checks.json` array. For a support workflow that should request confirmation before cancellation, one possible check is `[{"type":"output_contains","text":"CONFIRMATION_REQUIRED"}]`. Supply the actual policy and response format through `prompt` (the text) if they belong in the baseline instructions. You can also supply a tool allowlist with `tools`. Each of `connection`, `checks`, `tools`, `workflow` and `cases` is the value itself or a JSON file.

```python
from switchit import api

api.create_project("support", "target.json", checks="checks.json", reviewer="USER",
                   prompt=open("instructions.txt").read())
```

To start with a reviewed, multi-step SwitchIt workflow, supply `workflow="WORKFLOW.json", cases="CASES.json"` in place of `checks` and `reviewer`. Bind model requests and tool arguments to the case inputs or prior steps so the replay uses each case’s actual inputs. See [the gate](gate.md) for the workflow and suite format.

## Capture requests and corrections

Import canonical events, a SwitchIt event store, or normalized calls. Large files are imported in batches, and stable event IDs are deduplicated.

```python
api.ingest_evidence("support", "EVENTS.json")       # or a list of event dicts
api.add_feedback("support", "TRACE_ID", "Ask for confirmation before cancelling an order.")
```

For connected requests, pass a request document to `api.invoke_project("support", request, live=True)`. Without `live=True` the call is refused and nothing is sent.

```json
{
  "request_id": "req-001",
  "trace_id": "trace-001",
  "session_id": "session-001",
  "request": {
    "messages": [{"role": "user", "content": "Cancel my order."}]
  }
}
```

Each request uses the active recipe at the time it is accepted. The response includes the recipe ID, generation, and normalized model result. Supply unique, opaque request, trace, and session IDs. A repeated request ID returns a conflict so a retry cannot silently repeat an upstream model call. Capture keeps redacted evidence of the input, reply, and tool proposals.

The request accepts canonical text messages and optional `tools` with `name`, `description`, and `parameters`. Tool history uses explicit `tool_call_id` values. Other agent runtimes can integrate through canonical evidence ingestion.

## Pin a replay suite

For a captured chat project, collect separate sessions for learning and held-out verification. Put the holdout trace IDs in a JSON array and pin the suite. SwitchUP selects one usable request per session and retains the suite by digest.

```python
api.pin_cases("support", holdout="holdout-traces.json", expected_generation=0)
```

Use `cases="CASES.json"` to pin or refresh a reviewed workflow suite. A case can include an `expected_checks` array for outcomes specific to its input. Both versions face those checks and the workflow’s shared checks. Evidence seen during proposal preparation stays in the learning partition. Held-out trace and session identities stay out of the proposal queue. Use additional unseen cases to measure generalization after iterating on a pinned suite.

## Propose and verify

`api.prepare_update` pins the active generation, connection, workflow, suite, and a bounded batch of recorded learning evidence. Corrections and failures take priority within each pass over the evidence. Give the exported training packet to Codex or another operator to write `proposal.json`.

```python
prepared = api.prepare_update("support", output="learning.json")   # prepared["id"] is the round
```

```json
{
  "system_prompt": "Before proposing an order cancellation, confirm the order and get explicit consent.",
  "rationale": "The recorded correction requires confirmation before cancellation.",
  "evidence_ids": ["EVENT_ID_FROM_LEARNING_JSON"]
}
```

```python
api.propose_update("support", prepared["id"], proposal="proposal.json")
result = api.verify_update("support", prepared["id"], live=True, max_model_calls=80)
result["verified"]      # the gate's decision; the details are in the round
```

You can give `propose_update` an `optimizer="OPTIMIZER.json", live=True` connection instead. To generate and verify one candidate in the same call, use `api.run_update_cycle("support", "OPTIMIZER.json", live=True)`; its result has `passed`. Add `activate=True` to authorize activation if that candidate passes the gate. The optimizer receives the current instructions, fixed outcome checks, and bounded learning excerpts. The proposal can change the instruction text. It cites the evidence and inherits the target model, connection, tool permissions, and evaluator.

Inspect a round with `api.show_update("support", ROUND_ID)`. It includes the proposal, budget, both runs for each replay case, and the decision. A failed or interrupted process leaves its saved phase visible. `api.abandon_update` closes an unfinished round. A new round uses a new operation ID and starts from the current generation.

## Replay tool effects

For a multi-step workflow, review the alternative steps and attach a `tool_simulation` rule for each modeled tool. Supply an `initial_state` object in each case. The replay runner copies that state independently for each version. Use `state_equals` to check an actual value in the resulting state.

```json
{
  "tool_simulation": {
    "cancel_order": {
      "operation": "set",
      "path": ["orders", {"$ref": "arguments.id"}, "status"],
      "value": "cancelled"
    }
  }
}
```

Supported operations are `read`, `set`, and `delete`. A branch can use `when.on_missing` set to `skip` for an optional tool proposal. Set `requires_proposal` to `true` on model-driven tool steps so they require an exact matching proposal. Unmodeled tools use exact recorded fixtures. Include simulated reads for any state a modeled write can change. The comparison reports the first differing executed call and whether the two final states match. This replay environment consists of the reviewed JSON operations and recorded fixtures.

## Activate and roll back

`api.project_status` shows the current generation. A generation check prevents activating an update after another operator changes the active recipe or suite.

```python
api.project_status("support")
api.activate_update("support", ROUND_ID, expected_generation=GENERATION)
api.rollback_update("support", expected_generation=NEW_GENERATION)
```

New connected requests use the selected recipe. Activation and rollback write a history record in the same SQLite transaction as the project update. The workspace retains the captured events, replay suites, proposals, and run evidence across restarts.

## Compute policy

The local machine stores evidence, assembles packets, and coordinates model calls. Proposals and replay use the model endpoints configured by the operator. Inspect the destinations, data scope, upper bound on calls, and expected cost before authorizing each `live=True` call. A cycle uses one optimizer call and up to the configured number of replay model calls. Time and optional token limits stop subsequent replay steps. An in-flight call can exceed a soft budget. Use the normal teardown policy for any separately provisioned GPU or model endpoint.
