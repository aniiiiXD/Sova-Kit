# Examples

Everything in this folder is **synthetic**: invented retail-support traces
written for this repository so the harness can be exercised end to end without
any real data, external credentials, or network access. Nothing here is
derived from any assessment or third-party dataset.

| File | What it is | Importer |
|---|---|---|
| `traces.jsonl` | 16 calls across 6 traces / 3 workflows, mixed usage provenance (`source_reported`, `estimated`, `unknown`), one failed call, one message with a fake email + phone so redaction is visible | `jsonl=[...]` |
| `otlp_traces.json` | OTLP JSON with two `gen_ai` LLM spans and one plain HTTP span (the importer must skip the non-LLM span) | `otlp=[...]` |
| `langfuse_export.json` | Langfuse-style export: two GENERATION observations (one ERROR level) on one trace | `langfuse=[...]` |
| `app_config.json` | The app-configuration input: system prompt, three tool schemas, current provider options | `app_config=` |

## Try them

```python
from switchit import api

state = "/tmp/switchit-example"
api.import_sessions(jsonl=["examples/traces.jsonl"], app_config="examples/app_config.json", state_dir=state)
api.map_workflows(state_dir=state)
api.select_cases(state_dir=state)
api.replay_cases(state_dir=state)          # offline: recorded baseline vs mock target
api.write_report(state_dir=state)["html"]  # /tmp/switchit-example/run/report.html
```

Or the one-call version:

```python
api.run_pipeline(jsonl=["examples/traces.jsonl"], app_config="examples/app_config.json", state_dir=state)
```

The other importers work the same way: add `otlp=["examples/otlp_traces.json"]`
and/or `langfuse=["examples/langfuse_export.json"]` to the `import_sessions` call.

Live providers are covered in the top-level README; they require `remote=True`
and an environment key, and are never exercised by these examples.
