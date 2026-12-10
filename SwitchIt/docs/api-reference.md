# API reference

Generated from the docstrings in [switchit/api.py](../switchit/api.py); `tests/test_api.py` checks it is current.
How the old commands map to these functions: [api-migration.md](api-migration.md).

```python
from switchit import api
```

## Rules every function keeps

- Arguments are keyword arguments with defaults; `state_dir` defaults to the kit's workspace folder
  (`Sova-Kit-data/workspace`, else `.switchit`).
- Results are plain data (dicts and lists). Nothing is printed and nothing calls `sys.exit`.
- Errors are exceptions: `NotReadyError` when an earlier step has not run, `ContractError` (a
  `ValueError`) for bad input or a refusal, `RemoteDisabledError` (a `ProviderError`) when a live model
  would be contacted without `remote=True`.
- Nothing reaches the network or spends money unless the caller opts in: `remote=True` (or `live=True`
  for SwitchUp and the relay's routing), and spend caps such as `max_usd` where a call costs money.
  Keys come from the environment only; no function takes a credential.
- Long calls (replays, comparisons, whole tasks, teacher data, best-of-N, evaluations, re-checks, the
  Verifier, SwitchUp verification) take `should_stop`, a callable checked between cases; when it returns
  True the call raises `Stopped`. Each docstring says what is kept, and most resume when called again.

## Errors

### `NotReadyError(FileNotFoundError)`

A step that must run first has not: its output is missing from the state folder.

### `ContractError(ValueError)`

An artifact is invalid or incompatible; do not silently reinterpret it.

### `ProviderError(Exception)`

Raised for any provider-side failure, including configuration gaps.

### `RemoteDisabledError(ProviderError)`

Raised when a live adapter is used without the explicit remote opt-in.

### `Stopped(BaseException)`

A long call stopped because its `should_stop()` returned True, between two cases.

What finished before it is kept as that function says (most resume where they stopped when called again).
It derives from BaseException, like KeyboardInterrupt, so no `except Exception` inside a step can swallow it.

## Capture and sort

### `import_sessions`

```python
import_sessions(*, state_dir=None, agents=None, jsonl=(), otlp=(), langfuse=(), parquet=(), app_config=None, demo: bool = False) -> dict
```

Import and normalize calls into the canonical store (`<state_dir>/store.db`), redacting at import.

`agents` names coding-agent sessions to read: a dict `{"codex": "~/.codex/sessions"}`, or a list of
`"AGENT=PATH"` strings or `(agent, path)` pairs (to give one agent several folders). SwitchIt never
searches for sessions itself. `jsonl`, `otlp`, `langfuse` and `parquet` are lists of export files
(parquet needs pyarrow). `app_config` is an app configuration dict or JSON file (prompts, tool
definitions); `demo=True` adds the bundled synthetic demo dataset. Reads local files only.

Returns {"store": path, "totals": {...}, "sources": [...], "notes": [...]}.

### `build_trajectories`

```python
build_trajectories(*, state_dir=None, holdout: float = 0.2, seed: str = switchit, only=None, out_dir=None, prices=None, job_types: bool = True) -> dict
```

Order each session's calls into a trajectory and split them into train and holdout.

Writes train.jsonl, holdout.jsonl, set_aside.json and summary.json to `out_dir` (default
`<state_dir>/trajectories`). With `job_types` (default), Roost groups the trajectories into kinds of
work (clans) saved in `<state_dir>/taxonomy.json`, with cost and outcomes per kind, and the split is
balanced by kind. `only` limits to some agents or importers. `prices` (dict or JSON file, dollars per
million tokens) adds dollar costs; without it cost is in tokens only.

Returns {"out_dir", "taxonomy", "summary"}.

### `list_job_types`

```python
list_job_types(*, state_dir=None) -> dict
```

The kinds of work (clans) Roost found: each group's name, size, agents and tools, and the cost and
outcome signals per kind (medians per task; signals, not verdicts).

Rename a kind by editing its name in taxonomy.json (the same name merges two groups).
Returns {"taxonomy": path, "groups": [...], "categories": {...}}.

### `profile`

```python
profile(*, state_dir=None) -> dict
```

Dig through the store: system prompts, tool inventory with inferred schemas, provider mix, errors.

Writes `<state_dir>/profile.json` and an editable `app_config.inferred.json`.
Returns {"profile", "app_config_inferred", "paths"}.

### `map_workflows`

```python
map_workflows(*, state_dir=None, threshold: float = 0.34, keep_edits: bool = False) -> dict
```

Provisionally group traces into workflows; writes `<state_dir>/workflows.json`.

Labels are triage aids, not measured accuracy. With `keep_edits`, workflows you marked
`"edited": true` in the previous map are kept. Returns {"path", "workflows", "unassigned_trace_ids"}.

### `select_cases`

```python
select_cases(*, state_dir=None, max_cases: int = 24) -> dict
```

Select representative replay cases with default checks; writes `<state_dir>/cases.json`.

Default checks are starting points: edit cases.json to define real success checks.
Returns {"path", "cases"}.

### `replay_cases`

```python
replay_cases(*, state_dir=None, target: str = mock, target_model=None, base_url=None, mock_mode: str = mirror, mock_text=None, timeout: int = 60, remote: bool = False, chain: bool = False, run_dir=None, fresh: bool = False, should_stop=None) -> dict
```

Replay the cases in cases.json through the recorded history (baseline) and a target adapter.

`target` is "mock" (offline, default), "openai", "anthropic", "bedrock", a preset (grok, groq, deepseek,
mistral, openrouter, together, fireworks, ollama, vllm), or "endpoint:NAME" (see `register_endpoint`).
Any live target needs `remote=True`; keys come from the environment. `chain=True` continues the
target's tool proposals with recorded tool fixtures, so checks see the workflow's final answer
offline; no real business tool is run. Resumes from the run folder's checkpoint unless `fresh`.

Returns {"results": path, "run_dir", "verdicts": {verdict: count}}.

`should_stop()` is checked between cases: True raises `Stopped`; finished cases stay checkpointed, and the same call resumes.

### `write_report`

```python
write_report(*, state_dir=None, run_dir=None) -> dict
```

Compare the replay results and write the JSON and HTML migration report into the run folder.

Returns {"html", "json", "verdicts", "prioritized_fixes"}.

### `run_pipeline`

```python
run_pipeline(*, state_dir=None, demo: bool = False, agents=None, jsonl=(), otlp=(), langfuse=(), parquet=(), app_config=None, threshold: float = 0.34, max_cases: int = 24, target: str = mock, target_model=None, base_url=None, mock_mode: str = mirror, mock_text=None, timeout: int = 60, remote: bool = False, chain: bool = False, run_dir=None, fresh: bool = False, should_stop=None) -> dict
```

The whole replay check in one call: import, map, cases, replay, report. Offline unless `remote=True`.

`run_pipeline(demo=True, state_dir="/tmp/switchit-demo")` is the offline smoke test on synthetic data.
Returns {"import", "workflows", "cases", "replay", "report"}.

`should_stop()` is checked between cases: True raises `Stopped`; passed to `replay_cases`.

## Tests and the bar

### `make_tests`

```python
make_tests(*, state_dir=None, holdout_path=None, max_cases: int = None, seed: str = switchit, max_context_chars: int = None, only=None) -> dict
```

Cut each kind of work's holdout trajectories into a fixed test of decision points (the drills).

Writes `<state_dir>/bench/` with one tests file per kind and index.json. `only` limits to some kinds.
Returns the index: {"categories": {name: {"cases", "tool_cases", "text_cases", "file"}}, ...}.

### `draft_bar`

```python
draft_bar(*, state_dir=None) -> dict
```

Draft the bar (what a model must meet per kind of work) from the profile, keeping rules you reviewed.

A draft routes nothing; approve each rule with `approve_bar`. Writes `<state_dir>/bar.json`.
Returns {"path", "bar", "kept_reviewed"}.

### `approve_bar`

```python
approve_bar(category: str, *, state_dir=None, min_score=None, max_cost_usd=None, max_cost_ratio=None, max_gap=None, min_cases=None, min_success=None, max_success_gap=None) -> dict
```

Mark a kind's rule in the bar as yours (reviewed), optionally setting its limits.

`min_score` (0-1), `max_cost_usd` per test case, `max_cost_ratio` against the recorded model,
`max_gap` below the reference model, `min_cases`; for whole tasks `min_success` and
`max_success_gap` (0-1, need a calibrated judge). Only a reviewed rule lets a model be promoted.
Returns {"path", "category", "rule"}.

### `show_bar`

```python
show_bar(*, state_dir=None) -> dict
```

The bar as it stands: each kind's resolved rule and whether you reviewed it.
Returns {"path", "rules": {category: rule}}.

## Compare models

### `compare_models`

```python
compare_models(candidates, *, state_dir=None, reference=None, categories=None, prices=None, remote: bool = False, fresh: bool = False, max_cases: int = None, timeout: int = None, base_url=None, progress=None, should_stop=None) -> dict
```

Run candidate models on each kind's tests (one decision point each) and judge them against the bar.

`candidates` are specs, `KIND` or `KIND:MODEL` (e.g. "mock:mirror", "openai:MODEL", "groq",
"endpoint:NAME"). `reference` is the model used now, re-run on the same tests as the ceiling: without
it a bar with `max_gap` fails every candidate. Live models need `remote=True` (keys from the
environment); without it only mock candidates run. `prices` (dict or JSON file) prices the calls.
Resumes earlier cases unless `fresh`. `progress(candidate_id, done, total)` is called as cases finish.

Returns {"categories": {name: results}, "judged": bool, "notes": [...]}; each results dict has the
rows per candidate, the verdicts and the `pick` (the cheapest that passed).

`should_stop()` is checked between cases: True raises `Stopped`; finished cases stay stored, and the same call resumes.

### `run_whole_tasks`

```python
run_whole_tasks(candidates, *, state_dir=None, reference=None, categories=None, judge: str = rules, prices=None, remote: bool = False, max_tasks: int = None, rejudge: bool = False, fresh: bool = False, holdout_path=None, seed: str = switchit, timeout: int = None, base_url=None, verifier: str = replay, sandbox=None, progress=None, should_stop=None) -> dict
```

Candidates (and the reference) run whole held-out tasks; a judge decides whether each finished.

`judge` is "rules" (offline, default) or a model spec such as "fireworks:MODEL" (needs `remote=True`).
`verifier="sandbox"` runs the candidate's tool calls for real in a temp copy of the task's repo and checks
the recorded tests; `sandbox` holds `sandbox_options()` arguments (an `image` for docker, or
`allow_host=True`; without either, shell commands are refused). `rejudge=True` judges the stored
rollouts again and contacts no candidate. The numbers are carried into the comparison rows for
`promote_route`.

Returns {"categories": {name: {"results", "results_file", "verifier", "pushed_to"}}, "notes": [...]}.

`should_stop()` is checked between cases: True raises `Stopped`; finished rollouts stay stored, and the same call resumes.

### `judge_rollouts`

```python
judge_rollouts(candidates, *, state_dir=None, reference=None, categories=None, judge: str = rules, prices=None, remote: bool = False, timeout: int = None, holdout_path=None, seed: str = switchit, max_tasks: int = None) -> dict
```

Judge the stored whole-task rollouts again (e.g. with a new `judge`); no candidate is contacted.

Only a model judge (`judge="KIND:MODEL"`) needs `remote=True`. `prices` (dict or JSON file) prices the
stored runs in the table, as in `run_whole_tasks`. Same result as `run_whole_tasks`.

### `calibrate_judge`

```python
calibrate_judge(labels, *, state_dir=None, source: str = judge, judge: str = rules, categories=None, remote: bool = False, timeout: int = None) -> dict
```

Compare a judge's verdicts (or, with `source="verifier"`, the Verifier's) on stored rollouts with your
yes/no labels, and record whether it is calibrated (enough labels, few false passes).

`labels` is a JSONL file of {"rollout_id", "label": "yes"|"no"} lines. A model judge needs `remote=True`.
Run `run_whole_tasks` again (stored rollouts are reused) to carry the calibration into the results.
Returns {"report", "calibration_file", "unmatched"}.

### `label_cards`

```python
label_cards(*, state_dir=None, categories=None, candidates=None, judge: str = rules, seed: str = switchit, blind: bool = False, limit: int = None, labels_path=None) -> dict
```

The stored rollouts still to label, as cards for a person to answer yes (finished) or no.

Each card has the rollout id, its kind, the lines to show and, unless `blind`, the candidate and the
stored verdict of `judge` (no judge is run). Answer with `add_labels`.
Returns {"labels_path", "labelled", "cards": [...]}.

### `add_labels`

```python
add_labels(labels: dict, *, state_dir=None, categories=None, labels_path=None) -> dict
```

Store yes/no labels for stored rollouts: `labels` maps rollout id to True/"yes" or False/"no".

Each label is appended at once; a rollout already labelled is refused (change it through
`import_labels(overwrite=True)`). Returns {"labels_path", "added", "total", "next"}.

### `label_interactively`

```python
label_interactively(ask, *, show=None, state_dir=None, categories=None, candidates=None, judge: str = rules, seed: str = switchit, blind: bool = False, limit: int = None, labels_path=None) -> dict
```

Ask about each stored rollout in turn: `show(line)` displays a card line and `ask(prompt)` returns
the answer, y / n / s (skip) / q (quit) / ? (EOFError means quit). Answers are stored at once.

Both are callables the caller supplies (a UI, or `input` and `print` in a terminal); nothing is read
or printed otherwise. Returns the counts: yes, no, skipped, shown, already, remaining, quit.

### `export_labels`

```python
export_labels(csv_path, *, state_dir=None, categories=None, candidates=None, judge: str = rules, seed: str = switchit, blind: bool = False, limit: int = None, labels_path=None, overwrite: bool = False) -> dict
```

Write the stored rollouts (with any labels) to a CSV to label in a spreadsheet.

The CSV holds real session text: a path git would pick up is refused, and so is an existing file
unless `overwrite`. Returns {"csv", "rows"}.

### `import_labels`

```python
import_labels(csv_path, *, state_dir=None, categories=None, labels_path=None, overwrite: bool = False) -> dict
```

Read labels from an edited CSV (see `export_labels`). A changed label is refused unless `overwrite`.
Returns {"added", "changed", "unchanged", "rows", "total", "next"}.

## Verify

### `sandbox_options`

```python
sandbox_options(**options) -> dict
```

Checked sandbox options: image, allow_host (default off), cpus, memory, pids_limit, command_timeout,
infer_commit. Pass the result (or the same keywords as a dict) as `sandbox=`.

### `verify_coverage`

```python
verify_coverage(*, state_dir=None, categories=None, split: str = both, check_local: bool = False, infer_commit: bool = False) -> dict
```

How many tasks recorded their starting repo, and how many can be rebuilt here. Counts only.

`split` is "train", "holdout" or "both"; `check_local` checks the repos and commits on this machine
(read-only git); `infer_commit` finds a branch's commit at the session's start when none was recorded.

### `verify_rollouts`

```python
verify_rollouts(category: str, *, state_dir=None, rollout_ids=None, candidates=None, holdout_path=None, sandbox=None, should_stop=None) -> dict
```

Replay stored whole-task rollouts in a sandbox (a temp copy of the task's repo) and append the results
to verified.jsonl. Shell commands run only in docker (`sandbox={"image": ...}`) or, with
`sandbox={"allow_host": True}`, on this machine; otherwise checks cannot run and get an error.

Run `run_whole_tasks` again (stored rollouts are reused) to use the results.
Returns {"results", "tally", "verified_file", "notes"}.

`should_stop()` is checked between cases: True raises `Stopped`; verdicts already written stay.

## Route

### `promote_route`

```python
promote_route(category: str, *, state_dir=None, candidate=None, endpoint=None) -> dict
```

Send a kind's calls to a candidate that met its approved bar in `compare_models`.

`candidate` defaults to the comparison's pick; `endpoint="NAME"` routes to a registered endpoint (it must
have been compared as "endpoint:NAME"). Every check runs before routes.json is written. The relay
sends routed calls only when started with `live=True`. Returns the route entry.

### `demote_route`

```python
demote_route(category: str, *, state_dir=None) -> dict
```

Put back the route a kind had before (or none, so its calls keep the model the client asks for).
Returns {"category", "restored": entry or None}.

### `list_routes`

```python
list_routes(*, state_dir=None) -> dict
```

The promoted routes and the evidence behind each. Returns {"path", "routes": {category: entry}}.

### `route_log`

```python
route_log(*, state_dir=None, days: int = 1) -> dict
```

What the relay sorted into which kind and what it routed, over the last `days` days.

### `which_route`

```python
which_route(text: str, *, state_dir=None, model=None) -> dict
```

Sort one piece of request text as the relay would and say which model routing would choose.
Writes no log. Returns the kind, confidence, margin, runner-up and the chosen model with its reason.

### `recheck`

```python
recheck(category: str, reference: str, *, state_dir=None, sample: int = None, days: int = None, traces=None, judge=None, remote: bool = False, max_usd=None, prices=None, seed: str = switchit, apply: bool = False, timeout: int = None, should_stop=None) -> dict
```

Re-check a promoted model on the calls it answered live: the `reference` (the model used before,
"KIND:MODEL") is asked the same requests again and the agreement is compared with the bar.

Live models need `remote=True`; `max_usd` stops before the spend would pass it. `judge` adds an
advisory whole-task judge. With `apply=True` a route below the bar is demoted (never on too few calls).
Returns the report: verdict ("ok", "below_belt", "too_few_calls", ...), numbers, spend, and `applied`.

`should_stop()` is checked between cases: True raises `Stopped`; no report is written and no route changes.

### `Relay`

```python
class Relay
```

A running relay (Perch): records every model call that passes through it, and with routing on,
sorts and routes calls. Serves in a background thread until `stop()`.

- `recorded`: Calls recorded since it started.
- `info(self) -> 'dict'`: Where to point clients, where traces go, and the routing mode.
- `wait(self, timeout=None) -> 'None'`: Block until the relay stops (or `timeout` seconds pass).
- `stop(self) -> 'dict'`: Stop serving and close the socket. Returns {"recorded": calls recorded}.

### `start_relay`

```python
start_relay(*, host: str = '127.0.0.1', port: int = None, openai=None, anthropic=None, routes=None, out_dir=None, allow_remote_hosts: bool = False, watch: bool = False, live: bool = False, state_dir=None, dump_raw=None, log=None) -> Relay
```

Start the relay (Perch), a drop-in capture proxy, in a background thread; returns a `Relay` to stop.

Point a client's OPENAI_BASE_URL at `relay.url + "/v1"` (or ANTHROPIC_BASE_URL at `relay.url`); every
call is recorded as a trace line in `out_dir` (default Sova-Kit-data/traces/proxy) and passes through
unchanged. `routes` adds OpenAI-style upstreams, `{"vllm": "http://localhost:8000"}`, reached at
/u/NAME/v1. It listens on this machine only unless `allow_remote_hosts=True`.

Routing is off by default. `watch=True` sorts each call into a kind and logs the model routing would
choose, while the call still goes to the model the client asked for. `live=True` sends calls of a
kind with a promoted route to that route's model (a failure falls back to the client's model).
`log(line)` receives a line per request or problem; without it the lines go to the "switchit.relay"
logger (silent unless the caller configures logging). `port=0` picks a free port.

### `relay_status`

```python
relay_status(*, host: str = '127.0.0.1', port: int = None, out_dir=None) -> dict
```

Whether a relay answers at host:port, and what today's trace file holds. Contacts only that address.
Returns {"running", "url", "server", "today"}.

## Your own model anywhere: endpoints

### `register_endpoint`

```python
register_endpoint(name: str, *, state_dir=None, base_url=None, model=None, key_env=None, headers=None, timeout=None, format: str = 'openai-chat', kind: str = 'openai-chat', sagemaker_endpoint=None, region=None, allow_http: bool = False, allow_provider_key: bool = False, replace: bool = False, force: bool = False) -> dict
```

Name a model you serve anywhere, to use as "endpoint:NAME": an OpenAI-chat-compatible `base_url` and
the `model` it serves, or `kind="sagemaker"` with `sagemaker_endpoint`. `key_env` is the NAME of the
environment variable holding its key, never the key; no secret is stored.

Plain http to another machine needs `allow_http`; naming another provider's key variable needs
`allow_provider_key`; `replace` overwrites a name, and `force` does so even when a route uses it.
Nothing is contacted. Returns {"endpoint": description, "registry": path}.

### `list_endpoints`

```python
list_endpoints(*, state_dir=None) -> dict
```

The registered endpoints and whether each key is set (never its value).

### `remove_endpoint`

```python
remove_endpoint(name: str, *, state_dir=None, force: bool = False) -> dict
```

Forget an endpoint. Refused while a route uses it, unless `force` (its calls then fall back to the
client's model). Returns {"removed": description}.

### `check_endpoint`

```python
check_endpoint(name: str, *, state_dir=None, remote: bool = False, timeout=None) -> dict
```

Check an endpoint's record and whether its key is set. Offline by default; `remote=True` sends one
tiny made-up chat request and reports status and latency only. Returns the report with "ok".

## Train

### `build_dataset`

```python
build_dataset(category: str, *, state_dir=None, finished_only: bool = False, max_tokens: int = None, validation: float = None, seed: str = switchit, out_dir=None) -> dict
```

Chat examples from a kind's train trajectories, checked against the holdout and the tests (refused,
writing nothing, if any example could have seen them). Writes `<state_dir>/forge/<kind>/dataset`.
Returns the manifest with "out".

### `distill`

```python
distill(category: str, teacher: str, *, state_dir=None, max_usd=None, prices=None, remote: bool = False, max_tokens: int = None, max_points_per_task: int = None, validation: float = None, seed: str = switchit, partial: bool = False, timeout: int = None, out_dir=None, progress=None, should_stop=None) -> dict
```

Ask a teacher model at your decision points and build a dataset from its answers.

`teacher` is "KIND:MODEL" (e.g. "mock:canned"); a live teacher needs `remote=True` and a spend cap
`max_usd` with `prices`. Answers are cached, so a rerun costs nothing for points already asked.
`partial=True` builds from the answered points even if some are unanswered.
Returns the manifest with "out".

`should_stop()` is checked between cases: True raises `Stopped`; answers stay cached and spend recorded, and the same call resumes.

### `best_of_n`

```python
best_of_n(category: str, student: str, *, state_dir=None, n: int = None, judge: str = rules, temperature: float = None, max_tasks: int = None, pairs_per_task: int = None, max_usd=None, prices=None, remote: bool = False, max_tokens: int = None, validation: float = None, seed: str = switchit, fresh: bool = False, timeout: int = None, out_dir=None, sandbox=None, progress=None, should_stop=None) -> dict
```

The student tries each train task `n` times; its best clean attempts become examples and its failures
preference pairs.

`judge` is "rules" (offline), "verifier" (run in a sandbox where the repo can be rebuilt; see `sandbox`)
or a model spec (needs `remote=True`). A live student needs `remote=True` and `max_usd`. When the cap
stops the run, no dataset is written and the report has `stopped`; kept attempts cost nothing on a rerun.
Returns the report: attempts, spend, stopped, and the manifest and "out" when a dataset was written.

`should_stop()` is checked between cases: True raises `Stopped`; attempts stay stored and spend recorded, and the same call resumes.

### `training_plan`

```python
training_plan(category: str, method: str, *, state_dir=None, dataset=None, runner: str = none, job_name=None) -> dict
```

A portable training spec (spec-METHOD.json, runnable on any GPU; see docs/training-spec.md) and what the
run would take. Never launches anything.

`method` is sft, distill, dpo or deepdream (`forge.METHODS`); to train on best-of-N winners, give sft with
`dataset="<state>/forge/<kind>/bestofn/dataset"` (`new_round` also takes method="bestofn" for that).
`runner="sagemaker"` adds the Amazon SageMaker
command and cost. Returns {"plan", "spec_path", "plan_path"}.

### `new_round`

```python
new_round(category: str, method: str, *, state_dir=None, dataset=None, after=None, note=None, runner: str = none, job_name=None) -> dict
```

Record a training round and its plan (spec.json in the round's folder); launches nothing.

`method` is sft, distill, bestofn or dpo; `after` is the round this one follows.
Returns {"round", "plan", "folder"}.

### `evaluate_round`

```python
evaluate_round(round_id: str, endpoint: str, *, state_dir=None, base_endpoint=None, base_results=None, remote: bool = False, max_usd=None, prices=None, max_cases: int = None, timeout=None, should_stop=None) -> dict
```

Replay the round's tests against the trained model served at a registered endpoint, scored like the
gate. `base_endpoint` (the base model served the same way) or `base_results` (a file) gives the paired
base side. Needs `remote=True`; `max_usd` with `prices` (by endpoint name or model) stops before
overspending. Then call `round_results(round_id, evaluated=True)`.
Returns {"round", "evaluation", "folder"}.

`should_stop()` is checked between cases: True raises `Stopped`; nothing of the evaluation is recorded.

### `round_results`

```python
round_results(round_id: str, *, state_dir=None, base=None, candidate=None, replay=None, evaluated: bool = False, allow_partial: bool = False, mode: str = None, min_cases: int = None, alpha: float = None, margin: float = None, pass_threshold: float = None, max_regression_set_regressions: int = None, max_cost_ratio=None, max_latency_ratio=None, train_digests=None, actual_cost_usd=None) -> dict
```

Compare a run's results with its base and keep or discard the round on the gate.

Give `base` and `candidate` (per-case result files), or `replay` (a worker's replay.json), or
`evaluated=True` to use the round's last `evaluate_round`. A partial evaluation is refused unless
`allow_partial`. `train_digests` (a file) fails the gate on any shared case.
Returns {"round", "gate", "passed", "report", "folder"}; the round is "kept" or "discarded".

### `list_rounds`

```python
list_rounds(*, state_dir=None, category=None) -> dict
```

Rounds with status, cost and difference, and the totals. Returns {"rounds": [...], "totals": {...}}.

### `grade_job_types`

```python
grade_job_types(*, state_dir=None, planted: bool = False, seed: int = 0, per_kind: int = 30, seeds: int = 4, resamples: int = 4, out=None) -> dict
```

Score trajectory building, the kinds of work, the split and the classifier, offline: on the store, or
with `planted=True` on a deterministic planted corpus with a known answer. `out` also writes the JSON.

### `retrain_gate`

```python
retrain_gate(base, candidate, *, train_digests=None, mode: str = None, min_cases: int = None, alpha: float = None, margin: float = None, pass_threshold: float = None, max_regression_set_regressions: int = None, max_cost_ratio=None, max_latency_ratio=None, out=None) -> dict
```

Compare a base and a candidate on the same cases (per-case result files) and give a gate verdict.

`mode` "improve" (the candidate must be better) or "noninferior" (not worse by more than `margin`).
Returns the comparison with "gate": {"passed", "reasons"}; `out` also writes it as JSON.

## Host on Amazon SageMaker (one way to host)

### `plan_hosting`

```python
plan_hosting(model: str, name: str, image: str, *, instance: str = None, region=None, adapter=None, env=None, role_arn=None, profile=None, out_dir=None) -> dict
```

Write a SageMaker endpoint bundle (deploy.sh, teardown.sh, request documents, README) and a cost
estimate. Contacts nothing and reads no credential. `image` is an LMI or vLLM container image URI
(never guessed); `env` is a dict or "K=V" list (secret-looking names are refused).

Deploying is yours to approve and run. After deploy, `register_hosted_endpoint(name)` makes it
"endpoint:NAME". Returns the bundle's manifest.

### `hosting_status`

```python
hosting_status(name: str, *, region=None, profile=None, out_dir=None) -> dict
```

The aws command that shows an endpoint's state. It is returned, not run (it would use your AWS
credentials). Returns {"name", "region", "planned", "command"}.

### `register_hosted_endpoint`

```python
register_hosted_endpoint(name: str, *, region=None, out_dir=None, state_dir=None, replace: bool = False, force: bool = False) -> dict
```

Record a deployed SageMaker endpoint in the endpoint registry as "endpoint:NAME", reading the planned
bundle when there is one. Makes no AWS call. Returns {"record", "registry", "planned"}.

## SwitchUp's instruction loop

### `create_project`

```python
create_project(project: str, connection, *, checks=None, workflow=None, reviewer=None, tools=None, prompt='', cases=None, state_dir=None) -> dict
```

Create a SwitchUp project with a pinned target model and reviewed checks.

`connection` is the model connection (dict or JSON file). Give either a reviewed `workflow`, or `checks`
(outcome checks for a captured chat workflow) with an optional `reviewer` and `tools` allowlist.
`prompt` is the initial instructions (text). `cases` is an optional reviewed replay suite. Dicts or
JSON file paths. Returns the project summary.

### `ingest_evidence`

```python
ingest_evidence(project: str, events, *, state_dir=None) -> dict
```

Import canonical evidence events (a list, or a file: events JSON, a SwitchIt store.db, or calls JSON).
Redacted on the way in. A file that cannot be read or has the wrong shape raises ContractError.
Returns {"added", "duplicates"}.

### `add_feedback`

```python
add_feedback(project: str, trace_id: str, correction: str, *, event_id=None, state_dir=None) -> dict
```

Link a correction to a captured trace (`event_id` makes it idempotent).

### `pin_cases`

```python
pin_cases(project: str, *, expected_generation: int, cases=None, holdout=None, max_cases: int = 30, state_dir=None) -> dict
```

Pin the replay suite: a reviewed `cases` suite, or `holdout` (a list of held-out trace ids) for chat
replay. `expected_generation` must match the project's. Returns the project summary.

### `prepare_update`

```python
prepare_update(project: str, *, evidence_limit: int = 20, output=None, state_dir=None) -> dict
```

Reserve training evidence for a new improvement round. Returns the round summary, the evidence event
ids and the training packet ({"round", "baseline", "evidence"}); `output` also writes the packet.

### `propose_update`

```python
propose_update(project: str, round_id: str, *, proposal=None, optimizer=None, live: bool = False, timeout: float = 45, state_dir=None) -> dict
```

Submit a written instruction update (`proposal`: {"system_prompt", "rationale", "evidence_ids"}), or
ask a configured `optimizer` model for one. Sending the packet to a model needs `live=True`.
Returns the round summary with "candidate_recipe_id".

### `verify_update`

```python
verify_update(project: str, round_id: str, *, live: bool = False, timeout: float = 45, max_model_calls: int = 80, max_tokens=None, state_dir=None, should_stop=None) -> dict
```

Replay both versions against the same pinned cases and decide. Model calls need `live=True`;
`max_model_calls` and `max_tokens` bound them. Returns the round summary with "verified": bool.

`should_stop()` is checked between cases: True raises `Stopped`; the round is left verification_failed.

### `run_update_cycle`

```python
run_update_cycle(project: str, optimizer, *, live: bool = False, timeout: float = 45, max_model_calls: int = 80, max_tokens=None, evidence_limit: int = 20, activate: bool = False, state_dir=None, should_stop=None) -> dict
```

Prepare one model-generated improvement and verify it; with `activate=True` a passing candidate is
activated. Needs `live=True` (the optimizer and replay legs call models).
Returns the round summary with "passed": bool.

`should_stop()` is checked between cases: True raises `Stopped`; the round is left verification_failed.

### `activate_update`

```python
activate_update(project: str, round_id: str, *, expected_generation: int, state_dir=None) -> dict
```

Activate a verified candidate for subsequent requests. Returns the project summary.

### `rollback_update`

```python
rollback_update(project: str, *, expected_generation: int, state_dir=None) -> dict
```

Restore the previous active recipe. Returns the project summary.

### `abandon_update`

```python
abandon_update(project: str, round_id: str, *, state_dir=None) -> dict
```

Close an unfinished round and keep its evidence. Returns the round summary.

### `project_status`

```python
project_status(project=None, *, state_dir=None) -> dict
```

Projects (or one), their active versions and recent rounds. Returns {"projects": [...]}.

### `active_version`

```python
active_version(project: str, *, state_dir=None) -> dict
```

The version used for new requests: {"project", "generation", "connection", "recipe"}.

### `show_update`

```python
show_update(project: str, round_id: str, *, state_dir=None) -> dict
```

An improvement round and its evidence, as stored.

### `export_evidence`

```python
export_evidence(project: str, *, suite_digest=None, output=None, state_dir=None) -> dict
```

The captured events ({"events": [...]}), or the pinned replay suite with `suite_digest`.
`output` also writes it as JSON.

### `invoke_project`

```python
invoke_project(project: str, request, *, live: bool = False, timeout: float = 45, state_dir=None) -> dict
```

Send one request ({"request_id", "trace_id", "session_id", "request"}) through the project's active
recipe. Needs `live=True`. Returns the result with "status" ("completed" or "failed").
