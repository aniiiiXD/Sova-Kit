---
name: switchit
description: Import agent traces, turn them into ordered trajectories split into train and holdout, and verify a move between vendors using fixed checks and reproducible reports. Prepare and verify SwitchUP instruction updates from recorded corrections.
---

# SwitchIt!

Capture what agents actually did, as calls in one store, and use it: ordered trajectories for training and evaluation, and replay against a target provider to check that required outcomes survive a move. Importing Codex, Claude Code, OpenCode, Grok, or Muse records does not itself establish that a target can do the same work.

## Working discipline

1. Inspect the repository, authorized source locations, runtime configuration, and existing success criteria. Reuse authorization and constraints already present in the session; ask only for missing information that materially affects execution. Do not repeatedly request approval already granted.
2. Discover and import evidence with source IDs, revisions, tool identities, usage provenance, and diagnostics intact. Keep credentials out of artifacts. Keep raw personal trace files separate from public release artifacts; use synthetic or explicitly authorized sanitized fixtures for distribution.
3. Build trajectories and check them: each trace's steps in order, recorded tool calls paired with their results, nothing invented. Missing tool results must stay missing. Keep train and holdout apart by session and opening request; never move a held-out trajectory into training.
4. Group the work, select cases, and establish explicit outcome checks. An observed answer is not a success criterion by itself. Review must reflect the user's requirements or the standing plan policy.
5. Replay with recorded fixtures first. Use live targets only within the authorized destinations, data-transfer scope, tool permissions, and budgets. Verify the target's current documented capabilities; unsupported execution must be reported explicitly.
6. Compare complete outcomes, tool sequence and arguments, artifacts/state where observable, and whole-run usage/latency. Keep pass, fail, error, and uncertain distinct. Never weaken fixed checks or move held-out cases into training to make a candidate pass.
7. Publish only within the user's requested release scope. Running a replay and publishing a package or deployment are different operations. Respect an existing no-push/no-publish instruction until the user changes that scope.

## Harness access

SwitchIt is a Python library (Python 3.10+, standard library only) with no command line. Call `switchit.api` from Python, in a checkout (`SwitchIt/` on the path) or after `pip install ./SwitchIt`. Every function takes keyword arguments, returns plain data (dicts and lists), prints nothing and raises instead of exiting: `api.NotReadyError` when an earlier step has not run, `api.ContractError` for bad input or a refusal, `api.RemoteDisabledError` when a live model is asked for without `remote=True`. Each function's docstring says what it reads, writes and returns; `docs/api-reference.md` lists them all.

`state_dir` defaults to the workspace (`Sova-Kit-data/workspace/` beside a Sova-Kit checkout, else `.switchit`). Pass a scratch folder when you only want to look.

## Coding-agent sessions on disk

SwitchIt does not search for sessions. Find them first with the `pellet` skill (`skills/pellet/SKILL.md`), then import every location in one call: `api.import_sessions(agents={"codex": "~/.codex/sessions", "claude-code": "~/.claude/projects"})`. A wrong path or unknown agent name raises `api.ContractError`.

## Live capture with Perch

To record an agent's or app's model calls as they happen, route it through Perch, the local capture proxy: `relay = api.start_relay()`, then point the client's base URL at `relay.url`. The `perch` skill (`skills/perch/SKILL.md`) has the full method: running it in a background process, finding the base URL switch, wiring one process, and proving a real call was captured with `api.relay_status()`.

## SwitchUP improvement projects

Use `api.project_status(project="PROJECT")` to inspect the active recipe, generation, and recent rounds. `api.prepare_update("PROJECT", output="learning.json")` exports recorded learning evidence for a pinned round (the packet is also in the result). Use only that packet to author an instruction update. Submit `{"system_prompt", "rationale", "evidence_ids"}` with `api.propose_update("PROJECT", round_id, proposal=...)`. Cite actual event IDs and preserve the reviewed tool scope and outcomes.

`api.verify_update("PROJECT", round_id, live=True)` runs both versions using the pinned suite and calls the configured model connection; pass `live=True` only with explicit authorization for that connection. Without it the call is refused. Read the saved decision and replay evidence with `api.show_update("PROJECT", round_id)`. Activate a verified round with `api.activate_update("PROJECT", round_id, expected_generation=...)` only within the user's release scope. An activation is used for subsequent connected requests. See `SwitchUp/docs/switchup.md` in Sova-Kit for project setup, capture, replay, and rollback.

## The pipeline

```python
from switchit import api

# Offline smoke test on synthetic data:
api.run_pipeline(demo=True, state_dir="/tmp/switchit-demo")

# Import, then build trajectories split into train and holdout:
api.import_sessions(agents={"codex": "~/.codex/sessions"}, state_dir=".switchit")
summary = api.build_trajectories(state_dir=".switchit")

# Replay against a target and report:
api.profile(state_dir=".switchit")
api.map_workflows(keep_edits=True, state_dir=".switchit")
api.select_cases(state_dir=".switchit")
api.replay_cases(state_dir=".switchit")          # mock target; a live target needs remote=True
report = api.write_report(state_dir=".switchit")
```

`build_trajectories` writes `train.jsonl`, `holdout.jsonl`, `set_aside.json` and `summary.json`, and Roost's task categories to `<state-dir>/taxonomy.json`; `api.list_job_types()` lists them. Read the summary before using the split: check each agent's counts, each category's train and holdout counts, and why trajectories were set aside, and say so when an agent's tool results are missing. Category names come from words and actions, so they are rough: let the user rename them in `taxonomy.json` (a shared name merges two groups) rather than renaming them yourself. A category that is one session cannot have a holdout without leaking. `api.list_job_types()` also gives each category's cost (tokens, active time, dollars only from `prices` the user supplies; never invent prices) and outcome signals (finished, failed tool results, errors, follow-ups), per main model too. Present these as signals: a failed command can be part of good work, and a model with few tasks in a category proves little.

The docs also use Dojo names: categories are clans, tests are shuriken, the bar is a belt, comparisons are duels between students (candidates) and the sensei (the reference), and routing is the katana. The functions use the plain words. To look for a cheaper model per category: `api.make_tests()` builds tests from the holdout, `api.draft_bar()` drafts a rule per category, and `api.compare_models(["KIND:MODEL"], reference="KIND:MODEL")` re-runs the model the user has now as the ceiling and tries a cheaper one on the same tests. Without a reference every candidate fails with `no_reference`, and without prices it fails on cost: say so instead of loosening the bar. The test score is lexical (right tool, similar arguments, similar text), so treat it as a first filter, not proof of quality. Leave `api.approve_bar` and `api.promote_route` to the user: they decide what is good enough and what gets routed. Never pass `remote=True` to `compare_models` (or any other function) without the user's yes, because it sends their test conversations to that provider and costs money. Suggest `api.start_relay(watch=True)` first, which logs the route each call would take without changing any model, and read `api.route_log()` together before anyone turns on `live=True`.

After mapping, correct uncertain groups rather than guessing. After case generation, replace default checks with explicit required outcomes. Historical behavior is a reference, not ground truth. Legacy name-only tool fixtures do not prove full workflow fidelity.

## Report honestly

Explain the workflow, source evidence, target capabilities, checks performed, observed results, unresolved gaps, and next concrete action. Identify which results came from fixtures and which came from live executions. Usage estimates are not invoices; absent state, cost, or artifact evidence cannot be a passing check. Configuration rollback does not undo external tool effects.
