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

Use Python switchit-harness 0.2.0 or later for the commands below. The Python package is the execution engine. The npm `switchit-harness` package is a thin CLI launcher, not a second implementation; it requires Python 3.10+ and the separately installed Python engine. Set `SWITCHIT_PYTHON` to the intended interpreter when using that launcher. It does not install anything automatically.

The examples below run the Python engine directly from a checkout or installed environment.

## Coding-agent sessions on disk

SwitchIt does not search for sessions. Find them first with the `pellet` skill (`skills/pellet/SKILL.md`), then import every location in one run: `python3 -m switchit.cli import --agent codex=~/.codex/sessions --agent claude-code=~/.claude/projects ...`. A wrong path or unknown agent name stops the import with an error.

## Live capture with Perch

To record an agent's or app's model calls as they happen, route it through Perch, the local capture proxy: `python3 -m switchit.cli perch`, then point the client's base URL at it. The `perch` skill (`skills/perch/SKILL.md`) has the full method: finding the base URL switch, wiring one process, and proving a real call was captured with `perch --status`.

## SwitchUP improvement projects

Use `improve status` to inspect the active recipe, generation, and recent rounds. `improve prepare --project PROJECT --output learning.json` exports recorded learning evidence for a pinned round. Use only that packet to author an instruction update. Submit JSON with `system_prompt`, `rationale`, and `evidence_ids` through `improve propose --proposal`. Cite actual event IDs and preserve the reviewed tool scope and outcomes.

`improve verify` runs both versions using the pinned suite and requires explicit authorization for the configured model connection. Read the saved decision and replay evidence with `improve show`. Activate a verified round with `improve activate --expected-generation` only within the user's release scope. An activation is used for subsequent connected requests. See `SwitchUp/docs/switchup.md` in Sova-Kit for project setup, capture, replay, and rollback.

## The pipeline

```sh
# Offline smoke test on synthetic data:
python3 -m switchit.cli run --demo --state-dir /tmp/switchit-demo

# Import, then build trajectories split into train and holdout:
python3 -m switchit.cli import --agent codex=~/.codex/sessions --state-dir .switchit
python3 -m switchit.cli trajectories --state-dir .switchit

# Replay against a target and report:
python3 -m switchit.cli profile --state-dir .switchit
python3 -m switchit.cli map --keep-edits --state-dir .switchit
python3 -m switchit.cli cases --state-dir .switchit
python3 -m switchit.cli replay --state-dir .switchit
python3 -m switchit.cli report --state-dir .switchit
```

`trajectories` writes `train.jsonl`, `holdout.jsonl`, `set_aside.json` and `summary.json`, and Roost's task categories to `<state-dir>/taxonomy.json`; `switchit roost` lists them. Read the summary before using the split: check each agent's counts, each category's train and holdout counts, and why trajectories were set aside, and say so when an agent's tool results are missing. Category names come from words and actions, so they are rough: let the user rename them in `taxonomy.json` (a shared name merges two groups) rather than renaming them yourself. A category that is one session cannot have a holdout without leaking. `switchit roost` also shows each category's cost (tokens, active time, dollars only from a `--prices` file the user supplies; never invent prices) and outcome signals (finished, failed tool results, errors, follow-ups), per main model too. Present these as signals: a failed command can be part of good work, and a model with few tasks in a category proves little.

The commands have Dojo names (the old ones still work): categories are clans (`sova clans`), tests are shuriken (`sova shuriken`), the bar is a belt (`sova belt`), trials are duels (`sova duel --sensei --student`), routing is the katana (`sova katana promote | demote | log`), and Perch watches with `--shadow` and routes with `--strike`. To look for a cheaper model per category: `switchit talon` builds tests from the holdout, `switchit bar --draft` drafts a rule per category, and `switchit fledge --reference KIND:MODEL --candidate KIND:MODEL` re-runs the model the user has now as the ceiling and tries a cheaper one on the same tests. Without a reference every candidate fails with `no_reference`, and without prices it fails on cost: say so instead of loosening the bar. Talon's score is lexical (right tool, similar arguments, similar text), so treat it as a first filter, not proof of quality. Leave `bar --approve` and `glide accept` to the user: they decide what is good enough and what gets routed. Never pass `fledge --remote` without the user's yes, because it sends their test conversations to that provider and costs money. Suggest `switchit perch --watch` first, which logs the route each call would take without changing any model, and read `switchit glide log` together before anyone turns on `--live`.

After mapping, correct uncertain groups rather than guessing. After case generation, replace default checks with explicit required outcomes. Historical behavior is a reference, not ground truth. Legacy name-only tool fixtures do not prove full workflow fidelity.

## Report honestly

Explain the workflow, source evidence, target capabilities, checks performed, observed results, unresolved gaps, and next concrete action. Identify which results came from fixtures and which came from live executions. Usage estimates are not invoices; absent state, cost, or artifact evidence cannot be a passing check. Configuration rollback does not undo external tool effects.
