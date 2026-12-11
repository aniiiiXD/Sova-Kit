# From the command line to the Python API

SwitchIt and SwitchUp no longer have a command line. The kit is a library: coding agents call code, and a
UI will come later on top of the same functions. Everything the commands did is in one module,
[`switchit.api`](../switchit/api.py), with plain names grouped by the loop. See [api-reference.md](api-reference.md)
for every function and its arguments.

```python
from switchit import api

api.import_sessions(agents={"codex": "~/.codex/sessions"}, state_dir=".switchit")
api.build_trajectories(state_dir=".switchit")
```

## What every function keeps

- Keyword arguments with defaults; `state_dir` defaults to the workspace folder (`Sova-Kit-data/workspace`,
  else `.switchit`), as `--state-dir` did.
- Plain data back (dicts and lists). Nothing prints and nothing calls `sys.exit`. What a command printed is
  in the result; its warnings are in a `notes` list.
- Exceptions instead of exit codes: `api.NotReadyError` (an earlier step has not run), `api.ContractError`
  (a `ValueError`: bad input or a refusal), `api.RemoteDisabledError` (a live model without `remote=True`).
  A command that exited 1 on a failed gate now returns the verdict: `passed`, `ok`, `below_bar`, `stopped`.
- The safety switches stay explicit and off by default: `remote=False`, `live=False` (and `watch=False`) for
  the relay and SwitchUp, `allow_http`, `allow_provider_key`, `allow_remote_hosts`, `allow_partial`,
  `replace`, `force`, `overwrite`, `apply`, and spend caps (`max_usd`). Keys still come from the environment
  only. A prices file can be given as a path or as a dict.
- Library warnings (skipped duplicate sessions, a forced endpoint change, the Verifier on the host) go to the
  `switchit` logger, which is silent until the caller configures logging.

## Command to function

The Dojo names on the left were aliases of the plain ones; all of them map to the same function.

### Capture and sort

| Old command | New function |
| --- | --- |
| `switchit import` / `sneak` (`--agent`, `--jsonl`, `--otlp`, `--langfuse`, `--parquet`, `--app-config`) | `api.import_sessions(agents=..., jsonl=[...], otlp=[...], langfuse=[...], parquet=[...], app_config=...)` |
| `switchit trajectories` (`--holdout`, `--seed`, `--only`, `--out`, `--prices`, `--no-taxonomy`) | `api.build_trajectories(holdout=, seed=, only=, out_dir=, prices=, job_types=False)` |
| `sova clans` / `roost` / `taxonomy` | `api.list_job_types()` |
| `switchit profile` | `api.profile()` |
| `switchit map` (`--threshold`, `--keep-edits`) | `api.map_workflows(threshold=, keep_edits=)` |
| `switchit cases` (`--max-cases`) | `api.select_cases(max_cases=)` |
| `switchit replay` (`--target`, `--target-model`, `--base-url`, `--mock-mode`, `--mock-text`, `--timeout`, `--remote`, `--chain`, `--run-dir`, `--fresh`) | `api.replay_cases(target=, target_model=, base_url=, mock_mode=, mock_text=, timeout=, remote=, chain=, run_dir=, fresh=)` |
| `switchit report` (`--run-dir`) | `api.write_report(run_dir=)` |
| `switchit run` (`--demo` and the import and replay flags) | `api.run_pipeline(demo=True, ...)` |

### Tests and the bar

| Old command | New function |
| --- | --- |
| `sova shuriken` / `talon` / `bench` (`--holdout`, `--max-cases`, `--seed`, `--max-context-chars`, `--only`) | `api.make_tests(holdout_path=, max_cases=, seed=, max_context_chars=, only=)` |
| `sova belt --draft` / `bar --draft` | `api.draft_bar()` |
| `sova belt --approve CLAN` (`--min-score`, `--max-cost-usd`, `--max-cost-ratio`, `--max-gap`, `--min-cases`, `--min-success`, `--max-success-gap`) | `api.approve_bar(category, min_score=, ...)` |
| `sova belt` (show) | `api.show_bar()` |

### Compare models and judge

| Old command | New function |
| --- | --- |
| `sova duel` / `fledge` / `trial` (`--student`, `--sensei`, `--category`, `--prices`, `--remote`, `--fresh`, `--max-cases`, `--timeout`, `--base-url`) | `api.compare_models(candidates, reference=, categories=, prices=, remote=, fresh=, max_cases=, timeout=, base_url=)` |
| `sova kumite` (`--student`, `--sensei`, `--clan`, `--judge`, `--prices`, `--remote`, `--max-kata`, `--fresh`, `--holdout`, `--seed`, `--timeout`, `--base-url`, `--verifier`, sandbox flags) | `api.run_whole_tasks(candidates, reference=, categories=, judge=, prices=, remote=, max_tasks=, fresh=, holdout_path=, seed=, timeout=, base_url=, verifier=, sandbox=)` |
| `sova kumite --rejudge` | `api.judge_rollouts(candidates, judge=...)` (or `run_whole_tasks(rejudge=True)`) |
| `sova shinpan calibrate` (`--labels`, `--source`, `--judge`, `--clan`, `--remote`, `--timeout`) | `api.calibrate_judge(labels, source=, judge=, categories=, remote=, timeout=)` |
| `sova shinpan label` (interactive) | `api.label_interactively(ask, show=...)`, or `api.label_cards()` then `api.add_labels({...})` |
| `sova shinpan label --export CSV` / `--import CSV` (`--overwrite`, `--blind`, `--limit`, `--student`, `--seed`) | `api.export_labels(csv_path, ...)` / `api.import_labels(csv_path, overwrite=)` |

### Verify

| Old command | New function |
| --- | --- |
| `sova verify coverage` (`--clan`, `--split`, `--check-local`, `--infer-commit`) | `api.verify_coverage(categories=, split=, check_local=, infer_commit=)` |
| `sova verify rollout` (`--clan`, `--rollout`, `--student`, `--holdout`, `--image`, `--allow-host`, `--cpus`, `--memory`, `--pids-limit`, `--command-timeout`, `--infer-commit`) | `api.verify_rollouts(category, rollout_ids=, candidates=, holdout_path=, sandbox={"image": ..., "allow_host": False, ...})` |
| the shared sandbox flags | `api.sandbox_options(image=, allow_host=False, cpus=, memory=, pids_limit=, command_timeout=, infer_commit=)` |

### Route

| Old command | New function |
| --- | --- |
| `sova katana promote` / `glide accept` (`--clan`, `--student`, `--endpoint`) | `api.promote_route(category, candidate=, endpoint=)` |
| `sova katana demote` / `rollback` | `api.demote_route(category)` |
| `sova katana show` | `api.list_routes()` |
| `sova katana log` (`--days`) | `api.route_log(days=)` |
| `sova katana which TEXT` (`--model`) | `api.which_route(text, model=)` |
| `sova katana recheck` (`--clan`, `--sensei`, `--sample`, `--days`, `--traces`, `--judge`, `--remote`, `--max-usd`, `--prices`, `--seed`, `--timeout`, `--apply`) | `api.recheck(category, reference, sample=, days=, traces=, judge=, remote=, max_usd=, prices=, seed=, timeout=, apply=)` |
| `switchit perch` / `proxy` (`--host`, `--port`, `--openai`, `--anthropic`, `--route`, `--out`, `--allow-remote`, `--quiet`, `--dump-raw`, `--shadow`/`--watch`, `--strike`/`--live`, `--state-dir`) | `relay = api.start_relay(host=, port=, openai=, anthropic=, routes={...}, out_dir=, allow_remote_hosts=, log=, dump_raw=, watch=, live=, state_dir=)`; `relay.stop()` |
| `switchit perch --status` | `api.relay_status(host=, port=, out_dir=)` |

### Your own model on any infrastructure

| Old command | New function |
| --- | --- |
| `sova endpoint add` (`--name`, `--base-url`, `--model`, `--key-env`, `--header`, `--timeout`, `--format`, `--kind`, `--sagemaker-endpoint`, `--region`, `--allow-http`, `--allow-provider-key`, `--replace`, `--force`) | `api.register_endpoint(name, base_url=, model=, key_env=, headers=, timeout=, format=, kind=, sagemaker_endpoint=, region=, allow_http=, allow_provider_key=, replace=, force=)` |
| `sova endpoint list` | `api.list_endpoints()` |
| `sova endpoint remove` (`--force`) | `api.remove_endpoint(name, force=)` |
| `sova endpoint check` (`--remote`, `--timeout`) | `api.check_endpoint(name, remote=, timeout=)` |

### Train

| Old command | New function |
| --- | --- |
| `sova forge dataset` (`--clan`, `--finished-only`, `--max-tokens`, `--validation`, `--seed`, `--out`) | `api.build_dataset(category, finished_only=, max_tokens=, validation=, seed=, out_dir=)` |
| `sova forge distill` (`--teacher`, `--max-usd`, `--prices`, `--remote`, `--max-points-per-kata`, `--partial`, ...) | `api.distill(category, teacher, max_usd=, prices=, remote=, max_points_per_task=, partial=, ...)` |
| `sova forge bestofn` (`--student`, `--n`, `--judge`, `--temperature`, `--max-kata`, `--pairs-per-kata`, `--max-usd`, `--remote`, `--fresh`, sandbox flags, ...) | `api.best_of_n(category, student, n=, judge=, temperature=, max_tasks=, pairs_per_task=, max_usd=, remote=, fresh=, sandbox=, ...)` |
| `sova forge plan` (`--clan`, `--method`, `--dataset`, `--runner`, `--job-name`) | `api.training_plan(category, method, dataset=, runner=, job_name=)` |
| `sova forge round new` | `api.new_round(category, method, dataset=, after=, note=, runner=, job_name=)` |
| `sova forge round evaluate` (`--round`, `--endpoint`, `--base-endpoint`, `--base-results`, `--remote`, `--max-usd`, `--prices`, `--max-cases`, `--timeout`) | `api.evaluate_round(round_id, endpoint, base_endpoint=, base_results=, remote=, max_usd=, prices=, max_cases=, timeout=)` |
| `sova forge round results` (`--base`, `--candidate`, `--replay`, `--evaluated`, `--allow-partial`, gate options, `--train-digests`, `--actual-cost-usd`, `--json`) | `api.round_results(round_id, base=, candidate=, replay=, evaluated=, allow_partial=, mode=, ..., train_digests=, actual_cost_usd=)`; exit 1 on discard is now `passed: False` |
| `sova forge round list` (`--clan`, `--json`) | `api.list_rounds(category=)` |
| `sova grading clans` (`--planted`, `--seed`, `--per-kind`, `--seeds`, `--resamples`, `--out`, `--json`) | `api.grade_job_types(planted=, seed=, per_kind=, seeds=, resamples=, out=)` |
| `sova grading retrain` (`--base`, `--candidate`, gate options, `--train-digests`, `--out`, `--json`) | `api.retrain_gate(base, candidate, ...)` |

### Host on Amazon SageMaker

| Old command | New function |
| --- | --- |
| `sova hideout plan` (`--model`, `--name`, `--instance`, `--image`, `--region`, `--adapter`, `--env`, `--role-arn`, `--profile`, `--out`) | `api.plan_hosting(model, name, image, instance=, region=, adapter=, env=, role_arn=, profile=, out_dir=)` |
| `sova hideout status` | `api.hosting_status(name, region=, profile=, out_dir=)` (the aws command is returned, never run) |
| `sova hideout status --register` (`--replace`, `--force`) | `api.register_hosted_endpoint(name, region=, out_dir=, replace=, force=)` |

### SwitchUp's instruction loop (`switchup improve ...`)

| Old command | New function |
| --- | --- |
| `improve init` (`--workflow` or `--checks`, `--connection`, `--prompt`, `--reviewer`, `--tools`, `--cases`) | `api.create_project(project, connection, workflow=` or `checks=, prompt=, reviewer=, tools=, cases=)` (dicts or JSON files; `prompt` is the text) |
| `improve ingest --events` | `api.ingest_evidence(project, events)` |
| `improve feedback` | `api.add_feedback(project, trace_id, correction, event_id=)` |
| `improve snapshot` (`--cases` or `--holdout`, `--expected-generation`, `--max-cases`) | `api.pin_cases(project, cases=` or `holdout=, expected_generation=, max_cases=)` |
| `improve prepare` (`--evidence-limit`, `--output`) | `api.prepare_update(project, evidence_limit=, output=)` (the packet is also in the result) |
| `improve propose` (`--proposal` or `--optimizer`, `--live`, `--timeout`) | `api.propose_update(project, round_id, proposal=` or `optimizer=, live=, timeout=)` |
| `improve verify` (`--live`, `--timeout`, `--max-model-calls`, `--max-tokens`) | `api.verify_update(project, round_id, live=, ...)`; exit 1 is now `verified: False` |
| `improve cycle` (`--optimizer`, `--live`, `--activate`, ...) | `api.run_update_cycle(project, optimizer, live=True, activate=, ...)`; exit 1 is now `passed: False` |
| `improve activate` | `api.activate_update(project, round_id, expected_generation=)` |
| `improve rollback` | `api.rollback_update(project, expected_generation=)` |
| `improve abandon` | `api.abandon_update(project, round_id)` |
| `improve status` | `api.project_status(project=None)` |
| `improve active` (`--output`) | `api.active_version(project)` |
| `improve show` (`--output`) | `api.show_update(project, round_id)` |
| `improve export` (`--suite-digest`, `--output`) | `api.export_evidence(project, suite_digest=, output=)` |
| `improve invoke` (`--request`, `--live`) | `api.invoke_project(project, request, live=)` |

`SwitchUp/Loop/commands.py` said "CLI and MCP entry points"; it held only the `improve` argparse commands
(there was no MCP server code). It is gone, along with its symlink `switchit/switchup/commands.py`.

## Inventory of what was removed

- `switchit/cli.py` (the `import, map, cases, replay, report, run, profile, trajectories, clans, shuriken,
  belt, duel, katana` commands and the parser that loaded every other module's commands) and
  `switchit/__main__.py` (`python -m switchit`).
- `[project.scripts]` in `pyproject.toml`: the `switchit`, `switchup` and `sova` console scripts.
- The `register()` parser builders and `cmd_*` printers in `bestofn`, `distill`, `endpoints`, `forge`,
  `grading` (`print_clans`, `print_retrain`), `hideout`, `kumite` (with `_extend_belt`), `labeling`, `proxy`
  (`cmd_proxy`, `_parse_routes`, `_print_glide`), `recheck`, `rounds` (`_print_plan`), `verifier`
  (`add_sandbox_args`, `options_from`, now `sandbox_options`), and `forge.print_plan`.
- `SwitchUp/Loop/commands.py` (`switchup improve ...`).
- `SwitchIt/harness-js`: the Node `switchit` launcher that ran `python -m switchit.cli` (bin, Python bridge,
  package files and its test). Its `skills/` folder was a byte-for-byte copy of the canonical
  `SwitchIt/skills/` (a packaging test checked that); the skills stay there, in `SwitchIt/skills/pellet`,
  `perch` and `switchit`, rewritten to call `switchit.api` in Python with the same purpose and safety notes,
  and the npm skill installer (`SwitchIt/npm`) still ships the same copies.
- The CI steps that ran `switchit --version` and `switchit run --demo`, and the harness-js test step.

Logic that lived only in the handlers moved into the library, so behaviour is unchanged: the import loop
(`import_sessions`), the replay adapter set-up and its remote refusal (`replay_cases`), the report's
capability lookup (`write_report`), the bar's known-category check and the whole-task fields (`approve_bar`),
the per-kind loops of the duel and kumite (`compare_models`, `run_whole_tasks`), calibration
(`calibrate_judge`), rollout gathering (`labeling.gather`), rollout selection for the Verifier
(`verify_rollouts`), the endpoint check before promoting (`promote_route`), the round results' evaluated and
partial checks (`round_results`), the relay's listen-address refusal (`start_relay`), and the SwitchUp
handlers.

## Kept as job internals

These run inside a training job or on the machine that hosts it, not as a user command line, so they stay
runnable with their own flags:

- `SwitchUp/Retraining/worker.py`, `forge_sft.py`, `forge_dpo.py`, `distillation.py`: the code the training
  container runs.
- `SwitchUp/LoRA-Route/prepare.py`: the reference runner that stages a SageMaker bundle. It is also callable as
  a function, `prepare(job_name, bucket, prefix, role_arn, profile, forge=..., method=...)`, which returns the
  summary it used to print and raises `ValueError` on bad input. The plans `training_plan` writes still give its
  command line, because that is what runs on the job's side.
- Hideout's generated `deploy.sh` and `teardown.sh`: shell scripts for you to approve and run.
- `SwitchIt/npm` (`switchit-skill`) and `scripts/install-skill.sh`: they install the agent skill file; they
  are not a command line to the kit.

Separate tools with their own command lines, untouched: `video-harness/` and `optimization/sova-cache-handoff/`.
