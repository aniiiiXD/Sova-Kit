# SwitchIt! module map

Updated on 9 November 2026 for the local Python module extraction based on commit `461bf79`. This describes the working tree; proposed capabilities are marked separately. Python package: 0.1.5. JavaScript package: 0.1.1. Release versions remain unchanged. Following extraction, independent workflow modules and replay correctness fixes were added locally; see the implementation contracts below.

## Product-level flow

```mermaid
flowchart LR
    I[Trace exports and agent sessions] --> N[Import, normalize, redact]
    N --> S[Canonical store]
    S --> P[Optional profile]
    S --> T[Trajectories, train and holdout]
    S --> W[Workflow grouping]
    W --> C[Case selection]
    S --> C
    C --> R[Replay and checks]
    A[Recorded, mock, live adapters] <--> R
    R --> O[Comparison report]
```

The default Python `run` command executes import → map → cases → replay → report. `profile` and `trajectories` are separate commands reading the imported store. Editing a workflow map or case file is an intentional review point between stages.

## Python implementation: primary harness

The Python implementation now has explicit source modules. New implementation code and tests should target the owners below. The CLI imports those owners directly.

| Logical module | Responsibility | Implementation | Main output |
| --- | --- | --- | --- |
| Entry points and orchestration | Parse commands, choose paths and adapters, run stages | [cli.py](../switchit/cli.py), [__main__.py](../switchit/__main__.py), [pyproject.toml](../pyproject.toml) | Stage execution and console output |
| Session layouts | Expand a session folder the caller names into that agent's session files. SwitchIt does not search for sessions; the Pellet skill tells an agent how to find them | [importers/layouts.py](../switchit/importers/layouts.py) | Agent/path list |
| File importers | Parse JSON/JSONL, OTLP, Langfuse-style exports, Parquet | [importers/files.py](../switchit/importers/files.py) | Raw call records |
| Agent-session importers | Read each agent format; dispatch explicitly selected paths | [importers/](../switchit/importers), [registry.py](../switchit/importers/registry.py), [common.py](../switchit/importers/common.py) | Raw calls and source IDs |
| Redaction | Redact messages, tool schemas, values, and bounded excerpts; also every Verifier sandbox answer and the student text Kumite stores | [redaction.py](../switchit/redaction.py) | Sanitized content |
| Normalization | Convert raw records into the existing canonical call format | [normalization.py](../switchit/normalization.py): `make_call` | Canonical calls |
| Usage accounting | Normalize and aggregate recorded, estimated, and unknown usage separately | [usage.py](../switchit/usage.py) | Usage counters with provenance |
| Trace/session hierarchy | Aggregate ordered calls into traces and group traces into sessions | [hierarchy.py](../switchit/hierarchy.py): `build_traces`, `build_sessions` | Existing containment hierarchy, not a causal execution graph |
| Store and persistence | Assemble the store, write it as SQLite (`import` streams each source's calls in as it reads them, then drops copied sessions and orders calls inside SQLite), read it whole or one trace at a time, and atomically write JSON artifacts | [storage.py](../switchit/storage.py): `StoreWriter`, `save_store`, `load_store`, `iter_trace_calls` | `store.db` and shared persistence helpers |
| Profile analysis | Extract prompts, tool inventory, inferred argument schemas, provider mix, usage and errors | [profiling.py](../switchit/profiling.py): `build_profile`, `infer_tool_schema` | `profile.json`, `app_config.inferred.json` |
| Trajectories | Order each trace's calls into steps and split them into train and holdout by session and opening request, balanced by category | [trajectories.py](../switchit/trajectories.py): `build_trajectories`, `segregate`, `write_split`, `split_store_file` | `trajectories/` folder |
| Near-duplicate split rule | Join sessions whose opening requests share at least 80% of their words, or are one another plus a word at the end (tagged context blocks removed first, as Roost does; single linkage, order-independent, short requests ignored), into one split group; refuse a split that has such a pair on both sides; grading counts with the same function | [trajectories.py](../switchit/trajectories.py): `NEAR_DUPLICATE`, `NEAR_TAIL_WORDS`, `opening_tokens`, `near_duplicate_pairs`, `check_separation` | `near_duplicates` in `trajectories/summary.json` |
| Clans (Roost) | Find task categories in the trajectories: words asked, actions taken (each agent's tool names mapped to shell, read, edit, search, web, agents…), file types; spherical k-means with the group count chosen by silhouette around sqrt(n/2); names from distinguishing features; reviewer names kept; per category and main model: tokens, active time, dollars from supplied prices, finished, tool failures, model errors, follow-ups ; saves each category's centre so a live request can be sorted into a category, or none when unsure | [roost.py](../switchit/roost.py): `features`, `build`, `keep_names`, `categories`, `measures`, `profile`, `Classifier`, `classify` | `taxonomy.json` |
| Drills from your work (Shuriken) | Cut each category's holdout trajectories into decision points (the conversation so far, the recorded next action) and score a model's next action against the recorded one: right tool, similar arguments, similar text | [bench.py](../switchit/bench.py): `build_from_file`, `load_tests`, `request_of`, `score_action`, `summarize` | `bench/` folder |
| The belt (bar) | Your rule per category: lowest score (judged on its low end), highest cost (always some cost limit), how far below the reference a model may score, fewest cases (30). Optional `min_success` and `max_success_gap` for Kumite task success, which also need a calibrated Shinpan judge. Drafted from the profile, but only a rule you approve can back a route | [bar.py](../switchit/bar.py) | `bar.json` |
| Duels (Fledge): students against the sensei | Run candidate models on a category's tests through the provider adapters, score them with a bootstrap 95% range, measure each one's gap to the reference (the model you use now, re-run on the same tests), judge them against the bar, resume where it stopped. Live models only with `--remote` | [trial.py](../switchit/trial.py) | `trials/<category>/results.json` |
| Kumite: whole kata | Run a student (and the sensei) through a whole sealed kata from its opening request: matching tool calls get the recorded result, others none (off-script); later user messages after a text reply; stop on the final reply, the turn cap (2x recorded steps) or a provider error. One line per rollout, resumable; re-judge stored rollouts with `--rejudge`. Success rate with a bootstrap 95% low end, gap to the sensei, off-script rate, $/kata, how many verdicts the judge and the Verifier each decided (`decided_by`) with `judge_calibrated` and `verifier_calibrated`; duel rows of the clan carry these numbers. Stored step texts, final replies and transcripts are redacted (`redaction.redact_literal`); tool-call arguments are kept exactly for `verify rollout` | [kumite.py](../switchit/kumite.py): `build_dojo`, `run_kata`, `run_kumite`, `attach`, `push_to_duel`, `register` | `kumite/<category>/rollouts.jsonl`, `verdicts.jsonl`, `results.json` |
| Shinpan: the task judge | Judge a rollout into success, score 0-1 and reason: offline rules (final reply, half the key recorded actions, no off-script destructive call) or a model behind any adapter with a fixed rubric and strict JSON (malformed = error, never a pass); calibrate against human yes/no labels (at least 20, false-pass at most 0.1); the Verifier is calibrated by the same rule on the labelled rollouts it decided (`shinpan calibrate --source verifier`, entry `verifier/v2`). Sandbox calls are shown to the judge as executed (or blocked), not off-script | [shinpan.py](../switchit/shinpan.py): `RuleJudge`, `LLMJudge`, `is_destructive`, `parse_verdict`, `calibrate`, `verifier_decision`, `verifier_verdicts` | `shinpan/calibration.json` |
| Forge: raise a disciple | Turn one clan's train kata into chat examples (whole conversations with tool calls and results, assistant turns to learn, tools inferred as Shuriken does), learn each decision once, cut to a token budget, split validation by session, record every source kata's digest; refuse and write nothing on any session, opening request or decision point shared with the sealed holdout or the clan's drills. Write a portable training spec (`build_spec`: dataset files with sha256, pinned base model, method, LoRA and training settings with the worker's render, cut and skip rules, expected adapter, drills, the deciding gate (`round results`, `grading.compare_results`) and the worker's advisory check, leakage guarantees; `load_spec` re-checks digests; `reference_runner_mismatches` lists settings the worker cannot follow) that any GPU can run, and a plan (estimate, duration cap) whose optional runner section (`--runner sagemaker`; default `none`) stages it through the reference runner `SwitchUp/LoRA-Route/prepare.py --forge SPEC` and `Retraining/forge_sft.py` (LoRA SFT, paired gate on the drills); never launches | [forge.py](../switchit/forge.py): `build_spec`, `build_plan`, `write_spec_and_plan`, `load_spec`; [training spec](training-spec.md), [retraining deep dive](retraining-deep-dive.md) | `forge/<clan>/dataset/`, `spec-<method>.json`, `plan-<method>.json` |
| Labeling rollouts | Show stored rollouts one card at a time (request, recorded outcome, student reply, off-script and destructive calls, stored verdict) and save your yes/no one flushed line at a time; `--blind` hides student and verdict; skips are asked again; export to CSV and import it back (formula-safe cells, conflicts refused unless `--overwrite`). Never runs a judge or a student | [labeling.py](../switchit/labeling.py): `label_session`, `pick_rollouts`, `export_csv`, `import_csv`, `register` | `shinpan/labels.jsonl` |
| Verify: check work for real | Import keeps each session's folder, branch and commit (`context.workspace`, on the kata as `workspace`); count how many kata can be rebuilt (read-only git; commit recorded or inferred from the branch, approximate); rebuild a kata's repo with `git clone --local --no-hardlinks` + detached checkout in a temp folder (your repo untouched), plus a bare copy outside the student's folder for the diff (locked-down git: no global config, hooks, fsmonitor, textconv); run read/write/edit/patch tools in Python held inside the copy and shell commands in docker (no network, caps, timeout, only the copy mounted) or on the host only with `--allow-host`; block destructive commands, sudo, git push, curl | sh, writes outside the copy and `cd` out of it; check the recorded test/build commands (only the check part of each command), each also run at the starting commit in a second clean copy before the student acts, nothing destructive and a diff summary; `passed` true only when a check that failed at the start passes now, none fails, and some file changed; false when a check fails afterwards or a destructive call was blocked; null when no check was recorded, every check was already green, or the student changed nothing. A pass with an empty diff never overrides the judge. Every answer the student gets (file text, command output) is redacted with the importers' `redaction.redact_literal` before the cap; the copy holds every tracked file, untracked files are never copied. Kumite `--verifier sandbox` runs kata through it and a non-null `passed` replaces the judge's verdict (`shinpan.apply_verified`); a belt counts those only once the Verifier is calibrated | [verifier.py](../switchit/verifier.py): `workspace_of`, `rebuild_status`, `coverage`, `open_sandbox`, `check_commands`, `verify_rollout`, `load_verified`, `append_verified`, `register` | `kumite/<category>/verified.jsonl` |
| Teacher data | Ask a teacher model what to do at a clan's own decision points (the recorded answer is never shown), keep each answer in a cache before using it, count dollars against a cap, and build a Forge dataset whose learned turns are the teacher's replies; checked against the sealed kata and drills before any call; `forge plan --method distill` stages it like sft | [distill.py](../switchit/distill.py) | `forge/<clan>/distill/{teacher_cache.jsonl,spend.json,dataset/}` |
| Best-of-N: the student's best tries | `forge bestofn`: the student plays each train kata of one clan N times (Kumite rollouts with a temperature and a seed per try, as request fields; live adapters forward `max_tokens`; of them only `endpoint:` adapters also forward temperature and seed). Every train kata is checked against the sealed kata and drills before any call. Judged by the rules, a model, or the Verifier (sandbox where rebuildable, else rules), with `judged_by` per try. The best clean success per kata (sandbox-run with no refused, blocked or unsupported call, or replayed with no off-script call; score, then turns, then k; identical tries once) becomes an example with every assistant turn learned. Failed tries against it become preference pairs at the first message where they part. One meter prices the student and a model judge against `--max-usd`, and every live call carries the `max_tokens` it was priced with (an adapter that cannot cap output is refused). Tries are kept one line each, so a stopped run continues; a sandbox that would not open is retried only for a new starting commit. The dataset loads like `forge dataset` (`method: "bestofn"`, plus `pairs.jsonl`) | [bestofn.py](../switchit/bestofn.py): `build`, `attempt_seed`, `read_attempts`, `common_prefix`, `register` | `forge/<clan>/bestofn/attempts.jsonl`, `spend.json`, `dataset/` |
| Preference training (DPO) | `forge plan --method dpo`: reads the best-of-N dataset (`pairs.jsonl`, at least `MIN_DPO_PAIRS` = 20 train pairs, else not runnable with what it needs), plans like sft (`ml.g5.xlarge`, estimate 3 × the pairs' tokens, a guess; duration cap; cost) and stages through `prepare.py --forge DIR --method dpo` (`forge-pairs.jsonl`, `forge_dpo.py` + `forge_sft.py`, `beta` 0.1, 2 epochs, lr 5e-5, batch 1). In the job: labels only on the final reply of each side (prompt tokens -100; a pair that does not fit or whose template re-renders history is skipped, never cut); reference log-probabilities once, with the LoRA layers off; loss `-log sigmoid(beta × ((pc − rc) − (pr − rr)))`; frozen base checked; then forge_sft's paired drill gate. Report adds beta, pairs used/skipped, mean reward margin and share preferring chosen, before and after. Starts from the base model, not an sft adapter | [forge.py](../switchit/forge.py) (`build_plan`), [prepare.py](../../SwitchUp/LoRA-Route/prepare.py), [forge_dpo.py](../../SwitchUp/Retraining/forge_dpo.py): `pair_messages`, `encode_pair`, `sequence_logprob_reference`, `dpo_loss_reference`, `dpo_loss`, `train`, `run` | `forge/<clan>/spec-dpo.json`, `plan-dpo.json`; job: `report.json`, `replay.json`, adapter |
| Training rounds | Record each attempt to improve a clan's model as a round: the dataset it uses (sft, teacher data, best-of-N winners, or the pairs for dpo; a dataset built by another method is refused), the Forge plan (command, machine, cap, cost; a plan that cannot run yet is kept as blocked), then the verdict from the paired comparison of `grading.compare_results` (accepts the worker's `replay.json`; drills the base already got right form the regression set, marked not applicable when the base passed none; with `--train-digests` each drill gets the digest of its opening request from the round's drills (`drill_digests`); replay cases pass on score, with text replies judged above the base score, and a falling paired score fails the gate). Writes `gate.json` and a one-page `report.md`, appends every action to an append-only ledger, lists rounds with costs and totals. Each round writes its `spec.json`; the plan's runner is optional (`--runner sagemaker`, default none). `round evaluate` replays the round's drills against any `endpoint:NAME` with the worker's replay settings and scorer (temperature 0, 256 new tokens, the context skip rule on an estimate, `bench.score_action`; `--remote`, optional `--max-usd`), base from `--base-endpoint` or `--base-results`; a drill either side errored on is left out of the pairing; it records the endpoint, its fingerprint, the counts and whether the run was partial; `round results --evaluated` judges it (`--allow-partial` for a partial run). Plans carry `plan_version` 2 and hardware-neutral `estimate_gpu_hours`, which round.json, the ledger, `round list` and the report show. Never launches anything, no AWS call | [rounds.py](../switchit/rounds.py): `new_round`, `evaluate`, `record_results`, `read_replay`, `drill_digests`, `round_drills`, `list_rounds`, `load_round`, `register` | `rounds/<id>/{round.json,manifest.json,spec.json,plan.json,gate.json,report.md,evaluate/}`, `rounds/ledger.jsonl` |
| Router (Katana) | Pick the model for a category from `routes.json`; accept a route only from a trial that passed an approved bar, keep the evidence, roll back to the previous route | [router.py](../switchit/router.py) | `routes.json` |
| Live re-check | Sample a promoted student's live routed calls (route log lines joined to Perch's trace records by trace and model; uncaptured and failed calls counted apart), ask the sensei each stored request twice with no recorded hint, score the stored answer and the second sensei answer against the first with `bench.score_action`, and judge the high end of the paired gap (sensei self-agreement minus student agreement) against the belt's `max_gap` (`too_few_calls` under 20, `below_belt`, `ok`); optional whole-task Shinpan model judge kept under its own `.../no-reference` judge id, advisory until that id has a calibration entry, with 20+ tasks judged and at most 20% judge errors (errors left out, not failures); spend capped for live models; `--apply` demotes on `below_belt` with the report as evidence in the route history | [recheck.py](../switchit/recheck.py): `join`, `sample`, `score_call`, `max_gap_of`, `judge_id_of`, `whole_tasks`, `run`, `demote`, `register`; [router.py](../switchit/router.py): `rollback(evidence, action)` | `recheck/<clan>/<time>.json` |
| Mission log (route log) | Append one line per routing choice (time, category, confidence, original and chosen model, reason, watch or live), never message content; daily files and summaries | [routelog.py](../switchit/routelog.py) | `routelog/` folder |
| Grading | Offline testing of trajectory building, the split, clans and retraining: a deterministic planted corpus (five kinds of work, noise, near-duplicate retries, forks); purity, NMI, ARI, stability over seeds and resamples, sensitivity to k, classifier accuracy and unsure rate, drift, split leakage; paired base-vs-candidate comparison (exact McNemar, paired bootstrap, regression set, digest leakage) with a gate verdict. Method in [testing-methodology.md](testing-methodology.md) | [grading.py](../switchit/grading.py): `planted_corpus`, `grade_clans`, `grade_planted`, `grade_store`, `compare_results`, `digest_leakage` | `sova grading clans`, `sova grading retrain` |
| Endpoints | Name a model served anywhere that speaks OpenAI chat completions (base URL, model, the **name** of the key's environment variable, extra headers, timeout), or a SageMaker endpoint (`--kind sagemaker`). No secret is stored: key-like `--key-env` values and other providers' key variables (without `--allow-provider-key`), credentials or credential-named fields in URLs or headers, control characters, and plain http to anything but `localhost` or a loopback IP (without `--allow-http`) are refused. `endpoint:NAME` is an adapter spec everywhere (`trial.build_candidate`, `providers.build_adapter`); the key is read at call time and sent as a Bearer token, and redirects are refused (`providers.open_no_redirect`, used by every keyed adapter). A `fingerprint` of the record (kind, address, model, SageMaker name and region, key variable) goes into duel rows, route entries and their evidence; promote refuses a changed record, Perch falls back on a mismatch, and `add --replace`/`remove` refuse a routed name without `--force`. `check` is offline unless `--remote` (one made-up request; status and latency only) | [endpoints.py](../switchit/endpoints.py): `make_record`, `add`, `remove`, `get`, `build`, `fingerprint`, `routes_using`, `check`, `EndpointAdapter`, `register` | `endpoints.json` |
| Hideout | One way to host: Amazon SageMaker. Plan hosting a model on your own SageMaker with no AWS call: Model, EndpointConfig and Endpoint request JSON for an OpenAI-chat-compatible LMI or vLLM container (or inference components for a LoRA adapter, unverified against live AWS), `deploy.sh` that refuses unless `HIDEOUT_APPROVED=yes`, `teardown.sh`, a rough cost estimate marked check current AWS pricing, a README. `--image` is required, secret-looking `--env` is refused. `status` prints the `aws` command and does not run it; `status --register` records the endpoint as `endpoint:NAME` (sagemaker kind) with no AWS call | [hideout.py](../switchit/hideout.py): `plan`, `status`, `register_endpoint`, `estimate`, `parse_env`, `build_documents` | `runs/hideout/<name>/` bundle in the data folder |
| `sagemaker` provider | `sagemaker:ENDPOINT` (or `ENDPOINT/COMPONENT`) as a duel student and a katana route: `InvokeEndpoint` with an OpenAI chat body, SigV4 in the standard library, keys only from `AWS_*` environment variables or explicit config, `remote=True` required. Also reachable as a registered `endpoint:NAME` of kind sagemaker. Perch `--strike` answers a hosted route from the endpoint (JSON or event stream) and falls back to the original provider, logging it, when the endpoint fails | [sagemaker_adapter.py](../switchit/sagemaker_adapter.py): `SageMakerAdapter`, `sign_request`; [proxy.py](../switchit/proxy.py): `_hosted`, `hosted_chat_reply`; [router.py](../switchit/router.py): `HOSTED_PROVIDERS` (`endpoint`, `sagemaker`), `is_hosted`, `hosted_target`, `note_fallback` | Normalized replay results; Glide log lines |
| Workflow discovery | Group traces using text similarity and tool overlap | [workflow_discovery.py](../switchit/workflow_discovery.py): `group_workflows` | Provisional workflow groups |
| Workflow review | Save/load maps and preserve reviewed edits when requested | [workflow_review.py](../switchit/workflow_review.py): `apply_edits` | `workflows.json`; not an executable workflow builder |
| Case selection and fixtures | Select common, costly, risky, failed cases; attach reference behavior, default checks and recorded tool fixtures | [cases.py](../switchit/cases.py): `select_cases`, `default_checks` | `cases.json` |
| Provider adapters | Convert requests/responses and provide recorded, mock, OpenAI-compatible, Anthropic and Bedrock interfaces | [providers.py](../switchit/providers.py) | Normalized replay results and capability declarations |
| Replay engine | Run selected cases, optionally continue with recorded fixtures, checkpoint and resume | [replay.py](../switchit/replay.py): `run_replay`, `replay_case`, `_chain_target_turns` | `results.json`, `run_state.json` |
| Checkpoints | Calculate run identity and load resumable state | [checkpoints.py](../switchit/checkpoints.py) | Run fingerprint and saved state |
| Evaluation | Evaluate declared checks, compare tools, classify pass/fail/error/uncertain | [evaluation.py](../switchit/evaluation.py): `evaluate_check`, `compare_tools`, `finalize_case` | Per-case verdicts and findings |
| Aggregation | Aggregate findings, usage and capability gaps; prioritize fixes | [aggregation.py](../switchit/aggregation.py): `aggregate` | Run summary |
| Reporting | Assemble/persist reports and render self-contained HTML | [reporting.py](../switchit/reporting.py), [report_html.py](../switchit/report_html.py) | `report.json`, `report.html` |
| Synthetic demonstration | Provide bundled records without reading personal traces | [demo_data.py](../switchit/demo_data.py), [examples](../examples) | Demonstration inputs |

Local importer functions cover Claude Code, Codex, Cursor (CLI and editor), OpenCode, OpenClaw, Cline, Aider, Gemini CLI, Copilot CLI, Muse, and Grok Build. Source completeness varies by format.

Capability presence is not a correctness certification.

## One pipeline

SwitchIt has one data model, the call, and one pipeline over it: import → store → trajectories, with profile, map, cases, replay and report reading the same store. The reviewed-workflow replay gate that SwitchUp uses to verify a change before activating it lives in [`SwitchUp/Gate/`](../../SwitchUp/Gate) and is importable as `switchit.switchup.*`; see [the gate](../../SwitchUp/docs/gate.md).

## Actual dependency structure

```mermaid
flowchart TD
    Skill[Companion skill] -. finds session paths .-> CLI[cli.py]
    CLI --> Layouts[importers/layouts.py]
    CLI --> Import[importers/]
    Import --> Helpers[Shared parsing helpers]
    CLI --> Normalize[normalization.py and redaction.py]
    CLI --> Store[storage.py]
    Store --> Hierarchy[hierarchy.py and usage.py]
    CLI --> Analysis[profiling.py / trajectories.py / roost.py / bench.py / bar.py / trial.py / kumite.py / shinpan.py / router.py / routelog.py / workflow_discovery.py / workflow_review.py / cases.py]
    CLI --> Providers[providers.py]
    CLI --> Replay[replay.py]
    Replay --> Evaluation[evaluation.py]
    Replay --> Checkpoints[checkpoints.py]
    CLI --> Reports[aggregation.py / reporting.py / report_html.py]
    CLI --> Demo[demo_data.py]
    Replay -. calls supplied adapter .-> Providers
    Store --> Disk[Local JSON artifacts]
    Replay --> Store
    Reports --> Store
```

The CLI is the orchestrator. The skill supplies agent instructions; it does not execute the harness by itself.

Importing a parser, discovery, hierarchy, workflow discovery, or evaluation module does not eagerly load the CLI, providers, replay, or reporting.

## Data artifacts and boundaries

```text
.switchit/                     default configurable state directory
├── store.db                   normalized calls, traces, sessions, provenance (SQLite)
├── profile.json               optional analysis of imported usage
├── app_config.inferred.json   optional editable inferred configuration
├── trajectories/              train.jsonl, holdout.jsonl, set_aside.json, summary.json
├── taxonomy.json              Roost's task categories; edit names to rename or merge
├── workflows.json            inferred/reviewed task groupings
├── cases.json                selected inputs, historical evidence and checks
└── run/                      overridable with a run-directory option
    ├── run_state.json        checkpoint and run fingerprint
    ├── results.json          per-case replay results
    ├── report.json           structured comparison report
    └── report.html           self-contained human-readable report
```

`store.db` organizes source material into calls → traces → sessions. `import` writes it without holding every call (on 247k real calls: 1.7 GB peak, down from 7.3 GB), and `trajectories` reads it one trace at a time; the other stages load it whole. Workflow grouping operates on traces. Case selection uses both the store and workflow map. Replay consumes cases; reporting consumes cases and completed results, plus adapter capability information.

This is local file persistence, not a hosted database or multi-tenant service. The store is a single-writer SQLite file, replaced in one step on each import.

Live model replay requires explicit remote opt-in. Recorded tool fixtures can be supplied during replay, but the harness does not execute actual Supermemory, messaging, payment, or other business tools. A live target model can still incur inference charges when tool results are recorded fixtures.

## TypeScript implementation: separate port

The Node package is now a thin launcher for the single Python engine.

| File | Responsibility |
| --- | --- |
| [python-bridge.js](../harness-js/lib/python-bridge.js) | Validate the selected Python interpreter and forward arguments, streams, exit codes and signals |
| [switchit.js](../harness-js/bin/switchit.js) | Launch `python -m switchit.cli` |

The duplicate TypeScript engine has been removed. Node users install the Python engine separately, and may select its executable through `SWITCHIT_PYTHON`. See [distribution](distribution.md) for packaging and installer checks.

## Agent skill and packaging

| Location | Responsibility |
| --- | --- |
| [skills/switchit/SKILL.md](../skills/switchit/SKILL.md) | Guides workflow review, defining checks, replay and interpreting uncertainty |
| [scripts/install-skill.sh](../scripts/install-skill.sh) | Shell installation path for the skill |
| [npm/bin/install.js](../npm/bin/install.js) | `switchit-skill` installer; copies the bundled skill to `~/.agents/skills/switchit` |
| [npm/skills/switchit/SKILL.md](../npm/skills/switchit/SKILL.md) | Installer package's skill copy |
| [harness-js/skills/switchit/SKILL.md](../harness-js/skills/switchit/SKILL.md) | Node harness's skill copy |
| [pyproject.toml](../pyproject.toml), [harness-js/package.json](../harness-js/package.json) | Harness package metadata and executable entry points |

The skill installer and the JavaScript harness are distinct npm packages with different jobs. Multiple skill copies require release-time synchronization.

## Verification modules

Python tests are organized around core import/analysis, agent session shapes, trajectories, provider conversion, runner behavior, CLI, the SwitchUp gate, and Muse/Grok importers. See [tests](../tests). Sample JSON/JSONL/OTLP/config inputs live in [examples](../examples).

The suite covers importers, trajectories, replay correctness, public commands, the SwitchUp gate and packaging. Optional-format tests skip when their dependencies are unavailable.

The Node launcher and skill installer have substantive protocol, process, packaging and isolated-install tests. Business logic is shared by forwarding to Python.

## Proposed extensions and their attachment points

| Proposed module — not implemented | Attaches to | Purpose |
| --- | --- | --- |
| Additional vendor relationship capture | Source importers and `trajectories.py` | Extend tested source schemas and recover more explicitly recorded relationships |
| App-specific workflow templates | SwitchUp's `workflow_builder.py` | Supply reviewed parameterization, business outcomes and representative cases |
| Native agent runtime integrations | SwitchUp's `runtime_adapters.py` and `composer.py` | Implement/test vendor-specific wrappers and live compatibility rather than assuming execution from importer support |
| Hermes/OpenClaw capture adapters | Import boundary and canonical store | Capture host-specific actions, IDs, skills, configuration and outcomes |
| Native Hermes plugin | CLI plus host hooks | Make selected capture and assessment available inside Hermes |
| Isolated environment runner | Replay engine | Prepare/reset memory and tool state; validate effects in staging |
| Versioned workflow registry | Artifact persistence | Store reusable contracts, fixtures and test history |
| CI/team reporting | Reports and run metadata | Apply reviewed thresholds and share change evidence |

Supermemory belongs at the business-tool/context boundary in this design. It should not be added as a chat-model provider. Dedicated live memory evaluation would require new adapters and controlled state.

## Working on a module

Edit the owner module. Existing dictionary-based inputs/outputs and function signatures remain the contracts for this extraction. Importer dispatch accepts an explicit registry for isolated use.

Run the relevant existing tests and the module boundary tests, then the full offline suite with `python3 -m unittest discover -s tests`. Parser fixtures belong at the importer boundary; hierarchy fixtures should test recorded containment; workflow quality evals belong with the future implementations.

Source coverage is uneven, workflow grouping remains heuristic, native agent wrappers are not supplied, and live workflow portability has not been established by synthetic tests.
