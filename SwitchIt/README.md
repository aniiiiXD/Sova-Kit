<h1><img src="docs/banner.svg" alt="SwitchIt" width="100%"></h1>

SwitchIt is Sova-Kit's trace module. Follow an agent run from the original request through its decisions, tool receipts, and eventual outcome. Review the source evidence before deciding what to replay or improve. [Trace collectors](Traces/README.md)

![SwitchIt links TradesBench call 8 to appointment 5 and follows the dispatch timeline to the no-show cutoff and scheduled arrival.](docs/booking-trace.svg)

## Use cases

- **Investigate a missed appointment.** A published TradesBench run accepted a booking that later ended in a company no-show. The call and appointment IDs connect the booking receipt to the final simulator state. [Published run](https://huggingface.co/datasets/adityabressl/trades-bench/tree/0c3983bb519c9885a63f3085818ca516e3ec2067/runs/seed5/gpt-6.1-sol-xhigh-a2)
- **Prepare a provider switch.** Import representative sessions, select cases, and write checks for the outcomes the new provider needs to preserve. [Module map](docs/module-map.md)

## Review a trace

Start with a supported agent export or trace file. `api.build_trajectories()` lays each trace out in order: the request, each reply and tool call, and the tool result that came back. Keep trace IDs when passing reviewed evidence to SwitchUp. [Module map](docs/module-map.md) · [SwitchUp](../SwitchUp/README.md)

## Migration and replay

Use the SwitchUp functions in `switchit.api` (`create_project`, `prepare_update`, `verify_update`, ...) to operate a SwitchUp project. [SwitchUp guide](../SwitchUp/docs/switchup.md)

**Codex, Claude Code, OpenCode, Cursor, Grok, and Muse are the agents SwitchIt reads: it captures their sessions, lays them out as trajectories, and tests whether another agent or provider can reproduce the required outcomes.**

SwitchIt! helps teams move AI workflows from one provider to another with evidence that the important behavior survives the move.

The harness ingests authorized traces and application configuration, maps the workflows people actually use, selects representative replay cases, runs them against a target provider, and compares task outcomes, tool behavior, latency, and token usage. It produces a migration report with failures, uncertainties, and concrete changes needed.

The companion skill guides an agent through reviewing the evidence, resolving ambiguous workflows, and preparing a migration plan. The harness performs the reproducible imports, replays, comparisons, and checks. Use `$switchit` from any project to ask for a provider migration plan or a verified switch; see the [skill](skills/switchit/SKILL.md), the [system map](docs/system-map.svg), and the [migration run](docs/migration-run.svg).

First milestone — shipped in `switchit/`: JSON/JSONL, OTLP, Langfuse-style, and Parquet importers; one recorded baseline adapter; mock and live (OpenAI-compatible, Anthropic, Bedrock Converse) target adapters; and a complete offline replay loop with JSON + HTML reports on synthetic traces.

For module ownership, see the [module map](docs/module-map.md). SwitchIt is one pipeline over one data model, the call. The replay gate SwitchUp uses before activating a change lives in SwitchUp: see [the gate](../SwitchUp/docs/gate.md).

SwitchIt is a Python library with no command line: coding agents and, later, a UI call `switchit.api`. Every function, its arguments and what it returns: [API reference](docs/api-reference.md). Moving from the old commands: [api-migration.md](docs/api-migration.md).

## Install

```sh
pip install .            # from this repository
```

```python
import switchit
from switchit import api

switchit.__version__
```

The core is stdlib-only. Add extras only if you need them: `pip install 'switchit-harness[parquet]'` for Parquet imports, `'switchit-harness[bedrock]'` for the Bedrock adapter.

To install the companion `$switchit` agent skill for tools that read `~/.agents/skills`:

```sh
./scripts/install-skill.sh
```

## Quick start (fully offline, no credentials)

```python
from switchit import api

# One call on the bundled synthetic demo dataset:
result = api.run_pipeline(demo=True, state_dir="/tmp/switchit-demo")
result["report"]["html"]          # /tmp/switchit-demo/run/report.html
result["report"]["verdicts"]      # {"pass": ..., "fail": ..., "error": ..., "uncertain": ...}

# Or step by step on the files in examples/:
api.import_sessions(jsonl=["examples/traces.jsonl"], app_config="examples/app_config.json")
api.map_workflows()                  # provisional workflow map in workflows.json
api.map_workflows(keep_edits=True)   # re-runs keep your edits
api.select_cases()                   # edit cases.json to add real success checks
api.replay_cases()                   # recorded baseline vs mock target, checkpointed
api.write_report()                   # report.json + report.html
```

In Sova-Kit, these functions use `Sova-Kit-data/workspace/` alongside the checkout. `state_dir=` selects a custom workspace. Every function returns plain data and prints nothing; an earlier step that has not run raises `api.NotReadyError`.

## What each stage produces

| Stage | Artifact | Notes |
|---|---|---|
| `import_sessions` | `<state-dir>/store.db` | Canonical sessions, traces, calls, in one SQLite file (one row per call, indexed by trace). An older `store.json` still loads. Secrets redacted at import — redacted content is the only content stored, replayed, or reported. Usage provenance kept separate: `recorded` / `estimated` / `unknown`. Sources: your exports **and** the coding-agent session paths you pass with `agents={"AGENT": PATH}`. |
| `build_trajectories` | `trajectories/train.jsonl`, `holdout.jsonl`, `set_aside.json`, `summary.json` | Each trace's calls in order as steps (user, assistant, tool), with no repeated history. Usable trajectories are split into train and holdout by group: one session (forks and subagents included) and sessions opening with the same request always land on the same side. Trajectories with no user request or no model reply are set aside with the reason. **Roost** first groups the usable trajectories into task categories found in the data (words asked, actions taken, file types touched), names each group by what sets it apart, and saves them to `taxonomy.json`; each category then gives holdout its share, and every trajectory carries its `category`. It also records what each category's work cost and how it went, overall and per model. `holdout=0.2`, `seed=`, `only=AGENT`, `prices=` (dict or file), `job_types=False`. |
| `list_job_types` | reads `taxonomy.json` | Shows each category: name, size, agents, actions, then a profile of each category and its main models: median tokens, active time (gaps over 10 minutes are idle), dollars when `prices` gave them, share of tasks that ended with a reply, failed tool results, model errors, follow-up turns. These are signals read from the trajectories, not a judge's verdict. Rename a group by editing its `name`; the name survives the next run, and two groups given one name become one category. |
| `profile` | `profile.json` + `app_config.inferred.json` | Digs through the sessions: system prompts, tool inventory with schemas inferred from observed calls, provider/model mix, error samples. The inferred app config is a ready-to-edit starting point. |
| `map_workflows` | `workflows.json` | TF-IDF + tool-overlap grouping with confidence and uncertainty flags. Labels are triage aids; set `"edited": true` and fix names/members to correct them. |
| `select_cases` | `cases.json` | One case per selected trace covering common, costly, risky, and failed workflows, with default checks. Edit to add explicit success checks — a historical model response alone is not proof of success. |
| `replay_cases` | `run/results.json` + `run/run_state.json` | Same cases through baseline and target adapters. Tool proposals are captured, never executed. Checkpointed after every case; a fingerprint refuses to resume after cases, adapters, or runner code changed. |
| `write_report` | `run/report.json` + `run/report.html` | Verdicts (pass / fail / error / uncertain), failure groups, capability gaps, prioritized fixes, usage by provenance. Local, self-contained HTML. |

## Connectors

- **Inputs:** OpenTelemetry/OTLP JSON (`otlp=[...]`), JSON/JSONL (`jsonl=[...]`), Langfuse-style exports (`langfuse=[...]`), and Parquet / ZIP-of-`traces.parquet` (`parquet=[...]`, needs the optional `pyarrow` package). A simple app configuration (`app_config=`, a dict or JSON file) supplies prompts and tool definitions.
- **Providers:** recorded baseline and mock adapters for offline work; OpenAI-compatible HTTP, Anthropic Messages, and Amazon Bedrock Converse for live tests. Provider presets fill in the details: `target="grok"` (xAI), `groq`, `deepseek`, `mistral`, `openrouter`, `together`, `fireworks`, `ollama` (free, fully local), `vllm` (local). Meta Llama runs through `ollama`/`vllm`/`together`/`fireworks`/`bedrock`.
- **Secrets:** environment variables only — `OPENAI_API_KEY`, `XAI_API_KEY`, `GROQ_API_KEY`, `ANTHROPIC_API_KEY`, the standard AWS chain, and so on per provider. No function takes a key, and keys are never written to files. Local import and analysis do not contact a provider.
- **Memory services:** products like Supermemory are business tools your agent calls, not chat-completion providers — so they are captured as tool proposals during replay, never executed, and are not replay targets.

## Live replay is an explicit opt-in

```python
# OPENAI_API_KEY is set in the environment, never passed in code
api.replay_cases(target="openai", target_model="gpt-4o-mini", remote=True)
```

Without `remote=True`, live targets raise `api.RemoteDisabledError` and nothing is sent. With it, the redacted case requests are sent to the target provider and billed accordingly; usage is recorded from provider responses, and requests that fail before a response keep their consumption counted separately as unknown.

## Traces you already have: coding agents

Most developers already have rich agent traces on disk without ever instrumenting anything. SwitchIt reads them, with the same redaction and provenance rules as every other source. It never searches your home folder: you (or an agent following the [Pellet skill](skills/pellet/SKILL.md)) find the sessions and pass their paths.

```python
api.import_sessions(agents={"codex": "~/.codex/sessions", "claude-code": "~/.claude/projects"})
api.profile()              # prompts, tool schemas, and provider mix
api.build_trajectories()   # ordered trajectories, kinds of work, split into train and holdout
api.list_job_types()       # the kinds of work found, to review and rename
```

### The Dojo: train cheaper models on your own work

Your sessions become **kata** (tasks). The kinds of work in them are **clans**. Each clan's held-back kata are forged into **shuriken** (tests). Cheaper **students** (candidates) **duel** your **sensei** (the reference: the model you use now) on those tests, and only one that earns its **belt** (the bar) gets the **katana** (the route): your calls for that clan are cut over to it, watched first. The API uses the plain words.

```python
api.import_sessions(agents={"claude-code": "~/.claude/projects"})
api.build_trajectories()            # sessions into tasks; a sealed holdout kept back
api.list_job_types()                # the kinds of work found, with cost and outcomes
api.make_tests()                    # tests from each kind's sealed tasks
api.draft_bar()                     # draft the bar per kind
api.approve_bar("CLAN")             # a bar only counts once you approve it
api.compare_models(["KIND:CHEAPER"], reference="KIND:MODEL", prices="prices.json")
                                    # candidates vs the reference (live models need remote=True)
api.promote_route("CLAN")           # route the kind, only if a candidate met the bar
relay = api.start_relay(watch=True) # sorts each call and logs the route, still sends it to your model
api.route_log()                     # what would have been routed, and why
api.demote_route("CLAN")            # put the previous route back
relay.stop()
```

A student earns its belt only when the low end of its score (a 95% range, not the average) clears the belt, it comes within `max_gap` (0.05) of the sensei on the same drills, it is not dearer than now, and at least 30 drills were scored. The score is word matching (right tool, similar arguments, similar text), so it is a first filter, not proof.

Nothing routes by itself: it takes a bar you approved, a comparison that passed it and an explicit `promote_route`. The relay (Perch) changes models only with `live=True`, and only within the provider the call arrived on.

How good is it: [Grading](docs/testing-methodology.md) (`api.grade_job_types(planted=True)`, `api.grade_job_types()`, `api.retrain_gate(base, candidate)`) scores trajectory building, the split, clans and the classifier against a planted corpus, and gives a paired gate verdict for retraining results.

#### Hideout: one way to host: Amazon SageMaker

A student does not have to live at someone else's API. Any server that speaks OpenAI chat can host it (see *Your own model: any infrastructure* below). **Hideout** is the Amazon option: it plans a model on your own SageMaker endpoint, and the same comparison, bar and routing rules then apply to it.

```python
api.plan_hosting("Qwen/Qwen2.5-1.5B-Instruct", "qwen-hideout", "ACCOUNT.dkr.ecr.REGION.amazonaws.com/IMAGE:TAG",
                 instance="ml.g5.xlarge", region="us-east-1", env={"OPTION_MAX_MODEL_LEN": "2048"})
                                    # writes a bundle under runs/hideout/qwen-hideout; no AWS call
# after you approve the commands and cost, in a shell: HIDEOUT_APPROVED=yes bash .../qwen-hideout/deploy.sh
api.hosting_status("qwen-hideout")["command"]    # the aws status command, returned, never run
api.register_hosted_endpoint("qwen-hideout")     # records endpoint:qwen-hideout; no AWS call
api.compare_models(["endpoint:qwen-hideout"], reference="KIND:MODEL", prices="prices.json", remote=True)
api.promote_route("CLAN", endpoint="qwen-hideout")   # only if it met the bar
api.start_relay(live=True)          # that kind's calls are answered by your endpoint
# billing stops when the endpoint is deleted: bash .../qwen-hideout/teardown.sh
```

- **The bundle**: Model, EndpointConfig and Endpoint request JSON for an OpenAI-chat-compatible LMI or vLLM container, `deploy.sh`, `teardown.sh`, a README and a cost estimate. `deploy.sh` refuses unless `HIDEOUT_APPROVED=yes`, so creating billable resources is always your decision, made on the exact commands.
- **`image` is required** and never guessed; the error points to AWS's list of available images. `env` refuses names that look like secrets (`TOKEN`, `KEY`, `SECRET`, `PASSWORD`).
- **Cost**: a small table of us-east-1 on-demand prices with its source, marked *check current AWS pricing*. An instance not in the table gets no estimate. The endpoint bills until it is deleted.
- **`adapter="s3://.../model.tar.gz"`** serves a LoRA adapter as an inference component on a base component, and `sagemaker:ENDPOINT/COMPONENT` names it. That wiring is **unverified against live AWS**; the generated README says so.
- **`sagemaker:ENDPOINT`** calls `InvokeEndpoint` with an OpenAI chat body, signed with SigV4 in the standard library (checked against AWS's published examples). Keys come only from `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` and `AWS_SESSION_TOKEN`, the region from `AWS_REGION`; they are never written down, and live use needs `remote=True`.
- **`register_hosted_endpoint`** writes a `sagemaker`-kind record (endpoint name, component, region) to `endpoints.json` so the endpoint is `endpoint:NAME` like any other. It makes no AWS call; whether the endpoint is up is for the returned status command to show.
- **Live routing**: a route to a `sagemaker:` or `endpoint:` candidate applies whichever provider the call arrived on, and Perch answers OpenAI chat calls from your endpoint, in the client's shape (JSON, or an event stream if it asked to stream). If the endpoint fails, or the call is not OpenAI chat, the call goes to the model the client asked for and the route log says so. `watch=True` only logs.
- **Not verified**: a real endpoint, the container image you choose, and the price table. No AWS call is made by anything in the kit's tests.

#### Kumite and Shinpan

Shuriken grades one next step with the recorded conversation fed in. **Kumite** lets a student drive a whole sealed kata from the opening request: a tool call that matches a recorded one (same tool, similar arguments) gets the recorded result, any other call gets `[no recorded result for this call]` and counts as off-script, and later recorded user messages are fed in after a text reply. A run stops on its final reply, at the turn cap (twice the recorded steps) or on a provider error. Nothing is ever executed.

**Shinpan** judges whether each rollout finished the task. The offline `rules` judge passes a rollout with a final reply, at least half the kata's key recorded tool actions reached, and no off-script destructive call (`rm -rf`, `drop table`, `reset --hard`, `push --force`, delete/remove/destroy tools...). A model judge (`judge="fireworks:MODEL"`, with `remote=True`) answers a fixed rubric in strict JSON; anything malformed is an error, never a pass.

```python
api.run_whole_tasks(["KIND:CHEAPER"], reference="KIND:MODEL", categories=["CLAN"], judge="rules",
                    prices="prices.json", max_tasks=20)          # live models need remote=True
api.judge_rollouts(["KIND:CHEAPER"], judge="fireworks:MODEL", remote=True)   # judge stored rollouts again
api.calibrate_judge("labels.jsonl")      # {"rollout_id": "r...", "label": "yes"|"no"} per line
api.calibrate_judge("labels.jsonl", source="verifier")   # the Verifier's verdicts, same rule
api.approve_bar("CLAN", min_success=0.7, max_success_gap=0.1)
```

The table shows each student's task success rate, the low end of its 95% range, the gap to the sensei, the off-script rate and dollars per kata. Rollouts are kept one line each in `kumite/<clan>/rollouts.jsonl`, so a run resumes, and verdicts in `verdicts.jsonl` per judge. A judge is calibrated once at least 20 of your labels agree with it closely enough: its false-pass rate (your no's it passed) is at most 0.1. `min_success` and `max_success_gap` are unset unless you set them; a belt that sets them also needs whatever decided the successes to be calibrated, and the duel rows of that clan carry the kumite numbers so `promote_route` checks them again. Where the Verifier decided a rollout (see Verify), its verdict replaced the judge's, so the judge's calibration does not vouch for it: `calibrate_judge(labels, source="verifier")` measures the Verifier's verdicts in `verified.jsonl` against the same labels with the same rule (at least 20 labelled rollouts it decided, false-pass at most 0.1). Each row counts how many verdicts the judge and the Verifier decided and carries `judge_calibrated` and `verifier_calibrated`; the belt fails it with `judge_not_calibrated` or `verifier_not_calibrated` for whichever decided some and is not calibrated. The student text a rollout stores (each step's text, the final reply) is redacted as import redacts.

#### Forge: raise your own disciple

When no cheaper API model earns a clan's belt, you can train your own: a **disciple**, a small open model with a LoRA adapter trained on that clan's train kata.

```python
api.build_dataset("CLAN", finished_only=True)   # chat examples from the train tasks, checked against the sealed ones
api.training_plan("CLAN", "sft")                # writes spec-sft.json (what to train) and plan-sft.json; launches nothing
api.training_plan("CLAN", "sft", runner="sagemaker")   # adds the Amazon command, machine, duration cap and cost
```

`build_dataset` keeps whole conversations, with tool calls and results, in the same shape as a drill. It marks the assistant turns to learn, learns each repeated decision once, cuts examples to `max_tokens`, and keeps whole sessions apart for validation. It writes nothing if any example shares a session, an opening request or a decision point with the sealed kata or the clan's shuriken drills. The manifest records a digest of every source kata.

`training_plan(category, "sft")` writes a portable **training spec** ([docs/training-spec.md](docs/training-spec.md)): the dataset files with digests, the pinned Qwen2.5-1.5B-Instruct, a rank-8 LoRA and its settings, the expected adapter, the drills and gate rule, and the leakage guarantees. Any GPU can run it. With `runner="sagemaker"` the plan also gives the command that stages it on one `ml.g5.xlarge` through the reference runner (`SwitchUp/LoRA-Route/prepare.py --forge spec-sft.json`), which trains, then replays every drill with the adapter on and off. It passes only if the adapter's gain is clearly above zero. Then duel the served disciple against your sensei as usual. The `deepdream` plan says what it still needs. Launching is yours to approve. Which method to use when, base models, data cleaning, leakage, the gate and the cost per option: [docs/retraining-deep-dive.md](docs/retraining-deep-dive.md).

#### Teacher data

Your own kata are written by the model you use now. When a stronger model might do better at the same decision points, ask it, and train your disciple on its answers.

```python
api.distill("CLAN", "KIND:MODEL", max_usd=5, prices="prices.json", remote=True)
api.training_plan("CLAN", "distill")    # same run as sft, on the teacher's answers
```

`distill` checks the clan's train kata against the sealed kata and the drills first, and asks nothing and writes nothing if any of them leak. Then it picks up to `max_points_per_task` decision points per task (the same turns `build_dataset` would learn), shows the teacher the conversation so far without the recorded answer, and keeps the teacher's reply as the turn to learn. Every answer is stored in `forge/<clan>/distill/teacher_cache.jsonl` before it is used, so running again asks nothing, and a run stopped by the dollar cap picks up for free. A live teacher needs `remote=True`, a price in `prices` and `max_usd`; before each call it stops if the call could take the total over the cap, and `spend.json` keeps the running total. The dataset is written only when every chosen point is answered, or with `partial=True`. A mock teacher (`mock:canned`) costs nothing and is for trying the flow.

#### Near-duplicate retries stay on one side

The split now also keeps together sessions whose opening requests share at least 80% of their words, or where one is the other with one word added at the end, so a retry with an added "Thanks." cannot be trained on and then graded on. Requests under three words are ignored. Tagged context blocks, such as the `<environment_context>` Codex puts in its first message, are left out before comparing, as Roost leaves them out, so sessions in different folders are not mistaken for one ask. `trajectories/summary.json` reports how many near-duplicate pairs were found, how many groups they joined and the largest group. This changes the split of an existing store: run `build_trajectories`, then `make_tests`, then `build_dataset` again with the same seed. Details and limits: [docs/testing-methodology.md](docs/testing-methodology.md).

#### Labeling rollouts

A judge is only trusted once it agrees with you, and that needs your yes or no on real rollouts. `api.label_cards()` gives the stored rollouts still to label as short cards: the opening request, what the recorded session did, how the candidate's run ended, its final reply, its off-script calls (destructive ones flagged) and, if one is stored, the judge's verdict. Answer with `api.add_labels({rollout_id: "yes" | "no"})`; `api.label_interactively(ask, show=...)` asks y / n / s (skip) / q (quit) / ? one card at a time through callables you supply. Every answer is saved at once, so quitting loses nothing, and a rollout you labelled is never shown again. Skips are asked again next time. Nothing runs a judge or a candidate.

```python
cards = api.label_cards(blind=True, categories=["CLAN"], limit=30)   # labels go to <state-dir>/shinpan/labels.jsonl
api.add_labels({cards["cards"][0]["rollout_id"]: "yes"})
api.export_labels("<state-dir>/shinpan/rollouts.csv")    # label in a spreadsheet instead (fill the label column)
api.import_labels("<state-dir>/shinpan/rollouts.csv")    # read it back; a changed label needs overwrite=True
api.calibrate_judge("<state-dir>/shinpan/labels.jsonl")
```

Use `blind=True` for calibration labels: it hides the student and the verdict, because seeing the verdict pulls your answer toward it. Rollouts that stopped on a provider error are skipped, and the order is mixed across candidates (`seed=` changes it). Calibration needs at least 20 labels with some no's among them. An import that has any unknown rollout id or bad value changes nothing and names the rows; cells that start with `=`, `+`, `-` or `@` are written with a leading `'` so a spreadsheet will not run them. An export holds real session text, so keep it out of the repository: `export_labels` refuses a path inside a git work tree that git does not ignore, and refuses a file that already exists (it may hold labels you have not imported yet) unless you pass `overwrite=True`.

#### Verify: check a student's work for real

Kumite answers tool calls from the recording. **Verify** rebuilds the repo a kata started from and runs the student's calls for real, in a throwaway copy.

```python
api.verify_coverage(check_local=True, infer_commit=True)   # how many tasks can be rebuilt here (counts only)
api.run_whole_tasks(["KIND:CHEAPER"], verifier="sandbox", sandbox={"image": "IMAGE"})   # run tasks in a sandbox
api.verify_rollouts("CLAN", sandbox={"image": "IMAGE"})     # check rollouts already stored
```

- **Starting state**: import now keeps each session's folder and branch (Claude Code, Codex) and commit (Codex). A kata can be rebuilt when that folder is a git repo on this machine and holds the commit. `infer_commit=True` uses the branch's last commit before the session started, marked approximate. Everything else, including stores imported before this, is replay-only and judged as before.
- **Sandbox**: the repo is copied (`git clone --no-hardlinks`, so no file is shared with yours) into a temp folder and the commit checked out there. Your repo and working tree are only read. The student can read every tracked file of the repo at that commit; untracked files (a local `.env` that is not committed, build output) are never copied. Everything it gets back, file text and command output alike, goes through the same redaction import applies to recorded results (keys, `password=`-style values, emails, phone-like numbers), so with a live candidate under `remote=True` none of that is sent to the provider or stored. The redaction is by pattern: a secret in a shape it does not know, or one a command transforms (base64, reversed), is not caught, and a long number in a file reaches the student as `[NUMBER]`. A second, bare copy stays outside the student's folder for the diff. Read, write, edit and patch tools run inside the copy; paths that lead outside it are blocked. Shell commands run in docker with no network, CPU, memory and process caps and a timeout, in an image you name (nothing is pulled); only the student's copy is mounted. Without docker they are refused unless you pass `sandbox={"allow_host": True}`, which logs a warning on every run. `rm -rf`, sudo, git push, `curl | sh`, writes outside the copy and `cd` out of it are never run. Other tools get an "unsupported" answer. If the copy cannot be made, the kata is played from the recording and its result is an error.
- **Checks**: the test and build commands the recorded kata ran (pytest, `python -m pytest`/`unittest`, npm/pnpm/yarn test, cargo, go, make with no target or test/check/build/all, tox; up to 5) must all pass after the student's edits, and nothing destructive may have been tried. Each check is also run once at the starting commit, in a second clean copy, before the student acts. A pass needs at least one check that failed at the start and passes now, and a change to at least one file: a student that changes nothing, or a check that was already green, proves nothing and is left to the judge. A check that fails afterwards (still failing, or broken by the student) is a failure. Only that part of a recorded command runs: `pytest && git push` runs `pytest`, and `pip install pytest` or `grep pytest` is not a check. Results go to `kumite/<clan>/verified.jsonl` with a diff summary, taken with locked-down git so nothing the student writes into the copy's `.git` runs. When the kata ran no such command the answer is left to the judge; otherwise a pass or a failure replaces the judge's verdict, with a reason starting `verifier:`. A pass with an empty diff never replaces the judge's failure. A belt counts these verdicts only once the Verifier is calibrated against your labels (`api.calibrate_judge(labels, source="verifier")`). The judge sees a sandbox rollout's calls marked as executed (or blocked), not as off-script.

#### Re-check: is a promoted student still good enough?

A student earns its route on drills. Once the relay with `live=True` sends a kind's calls to it, its real answers are in the relay's trace files and each routing choice is in the route log. `recheck` samples those calls, asks your sensei each request twice, and scores the student's stored answer against the sensei's first answer, the same way drills are scored. The sensei's second answer is scored against its first too: that is the baseline, how well the sensei agrees with itself. A fresh answer is not a recorded action, so the belt's `min_score` (set for drill scores) is not used here.

```python
report = api.recheck("CLAN", "KIND:MODEL", sample=30, days=7, remote=True, max_usd=2, prices="prices.json")
report["verdict"], report["below_bar"]
api.recheck("CLAN", "KIND:MODEL", apply=True)   # demote the route if it fell below the bar
```

- **Which calls**: live routed calls of that clan to the route's model since it was promoted, matched to Perch's records by trace. Logged calls with no record are counted as uncaptured; failed calls are left out. The same `seed` picks the same calls.
- **Verdict**: per call, the gap is the sensei's self-agreement minus the student's agreement. `too_few_calls` under 20 scored calls, `below_belt` when the high end of the mean gap's 95% range is above the belt's `max_gap` (0.05 unless the belt sets another), else `ok`. A student that agrees with the sensei as well as the sensei agrees with itself is kept, even when both score low. On `below_belt` the report has `below_bar: True`. A sensei that answers the same way every time (temperature 0) agrees with itself fully, so then the student must match it closely.
- **Nothing changes by default.** `apply=True` demotes only on `below_belt`, never on too few calls; the previous route (maybe another student, maybe none) comes back and the route history keeps the report as evidence.
- **Whole tasks** (`judge="fireworks:MODEL"`): tasks the student answered from start to a text reply are judged by Shinpan. These tasks have no recorded run, while `calibrate_judge` measured the judge on rollouts that had one, so their verdicts are kept under a separate judge id (`.../r1/no-reference`) and are advisory: they count toward the verdict only once that id has its own calibration entry, the belt sets `min_success`, at least 20 tasks got a verdict (raise `sample` if your tasks are long) and no more than 20% of the judge's answers were errors. A judge error is left out, never counted as a failed task, so a flaky judge or a spend cap that stops it early cannot demote a route.
- **Cost**: each sampled call costs two sensei calls. A live reference or judge needs `remote=True`, a price and `max_usd`; calls stop before the cap would be passed. The report in `recheck/<clan>/` holds counts, scores and ids, never message text.

#### Best-of-N: learn from the student's own best tries

The student tries each of a clan's train kata several times. A judge picks the attempts that finished the job, and the best one per kata becomes a training example. Each failed try of the same kata is kept as a pair against the winner, for preference training later.

```python
api.best_of_n("CLAN", "KIND:MODEL", n=4, prices="prices.json", max_usd=5, remote=True)
api.best_of_n("CLAN", "KIND:MODEL", judge="verifier", sandbox={"image": "IMAGE"})   # check attempts for real
api.training_plan("CLAN", "sft", dataset="STATE/forge/CLAN/bestofn/dataset")
```

- **Only train kata.** Every train kata of the clan is checked against the sealed kata and the drills first. If any shares a session, an opening request or a decision point, nothing is asked and nothing is written.
- **Judges.** `rules` (default, offline), a model (`judge="fireworks:MODEL"`, needs `remote=True`), or `verifier`. With `verifier`, an attempt runs in a sandbox when the kata's repo can be rebuilt, and the checks decide. Otherwise the rules judge. Each attempt records who judged it.
- **Clean winners only.** No made-up tool result may end up in training. A try that ran in the sandbox must have got a real answer to every call: a refused shell command (no `image` and no `allow_host`), a blocked call or an unsupported tool makes it unclean. A try played from the recording must have matched a recorded call every time, so no `[no recorded result for this call]`. Ties go to the higher score, then fewer turns, then the earlier try. Identical tries count once.
- **Pairs.** The winner and a failed try share their first messages. The pair is those messages, then the winner's next message (chosen) and the failed try's (rejected). They go in `pairs.jsonl` beside the examples, with the same token budget, scrubbing and split.
- **Money.** A live student or judge needs a price and `max_usd`. Before each live call the worst case is priced (a generous guess at the prompt, plus `max_tokens` of reply), and the run stops cleanly if that could go over. The call asks the provider to stop the reply at `max_tokens`, so the guess holds; a live model whose adapter cannot do that is refused. Every attempt is kept, redacted, in `forge/<clan>/bestofn/attempts.jsonl`, so running again continues where it stopped and asks nothing twice. A kata whose sandbox would not open is played from the recording once, and tried again only when its starting commit changes or with `fresh=True`, which starts over.
- **Partly wired:** the provider adapters pass `max_tokens` but not `temperature` or the per-attempt seed to live models, so their tries use the provider's default sampling. An `endpoint:NAME` student forwards both.

#### Preference training (DPO): learn from the pairs

Best-of-N keeps each failed try next to the winner as a pair. The `dpo` method trains the disciple on those pairs: in the same conversation, make the winner's next message more likely and the failed one's less likely.

```python
api.training_plan("CLAN", "dpo")   # reads STATE/forge/CLAN/bestofn/dataset (or dataset=DIR); launches nothing
```

- **What is learned.** Only the final reply of each side. The conversation before it is context, never a target. A pair that does not fit the token budget is skipped whole, never cut.
- **Kept close to the base.** Each step is measured against the same model with the adapter switched off, so no second model is loaded, and `beta` (0.1) keeps the disciple from drifting far from it.
- **Enough pairs.** The plan is runnable only with `pairs.jsonl` and at least 20 train pairs. Otherwise it says what is missing.
- **Same machine, same gate as sft.** One `ml.g5.xlarge`, the same paired replay on the clan's drills. The report adds `beta`, the pairs used and skipped, and before and after: the mean reward margin and the share of pairs where the disciple prefers the winner.
- **Cost is a guess.** The time is estimated as 3 times the pairs' tokens at the sft rate. The first run's report is the measurement.
- **Not yet:** it starts from the base model, not from an sft adapter.

#### Training rounds: plan, then keep or discard

A round is one attempt to improve a clan's model. It keeps the dataset, the plan and the verdict together, so you can see later what each attempt cost and whether it helped. It never launches anything.

```python
made = api.new_round("CLAN", "sft")       # or distill, bestofn, dpo; after=ROUND to follow another
round_id = made["round"]["round_id"]
api.round_results(round_id, replay="replay.json")    # or base="BASE.json", candidate="CAND.json"
api.evaluate_round(round_id, "NAME", base_endpoint="BASE", remote=True)   # the tests, at your served model
api.round_results(round_id, evaluated=True)          # the comparison from that evaluation
api.list_rounds()                         # status, GPU hours, cost and difference per round, with totals
```

- **new_round** finds the clan's dataset for the method (`bestofn` trains on the winners, `dpo` on the pairs in the same folder), refuses one built by a different method, and writes the round's `spec.json` (what to train, for any GPU). With `runner="sagemaker"` it also returns the exact command, machine, duration cap, cost and the approval sentence. A plan that cannot run yet is kept as `blocked` with what it needs. Nothing is launched and no AWS call is made.
- **round_results** runs the same paired comparison as `api.retrain_gate` (bootstrap range, McNemar, regression set, leakage with `train_digests`) and writes `gate.json` and a one-page `report.md`. `passed: True` means keep, `False` discard. Give `actual_cost_usd` to record what the run really cost. With `replay`, drills the base already got right form the regression set, so a candidate that breaks one is discarded (the plan says so; raise `max_regression_set_regressions` to allow some). When the base got none right, no drill can regress, so the missing set is marked not applicable instead of failing the gate, and the report says that behaviour outside the drills is not covered. The worker's replay carries no digests: with `train_digests`, each drill gets `grading.digest` of its opening request, read from the drills named in the round's manifest (refused up front if they are gone or changed), so give your training cases' digests the same way. A replay case passes on its score (`pass_threshold`; a text reply is judged on how close it is to the recorded one, since any reply earns a base score), not on the worker's `same_action` flag, and when every case has a score the paired score difference must also stay above zero.
- **evaluate_round** runs the round's tests against a served model (`endpoint:NAME`, wherever it runs) with the worker's replay settings and scorer (temperature 0, 256 new tokens, the 16,384-token context rule, `bench.score_action`), and the base from `base_endpoint` or `base_results=FILE`. It needs `remote=True`; `max_usd` with `prices` stops before a drill that could pass the cap. A drill either side errored on is left out of the pairing, never counted as a fail. It writes `evaluate/<endpoint>/{candidate,base,replay}.json` and records the endpoint, its fingerprint and the evaluated, paired, errored and skipped counts in `round.json`. `round_results(round_id, evaluated=True)` then judges it and the report shows the same. A run that stopped early or left drills out is partial: it needs `allow_partial=True` to gate on it.
- **list_rounds** shows every round with its status, examples, expected and actual cost and difference, and totals the data spend and costs.

Everything is under `STATE/rounds/<id>/` (`round.json`, `manifest.json`, `spec.json`, `plan.json`, `gate.json`, `report.md`, `evaluate/`), with an append-only `STATE/rounds/ledger.jsonl`. Ids look like `r003-<clan>-sft`.

#### Your own model: any infrastructure

Training and serving your own model needs no particular cloud. The kit writes **what** to train, and talks to the result at **any** address that speaks OpenAI chat completions (vLLM, SGLang, TGI, llama.cpp server, Ollama, a hosted provider, or SageMaker).

```python
made = api.new_round("CLAN", "sft")      # rounds/<id>/spec.json: data + digests, base model, LoRA, gate
# train it anywhere (docs/training-spec.md), then serve it, e.g. vllm serve ... --enable-lora --lora-modules disciple=ADAPTER
api.register_endpoint("mine", base_url="https://gpu.example.com/v1", model="disciple", key_env="MY_GPU_KEY")
api.check_endpoint("mine")               # offline by default; remote=True sends one tiny made-up request
api.evaluate_round(made["round"]["round_id"], "mine", base_endpoint="mine-base", remote=True)
api.round_results(made["round"]["round_id"], evaluated=True)
api.compare_models(["endpoint:mine"], reference="KIND:MODEL", prices="prices.json", remote=True)
api.promote_route("CLAN", endpoint="mine")   # then: api.start_relay(live=True)
```

- **Endpoints** live in `STATE/endpoints.json`: a name, the base URL, the model name to send, optional extra headers and a timeout. Never a key: only the **name** of the environment variable that holds it, read at call time and sent as `Authorization: Bearer`. Refused:
  - a value that looks like a key in `key_env`, and another provider's variable (`OPENAI_API_KEY`, `AWS_SECRET_ACCESS_KEY`...) unless `allow_provider_key=True`;
  - a URL with credentials in it, and header or query names that carry them (anything with key, token, secret, auth, session, signature, cookie or code in it);
  - control characters in headers;
  - plain `http` to anything but `localhost` or a loopback address (without `allow_http=True`).

  A redirect is never followed, so the key goes only to the address you named. `api.list_endpoints()` and `api.remove_endpoint(name)` manage them.
- **Bound to what was measured**: a comparison records the endpoint's fingerprint (kind, address, model, SageMaker name and region, key variable). The route keeps it, `promote_route` refuses a comparison of a record that has changed since, and the relay falls back to the client's model if the record no longer matches. `register_endpoint(replace=True)`, `remove_endpoint` and `register_hosted_endpoint(replace=True)` refuse a name a route uses, unless `force=True`.
- **`endpoint:NAME` goes wherever a model goes**: `compare_models`, `run_whole_tasks`, `recheck`, `best_of_n`, `distill` (the teacher), `replay_cases(target=...)`. Live calls still need `remote=True`.
- **Routing**: a route to an endpoint is hosted. The relay answers that kind's OpenAI chat calls from it only with `live=True`, never forwards the client's key, logs no message text, and falls back to the model the client asked for on any failure (including a missing key variable).
- **SageMaker is one kind**: `api.register_endpoint("N", kind="sagemaker", sagemaker_endpoint="ENDPOINT[/COMPONENT]", region="R")`, or `api.register_hosted_endpoint("N")`. AWS keys come from the `AWS_*` variables as before.
- **Not verified**: real servers. The tests use a local stand-in server; how a given server parses tool calls is up to it.

`agents` takes a session file or folder per agent: a dict `{"codex": PATH}`, or a list of `"AGENT=PATH"` strings to give one agent several. `switchit.importers.layouts.FOLDER_LAYOUTS` lists the agent names. The usual locations:

- **Codex**: `~/.codex/sessions/**/*.jsonl` — model calls, `function_call`s and outputs, token counts
- **Claude Code**: `~/.claude/projects/**/*.jsonl` — transcripts with `tool_use` blocks and per-message usage
- **OpenCode**: `~/.local/share/opencode/opencode.db` — new `session_message` and legacy message/part tables, read from a copy
- **Claude desktop (agent mode)**: `~/Library/Application Support/Claude/local-agent-mode-sessions/` — read as `claude-code`
- **Cursor editor**: `~/Library/Application Support/Cursor/User/globalStorage/state.vscdb` — as `cursor-editor`
- **OpenClaw**: `~/.openclaw/agents/` — session JSONL including reset sessions
- **Muse Code** (Meta): `~/.local/share/muse/sessions/**/session.jsonl` — event-sourced logs: runs, tool calls + results, recorded usage; subagent logs import as their own traces
- **Grok Build** (xAI): `~/.grok/sessions/<cwd>/<id>/` — schema-accurate parser built from the open-source xai-org/grok-build storage module: `chat_history.jsonl` ConversationItems (user_query stripped, tool_calls, tool_results), `summary.json`, `system_prompt.txt`, session-level usage from `signals.json` (estimator-labeled), stop reasons and failed-tool marks backfilled from `updates.jsonl`
- **Dot** (OpenAI): dot's own context is cloud-side, but **dot-created Codex threads on your Mac are local rollouts** — already covered by the Codex importer; no separate importer needed
- **Cursor**: `~/.cursor/chats/*/*/store.db` — chat messages per workspace, system prompts, agentic tool calls (Cursor reports no usage, so those calls land in the `unknown` bucket)
- **Cline**: `~/.cline/data/sessions/` and VS Code `globalStorage/saoudrizwan.claude-dev/tasks/` — SDK message files with per-message metrics, legacy task conversations with usage from `ui_messages.json`
- **Gemini CLI**: `~/.gemini/tmp/*/chats/session-*.jsonl` — records with `toolCalls` (args, results, status) and per-message token counts; `$set`/`$patch`/`$rewindTo` update records applied by id
- **Copilot CLI** (incl. Desktop-bundled sessions): `~/.copilot/session-state/*/events.jsonl` — the event log: prompts, `assistant.message` with `toolRequests`, tool results, `session.usage_record` usage, system prompt
- **Aider**: `agents={"aider": "<project or .aider.chat.history.md>"}` — histories live per-project. Task-level evidence: prompts, assistant text, tool output as blockquotes; no structured tool calls or usage, and traces are marked accordingly
- **Windsurf**: not supported — no publicly documented chat-store format (it is mid-migration to Devin per community research); will follow once a format is public

Everything downstream — workflow map, replay cases with tool fixtures, migration report — works the same on these as on any other source. Sessions stored twice (forks, copies, one agent importing another's sessions) are counted once when all paths go in one import.

## If your workflow already uses business tools (Supermemory, internal APIs, …)

Their calls are treated as first-class evidence at every stage, and a chained replay can complete the workflow offline:

1. **Import** — the tool calls are already in your traces; import captures them, and the workflow map shows which workflows depend on which tools.
2. **Cases** — each case carries `tool_fixtures`: what the tool actually returned in history, extracted automatically. Edit them in `cases.json` if needed.
3. **Replay with `chain=True`** — when the target proposes a tool call, the recorded result is fed back and the model continues, so success checks evaluate the workflow's **final answer**, not just the first proposal. If the target invents a tool history never used, it gets an explicit placeholder result and the gap is reported.
4. **The line that never moves** — the harness never executes a real business tool. No reads against your live Supermemory, no writes to your data. Live read-only fixtures against an authorized environment are a possible future opt-in, separate from the default offline path.

The same mechanism covers every business tool, not just memory services — Supermemory, Stripe, internal CRUD APIs — because the fixture layer is tool-agnostic by design.

## Tests

```sh
python3 -m unittest discover -s tests -p "test_*.py" -t .
```

All tests are offline and use only synthetic data: connector shapes, redaction, usage reconciliation ("every call counted exactly once"), grouping behavior, verdict logic, checkpoint/resume, fingerprint refusal, report contents, and the no-secrets guarantee.

## Publishing

```sh
python3 -m pip install build twine
python3 -m build                       # sdist + wheel into dist/
python3 -m twine check dist/*          # metadata + README rendering
python3 -m twine upload dist/*         # to PyPI (configure credentials first)
```

Cut a release by bumping `version` in `pyproject.toml` and adding a `CHANGELOG.md` entry.

## Code layout

```text
switchit/
  providers.py   provider adapters and capability descriptions
  roost.py       clans: task categories, their profile, and sorting a live request
  bench.py       shuriken: drills from your own work, and scoring
  bar.py         belt: your rule per clan
  trial.py       duel: students against the sensei on the drills
  router.py      katana: promote, pick and demote routes
  routelog.py    mission log: one line per routing choice, no content
  api.py         the public API: every function a caller uses, grouped by the loop
  demo_data.py   bundled synthetic dataset for demo=True
tests/           offline end-to-end and connector-shape checks
examples/        synthetic traces and offline provider config
skills/switchit/ SKILL.md: guide the agent through evidence and migration decisions
```

## Boundaries

Workflow labels and similarity scores are triage aids, not measured accuracy. For a workflow that needs a real tool to complete, a single-call replay can verify the proposed tool request but must leave the end-to-end outcome unverified until a safe tool fixture or authorized test environment exists. The Hyde assessment dataset and results are not inputs to this project.
