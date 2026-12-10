"""The Sova Kit API: the one documented entry point to SwitchIt and SwitchUp.

Call these functions from code (a coding agent, a notebook, a UI). Grouped by the loop:

1. Capture and sort: `import_sessions`, `build_trajectories`, `list_job_types`, `profile`,
   and the replay check of a provider move: `map_workflows`, `select_cases`, `replay_cases`,
   `write_report`, `run_pipeline`.
2. Tests and the bar: `make_tests`, `draft_bar`, `approve_bar`, `show_bar`.
3. Compare models: `compare_models` (one decision point at a time), `run_whole_tasks` (whole tasks),
   `judge_rollouts`, `calibrate_judge`, and labels (`label_cards`, `add_labels`, `label_interactively`,
   `export_labels`, `import_labels`).
4. Verify: `verify_coverage`, `verify_rollouts`.
5. Route: `promote_route`, `demote_route`, `list_routes`, `route_log`, `which_route`, `recheck`,
   and the relay that records and routes live calls: `start_relay`, `relay_status`.
6. Your own model anywhere: `register_endpoint`, `list_endpoints`, `remove_endpoint`, `check_endpoint`.
7. Train: `build_dataset`, `distill`, `best_of_n`, `training_plan`; training rounds: `new_round`,
   `evaluate_round`, `round_results`, `list_rounds`; offline grading: `grade_job_types`, `retrain_gate`.
8. Host on Amazon SageMaker (one way to host): `plan_hosting`, `hosting_status`, `register_hosted_endpoint`.
9. SwitchUp's instruction loop: `create_project`, `ingest_evidence`, `add_feedback`, `pin_cases`,
   `prepare_update`, `propose_update`, `verify_update`, `run_update_cycle`, `activate_update`,
   `rollback_update`, `abandon_update`, `project_status`, `active_version`, `show_update`,
   `export_evidence`, `invoke_project`.

Rules every function keeps:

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
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import logging
import os
from pathlib import Path
import threading

from switchit import providers as pv
from switchit import storage
from switchit.contracts import ContractError, require
from switchit.data_paths import workspace_dir
from switchit.providers import ProviderError, RemoteDisabledError

__all__ = [
    # errors
    "NotReadyError", "ContractError", "ProviderError", "RemoteDisabledError", "Stopped",
    # 1. capture and sort
    "import_sessions", "build_trajectories", "list_job_types", "profile",
    "map_workflows", "select_cases", "replay_cases", "write_report", "run_pipeline",
    # 2. tests and the bar
    "make_tests", "draft_bar", "approve_bar", "show_bar",
    # 3. compare models
    "compare_models", "run_whole_tasks", "judge_rollouts", "calibrate_judge",
    "label_cards", "add_labels", "label_interactively", "export_labels", "import_labels",
    # 4. verify
    "sandbox_options", "verify_coverage", "verify_rollouts",
    # 5. route
    "promote_route", "demote_route", "list_routes", "route_log", "which_route", "recheck",
    "start_relay", "relay_status", "Relay",
    # 6. endpoints
    "register_endpoint", "list_endpoints", "remove_endpoint", "check_endpoint",
    # 7. train
    "build_dataset", "distill", "best_of_n", "training_plan",
    "new_round", "evaluate_round", "round_results", "list_rounds",
    "grade_job_types", "retrain_gate",
    # 8. host
    "plan_hosting", "hosting_status", "register_hosted_endpoint",
    # 9. SwitchUp instruction loop
    "create_project", "ingest_evidence", "add_feedback", "pin_cases", "prepare_update", "propose_update",
    "verify_update", "run_update_cycle", "activate_update", "rollback_update", "abandon_update",
    "project_status", "active_version", "show_update", "export_evidence", "invoke_project",
]


class NotReadyError(FileNotFoundError):
    """A step that must run first has not: its output is missing from the state folder."""


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _state(state_dir) -> Path:
    return workspace_dir() if state_dir is None else Path(state_dir)


class Stopped(BaseException):
    """A long call stopped because its `should_stop()` returned True, between two cases.

    What finished before it is kept as that function says (most resume where they stopped when called again).
    It derives from BaseException, like KeyboardInterrupt, so no `except Exception` inside a step can swallow it."""


def _stopper(should_stop):
    """A check to run between cases: raises Stopped once `should_stop()` returns True. None when not asked."""
    if should_stop is None:
        return None
    require(callable(should_stop), "should_stop must be a callable that returns True to stop")

    def check():
        if should_stop():
            raise Stopped("stopped: should_stop() returned True before the next case")
    return check


def _with_stop(progress, should_stop):
    """`progress` (called as each case is saved) that also checks `should_stop` there."""
    check = _stopper(should_stop)
    if check is None:
        return progress

    def report(*args):
        if progress is not None:
            progress(*args)
        check()
    return report


def _prices(prices):
    """Prices as a dict ({"model": {"input": n, "output": n}}, dollars per million tokens), a JSON file, or None."""
    from switchit import bar as bar_rules
    if prices is None:
        return None
    if isinstance(prices, dict):
        return bar_rules.check_prices(prices)
    require(isinstance(prices, (str, os.PathLike)), "prices must be a dict or the path of a JSON file")
    return bar_rules.load_prices(prices)


def _json_value(value, what: str):
    """A dict or list as given, or read from a JSON file path."""
    if value is None or isinstance(value, (dict, list)):
        return value
    path = Path(value)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ContractError(f"{what}: cannot read {path}: {error}") from None


def _names(value):
    """None, one name, or a list of names, as a list (or None)."""
    if value is None:
        return None
    return [value] if isinstance(value, str) else list(value)


def _existing_store(state: Path) -> Path:
    """The saved store: store.db, or a store.json written by an older version."""
    for path in (state / storage.STORE_FILE, state / "store.json"):
        if path.exists():
            return path
    raise NotReadyError(f"No store at {state / storage.STORE_FILE}. Import sessions first (api.import_sessions).")


def _holdout_path(state: Path, holdout_path) -> Path:
    path = Path(holdout_path) if holdout_path else state / "trajectories" / "holdout.jsonl"
    if not path.is_file():
        raise NotReadyError(f"No holdout at {path}. Build trajectories first (api.build_trajectories).")
    return path


def _taxonomy(state: Path) -> dict:
    from switchit import roost
    path = state / "taxonomy.json"
    taxonomy = roost.load(path)
    if taxonomy is None:
        raise NotReadyError(f"No taxonomy at {path}. Build trajectories first (api.build_trajectories).")
    return taxonomy


def _clan_names(state: Path):
    from switchit import roost
    taxonomy = roost.load(state / "taxonomy.json")
    return roost.categories(taxonomy) if taxonomy and taxonomy.get("groups") else None


def _sandbox(sandbox):
    from switchit import verifier
    if sandbox is None:
        return verifier.sandbox_options()
    require(isinstance(sandbox, dict), "sandbox must be a dict of sandbox_options() arguments")
    if "infer" in sandbox and "infer_commit" not in sandbox:  # already checked options
        unknown = sorted(set(sandbox) - set(verifier.DEFAULT_OPTIONS))
        require(not unknown, f"unknown sandbox options: {', '.join(unknown)}")
        return verifier._checked(sandbox)
    return verifier.sandbox_options(**sandbox)


def _sandbox_notes(options, refused_note) -> list:
    """The note a caller must see about where sandbox shell commands run: on this machine (allow_host), or
    nowhere (`refused_note`, when given)."""
    from switchit import verifier
    runner = verifier.runner_for(options)
    if runner == "host":
        return [verifier.HOST_WARNING]
    return [refused_note] if runner is None and refused_note else []


# ---------------------------------------------------------------------------
# 1. Capture and sort
# ---------------------------------------------------------------------------


def _agent_specs(agents) -> list:
    if not agents:
        return []
    if isinstance(agents, dict):
        return [f"{agent}={path}" for agent, path in agents.items()]
    if isinstance(agents, str):
        return [agents]
    return [item if isinstance(item, str) else f"{item[0]}={item[1]}" for item in agents]


def import_sessions(*, state_dir=None, agents=None, jsonl=(), otlp=(), langfuse=(), parquet=(), app_config=None,
                    demo: bool = False) -> dict:
    """Import and normalize calls into the canonical store (`<state_dir>/store.db`), redacting at import.

    `agents` names coding-agent sessions to read: a dict `{"codex": "~/.codex/sessions"}`, or a list of
    `"AGENT=PATH"` strings or `(agent, path)` pairs (to give one agent several folders). SwitchIt never
    searches for sessions itself. `jsonl`, `otlp`, `langfuse` and `parquet` are lists of export files
    (parquet needs pyarrow). `app_config` is an app configuration dict or JSON file (prompts, tool
    definitions); `demo=True` adds the bundled synthetic demo dataset. Reads local files only.

    Returns {"store": path, "totals": {...}, "sources": [...], "notes": [...]}."""
    from switchit import demo_data, normalization
    from switchit.importers import files as file_importers, layouts, registry as agent_importers
    state = _state(state_dir)
    inputs = {kind: [str(path) for path in paths] for kind, paths in
              (("jsonl", jsonl), ("otlp", otlp), ("langfuse", langfuse), ("parquet", parquet)) if paths}
    agent_sources = _agent_specs(agents)
    require(inputs or demo or agent_sources,
            "Nothing to import: give agents=..., or jsonl/otlp/langfuse/parquet files (or demo=True).")
    sessions_found = []
    for spec in agent_sources:
        try:
            agent, path = layouts.parse_source(spec)
            sessions_found.append((agent, path, layouts.session_files(agent, Path(path).expanduser())))
        except (ValueError, OSError) as error:
            raise ContractError(f"agents {spec}: {error}") from None
    app = _json_value(app_config, "app_config") if app_config is not None else (
        demo_data.DEMO_APP_CONFIG if demo else None)
    source_files, notes = [], []
    store_path = state / storage.STORE_FILE
    # Calls are written to the store as each source is read; only digests for spotting copies stay in memory.
    writer = storage.StoreWriter(store_path)
    try:
        dropped = set()
        if demo:
            count = writer.add(
                normalization.make_call(raw, "demo", "demo_data.py")
                for raw in file_importers.parse_jsonl_lines(demo_data.demo_lines(), "demo_data.py"))
            source_files.append({"importer": "demo", "path": "demo_data.py", "records": count})
            notes.append("Includes the bundled synthetic demo dataset (demo_data.py).")
        if sessions_found:
            sessions = []
            for agent, path, found in sessions_found:
                sessions.extend(found)
                source_files.append({"importer": f"agent:{agent}", "path": path, "session_files": len(found)})
            # Imported together, so copies of one session across folders or agents are dropped once.
            copies = agent_importers.CopyFinder()
            calls_per_trace = {}
            for raw_calls in agent_importers.iter_agent_sessions(sessions):
                copies.observe(raw_calls)
                for raw in raw_calls:
                    calls_per_trace[raw.get("trace_id")] = calls_per_trace.get(raw.get("trace_id"), 0) + 1
                writer.add(normalization.make_call(raw, "agents", "agent-sessions") for raw in raw_calls)
            dropped = copies.dropped()
            records = sum(count for trace_id, count in calls_per_trace.items() if trace_id not in dropped)
            source_files.append({"importer": "agents", "path": "all agent paths", "records": records})
            notes.append("Includes coding-agent sessions from the paths given in agents; "
                         "same redaction and provenance rules as every other source.")
            if any(spec.startswith("aider=") for spec in agent_sources):
                notes.append("Aider histories are task-level evidence (no model-level calls or usage); "
                             "their traces carry assistant/task text and tool output but no replayable calls.")
        for kind, paths in inputs.items():
            importer = file_importers.IMPORTERS[kind]
            for path in paths:
                count = writer.add(normalization.make_call(raw, kind, str(path)) for raw in importer(path))
                source_files.append({"importer": kind, "path": str(path), "records": count})
        all_notes = ["All message content was redacted at import; redacted content is the only content stored, "
                     "replayed, or reported."] + notes
        if app and isinstance(app, dict):
            all_notes.append("App configuration supplies prompts and tool definitions; it is descriptive, "
                             "not evidence of behavior.")
        store = writer.finish(app_config=app, source_files=source_files, notes=all_notes, drop_traces=dropped)
    except BaseException:
        writer.abort()
        raise
    return {"store": str(store_path), "totals": store["totals"], "sources": source_files, "notes": all_notes}


def build_trajectories(*, state_dir=None, holdout: float = 0.2, seed: str = "switchit", only=None, out_dir=None,
                       prices=None, job_types: bool = True) -> dict:
    """Order each session's calls into a trajectory and split them into train and holdout.

    Writes train.jsonl, holdout.jsonl, set_aside.json and summary.json to `out_dir` (default
    `<state_dir>/trajectories`). With `job_types` (default), Roost groups the trajectories into kinds of
    work (clans) saved in `<state_dir>/taxonomy.json`, with cost and outcomes per kind, and the split is
    balanced by kind. `only` limits to some agents or importers. `prices` (dict or JSON file, dollars per
    million tokens) adds dollar costs; without it cost is in tokens only.

    Returns {"out_dir", "taxonomy", "summary"}."""
    from switchit import trajectories
    state = _state(state_dir)
    path = _existing_store(state)
    out = Path(out_dir) if out_dir else state / "trajectories"
    taxonomy_path = state / "taxonomy.json" if job_types else None
    result = trajectories.split_store_file(path, out, holdout_fraction=holdout, seed=seed,
                                           agents=set(_names(only)) if only else None,
                                           taxonomy_path=taxonomy_path, prices=_prices(prices))
    return {"out_dir": str(out), "taxonomy": str(taxonomy_path) if taxonomy_path else None,
            "summary": result["summary"]}


def list_job_types(*, state_dir=None) -> dict:
    """The kinds of work (clans) Roost found: each group's name, size, agents and tools, and the cost and
    outcome signals per kind (medians per task; signals, not verdicts).

    Rename a kind by editing its name in taxonomy.json (the same name merges two groups).
    Returns {"taxonomy": path, "groups": [...], "categories": {...}}."""
    state = _state(state_dir)
    taxonomy = _taxonomy(state)
    groups = [{**group, "renamed": group["name"] != group["auto_name"]} for group in taxonomy["groups"]]
    return {"taxonomy": str(state / "taxonomy.json"), "groups": groups,
            "categories": taxonomy.get("categories") or {}}


def profile(*, state_dir=None) -> dict:
    """Dig through the store: system prompts, tool inventory with inferred schemas, provider mix, errors.

    Writes `<state_dir>/profile.json` and an editable `app_config.inferred.json`.
    Returns {"profile", "app_config_inferred", "paths"}."""
    from switchit import profiling
    state = _state(state_dir)
    document = profiling.build_profile(storage.load_store(_existing_store(state)))
    profile_path, inferred_path = state / "profile.json", state / "app_config.inferred.json"
    storage.atomic_write_json(profile_path, document["profile"])
    storage.atomic_write_json(inferred_path, document["app_config_inferred"])
    return {"profile": document["profile"], "app_config_inferred": document["app_config_inferred"],
            "paths": {"profile": str(profile_path), "app_config_inferred": str(inferred_path)}}


def map_workflows(*, state_dir=None, threshold: float = 0.34, keep_edits: bool = False) -> dict:
    """Provisionally group traces into workflows; writes `<state_dir>/workflows.json`.

    Labels are triage aids, not measured accuracy. With `keep_edits`, workflows you marked
    `"edited": true` in the previous map are kept. Returns {"path", "workflows", "unassigned_trace_ids"}."""
    from switchit import workflow_discovery, workflow_review
    state = _state(state_dir)
    store = storage.load_store(_existing_store(state))
    path = state / "workflows.json"
    previous = workflow_review.load_workflows(path) if keep_edits and path.exists() else None
    workflow_map = workflow_discovery.group_workflows(store, threshold=threshold)
    if previous:
        workflow_map = workflow_review.apply_edits(workflow_map, previous)
    workflow_review.save_workflows(workflow_map, path)
    return {"path": str(path), "workflows": workflow_map["workflows"],
            "unassigned_trace_ids": workflow_map["unassigned_trace_ids"]}


def select_cases(*, state_dir=None, max_cases: int = 24) -> dict:
    """Select representative replay cases with default checks; writes `<state_dir>/cases.json`.

    Default checks are starting points: edit cases.json to define real success checks.
    Returns {"path", "cases"}."""
    from switchit import cases, workflow_review
    state = _state(state_dir)
    store = storage.load_store(_existing_store(state))
    workflows_path = state / "workflows.json"
    if not workflows_path.exists():
        raise NotReadyError(f"No workflow map at {workflows_path}. Map workflows first (api.map_workflows).")
    cases_doc = cases.select_cases(store, workflow_review.load_workflows(workflows_path), max_cases=max_cases)
    cases.save_cases(cases_doc, state / "cases.json")
    return {"path": str(state / "cases.json"), "cases": cases_doc["cases"]}


REPLAY_TARGETS = ["mock", "openai", "anthropic", "bedrock"] + sorted(pv.PROVIDER_PRESETS)


def _live_key(target: str):
    """The live adapter key, from the environment only."""
    if target in pv.PROVIDER_PRESETS:
        return pv.read_preset_key(target)
    if target == "openai":
        return os.environ.get("SWITCHIT_OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if target == "anthropic":
        return os.environ.get("SWITCHIT_ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")
    return None


def _replay_adapters(state: Path, target, target_model, base_url, mock_mode, mock_text, timeout, remote, chain):
    require(target in REPLAY_TARGETS or (isinstance(target, str) and target.startswith("endpoint:")
                                         and len(target) > len("endpoint:")),
            f"unknown target {target!r} (choose from {', '.join(REPLAY_TARGETS)}, or endpoint:NAME)")
    if target != "mock" and not remote:
        raise RemoteDisabledError(
            f"Refusing to contact the live '{target}' provider. Remote replay is an explicit opt-in: pass "
            "remote=True (with the provider's key in the environment) to allow data transfer. "
            "Offline target: target='mock'.")
    if target in pv.PROVIDER_PRESETS:
        config = pv.resolve_preset(target, {"base_url": base_url, "model": target_model})
        target_config = {"model": config["model"], "base_url": base_url or config["base_url"], "timeout": timeout,
                         "api_key": pv.read_preset_key(target), "preset": target}
    else:
        target_config = {"model": target_model, "mock_mode": mock_mode, "mock_text": mock_text,
                         "base_url": base_url, "timeout": timeout, "api_key": _live_key(target)}
    kind = target
    if target.startswith("endpoint:"):  # the registry holds its address, model and key name
        kind, target_config = "endpoint", {"endpoint": target[len("endpoint:"):], "timeout": timeout,
                                           "state_dir": state}
    target_adapter = pv.build_adapter(kind, target_config, remote=remote)
    baseline_adapter = pv.build_adapter("recorded", {}, remote=False)
    baseline_spec = pv.adapter_spec("recorded", {})
    target_spec = pv.adapter_spec(kind, target_config)
    if kind == "endpoint":  # the run is tied to the record as it is now, so a changed record is a new run
        target_spec["fingerprint"] = target_adapter.endpoint_fingerprint
    if chain:
        target_spec["chain"] = True
    return baseline_adapter, target_adapter, baseline_spec, target_spec


def replay_cases(*, state_dir=None, target: str = "mock", target_model=None, base_url=None, mock_mode: str = "mirror",
                 mock_text=None, timeout: int = pv.DEFAULT_TIMEOUT_SECONDS, remote: bool = False, chain: bool = False,
                 run_dir=None, fresh: bool = False, should_stop=None) -> dict:
    """Replay the cases in cases.json through the recorded history (baseline) and a target adapter.

    `target` is "mock" (offline, default), "openai", "anthropic", "bedrock", a preset (grok, groq, deepseek,
    mistral, openrouter, together, fireworks, ollama, vllm), or "endpoint:NAME" (see `register_endpoint`).
    Any live target needs `remote=True`; keys come from the environment. `chain=True` continues the
    target's tool proposals with recorded tool fixtures, so checks see the workflow's final answer
    offline; no real business tool is run. Resumes from the run folder's checkpoint unless `fresh`.

    Returns {"results": path, "run_dir", "verdicts": {verdict: count}}.

    `should_stop()` is checked between cases: True raises `Stopped`; finished cases stay checkpointed, and the same call resumes."""
    from switchit import cases, replay
    state = _state(state_dir)
    cases_path = state / "cases.json"
    if not cases_path.exists():
        raise NotReadyError(f"No cases at {cases_path}. Select cases first (api.select_cases).")
    cases_doc = cases.load_cases(cases_path)
    require(cases_doc.get("cases"), "cases.json contains no cases; nothing to replay.")
    adapters = _replay_adapters(state, target, target_model, base_url, mock_mode, mock_text, timeout, remote, chain)
    out = Path(run_dir) if run_dir else state / "run"
    results_doc = replay.run_replay(cases_doc, *adapters, out, resume=not fresh, stop_check=_stopper(should_stop))
    verdicts = {}
    for result in results_doc["case_results"]:
        verdicts[result["verdict"]] = verdicts.get(result["verdict"], 0) + 1
    return {"results": str(out / "results.json"), "run_dir": str(out), "verdicts": verdicts}


def write_report(*, state_dir=None, run_dir=None) -> dict:
    """Compare the replay results and write the JSON and HTML migration report into the run folder.

    Returns {"html", "json", "verdicts", "prioritized_fixes"}."""
    from switchit import aggregation, cases, reporting
    state = _state(state_dir)
    out = Path(run_dir) if run_dir else state / "run"
    results_path = out / "results.json"
    if not results_path.exists():
        raise NotReadyError(f"No replay results at {results_path}. Replay the cases first (api.replay_cases).")
    results_doc = json.loads(results_path.read_text(encoding="utf-8"))
    cases_path = state / "cases.json"
    if not cases_path.exists():
        raise NotReadyError(f"No cases at {cases_path}. Select cases first (api.select_cases).")
    cases_doc = cases.load_cases(cases_path)
    baseline_kind = (results_doc.get("baseline_spec") or {}).get("kind", "recorded")
    target_kind = (results_doc.get("target_spec") or {}).get("kind", "mock")
    capabilities_baseline = pv.build_adapter(baseline_kind, {}, remote=False).capabilities()
    if target_kind == "endpoint":  # described by its registry entry, which may have changed since the replay
        from switchit.endpoints import CAPABILITIES
        capabilities_target = dict(CAPABILITIES)
    else:
        capabilities_target = pv.build_adapter(target_kind, (results_doc.get("target_spec") or {}),
                                               remote=False).capabilities()
    summary = aggregation.aggregate(results_doc, cases_doc, capabilities_baseline, capabilities_target)
    report = reporting.build_report(results_doc, summary, cases_doc, meta={
        "cases_by_id": {case["case_id"]: case for case in cases_doc.get("cases") or []},
        "capabilities": {"baseline": capabilities_baseline, "target": capabilities_target}})
    paths = reporting.write_report(report, out)
    return {"html": str(paths["html"]), "json": str(paths["json"]), "verdicts": summary["verdicts"],
            "prioritized_fixes": summary["prioritized_fixes"]}


def run_pipeline(*, state_dir=None, demo: bool = False, agents=None, jsonl=(), otlp=(), langfuse=(), parquet=(),
                 app_config=None, threshold: float = 0.34, max_cases: int = 24, target: str = "mock", target_model=None,
                 base_url=None, mock_mode: str = "mirror", mock_text=None,
                 timeout: int = pv.DEFAULT_TIMEOUT_SECONDS, remote: bool = False, chain: bool = False, run_dir=None,
                 fresh: bool = False, should_stop=None) -> dict:
    """The whole replay check in one call: import, map, cases, replay, report. Offline unless `remote=True`.

    `run_pipeline(demo=True, state_dir="/tmp/switchit-demo")` is the offline smoke test on synthetic data.
    Returns {"import", "workflows", "cases", "replay", "report"}.

    `should_stop()` is checked between cases: True raises `Stopped`; passed to `replay_cases`."""
    require(demo or jsonl or otlp or langfuse or parquet or agents,
            "Give inputs (agents, jsonl, otlp, langfuse, parquet) or demo=True.")
    imported = import_sessions(state_dir=state_dir, agents=agents, jsonl=jsonl, otlp=otlp, langfuse=langfuse,
                               parquet=parquet, app_config=app_config, demo=demo)
    mapped = map_workflows(state_dir=state_dir, threshold=threshold)
    chosen = select_cases(state_dir=state_dir, max_cases=max_cases)
    replayed = replay_cases(state_dir=state_dir, target=target, target_model=target_model, base_url=base_url,
                            mock_mode=mock_mode, mock_text=mock_text, timeout=timeout, remote=remote, chain=chain,
                            run_dir=run_dir, fresh=fresh, should_stop=should_stop)
    report = write_report(state_dir=state_dir, run_dir=run_dir)
    return {"import": imported, "workflows": mapped, "cases": chosen, "replay": replayed, "report": report}


# ---------------------------------------------------------------------------
# 2. Tests and the bar
# ---------------------------------------------------------------------------


def make_tests(*, state_dir=None, holdout_path=None, max_cases: int = None, seed: str = "switchit",
               max_context_chars: int = None, only=None) -> dict:
    """Cut each kind of work's holdout trajectories into a fixed test of decision points (the drills).

    Writes `<state_dir>/bench/` with one tests file per kind and index.json. `only` limits to some kinds.
    Returns the index: {"categories": {name: {"cases", "tool_cases", "text_cases", "file"}}, ...}."""
    from switchit import bench, roost
    state = _state(state_dir)
    holdout = _holdout_path(state, holdout_path)
    taxonomy = roost.load(state / "taxonomy.json")
    names = roost.categories(taxonomy) if taxonomy and taxonomy.get("groups") else None
    index = bench.build_from_file(holdout, state / "bench",
                                  max_cases=bench.DEFAULT_MAX_CASES if max_cases is None else max_cases, seed=seed,
                                  max_context_chars=(bench.DEFAULT_MAX_CONTEXT_CHARS if max_context_chars is None
                                                     else max_context_chars),
                                  categories=names, only=set(_names(only)) if only else None)
    return {**index, "bench_dir": str(state / "bench")}


def draft_bar(*, state_dir=None) -> dict:
    """Draft the bar (what a model must meet per kind of work) from the profile, keeping rules you reviewed.

    A draft routes nothing; approve each rule with `approve_bar`. Writes `<state_dir>/bar.json`.
    Returns {"path", "bar", "kept_reviewed"}."""
    from switchit import bar as bar_rules
    state = _state(state_dir)
    profile_by_kind = _taxonomy(state).get("categories")
    if not profile_by_kind:
        raise NotReadyError(f"{state / 'taxonomy.json'} has no profile per kind. Build trajectories with "
                            "job_types=True.")
    path = state / "bar.json"
    bar = bar_rules.draft(profile_by_kind, previous=bar_rules.load(path))
    bar_rules.save(bar, path)
    kept = sum(entry.get("reviewed") is True for entry in bar["categories"].values())
    return {"path": str(path), "bar": bar, "kept_reviewed": kept}


def _known_categories(state: Path, bar: dict) -> set:
    """Kind names the caller could mean: in the bar, the profile, or the tests index."""
    from switchit import bench, roost
    known = set(bar.get("categories") or {})
    known.update((roost.load(state / "taxonomy.json") or {}).get("categories") or {})
    if (state / "bench" / "index.json").is_file():
        known.update(bench.load_index(state / "bench")["categories"])
    return known


def approve_bar(category: str, *, state_dir=None, min_score=None, max_cost_usd=None, max_cost_ratio=None,
                max_gap=None, min_cases=None, min_success=None, max_success_gap=None) -> dict:
    """Mark a kind's rule in the bar as yours (reviewed), optionally setting its limits.

    `min_score` (0-1), `max_cost_usd` per test case, `max_cost_ratio` against the recorded model,
    `max_gap` below the reference model, `min_cases`; for whole tasks `min_success` and
    `max_success_gap` (0-1, need a calibrated judge). Only a reviewed rule lets a model be promoted.
    Returns {"path", "category", "rule"}."""
    from switchit import bar as bar_rules
    state = _state(state_dir)
    path = state / "bar.json"
    bar = bar_rules.load(path) or bar_rules.draft({})
    known = _known_categories(state, bar)
    require(not known or category in known, f"Unknown category {category!r}. Known: " + "; ".join(sorted(known)))
    fields = {name: value for name, value in (("min_score", min_score), ("max_cost_usd", max_cost_usd),
                                              ("max_cost_ratio", max_cost_ratio), ("max_gap", max_gap),
                                              ("min_cases", min_cases), ("min_success", min_success),
                                              ("max_success_gap", max_success_gap)) if value is not None}
    for name in bar_rules.SUCCESS_FIELDS:
        if name in fields:
            require(0 <= fields[name] <= 1, f"{name} must be from 0 to 1")
    bar_rules.set_rule(bar, category, reviewed=True, **fields)
    bar_rules.save(bar, path)
    return {"path": str(path), "category": category, "rule": bar_rules.resolve(bar, category)}


def show_bar(*, state_dir=None) -> dict:
    """The bar as it stands: each kind's resolved rule and whether you reviewed it.
    Returns {"path", "rules": {category: rule}}."""
    from switchit import bar as bar_rules
    state = _state(state_dir)
    path = state / "bar.json"
    bar = bar_rules.load(path)
    if bar is None:
        raise NotReadyError(f"No bar at {path}. Draft it first (api.draft_bar), then approve_bar(category).")
    return {"path": str(path), "rules": {category: bar_rules.resolve(bar, category)
                                         for category in sorted(bar.get("categories") or {})}}


# ---------------------------------------------------------------------------
# 3. Compare models
# ---------------------------------------------------------------------------


def compare_models(candidates, *, state_dir=None, reference=None, categories=None, prices=None,
                   remote: bool = False, fresh: bool = False, max_cases: int = None, timeout: int = None,
                   base_url=None, progress=None, should_stop=None) -> dict:
    """Run candidate models on each kind's tests (one decision point each) and judge them against the bar.

    `candidates` are specs, `KIND` or `KIND:MODEL` (e.g. "mock:mirror", "openai:MODEL", "groq",
    "endpoint:NAME"). `reference` is the model used now, re-run on the same tests as the ceiling: without
    it a bar with `max_gap` fails every candidate. Live models need `remote=True` (keys from the
    environment); without it only mock candidates run. `prices` (dict or JSON file) prices the calls.
    Resumes earlier cases unless `fresh`. `progress(candidate_id, done, total)` is called as cases finish.

    Returns {"categories": {name: results}, "judged": bool, "notes": [...]}; each results dict has the
    rows per candidate, the verdicts and the `pick` (the cheapest that passed).

    `should_stop()` is checked between cases: True raises `Stopped`; finished cases stay stored, and the same call resumes."""
    from switchit import bar as bar_rules, bench, trial
    state = _state(state_dir)
    if not (state / "bench" / "index.json").is_file():
        raise NotReadyError(f"No tests in {state / 'bench'}. Make them first (api.make_tests).")
    index = bench.load_index(state / "bench")
    names = _names(categories) or list(index["categories"])
    unknown = [name for name in names if name not in index["categories"]]
    require(not unknown, f"No tests for {', '.join(map(repr, unknown))}. Known: " + "; ".join(index["categories"]))
    bar = bar_rules.load(state / "bar.json")
    price_table = _prices(prices)
    built = [trial.build_candidate(spec, remote=remote, timeout=timeout, base_url=base_url, state_dir=state)
             for spec in _names(candidates)]
    if reference:
        built.insert(0, trial.build_candidate(reference, remote=remote, timeout=timeout, base_url=base_url,
                                              reference=True, state_dir=state))
    notes = []
    if not reference and bar is not None:
        notes.append("No reference given: a bar with max_gap fails every candidate (no_reference) until the "
                     "model you use now is re-run on the same tests.")
    results = {}
    for name in names:
        tests_file = state / "bench" / index["categories"][name]["file"]
        rule = bar_rules.resolve(bar, name) if bar is not None else None
        out_dir = trial.trial_dir(state, name)
        found = trial.run_trial(bench.load_tests(tests_file), built, out_dir, rule=rule, prices=price_table,
                                resume=not fresh, max_cases=max_cases, progress=_with_stop(progress, should_stop),
                                tests_file=tests_file)
        found["results_file"] = str(out_dir / trial.RESULTS_FILE)
        if found.get("pick") and rule and not rule["reviewed"]:
            notes.append(f"{name}: the bar is a draft; approve it (api.approve_bar) before promoting a candidate.")
        results[name] = found
    if bar is None:
        notes.append("No bar yet, so nothing was judged. Draft one (api.draft_bar), approve it, and compare again.")
    return {"categories": results, "judged": bar is not None, "notes": notes}


def _stored_candidate(spec: str, reference: bool = False) -> dict:
    """A candidate known only by its spec, to judge stored rollouts without building an adapter."""
    from switchit import trial
    parsed = trial.parse_candidate(spec)
    name = f"{parsed['id']} (reference)" if reference else parsed["id"]
    return {"id": name, "provider": parsed["provider"], "model": parsed["model"], "reference": reference}


def run_whole_tasks(candidates, *, state_dir=None, reference=None, categories=None, judge: str = "rules",
                    prices=None, remote: bool = False, max_tasks: int = None, rejudge: bool = False,
                    fresh: bool = False, holdout_path=None, seed: str = "switchit", timeout: int = None,
                    base_url=None, verifier: str = "replay", sandbox=None, progress=None, should_stop=None) -> dict:
    """Candidates (and the reference) run whole held-out tasks; a judge decides whether each finished.

    `judge` is "rules" (offline, default) or a model spec such as "fireworks:MODEL" (needs `remote=True`).
    `verifier="sandbox"` runs the candidate's tool calls for real in a temp copy of the task's repo and checks
    the recorded tests; `sandbox` holds `sandbox_options()` arguments (an `image` for docker, or
    `allow_host=True`; without either, shell commands are refused). `rejudge=True` judges the stored
    rollouts again and contacts no candidate. The numbers are carried into the comparison rows for
    `promote_route`.

    Returns {"categories": {name: {"results", "results_file", "verifier", "pushed_to"}}, "notes": [...]}.

    `should_stop()` is checked between cases: True raises `Stopped`; finished rollouts stay stored, and the same call resumes."""
    from switchit import bar as bar_rules, kumite, roost, shinpan, trial, verifier as verifier_module
    state = _state(state_dir)
    holdout = _holdout_path(state, holdout_path)
    taxonomy = roost.load(state / "taxonomy.json")
    names = roost.categories(taxonomy) if taxonomy and taxonomy.get("groups") else None
    dojo = kumite.dojo_from_file(holdout, names, _names(categories),
                                 kumite.DEFAULT_MAX_KATA if max_tasks is None else max_tasks, seed)
    require(verifier in verifier_module.MODES, f"verifier must be one of {', '.join(verifier_module.MODES)}")
    judge_obj = shinpan.build_judge(judge, remote=remote, timeout=timeout, state_dir=state)
    calibrated = shinpan.is_calibrated(state, judge_obj.id)
    verifier_calibrated = shinpan.is_calibrated(state, verifier_module.CALIBRATION_ID)
    belt = bar_rules.load(state / "bar.json")
    price_table = _prices(prices)
    if rejudge:
        built = [_stored_candidate(spec) for spec in _names(candidates)]
        ref = _stored_candidate(reference, reference=True) if reference else None
    else:
        built = [trial.build_candidate(spec, remote=remote, timeout=timeout, base_url=base_url, state_dir=state)
                 for spec in _names(candidates)]
        ref = (trial.build_candidate(reference, remote=remote, timeout=timeout, base_url=base_url, reference=True,
                                     state_dir=state) if reference else None)
    built = ([ref] if ref else []) + built
    options = _sandbox(sandbox) if verifier == "sandbox" else None
    notes = []
    if options:
        notes += _sandbox_notes(options, "No docker image (image) and allow_host is off: shell commands are "
                                         "refused in the sandbox.")
    found = {}
    for name, clan in dojo.items():
        rule = bar_rules.resolve(belt, name) if belt is not None else None
        out_dir = kumite.kumite_dir(state, name)
        results = kumite.run_kumite(clan, built, out_dir, judge_obj, rule=rule, prices=price_table, resume=not fresh,
                                    calibrated=calibrated, rejudge=rejudge, progress=_with_stop(progress, should_stop),
                                    verifier_options=options, verifier_calibrated=verifier_calibrated)
        entry = {"results": results, "results_file": str(out_dir / kumite.RESULTS_FILE), "verifier": None}
        if options:
            verified = verifier_module.load_verified(out_dir / verifier_module.VERIFIED_FILE)
            ids = {line["rollout_id"] for line in kumite.read_rollouts(out_dir / kumite.ROLLOUTS_FILE)
                   if line.get("verifier") == "sandbox"}
            entry["verifier"] = verifier_module.tally(r for i, r in verified.items() if i in ids)
        pushed = kumite.push_to_duel(state, name, results)
        entry["pushed_to"] = str(pushed) if pushed else None
        found[name] = entry
    if not reference:
        notes.append("No reference given: a bar with max_success_gap fails every candidate until the reference "
                     "runs the same tasks.")
    return {"categories": found, "notes": notes}


def judge_rollouts(candidates, *, state_dir=None, reference=None, categories=None, judge: str = "rules",
                   prices=None, remote: bool = False, timeout: int = None, holdout_path=None, seed: str = "switchit",
                   max_tasks: int = None) -> dict:
    """Judge the stored whole-task rollouts again (e.g. with a new `judge`); no candidate is contacted.

    Only a model judge (`judge="KIND:MODEL"`) needs `remote=True`. `prices` (dict or JSON file) prices the
    stored runs in the table, as in `run_whole_tasks`. Same result as `run_whole_tasks`."""
    return run_whole_tasks(candidates, state_dir=state_dir, reference=reference, categories=categories, judge=judge,
                           prices=prices, remote=remote, rejudge=True, holdout_path=holdout_path, seed=seed, timeout=timeout,
                           max_tasks=max_tasks)


def calibrate_judge(labels, *, state_dir=None, source: str = "judge", judge: str = "rules", categories=None,
                    remote: bool = False, timeout: int = None) -> dict:
    """Compare a judge's verdicts (or, with `source="verifier"`, the Verifier's) on stored rollouts with your
    yes/no labels, and record whether it is calibrated (enough labels, few false passes).

    `labels` is a JSONL file of {"rollout_id", "label": "yes"|"no"} lines. A model judge needs `remote=True`.
    Run `run_whole_tasks` again (stored rollouts are reused) to carry the calibration into the results.
    Returns {"report", "calibration_file", "unmatched"}."""
    from switchit import kumite, shinpan, verifier as verifier_module
    state = _state(state_dir)
    require(source in ("judge", "verifier"), "source must be 'judge' or 'verifier'")
    label_map = shinpan.read_labels(labels)
    require(source == "judge" or judge == shinpan.RULES_JUDGE,
            "judge is for source='judge'; the Verifier is calibrated on its own verified.jsonl.")
    names = _names(categories)
    folders = ([kumite.kumite_dir(state, name) for name in names] if names
               else sorted(path for path in (state / "kumite").glob("*") if path.is_dir()))
    verdicts = {}
    if source == "verifier":
        judge_id = verifier_module.CALIBRATION_ID
        for folder in folders:
            found = verifier_module.load_verified(folder / verifier_module.VERIFIED_FILE)
            verdicts.update(shinpan.verifier_verdicts({k: v for k, v in found.items() if k in label_map}, judge_id))
    else:
        judge_obj = shinpan.build_judge(judge, remote=remote, timeout=timeout, state_dir=state)
        judge_id = judge_obj.id
        for folder in folders:
            rollouts = {line["rollout_id"]: line for line in kumite.read_rollouts(folder / kumite.ROLLOUTS_FILE)
                        if line["rollout_id"] in label_map}
            verdicts.update(shinpan.judge_rollouts(judge_obj, list(rollouts.values()),
                                                   folder / shinpan.VERDICTS_FILE))
    report = shinpan.calibrate(judge_id, verdicts, label_map)
    shinpan.save_calibration(state, report)
    return {"report": report, "calibration_file": str(shinpan.calibration_path(state)),
            "calibrated": bool(report.get("calibrated")), "unmatched": report.get("unmatched", 0)}


def _labels_path(state: Path, labels_path) -> Path:
    from switchit import labeling
    return Path(labels_path) if labels_path else state / "shinpan" / labeling.LABELS_NAME


def _gather(state: Path, categories, judge, seed, candidates):
    from switchit import labeling
    rollouts, verdicts = labeling.gather(state, _names(categories), judge, seed, _names(candidates))
    if not rollouts:
        raise NotReadyError("No stored rollouts to label. Run whole tasks first (api.run_whole_tasks); rollouts "
                            "that stopped on a provider error are skipped.")
    return rollouts, verdicts


def label_cards(*, state_dir=None, categories=None, candidates=None, judge: str = "rules", seed: str = "switchit",
                blind: bool = False, limit: int = None, labels_path=None) -> dict:
    """The stored rollouts still to label, as cards for a person to answer yes (finished) or no.

    Each card has the rollout id, its kind, the lines to show and, unless `blind`, the candidate and the
    stored verdict of `judge` (no judge is run). Answer with `add_labels`.
    Returns {"labels_path", "labelled", "cards": [...]}."""
    from switchit import labeling
    state = _state(state_dir)
    require(limit is None or limit > 0, "limit must be a positive number.")
    path = _labels_path(state, labels_path)
    rollouts, verdicts = _gather(state, categories, judge, seed, candidates)
    stored = labeling.read_existing(path)
    pending = [rollout for rollout in rollouts if rollout.get("rollout_id") not in stored]
    shown = pending[:limit] if limit else pending
    cards = [{"rollout_id": rollout["rollout_id"], "category": labeling.clan_of(rollout),
              "lines": labeling.format_card(rollout, position, len(pending), verdicts.get(rollout["rollout_id"]),
                                            blind)}
             for position, rollout in enumerate(shown, 1)]
    return {"labels_path": str(path), "labelled": len(stored), "remaining": len(pending), "cards": cards}


def add_labels(labels: dict, *, state_dir=None, categories=None, labels_path=None) -> dict:
    """Store yes/no labels for stored rollouts: `labels` maps rollout id to True/"yes" or False/"no".

    Each label is appended at once; a rollout already labelled is refused (change it through
    `import_labels(overwrite=True)`). Returns {"labels_path", "added", "total", "next"}."""
    from switchit import labeling
    state = _state(state_dir)
    path = _labels_path(state, labels_path)
    rollouts, _ = _gather(state, categories, "rules", "switchit", None)
    by_id = {rollout["rollout_id"]: rollout for rollout in rollouts}
    stored = labeling.read_existing(path)
    words = {True: True, False: False, "yes": True, "no": False, "y": True, "n": False}
    checked = {}
    for rollout_id, value in (labels or {}).items():
        require(rollout_id in by_id, f"no stored rollout {rollout_id!r}")
        require(rollout_id not in stored, f"rollout {rollout_id!r} is already labelled")
        require(value in words if isinstance(value, (bool, str)) else False,
                f"label for {rollout_id!r} must be yes or no")
        checked[rollout_id] = words[value]
    for rollout_id, value in checked.items():
        labeling.append_label(path, rollout_id, value, labeling.clan_of(by_id[rollout_id]))
    total = len(labeling.read_existing(path))
    return {"labels_path": str(path), "added": len(checked), "total": total,
            "next": labeling.next_step_lines(total, path, "rules", _names(categories))}


def label_interactively(ask, *, show=None, state_dir=None, categories=None, candidates=None, judge: str = "rules",
                        seed: str = "switchit", blind: bool = False, limit: int = None, labels_path=None) -> dict:
    """Ask about each stored rollout in turn: `show(line)` displays a card line and `ask(prompt)` returns
    the answer, y / n / s (skip) / q (quit) / ? (EOFError means quit). Answers are stored at once.

    Both are callables the caller supplies (a UI, or `input` and `print` in a terminal); nothing is read
    or printed otherwise. Returns the counts: yes, no, skipped, shown, already, remaining, quit."""
    from switchit import labeling
    require(callable(ask), "ask must be a callable that returns the answer text")
    require(limit is None or limit > 0, "limit must be a positive number.")
    state = _state(state_dir)
    path = _labels_path(state, labels_path)
    rollouts, verdicts = _gather(state, categories, judge, seed, candidates)
    counts = labeling.label_session(rollouts, path, verdicts, read=ask, write=show or (lambda line: None),
                                    blind=blind, limit=limit)
    return {**counts, "labels_path": str(path),
            "next": labeling.summary_lines(counts, path, judge, _names(categories))[1:]}


def export_labels(csv_path, *, state_dir=None, categories=None, candidates=None, judge: str = "rules",
                  seed: str = "switchit", blind: bool = False, limit: int = None, labels_path=None,
                  overwrite: bool = False) -> dict:
    """Write the stored rollouts (with any labels) to a CSV to label in a spreadsheet.

    The CSV holds real session text: a path git would pick up is refused, and so is an existing file
    unless `overwrite`. Returns {"csv", "rows"}."""
    from switchit import labeling
    require(limit is None or limit > 0, "limit must be a positive number.")
    state = _state(state_dir)
    rollouts, verdicts = _gather(state, categories, judge, seed, candidates)
    count = labeling.export_csv(csv_path, rollouts[:limit], labeling.read_existing(_labels_path(state, labels_path)),
                                verdicts, blind, overwrite=overwrite)
    return {"csv": str(csv_path), "rows": count}


def import_labels(csv_path, *, state_dir=None, categories=None, labels_path=None, overwrite: bool = False) -> dict:
    """Read labels from an edited CSV (see `export_labels`). A changed label is refused unless `overwrite`.
    Returns {"added", "changed", "unchanged", "rows", "total", "next"}."""
    from switchit import labeling
    state = _state(state_dir)
    path = _labels_path(state, labels_path)
    rollouts, _ = _gather(state, categories, "rules", "switchit", None)
    result = labeling.import_csv(csv_path, rollouts, path, overwrite=overwrite)
    total = len(labeling.read_existing(path))
    return {**result, "labels_path": str(path), "total": total,
            "next": labeling.next_step_lines(total, path, "rules", _names(categories))}


# ---------------------------------------------------------------------------
# 4. Verify
# ---------------------------------------------------------------------------


def sandbox_options(**options) -> dict:
    """Checked sandbox options: image, allow_host (default off), cpus, memory, pids_limit, command_timeout,
    infer_commit. Pass the result (or the same keywords as a dict) as `sandbox=`."""
    from switchit import verifier
    return verifier.sandbox_options(**options)


def verify_coverage(*, state_dir=None, categories=None, split: str = "both", check_local: bool = False,
                    infer_commit: bool = False) -> dict:
    """How many tasks recorded their starting repo, and how many can be rebuilt here. Counts only.

    `split` is "train", "holdout" or "both"; `check_local` checks the repos and commits on this machine
    (read-only git); `infer_commit` finds a branch's commit at the session's start when none was recorded."""
    from switchit import bench, verifier
    state = _state(state_dir)
    require(split in ("train", "holdout", "both"), "split must be train, holdout or both")
    splits = ("train", "holdout") if split == "both" else (split,)
    paths = [state / "trajectories" / f"{name}.jsonl" for name in splits]
    missing = [path.name for path in paths if not path.is_file()]
    if missing:
        raise NotReadyError(f"No {', '.join(missing)} in the state folder. Build trajectories first "
                            "(api.build_trajectories).")

    def rows():
        for path in paths:
            yield from bench._read_jsonl(path)

    report = verifier.coverage(rows(), _clan_names(state), _names(categories), check_local=check_local,
                               infer=infer_commit)
    return {**report, "splits": list(splits)}


def _wanted(rollout: dict, ids, candidates) -> bool:
    if ids and rollout["rollout_id"] not in ids:
        return False
    if candidates:
        name = rollout["student"]
        base = name[:-len(" (reference)")] if name.endswith(" (reference)") else name
        return base in candidates
    return True


def verify_rollouts(category: str, *, state_dir=None, rollout_ids=None, candidates=None, holdout_path=None,
                    sandbox=None, should_stop=None) -> dict:
    """Replay stored whole-task rollouts in a sandbox (a temp copy of the task's repo) and append the results
    to verified.jsonl. Shell commands run only in docker (`sandbox={"image": ...}`) or, with
    `sandbox={"allow_host": True}`, on this machine; otherwise checks cannot run and get an error.

    Run `run_whole_tasks` again (stored rollouts are reused) to use the results.
    Returns {"results", "tally", "verified_file", "notes"}.

    `should_stop()` is checked between cases: True raises `Stopped`; verdicts already written stay."""
    from switchit import kumite, trial, verifier
    state = _state(state_dir)
    options = _sandbox(sandbox)
    folder = kumite.kumite_dir(state, category)
    stored = kumite.read_rollouts(folder / kumite.ROLLOUTS_FILE)
    if not stored:
        raise NotReadyError("No stored rollouts for that kind. Run whole tasks first (api.run_whole_tasks).")
    holdout = _holdout_path(state, holdout_path)
    entries = {entry["kata_id"]: entry for entry in
               kumite.dojo_from_file(holdout, _clan_names(state), [category], max_kata=None)[category]["kata"]}
    wanted = set()
    for spec in _names(candidates) or []:
        wanted.add(spec)
        try:
            wanted.add(trial.parse_candidate(spec)["id"])
        except ContractError:
            pass  # a stored candidate is matched by the name it ran under
    ids = set(_names(rollout_ids) or [])
    if ids:
        chosen = list({line["rollout_id"]: line for line in stored if line["rollout_id"] in ids}.values())
    else:
        chosen = list(kumite._latest(stored, {kid: entry["digest"] for kid, entry in entries.items()}).values())
    chosen = [rollout for rollout in chosen if _wanted(rollout, ids, wanted)]
    require(chosen, "No stored rollout matches.")
    notes = []
    notes += _sandbox_notes(options, None)
    if verifier.runner_for(options) is None:
        notes.append("No docker image and allow_host is off: recorded checks cannot run; such rollouts get an "
                     "error.")
    results = []
    check = _stopper(should_stop)
    for rollout in chosen:
        if check is not None:
            check()
        result = verifier.verify_rollout(rollout, entries.get(rollout["kata_id"]), options)
        verifier.append_verified(folder / verifier.VERIFIED_FILE, result)
        results.append(result)
    return {"results": results, "tally": verifier.tally(results), "verified_file": str(folder / verifier.VERIFIED_FILE),
            "notes": notes}


# ---------------------------------------------------------------------------
# 5. Route
# ---------------------------------------------------------------------------


def promote_route(category: str, *, state_dir=None, candidate=None, endpoint=None) -> dict:
    """Send a kind's calls to a candidate that met its approved bar in `compare_models`.

    `candidate` defaults to the comparison's pick; `endpoint="NAME"` routes to a registered endpoint (it must
    have been compared as "endpoint:NAME"). Every check runs before routes.json is written. The relay
    sends routed calls only when started with `live=True`. Returns the route entry."""
    from switchit import bar as bar_rules, endpoints, router, trial
    state = _state(state_dir)
    bar = bar_rules.load(state / "bar.json")
    if bar is None:
        raise NotReadyError(f"No bar at {state / 'bar.json'}. Draft it first (api.draft_bar), then approve_bar.")
    results_path = trial.trial_dir(state, category) / trial.RESULTS_FILE
    if not results_path.is_file():
        raise NotReadyError(f"No comparison results for {category!r} at {results_path}. Compare models first "
                            "(api.compare_models).")
    if endpoint:
        require(not candidate or candidate == f"endpoint:{endpoint}", "Give endpoint or candidate, not both.")
        require(endpoints.exists(endpoints.check_name(endpoint), state),
                f"No endpoint named {endpoint!r} in {endpoints.registry_path(state)}. Register it "
                "(api.register_endpoint), compare it as endpoint:NAME, then promote.")
        candidate = f"endpoint:{endpoint}"

    def current(name):
        return endpoints.fingerprint(endpoints.get(name, state))

    entry = router.route_accept(state / "routes.json", results_path, bar, candidate=candidate,
                                endpoint_fingerprint=current)
    hosted = router.is_hosted(entry["provider"])
    return {**entry, "category": category, "hosted": hosted,
            "hosted_target": router.hosted_target(entry["provider"], entry["model"]) if hosted else None}


def demote_route(category: str, *, state_dir=None) -> dict:
    """Put back the route a kind had before (or none, so its calls keep the model the client asks for).
    Returns {"category", "restored": entry or None}."""
    from switchit import router
    state = _state(state_dir)
    return {"category": category, "restored": router.rollback(state / "routes.json", category)}


def list_routes(*, state_dir=None) -> dict:
    """The promoted routes and the evidence behind each. Returns {"path", "routes": {category: entry}}."""
    from switchit import router
    state = _state(state_dir)
    return {"path": str(state / "routes.json"), "routes": router.load_routes(state / "routes.json")["routes"]}


def route_log(*, state_dir=None, days: int = 1) -> dict:
    """What the relay sorted into which kind and what it routed, over the last `days` days."""
    from switchit import routelog
    return routelog.summarize(routelog.default_dir(_state(state_dir)), days=days)


def which_route(text: str, *, state_dir=None, model=None) -> dict:
    """Sort one piece of request text as the relay would and say which model routing would choose.
    Writes no log. Returns the kind, confidence, margin, runner-up and the chosen model with its reason."""
    from switchit import roost, router
    state = _state(state_dir)
    classifier = roost.Classifier(roost.load(state / "taxonomy.json") or {})
    if not classifier.ready:
        raise NotReadyError(f"No Roost classifier in {state / 'taxonomy.json'}. Build trajectories first "
                            "(api.build_trajectories).")
    found = classifier.classify([{"role": "user", "content": text}])
    chosen = router.choose(found["category"], model, router.load_routes(state / "routes.json"))
    return {"category": found["category"], "confidence": found["confidence"], "margin": found["margin"],
            "runner_up": found["runner_up"], "detail": found["reason"], "original_model": model,
            "chosen_model": chosen["model"], "reason": chosen["reason"]}


def recheck(category: str, reference: str, *, state_dir=None, sample: int = None, days: int = None, traces=None,
            judge=None, remote: bool = False, max_usd=None, prices=None, seed: str = "switchit",
            apply: bool = False, timeout: int = None, should_stop=None) -> dict:
    """Re-check a promoted model on the calls it answered live: the `reference` (the model used before,
    "KIND:MODEL") is asked the same requests again and the agreement is compared with the bar.

    Live models need `remote=True`; `max_usd` stops before the spend would pass it. `judge` adds an
    advisory whole-task judge. With `apply=True` a route below the bar is demoted (never on too few calls).
    Returns the report: verdict ("ok", "below_belt", "too_few_calls", ...), numbers, spend, and `applied`.

    `should_stop()` is checked between cases: True raises `Stopped`; no report is written and no route changes."""
    from switchit import recheck as recheck_module
    state = _state(state_dir)
    options = {}
    if sample is not None:
        options["sample_size"] = sample
    if days is not None:
        options["days"] = days
    report = recheck_module.run(state, category, reference, traces=traces, judge=judge, remote=remote,
                                max_usd=max_usd, prices=_prices(prices), seed=seed, apply=apply, timeout=timeout,
                                stop_check=_stopper(should_stop), **options)
    return {**report, "below_bar": report["verdict"] == "below_belt"}


class Relay:
    """A running relay (Perch): records every model call that passes through it, and with routing on,
    sorts and routes calls. Serves in a background thread until `stop()`."""

    def __init__(self, server, router=None):
        self._server = server
        self.router = router
        self.host, self.port = server.server_address[0], server.server_address[1]
        self.url = f"http://{self.host}:{self.port}"
        self._thread = threading.Thread(target=server.serve_forever, name="switchit-relay", daemon=True)
        self._thread.start()

    @property
    def trace_dir(self) -> str:
        return str(self._server.writer.out_dir)

    @property
    def recorded(self) -> int:
        """Calls recorded since it started."""
        return self._server.writer.written

    @property
    def routes(self) -> dict:
        return dict(self._server.routes)

    def info(self) -> dict:
        """Where to point clients, where traces go, and the routing mode."""
        from switchit.proxy import DEFAULT_UPSTREAMS
        return {"url": self.url, "openai_base_url": f"{self.url}/v1", "anthropic_base_url": self.url,
                "extra_routes": {name: f"{self.url}/u/{name}/v1" for name in self._server.routes
                                 if name not in DEFAULT_UPSTREAMS},
                "trace_dir": self.trace_dir, "routing": getattr(self.router, "mode", None),
                "routes_file": str(getattr(self.router, "routes_path", "")) or None,
                "route_log_dir": str(self.router.log.out_dir) if self.router is not None else None}

    def wait(self, timeout=None) -> None:
        """Block until the relay stops (or `timeout` seconds pass)."""
        self._thread.join(timeout)

    def stop(self) -> dict:
        """Stop serving and close the socket. Returns {"recorded": calls recorded}."""
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(5)
        return {"recorded": self.recorded}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stop()


def start_relay(*, host: str = "127.0.0.1", port: int = None, openai=None, anthropic=None, routes=None, out_dir=None,
                allow_remote_hosts: bool = False, watch: bool = False, live: bool = False, state_dir=None,
                dump_raw=None, log=None) -> Relay:
    """Start the relay (Perch), a drop-in capture proxy, in a background thread; returns a `Relay` to stop.

    Point a client's OPENAI_BASE_URL at `relay.url + "/v1"` (or ANTHROPIC_BASE_URL at `relay.url`); every
    call is recorded as a trace line in `out_dir` (default Sova-Kit-data/traces/proxy) and passes through
    unchanged. `routes` adds OpenAI-style upstreams, `{"vllm": "http://localhost:8000"}`, reached at
    /u/NAME/v1. It listens on this machine only unless `allow_remote_hosts=True`.

    Routing is off by default. `watch=True` sorts each call into a kind and logs the model routing would
    choose, while the call still goes to the model the client asked for. `live=True` sends calls of a
    kind with a promoted route to that route's model (a failure falls back to the client's model).
    `log(line)` receives a line per request or problem; without it the lines go to the "switchit.relay"
    logger (silent unless the caller configures logging). `port=0` picks a free port."""
    from switchit import proxy
    require(not (watch and live), "Give watch or live, not both.")
    require(host in ("127.0.0.1", "localhost", "::1") or allow_remote_hosts,
            "Refusing to listen beyond this machine. Pass allow_remote_hosts=True to accept other hosts.")
    upstreams = {}
    for name, url in (routes or {}).items():
        require(isinstance(name, str) and name and isinstance(url, str) and url.startswith(("http://", "https://")),
                f"routes needs {{NAME: URL}}, got {name!r}: {url!r}")
        upstreams[name] = url.rstrip("/")
    if openai:
        upstreams["openai"] = openai.rstrip("/")
    if anthropic:
        upstreams["anthropic"] = anthropic.rstrip("/")
    router = proxy.glide_router(_state(state_dir), "live" if live else "watch") if (watch or live) else None
    server = proxy.serve(host, proxy.DEFAULT_PORT if port is None else port, upstreams, out_dir,
                         dump_dir=dump_raw, router=router, log=log or logging.getLogger("switchit.relay").info)
    return Relay(server, router)


def relay_status(*, host: str = "127.0.0.1", port: int = None, out_dir=None) -> dict:
    """Whether a relay answers at host:port, and what today's trace file holds. Contacts only that address.
    Returns {"running", "url", "server", "today"}."""
    from switchit import proxy
    port = proxy.DEFAULT_PORT if port is None else port
    running = proxy.server_status(host, port)
    trace_dir = out_dir or (running or {}).get("trace_dir") or proxy.default_out_dir()
    return {"running": running is not None, "url": f"http://{host}:{port}", "server": running,
            "today": proxy.summarize(trace_dir)}


# ---------------------------------------------------------------------------
# 6. Your own model anywhere: endpoints
# ---------------------------------------------------------------------------


def register_endpoint(name: str, *, state_dir=None, base_url=None, model=None, key_env=None, headers=None,
                      timeout=None, format: str = "openai-chat", kind: str = "openai-chat",
                      sagemaker_endpoint=None, region=None, allow_http: bool = False,
                      allow_provider_key: bool = False, replace: bool = False, force: bool = False) -> dict:
    """Name a model you serve anywhere, to use as "endpoint:NAME": an OpenAI-chat-compatible `base_url` and
    the `model` it serves, or `kind="sagemaker"` with `sagemaker_endpoint`. `key_env` is the NAME of the
    environment variable holding its key, never the key; no secret is stored.

    Plain http to another machine needs `allow_http`; naming another provider's key variable needs
    `allow_provider_key`; `replace` overwrites a name, and `force` does so even when a route uses it.
    Nothing is contacted. Returns {"endpoint": description, "registry": path}."""
    from switchit import endpoints
    state = _state(state_dir)
    if isinstance(headers, dict):
        headers = [f"{key}={value}" for key, value in headers.items()]
    record = endpoints.make_record(name, base_url=base_url, model=model, key_env=key_env, headers=headers,
                                   timeout=timeout, fmt=format, kind=kind, sagemaker_endpoint=sagemaker_endpoint,
                                   region=region, allow_http=allow_http, allow_provider_key=allow_provider_key)
    path = endpoints.add(record, state, replace=replace, force=force)
    return {"endpoint": {**endpoints.describe(record), "key": endpoints.key_status(record)}, "registry": str(path)}


def list_endpoints(*, state_dir=None) -> dict:
    """The registered endpoints and whether each key is set (never its value)."""
    from switchit import endpoints
    state = _state(state_dir)
    records = endpoints.load(state)["endpoints"]
    return {"registry": str(endpoints.registry_path(state)),
            "endpoints": [{**endpoints.describe(record), "key": endpoints.key_status(record)}
                          for _, record in sorted(records.items())]}


def remove_endpoint(name: str, *, state_dir=None, force: bool = False) -> dict:
    """Forget an endpoint. Refused while a route uses it, unless `force` (its calls then fall back to the
    client's model). Returns {"removed": description}."""
    from switchit import endpoints
    gone = endpoints.remove(name, _state(state_dir), force=force)
    return {"removed": endpoints.describe(gone)}


def check_endpoint(name: str, *, state_dir=None, remote: bool = False, timeout=None) -> dict:
    """Check an endpoint's record and whether its key is set. Offline by default; `remote=True` sends one
    tiny made-up chat request and reports status and latency only. Returns the report with "ok"."""
    from switchit import endpoints
    return endpoints.check(name, _state(state_dir), remote=remote, timeout=timeout)


# ---------------------------------------------------------------------------
# 7. Train
# ---------------------------------------------------------------------------


def build_dataset(category: str, *, state_dir=None, finished_only: bool = False, max_tokens: int = None,
                  validation: float = None, seed: str = "switchit", out_dir=None) -> dict:
    """Chat examples from a kind's train trajectories, checked against the holdout and the tests (refused,
    writing nothing, if any example could have seen them). Writes `<state_dir>/forge/<kind>/dataset`.
    Returns the manifest with "out"."""
    from switchit import forge
    state = _state(state_dir)
    manifest = forge.build_dataset(state, category, finished_only=finished_only,
                                   max_tokens=forge.DEFAULT_MAX_TOKENS if max_tokens is None else max_tokens,
                                   seed=seed,
                                   validation_fraction=forge.DEFAULT_VALIDATION if validation is None else validation,
                                   out_dir=out_dir)
    out = Path(out_dir) if out_dir else forge.forge_dir(state, manifest["clan"]) / "dataset"
    return {**manifest, "out": str(out)}


def distill(category: str, teacher: str, *, state_dir=None, max_usd=None, prices=None, remote: bool = False,
            max_tokens: int = None, max_points_per_task: int = None, validation: float = None,
            seed: str = "switchit", partial: bool = False, timeout: int = None, out_dir=None, progress=None, should_stop=None) -> dict:
    """Ask a teacher model at your decision points and build a dataset from its answers.

    `teacher` is "KIND:MODEL" (e.g. "mock:canned"); a live teacher needs `remote=True` and a spend cap
    `max_usd` with `prices`. Answers are cached, so a rerun costs nothing for points already asked.
    `partial=True` builds from the answered points even if some are unanswered.
    Returns the manifest with "out".

    `should_stop()` is checked between cases: True raises `Stopped`; answers stay cached and spend recorded, and the same call resumes."""
    from switchit import distill as distill_module, forge, trial
    state = _state(state_dir)
    model = trial.build_candidate(teacher, remote=remote, timeout=timeout, state_dir=state)
    options = {}
    if max_points_per_task is not None:
        options["max_points_per_kata"] = max_points_per_task
    manifest = distill_module.build(state, category, model, max_usd=max_usd, prices=_prices(prices),
                                    max_tokens=forge.DEFAULT_MAX_TOKENS if max_tokens is None else max_tokens,
                                    validation_fraction=forge.DEFAULT_VALIDATION if validation is None else validation,
                                    seed=seed, partial=partial, out_dir=out_dir,
                                    progress=_with_stop(progress, should_stop), **options)
    out = Path(out_dir) if out_dir else distill_module.distill_dir(state, manifest["clan"]) / "dataset"
    return {**manifest, "out": str(out)}


def best_of_n(category: str, student: str, *, state_dir=None, n: int = None, judge: str = "rules",
              temperature: float = None, max_tasks: int = None, pairs_per_task: int = None, max_usd=None,
              prices=None, remote: bool = False, max_tokens: int = None, validation: float = None,
              seed: str = "switchit", fresh: bool = False, timeout: int = None, out_dir=None, sandbox=None,
              progress=None, should_stop=None) -> dict:
    """The student tries each train task `n` times; its best clean attempts become examples and its failures
    preference pairs.

    `judge` is "rules" (offline), "verifier" (run in a sandbox where the repo can be rebuilt; see `sandbox`)
    or a model spec (needs `remote=True`). A live student needs `remote=True` and `max_usd`. When the cap
    stops the run, no dataset is written and the report has `stopped`; kept attempts cost nothing on a rerun.
    Returns the report: attempts, spend, stopped, and the manifest and "out" when a dataset was written.

    `should_stop()` is checked between cases: True raises `Stopped`; attempts stay stored and spend recorded, and the same call resumes."""
    from switchit import bestofn, forge, shinpan, trial
    state = _state(state_dir)
    model = trial.build_candidate(student, remote=remote, timeout=timeout, state_dir=state)
    if judge in ("rules", bestofn.VERIFIER_JUDGE):
        judge_obj = judge
    else:
        judge_obj = shinpan.build_judge(judge, remote=remote, timeout=timeout, state_dir=state)
    options = _sandbox(sandbox) if judge == bestofn.VERIFIER_JUDGE else None
    notes = []
    if options:
        notes += _sandbox_notes(options, "No docker image and allow_host is off: shell commands are refused in the "
                                         "sandbox, and an attempt with a refused command is not used for training.")
    settings = {"n": n, "temperature": temperature, "max_kata": max_tasks, "pairs_per_kata": pairs_per_task}
    report = bestofn.build(state, category, model, judge=judge_obj, max_usd=max_usd, prices=_prices(prices),
                           max_tokens=forge.DEFAULT_MAX_TOKENS if max_tokens is None else max_tokens,
                           validation_fraction=forge.DEFAULT_VALIDATION if validation is None else validation,
                           seed=seed, fresh=fresh, out_dir=out_dir, verifier_options=options,
                           progress=_with_stop(progress, should_stop),
                           **{key: value for key, value in settings.items() if value is not None})
    return {**report, "notes": notes}


def training_plan(category: str, method: str, *, state_dir=None, dataset=None, runner: str = "none",
                  job_name=None) -> dict:
    """A portable training spec (spec-METHOD.json, runnable on any GPU; see docs/training-spec.md) and what the
    run would take. Never launches anything.

    `method` is sft, distill, dpo or deepdream (`forge.METHODS`); to train on best-of-N winners, give sft with
    `dataset="<state>/forge/<kind>/bestofn/dataset"` (`new_round` also takes method="bestofn" for that).
    `runner="sagemaker"` adds the Amazon SageMaker
    command and cost. Returns {"plan", "spec_path", "plan_path"}."""
    from switchit import forge
    state = _state(state_dir)
    clan, _, _ = forge.resolve_clan(state, category)
    _, plan, spec_path, plan_path = forge.write_spec_and_plan(
        state, clan, method, forge.forge_dir(state, clan), f"spec-{method}.json", f"plan-{method}.json",
        dataset_dir=dataset, job_name=job_name, runner=runner)
    return {"plan": plan, "spec_path": str(spec_path), "plan_path": str(plan_path)}


def new_round(category: str, method: str, *, state_dir=None, dataset=None, after=None, note=None,
              runner: str = "none", job_name=None) -> dict:
    """Record a training round and its plan (spec.json in the round's folder); launches nothing.

    `method` is sft, distill, bestofn or dpo; `after` is the round this one follows.
    Returns {"round", "plan", "folder"}."""
    from switchit import rounds
    result = rounds.new_round(_state(state_dir), category, method, dataset=dataset, after=after, note=note,
                              job_name=job_name, runner=runner)
    return {**result, "folder": str(result["folder"])}


def evaluate_round(round_id: str, endpoint: str, *, state_dir=None, base_endpoint=None, base_results=None,
                   remote: bool = False, max_usd=None, prices=None, max_cases: int = None, timeout=None, should_stop=None) -> dict:
    """Replay the round's tests against the trained model served at a registered endpoint, scored like the
    gate. `base_endpoint` (the base model served the same way) or `base_results` (a file) gives the paired
    base side. Needs `remote=True`; `max_usd` with `prices` (by endpoint name or model) stops before
    overspending. Then call `round_results(round_id, evaluated=True)`.
    Returns {"round", "evaluation", "folder"}.

    `should_stop()` is checked between cases: True raises `Stopped`; nothing of the evaluation is recorded."""
    from switchit import rounds
    outcome = rounds.evaluate(_state(state_dir), round_id, endpoint, base_endpoint=base_endpoint,
                              base_results=base_results, remote=remote, max_usd=max_usd, prices=_prices(prices),
                              timeout=timeout, max_cases=max_cases, stop_check=_stopper(should_stop))
    return {**outcome, "folder": str(outcome["folder"])}


def round_results(round_id: str, *, state_dir=None, base=None, candidate=None, replay=None, evaluated: bool = False,
                  allow_partial: bool = False, mode: str = None, min_cases: int = None, alpha: float = None,
                  margin: float = None, pass_threshold: float = None, max_regression_set_regressions: int = None,
                  max_cost_ratio=None, max_latency_ratio=None, train_digests=None, actual_cost_usd=None) -> dict:
    """Compare a run's results with its base and keep or discard the round on the gate.

    Give `base` and `candidate` (per-case result files), or `replay` (a worker's replay.json), or
    `evaluated=True` to use the round's last `evaluate_round`. A partial evaluation is refused unless
    `allow_partial`. `train_digests` (a file) fails the gate on any shared case.
    Returns {"round", "gate", "passed", "report", "folder"}; the round is "kept" or "discarded"."""
    from switchit import grading, rounds
    state = _state(state_dir)
    _, document = rounds.load_round(state, round_id)  # an unknown round is refused before any file is read
    gate = grading.gate_settings(mode=mode, min_cases=min_cases, alpha=alpha, margin=margin,
                                 pass_threshold=pass_threshold,
                                 max_regression_set_regressions=max_regression_set_regressions,
                                 max_cost_ratio=max_cost_ratio, max_latency_ratio=max_latency_ratio)
    evaluated_entry = None
    if evaluated:
        require(replay is None and base is None and candidate is None,
                "evaluated=True reads the round's last evaluation; give no other results")
        evaluated_entry = document.get("evaluation") or {}
        replay = (evaluated_entry.get("files") or {}).get("replay")
        require(replay, f"round {document['round_id']} has no evaluation with a base yet: run "
                        "evaluate_round(round_id, endpoint, base_endpoint=..., remote=True) first")
        counts = evaluated_entry.get("counts") or {}
        require(not evaluated_entry.get("partial") or allow_partial,
                f"round {document['round_id']}'s last evaluation is partial ({counts.get('paired')} of "
                f"{counts.get('total')} drills paired; errored {counts.get('errored')}; "
                f"stopped: {evaluated_entry.get('stopped') or 'no'}). Evaluate again, or pass allow_partial=True "
                "to gate on it")
    require((base is None) == (candidate is None),
            "give base and candidate together" + (" (candidate is missing)" if candidate is None else
                                                  " (base is missing)"))
    both = base is not None
    require(both != (replay is not None),
            "give either base and candidate, or replay (or evaluated=True), not both" if both else
            "give base and candidate, or replay, or evaluated=True")
    try:
        if replay:
            # the worker's lines carry no digest: with train_digests, take each drill's from the round's drills
            digests = rounds.drill_digests(state, round_id) if train_digests else None
            base_cases, candidate_cases = rounds.read_replay(replay, gate["pass_threshold"], digests)
        else:
            base_cases, candidate_cases = grading.read_results(base), grading.read_results(candidate)
        training = grading.read_digests(train_digests) if train_digests else None
    except OSError as error:
        raise ContractError(f"round_results: {error}") from None
    inputs = {"replay": bool(replay), "cases": len(base_cases), "train_digests": bool(train_digests)}
    if evaluated_entry:
        inputs["evaluated"] = {"endpoint": evaluated_entry["endpoint"]["endpoint"],
                               "fingerprint": evaluated_entry["endpoint"].get("fingerprint"),
                               "time": evaluated_entry["time"],
                               "base": (evaluated_entry.get("base") or {}).get("endpoint")
                               or (evaluated_entry.get("base") or {}).get("results"),
                               "counts": evaluated_entry.get("counts"), "partial": bool(evaluated_entry.get("partial")),
                               "stopped": evaluated_entry.get("stopped")}
    settings = {"mode": mode, "min_cases": min_cases, "alpha": alpha, "margin": margin,
                "pass_threshold": pass_threshold, "max_regression_set_regressions": max_regression_set_regressions}
    outcome = rounds.record_results(
        state, round_id, base_cases, candidate_cases, train_digests=training, actual_cost_usd=actual_cost_usd,
        max_cost_ratio=max_cost_ratio, max_latency_ratio=max_latency_ratio, inputs=inputs, replay=bool(replay),
        **{key: (gate[key] if value is None else value) for key, value in settings.items()})
    return {**outcome, "passed": outcome["gate"]["passed"], "folder": str(outcome["folder"])}


def list_rounds(*, state_dir=None, category=None) -> dict:
    """Rounds with status, cost and difference, and the totals. Returns {"rounds": [...], "totals": {...}}."""
    from switchit import rounds
    return rounds.list_rounds(_state(state_dir), category)


def grade_job_types(*, state_dir=None, planted: bool = False, seed: int = 0, per_kind: int = 30, seeds: int = 4,
                    resamples: int = 4, out=None) -> dict:
    """Score trajectory building, the kinds of work, the split and the classifier, offline: on the store, or
    with `planted=True` on a deterministic planted corpus with a known answer. `out` also writes the JSON."""
    from switchit import grading
    options = {"stability_seeds": seeds, "resamples": resamples}
    if planted:
        report = grading.grade_planted(seed, per_kind, **options)
    else:
        path = _state(state_dir) / storage.STORE_FILE
        if not path.exists():
            raise NotReadyError(f"No store at {path}. Import sessions first, or use planted=True.")
        report = grading.grade_store(path, seed=f"grading-{seed}", **options)
    if out:
        Path(out).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return report


def retrain_gate(base, candidate, *, train_digests=None, mode: str = None, min_cases: int = None, alpha: float = None,
                 margin: float = None, pass_threshold: float = None, max_regression_set_regressions: int = None,
                 max_cost_ratio=None, max_latency_ratio=None, out=None) -> dict:
    """Compare a base and a candidate on the same cases (per-case result files) and give a gate verdict.

    `mode` "improve" (the candidate must be better) or "noninferior" (not worse by more than `margin`).
    Returns the comparison with "gate": {"passed", "reasons"}; `out` also writes it as JSON."""
    from switchit import grading
    gate = grading.gate_settings(mode=mode, min_cases=min_cases, alpha=alpha, margin=margin,
                                 pass_threshold=pass_threshold,
                                 max_regression_set_regressions=max_regression_set_regressions,
                                 max_cost_ratio=max_cost_ratio, max_latency_ratio=max_latency_ratio)
    try:
        base_cases, candidate_cases = grading.read_results(base), grading.read_results(candidate)
        digests = grading.read_digests(train_digests) if train_digests else None
    except OSError as error:
        raise ContractError(f"retrain gate: {error}") from None
    settings = {"mode": mode, "min_cases": min_cases, "alpha": alpha, "margin": margin,
                "pass_threshold": pass_threshold, "max_regression_set_regressions": max_regression_set_regressions}
    result = grading.compare_results(base_cases, candidate_cases, digests, max_cost_ratio=max_cost_ratio,
                                     max_latency_ratio=max_latency_ratio,
                                     **{key: (gate[key] if value is None else value) for key, value in settings.items()})
    if out:
        Path(out).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return result


# ---------------------------------------------------------------------------
# 8. Host on Amazon SageMaker (one way to host)
# ---------------------------------------------------------------------------


def plan_hosting(model: str, name: str, image: str, *, instance: str = None, region=None, adapter=None, env=None,
                 role_arn=None, profile=None, out_dir=None) -> dict:
    """Write a SageMaker endpoint bundle (deploy.sh, teardown.sh, request documents, README) and a cost
    estimate. Contacts nothing and reads no credential. `image` is an LMI or vLLM container image URI
    (never guessed); `env` is a dict or "K=V" list (secret-looking names are refused).

    Deploying is yours to approve and run. After deploy, `register_hosted_endpoint(name)` makes it
    "endpoint:NAME". Returns the bundle's manifest."""
    from switchit import hideout
    if isinstance(env, dict):
        env = [f"{key}={value}" for key, value in env.items()]
    return hideout.plan(model, name, image, instance=instance or hideout.DEFAULT_INSTANCE, region=region,
                        adapter=adapter, env=env, role_arn=role_arn, profile=profile, root=out_dir)


def hosting_status(name: str, *, region=None, profile=None, out_dir=None) -> dict:
    """The aws command that shows an endpoint's state. It is returned, not run (it would use your AWS
    credentials). Returns {"name", "region", "planned", "command"}."""
    from switchit import hideout
    return hideout.status(name, region=region, profile=profile, root=out_dir)


def register_hosted_endpoint(name: str, *, region=None, out_dir=None, state_dir=None, replace: bool = False,
                             force: bool = False) -> dict:
    """Record a deployed SageMaker endpoint in the endpoint registry as "endpoint:NAME", reading the planned
    bundle when there is one. Makes no AWS call. Returns {"record", "registry", "planned"}."""
    from switchit import hideout
    found = hideout.status(name, region=region, root=out_dir)
    return hideout.register_endpoint(name, region=region or found["region"], root=out_dir,
                                     state_dir=_state(state_dir), replace=replace, force=force)


# ---------------------------------------------------------------------------
# 9. SwitchUp's instruction loop
# ---------------------------------------------------------------------------


def _switchup(state_dir):
    from switchit.switchup.store import Workspace
    return Workspace(workspace_dir() / "platform" / "switchup" if state_dir is None else Path(state_dir))


@contextmanager
def _missing_as_value_error():
    try:
        yield
    except KeyError as error:
        raise ContractError(f"missing SwitchUP project, artifact, or field {error}") from error


def create_project(project: str, connection, *, checks=None, workflow=None, reviewer=None, tools=None, prompt="",
                   cases=None, state_dir=None) -> dict:
    """Create a SwitchUp project with a pinned target model and reviewed checks.

    `connection` is the model connection (dict or JSON file). Give either a reviewed `workflow`, or `checks`
    (outcome checks for a captured chat workflow) with an optional `reviewer` and `tools` allowlist.
    `prompt` is the initial instructions (text). `cases` is an optional reviewed replay suite. Dicts or
    JSON file paths. Returns the project summary."""
    from switchit.switchup import loop
    from switchit.switchup.contracts import chat_workflow
    from switchit.switchup.store import project_summary
    require((workflow is None) != (checks is None), "give either workflow or checks")
    if workflow is not None:
        require(not reviewer and not tools, "reviewer and tools are supplied by the reviewed workflow")
        spec = _json_value(workflow, "workflow")
    else:
        spec = chat_workflow(project, _json_value(checks, "checks"), reviewer,
                             _json_value(tools, "tools") if tools else [])
    with _missing_as_value_error():
        made = loop.initialize(_switchup(state_dir), project, _json_value(connection, "connection"), spec, prompt or "",
                               _json_value(cases, "cases") if cases else None)
    return project_summary(made)


def ingest_evidence(project: str, events, *, state_dir=None) -> dict:
    """Import canonical evidence events (a list, or a file: events JSON, a SwitchIt store.db, or calls JSON).
    Redacted on the way in. A file that cannot be read or has the wrong shape raises ContractError.
    Returns {"added", "duplicates"}."""
    from switchit.switchup import traces
    require(isinstance(events, (list, str, Path)), "events must be a list of event objects or a file path")
    try:
        found = events if isinstance(events, list) else traces.read_events(events)
        with _missing_as_value_error():
            return traces.ingest_events(_switchup(state_dir), project, found)
    except ContractError:
        raise
    except (OSError, ValueError, TypeError, AttributeError, KeyError) as error:
        raise ContractError(f"ingest_evidence: {type(error).__name__}: {error}") from None


def add_feedback(project: str, trace_id: str, correction: str, *, event_id=None, state_dir=None) -> dict:
    """Link a correction to a captured trace (`event_id` makes it idempotent)."""
    with _missing_as_value_error():
        return _switchup(state_dir).feedback(project, trace_id, correction, event_id)


def pin_cases(project: str, *, expected_generation: int, cases=None, holdout=None, max_cases: int = 30,
              state_dir=None) -> dict:
    """Pin the replay suite: a reviewed `cases` suite, or `holdout` (a list of held-out trace ids) for chat
    replay. `expected_generation` must match the project's. Returns the project summary."""
    from switchit.switchup import traces
    from switchit.switchup.store import project_summary
    require((cases is None) != (holdout is None), "give either cases or holdout")
    workspace = _switchup(state_dir)
    with _missing_as_value_error():
        if cases is not None:
            made = workspace.install_suite(project, _json_value(cases, "cases"),
                                           expected_generation=expected_generation)
        else:
            made = traces.pin_chat_suite(workspace, project, _json_value(holdout, "holdout"),
                                         expected_generation=expected_generation, max_cases=max_cases)
    return project_summary(made)


def prepare_update(project: str, *, evidence_limit: int = 20, output=None, state_dir=None) -> dict:
    """Reserve training evidence for a new improvement round. Returns the round summary, the evidence event
    ids and the training packet ({"round", "baseline", "evidence"}); `output` also writes the packet."""
    from switchit.switchup.store import round_summary
    with _missing_as_value_error():
        record = _switchup(state_dir).prepare_round(project, evidence_limit)
    packet = {"round": round_summary(record), "baseline": record["baseline"], "evidence": record["evidence"]}
    if output:
        storage.atomic_write_json(output, packet)
    return {**round_summary(record), "event_ids": [event["event_id"] for event in record["evidence"]],
            "packet": packet, "output": str(output) if output else None}


def propose_update(project: str, round_id: str, *, proposal=None, optimizer=None, live: bool = False,
                   timeout: float = 45, state_dir=None) -> dict:
    """Submit a written instruction update (`proposal`: {"system_prompt", "rationale", "evidence_ids"}), or
    ask a configured `optimizer` model for one. Sending the packet to a model needs `live=True`.
    Returns the round summary with "candidate_recipe_id"."""
    from switchit.switchup import loop
    from switchit.switchup.store import round_summary
    require((proposal is None) != (optimizer is None), "give either proposal or optimizer")
    with _missing_as_value_error():
        record = loop.propose(_switchup(state_dir), project, round_id,
                              patch=_json_value(proposal, "proposal") if proposal is not None else None,
                              optimizer=_json_value(optimizer, "optimizer") if optimizer is not None else None,
                              allow_live=live, timeout=timeout)
    return {**round_summary(record), "candidate_recipe_id": record["candidate"]["recipe_id"]}


def verify_update(project: str, round_id: str, *, live: bool = False, timeout: float = 45, max_model_calls: int = 80,
                  max_tokens=None, state_dir=None, should_stop=None) -> dict:
    """Replay both versions against the same pinned cases and decide. Model calls need `live=True`;
    `max_model_calls` and `max_tokens` bound them. Returns the round summary with "verified": bool.

    `should_stop()` is checked between cases: True raises `Stopped`; the round is left verification_failed."""
    from switchit.switchup import loop
    from switchit.switchup.store import round_summary
    with _missing_as_value_error():
        record = loop.verify(_switchup(state_dir), project, round_id, allow_live=live, timeout=timeout,
                             max_model_calls=max_model_calls, max_tokens=max_tokens,
                             stop_check=_stopper(should_stop))
    return {**round_summary(record), "verified": record["status"] == "verified"}


def run_update_cycle(project: str, optimizer, *, live: bool = False, timeout: float = 45, max_model_calls: int = 80,
                     max_tokens=None, evidence_limit: int = 20, activate: bool = False, state_dir=None, should_stop=None) -> dict:
    """Prepare one model-generated improvement and verify it; with `activate=True` a passing candidate is
    activated. Needs `live=True` (the optimizer and replay legs call models).
    Returns the round summary with "passed": bool.

    `should_stop()` is checked between cases: True raises `Stopped`; the round is left verification_failed."""
    from switchit.switchup import loop
    from switchit.switchup.store import round_summary
    require(live, "authorize the optimizer and replay legs with live=True")
    with _missing_as_value_error():
        record = loop.run_round(_switchup(state_dir), project, optimizer=_json_value(optimizer, "optimizer"),
                                allow_live=True, timeout=timeout, max_model_calls=max_model_calls,
                                max_tokens=max_tokens, evidence_limit=evidence_limit, activate_verified=activate,
                                stop_check=_stopper(should_stop))
    return {**round_summary(record), "passed": record["status"] in ("verified", "activated")}


def activate_update(project: str, round_id: str, *, expected_generation: int, state_dir=None) -> dict:
    """Activate a verified candidate for subsequent requests. Returns the project summary."""
    from switchit.switchup import loop
    from switchit.switchup.store import project_summary
    with _missing_as_value_error():
        return project_summary(loop.activate(_switchup(state_dir), project, round_id,
                                             expected_generation=expected_generation))


def rollback_update(project: str, *, expected_generation: int, state_dir=None) -> dict:
    """Restore the previous active recipe. Returns the project summary."""
    from switchit.switchup.store import project_summary
    with _missing_as_value_error():
        return project_summary(_switchup(state_dir).rollback(project, expected_generation))


def abandon_update(project: str, round_id: str, *, state_dir=None) -> dict:
    """Close an unfinished round and keep its evidence. Returns the round summary."""
    from switchit.switchup.store import round_summary
    workspace = _switchup(state_dir)
    with _missing_as_value_error():
        record = workspace.round(project, round_id)
        require(record["status"] in ("prepared", "proposing", "proposed", "verifying"),
                "this round is already finished")
        _, record = workspace.transition(project, round_id, record["status"], "abandoned")
    return round_summary(record)


def project_status(project=None, *, state_dir=None) -> dict:
    """Projects (or one), their active versions and recent rounds. Returns {"projects": [...]}."""
    with _missing_as_value_error():
        return {"projects": _switchup(state_dir).status(project)}


def active_version(project: str, *, state_dir=None) -> dict:
    """The version used for new requests: {"project", "generation", "connection", "recipe"}."""
    with _missing_as_value_error():
        found = _switchup(state_dir).project(project)
    return {"project": found["name"], "generation": found["generation"], "connection": found["connection"],
            "recipe": found["active_recipe"]}


def show_update(project: str, round_id: str, *, state_dir=None) -> dict:
    """An improvement round and its evidence, as stored."""
    with _missing_as_value_error():
        return _switchup(state_dir).round(project, round_id)


def export_evidence(project: str, *, suite_digest=None, output=None, state_dir=None) -> dict:
    """The captured events ({"events": [...]}), or the pinned replay suite with `suite_digest`.
    `output` also writes it as JSON."""
    workspace = _switchup(state_dir)
    with _missing_as_value_error():
        value = workspace.suite(project, suite_digest) if suite_digest else {"events": list(workspace.events(project))}
    if output:
        storage.atomic_write_json(output, value)
    return value


def invoke_project(project: str, request, *, live: bool = False, timeout: float = 45, state_dir=None) -> dict:
    """Send one request ({"request_id", "trace_id", "session_id", "request"}) through the project's active
    recipe. Needs `live=True`. Returns the result with "status" ("completed" or "failed")."""
    from switchit.switchup import traces
    with _missing_as_value_error():
        return traces.invoke(_switchup(state_dir), project, _json_value(request, "request"), allow_live=live,
                             timeout=timeout)
