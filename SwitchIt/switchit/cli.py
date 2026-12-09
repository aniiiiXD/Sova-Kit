"""Command line interface: import → map → cases → replay → report.

Subcommands can be run one at a time (so a human or agent can review and edit
the intermediate artifacts) or as a single command via ``run``.

Local work (import, map, cases, offline replay with recorded/mock adapters)
never contacts a provider. Live replay requires BOTH the explicit ``--remote``
flag and a key in the environment; there is no way to pass credentials on the
command line.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import (
    __version__,
    aggregation,
    cases,
    demo_data,
    normalization,
    profiling,
    providers as pv,
    replay,
    reporting,
    roost,
    storage,
    trajectories,
    workflow_discovery,
    workflow_review,
)
from .data_paths import workspace_dir
from .importers import files as file_importers, layouts, registry as agent_importers

OFFLINE_TARGETS = ("mock",)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _state_dir(args) -> Path:
    state_dir = getattr(args, "state_dir", None)
    return workspace_dir() if state_dir is None else Path(state_dir)


def _store_path(args) -> Path:
    return _state_dir(args) / storage.STORE_FILE


def _existing_store_or_exit(args) -> Path:
    """The saved store: store.db, or a store.json written by an older version."""
    for path in (_store_path(args), _state_dir(args) / "store.json"):
        if path.exists():
            return path
    sys.exit(f"No store at {_store_path(args)}. Run 'import' first.")


def _workflows_path(args) -> Path:
    return _state_dir(args) / "workflows.json"


def _cases_path(args) -> Path:
    return _state_dir(args) / "cases.json"


def _run_dir(args) -> Path:
    run_dir = getattr(args, "run_dir", None)
    return Path(run_dir) if run_dir else _state_dir(args) / "run"


def _load_store_or_exit(args) -> dict:
    return storage.load_store(_existing_store_or_exit(args))


def _load_workflows_or_exit(args) -> dict:
    path = _workflows_path(args)
    if not path.exists():
        sys.exit(f"No workflow map at {path}. Run 'map' first.")
    return workflow_review.load_workflows(path)


def _load_cases_or_exit(args) -> dict:
    path = _cases_path(args)
    if not path.exists():
        sys.exit(f"No cases at {path}. Run 'cases' first.")
    return cases.load_cases(path)


def _print_usage_totals(store: dict) -> None:
    totals = store["totals"]["usage"]
    print(f"  traces: {store['totals']['traces']}  calls: {store['totals']['calls']}")
    for basis in ("recorded", "estimated", "unknown"):
        bucket = totals.get(basis) or {}
        print(
            f"  usage[{basis}]: calls={bucket.get('calls', 0)}"
            f" input={bucket.get('input_tokens_known', 0):,}"
            f" output={bucket.get('output_tokens_known', 0):,}"
            f" missing_any={bucket.get('calls_missing_either', 0)}"
        )


def _collect_import_inputs(args) -> dict:
    inputs = {}
    for kind, flag in (
        ("jsonl", "jsonl"),
        ("otlp", "otlp"),
        ("langfuse", "langfuse"),
        ("parquet", "parquet"),
    ):
        paths = getattr(args, flag, None) or []
        if paths:
            inputs[kind] = list(paths)
    return inputs


def _target_config(args) -> dict:
    target = args.target
    if target in pv.PROVIDER_PRESETS:
        config = pv.resolve_preset(target, {"base_url": args.base_url, "model": args.target_model})
        return {
            "model": config["model"],
            "base_url": args.base_url or config["base_url"],
            "timeout": args.timeout,
            "api_key": pv.read_preset_key(target),
            "preset": target,
        }
    return {
        "model": args.target_model,
        "mock_mode": args.mock_mode,
        "mock_text": args.mock_text,
        "base_url": args.base_url,
        "timeout": args.timeout,
        "api_key": _live_key(args.target),
    }


def _live_key(target: str):
    """Read the live adapter key from the environment. Never from arguments."""
    if target in pv.PROVIDER_PRESETS:
        return pv.read_preset_key(target)
    if target == "openai":
        return os.environ.get("SWITCHIT_OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if target == "anthropic":
        return os.environ.get("SWITCHIT_ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")
    return None


TARGET_CHOICES = ["mock", "openai", "anthropic", "bedrock"] + sorted(pv.PROVIDER_PRESETS)


def _build_adapters(args):
    remote = bool(args.remote)
    target = args.target
    if target != "mock" and not remote:
        sys.exit(
            f"Refusing to contact the live '{target}' provider. Remote replay is an explicit "
            "opt-in: re-run with --remote (and the provider's key in the environment) to "
            "enable data transfer. Offline target: --target mock."
        )
    target_config = _target_config(args)
    target_adapter = pv.build_adapter(target, target_config, remote=remote)
    baseline_adapter = pv.build_adapter(args.baseline, {}, remote=False)
    baseline_spec = pv.adapter_spec(args.baseline, {})
    target_spec = pv.adapter_spec(target, target_config)
    if getattr(args, "chain", False):
        target_spec["chain"] = True
    return baseline_adapter, target_adapter, baseline_spec, target_spec


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------


def cmd_import(args) -> int:
    inputs = _collect_import_inputs(args)
    demo = bool(getattr(args, "demo", False))
    agent_sources = getattr(args, "agent", None) or []
    if not inputs and not demo and not agent_sources:
        sys.exit("Nothing to import. Pass --agent AGENT=PATH, or one of --jsonl, --otlp, --langfuse, --parquet "
                 "(or use 'run --demo').")
    source_files = []
    notes = []
    # Calls are written to the store as each source is read; only digests for spotting copies stay in memory.
    writer = storage.StoreWriter(_store_path(args))
    try:
        dropped = set()
        if demo:
            count = writer.add(
                normalization.make_call(raw, "demo", "demo_data.py")
                for raw in file_importers.parse_jsonl_lines(demo_data.demo_lines(), "demo_data.py"))
            source_files.append({"importer": "demo", "path": "demo_data.py", "records": count})
            notes.append("Includes the bundled synthetic demo dataset (demo_data.py).")
        if agent_sources:
            sessions = []
            for spec in agent_sources:
                try:
                    agent, path = layouts.parse_source(spec)
                    found = layouts.session_files(agent, Path(path).expanduser())
                except (ValueError, OSError) as error:
                    sys.exit(f"--agent {spec}: {error}")
                print(f"{agent}: {len(found)} session files at {path}")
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
            source_files.append({"importer": "agents", "path": "all --agent paths", "records": records})
            notes.append("Includes coding-agent sessions from the paths given with --agent; "
                         "same redaction and provenance rules as every other source.")
            if any(spec.startswith("aider=") for spec in agent_sources):
                notes.append("Aider histories are task-level evidence (no model-level calls or usage); "
                             "their traces carry assistant/task text and tool output but no replayable calls.")
        for kind, paths in inputs.items():
            importer = file_importers.IMPORTERS[kind]
            for path in paths:
                count = writer.add(normalization.make_call(raw, kind, str(path)) for raw in importer(path))
                source_files.append({"importer": kind, "path": str(path), "records": count})
        app_config = None
        if args.app_config:
            with open(args.app_config, "r", encoding="utf-8") as stream:
                app_config = json.load(stream)
        elif demo:
            app_config = demo_data.DEMO_APP_CONFIG
        all_notes = [
            "All message content was redacted at import; redacted content is the only content stored, replayed, or reported.",
        ] + notes
        if app_config and isinstance(app_config, dict):
            all_notes.append(
                "App configuration supplies prompts and tool definitions; it is descriptive, not evidence of behavior."
            )
        store = writer.finish(app_config=app_config, source_files=source_files, notes=all_notes, drop_traces=dropped)
    except BaseException:
        writer.abort()
        raise
    print(f"Imported to {_store_path(args)}")
    _print_usage_totals(store)
    return 0


def cmd_map(args) -> int:
    store = _load_store_or_exit(args)
    previous = None
    if getattr(args, "keep_edits", False) and _workflows_path(args).exists():
        previous = workflow_review.load_workflows(_workflows_path(args))
    workflow_map = workflow_discovery.group_workflows(store, threshold=getattr(args, "threshold", 0.34))
    if previous:
        workflow_map = workflow_review.apply_edits(workflow_map, previous)
    workflow_review.save_workflows(workflow_map, _workflows_path(args))
    print(f"Workflow map written to {_workflows_path(args)}")
    for workflow in workflow_map["workflows"]:
        flags = ",".join(workflow["uncertainty"]) or "-"
        print(
            f"  {workflow['id']}  conf={workflow['confidence']:8s}  traces={workflow['stats']['traces']:3d}"
            f"  {workflow['name']}  [{flags}]"
        )
    if workflow_map["unassigned_trace_ids"]:
        print(f"  unassigned: {len(workflow_map['unassigned_trace_ids'])} trace(s)")
    print("  Labels are triage aids. Edit workflows.json (set \"edited\": true) to correct them.")
    return 0


def cmd_cases(args) -> int:
    store = _load_store_or_exit(args)
    workflow_map = _load_workflows_or_exit(args)
    cases_doc = cases.select_cases(store, workflow_map, max_cases=getattr(args, "max_cases", 24))
    cases.save_cases(cases_doc, _cases_path(args))
    print(f"Replay set written to {_cases_path(args)} ({len(cases_doc['cases'])} cases)")
    for case in cases_doc["cases"]:
        origins = ",".join(case["origins"])
        tools = ",".join(sorted({call["name"] for call in case["historical"]["tool_calls"] if call["name"]})) or "-"
        print(f"  {case['case_id']}  {case['workflow_id']:12s} [{origins:14s}] tools: {tools}")
    print("  Default checks are starting points. Edit cases.json to define real success checks.")
    return 0


def cmd_profile(args) -> int:
    """Dig through the store: system prompts, tool inventory with inferred
    schemas, provider mix, errors. Writes profile.json and an editable
    app_config.inferred.json."""
    store = _load_store_or_exit(args)
    document = profiling.build_profile(store)
    profile_path = _state_dir(args) / "profile.json"
    inferred_path = _state_dir(args) / "app_config.inferred.json"
    storage.atomic_write_json(profile_path, document["profile"])
    storage.atomic_write_json(inferred_path, document["app_config_inferred"])
    profile = document["profile"]
    totals = profile["totals"]
    print(f"Profile written to {profile_path}")
    print(f"Inferred app config written to {inferred_path} (edit before reuse)")
    print(f"  traces: {totals['traces']}  calls: {totals['calls']}  sessions: {totals['sessions']}  errored: {totals['calls_with_errors']}")
    for prompt in profile["system_prompts"][:3]:
        print(f"  system prompt (x{prompt['calls_using']}): {prompt['excerpt'][:80]}…")
    for tool in profile["tools"][:8]:
        schema = tool["schema_inferred"]
        keys = ", ".join(schema.get("properties", {})) or "-"
        print(f"  tool {tool['name']}: {tool['proposals']} proposal(s) in {tool['traces']} trace(s); args: {keys}")
    for provider in profile["providers"][:3]:
        print(f"  provider {provider['provider']}/{provider['model']}: {provider['calls']} call(s)")
    if profile.get("session_origins"):
        origins = ", ".join(f"{origin}: {count}" for origin, count in sorted(profile["session_origins"].items()))
        print(f"  session origins: {origins}")
    for session in profile.get("named_sessions", [])[:4]:
        print(f"  session '{session['title']}' [{session.get('origin', 'local')}]: {session['calls']} call(s)")
    return 0


def cmd_trajectories(args) -> int:
    """Build ordered trajectories from the store and split them into train and holdout."""
    path = _existing_store_or_exit(args)
    out_dir = Path(args.out) if args.out else _state_dir(args) / "trajectories"
    taxonomy_path = None if args.no_taxonomy else _state_dir(args) / "taxonomy.json"
    prices = None
    if args.prices:
        try:
            with open(args.prices, "r", encoding="utf-8") as stream:
                prices = json.load(stream)
        except (OSError, ValueError) as error:
            sys.exit(f"--prices {args.prices}: {error}")
        if not isinstance(prices, dict) or not all(isinstance(v, dict) for v in prices.values()):
            sys.exit('--prices: expected {"model": {"input": dollars per million, "output": dollars per million}}')
    result = trajectories.split_store_file(path, out_dir, holdout_fraction=args.holdout, seed=args.seed,
                                           agents=set(args.only) if args.only else None,
                                           taxonomy_path=taxonomy_path, prices=prices)
    summary = result["summary"]
    print(f"Trajectories written to {out_dir}")
    print(f"  train: {summary['trajectories']['train']} ({summary['groups']['train']} groups)"
          f"  holdout: {summary['trajectories']['holdout']} ({summary['groups']['holdout']} groups)"
          f"  set aside: {sum(summary['set_aside'].values())}")
    for agent, counts in summary["by_agent"].items():
        print(f"  {agent:14s} train={counts['train']:5d}  holdout={counts['holdout']:5d}"
              f"  set_aside={counts['set_aside']:5d}  replies={counts['replies']}")
    for reason, count in sorted(summary["set_aside"].items()):
        print(f"  set aside, {reason}: {count}")
    if summary.get("by_category"):
        print(f"  {len(summary['by_category'])} categories found (Roost), names in {taxonomy_path}:")
        for name, counts in summary["by_category"].items():
            print(f"    train={counts['train']:5d}  holdout={counts['holdout']:5d}  {name}")
        print("  Cost and outcomes per category: switchit roost")
    return 0


def _amount(value, kind):
    if value is None:
        return "-"
    if kind == "tokens":
        return f"{value / 1e6:.1f}M" if value >= 1e6 else f"{value / 1e3:.0f}k" if value >= 1e3 else str(int(value))
    if kind == "seconds":
        return f"{value / 3600:.1f}h" if value >= 3600 else f"{value / 60:.0f}m" if value >= 60 else f"{value:.0f}s"
    if kind == "rate":
        return f"{value * 100:.0f}%"
    return f"${value:.2f}"


def _profile_row(label, entry, priced):
    cost = f" {_amount(entry.get('median_cost_usd'), 'usd'):>8s}" if priced else ""
    return (f"{entry['trajectories']:5d} {_amount(entry['median_tokens'], 'tokens'):>8s}"
            f" {_amount(entry['median_seconds'], 'seconds'):>6s}{cost}"
            f" {_amount(entry['finished_rate'], 'rate'):>8s} {_amount(entry['tool_failure_rate'], 'rate'):>9s}"
            f" {_amount(entry['model_error_rate'], 'rate'):>7s} {entry['mean_follow_ups'] or 0:>9.1f}  {label}")


def cmd_roost(args) -> int:
    """Show the taxonomy Roost found: each group's name, size, agents and tools."""
    path = _state_dir(args) / "taxonomy.json"
    taxonomy = roost.load(path)
    if taxonomy is None:
        sys.exit(f"No taxonomy at {path}. Run 'trajectories' first.")
    print(f"{len(taxonomy['groups'])} groups in {path} (edit a name there to rename; same name merges)")
    for group in taxonomy["groups"]:
        renamed = "" if group["name"] == group["auto_name"] else f"  (found as: {group['auto_name']})"
        agents = ", ".join(f"{agent} {count}" for agent, count in group["agents"].items())
        print(f"  {group['size']:5d}  {group['name']}{renamed}")
        print(f"         agents: {agents}   tools: {', '.join(group['top_tools']) or 'none'}")
    categories = taxonomy.get("categories") or {}
    if categories:
        priced = any("median_cost_usd" in entry for entry in categories.values())
        print("\nCost and outcomes per category (medians per task; signals, not verdicts):")
        print(f"{'tasks':>5s} {'tokens':>8s} {'time':>6s}" + (f" {'cost':>8s}" if priced else "")
              + f" {'finished':>8s} {'tool fail':>9s} {'errors':>7s} {'follow-up':>9s}  category / main model")
        for name, entry in categories.items():
            print(_profile_row(name, entry, priced))
            if len(entry["by_model"]) > 1:
                for model, by_model in entry["by_model"].items():
                    print(_profile_row("   " + model, by_model, priced))
    return 0


def cmd_replay(args) -> int:
    cases_doc = _load_cases_or_exit(args)
    if not cases_doc.get("cases"):
        sys.exit("cases.json contains no cases; nothing to replay.")
    baseline_adapter, target_adapter, baseline_spec, target_spec = _build_adapters(args)
    results_doc = replay.run_replay(
        cases_doc,
        baseline_adapter,
        target_adapter,
        baseline_spec,
        target_spec,
        _run_dir(args),
        resume=not args.fresh,
    )
    verdicts = {}
    for result in results_doc["case_results"]:
        verdicts[result["verdict"]] = verdicts.get(result["verdict"], 0) + 1
    print(f"Replay complete; results in {_run_dir(args) / 'results.json'}")
    print(f"  verdicts: {json.dumps(verdicts, sort_keys=True)}")
    return 0


def cmd_report(args) -> int:
    run_dir = _run_dir(args)
    results_path = run_dir / "results.json"
    if not results_path.exists():
        sys.exit(f"No replay results at {results_path}. Run 'replay' first.")
    with open(results_path, "r", encoding="utf-8") as stream:
        results_doc = json.load(stream)
    cases_doc = _load_cases_or_exit(args)
    baseline_kind = (results_doc.get("baseline_spec") or {}).get("kind", "recorded")
    target_kind = (results_doc.get("target_spec") or {}).get("kind", "mock")
    capabilities_baseline = pv.build_adapter(baseline_kind, {}, remote=False).capabilities()
    capabilities_target = pv.build_adapter(target_kind, (results_doc.get("target_spec") or {}), remote=False).capabilities()
    summary = aggregation.aggregate(results_doc, cases_doc, capabilities_baseline, capabilities_target)
    report = reporting.build_report(
        results_doc,
        summary,
        cases_doc,
        meta={
            "cases_by_id": {case["case_id"]: case for case in cases_doc.get("cases") or []},
            "capabilities": {"baseline": capabilities_baseline, "target": capabilities_target},
        },
    )
    paths = reporting.write_report(report, run_dir)
    verdicts = summary["verdicts"]
    print(f"Report written to {paths['html']} and {paths['json']}")
    print(
        f"  pass={verdicts.get('pass', 0)} fail={verdicts.get('fail', 0)}"
        f" error={verdicts.get('error', 0)} uncertain={verdicts.get('uncertain', 0)}"
    )
    for fix in summary["prioritized_fixes"][:5]:
        print(f"  P{fix['priority']} {fix['title']}")
    return 0


def cmd_run(args) -> int:
    """One-command pipeline: import → map → cases → replay → report."""
    if not args.demo and not _collect_import_inputs(args):
        sys.exit("Provide inputs (--jsonl/--otlp/--langfuse/--parquet) or pass --demo.")
    cmd_import(args)
    cmd_map(args)
    cmd_cases(args)
    cmd_replay(args)
    cmd_report(args)
    return 0


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m switchit.cli",
        description="SwitchUP — evidence-based agent improvement and provider switching.",
    )
    parser.add_argument("--version", action="version", version=f"switchit {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)
    state_dir = str(workspace_dir())

    def add_state_args(sub):
        sub.add_argument("--state-dir", default=state_dir,
                         help="Directory for store.db, workflows.json, cases.json, and the run (default: %(default)s)")

    common_import = argparse.ArgumentParser(add_help=False)
    common_import.add_argument("--jsonl", nargs="*", help="JSON/JSONL call exports to import")
    common_import.add_argument("--otlp", nargs="*", help="OpenTelemetry/OTLP JSON exports to import")
    common_import.add_argument("--langfuse", nargs="*", help="Langfuse-style JSON exports to import")
    common_import.add_argument("--parquet", nargs="*", help="Parquet (or ZIP of traces.parquet) exports; needs pyarrow")
    common_import.add_argument("--app-config", help="App configuration JSON: prompts, tool definitions, provider options")
    common_import.add_argument("--agent", action="append", metavar="AGENT=PATH",
                               help="Coding-agent sessions to import: a session file or folder for one agent, "
                                    "e.g. codex=~/.codex/sessions. Repeat for more. Agents: "
                                    + ", ".join(sorted(layouts.FOLDER_LAYOUTS)) + ". "
                                    "SwitchIt never looks for sessions itself; the Pellet skill finds them.")

    sub = subparsers.add_parser("import", parents=[common_import], help="Import and normalize traces into the canonical store")
    add_state_args(sub)
    sub.set_defaults(func=cmd_import)

    sub = subparsers.add_parser("map", help="Provisionally group traces into workflows")
    add_state_args(sub)
    sub.add_argument("--threshold", type=float, default=0.34, help="Similarity threshold (default: %(default)s)")
    sub.add_argument("--keep-edits", action="store_true",
                     help="Preserve workflows you marked edited in the previous map")
    sub.set_defaults(func=cmd_map)

    sub = subparsers.add_parser("cases", help="Select representative replay cases with default checks")
    add_state_args(sub)
    sub.add_argument("--max-cases", type=int, default=24, help="Maximum number of cases (default: %(default)s)")
    sub.set_defaults(func=cmd_cases)

    sub = subparsers.add_parser("profile", help="Dig through the sessions: prompts, tool inventory with inferred schemas, provider mix, errors")
    add_state_args(sub)
    sub.set_defaults(func=cmd_profile)

    sub = subparsers.add_parser("trajectories",
                                help="Order each session's calls into a trajectory and split them into train and holdout")
    add_state_args(sub)
    sub.add_argument("--holdout", type=float, default=0.2,
                     help="Share of session groups held out (default: %(default)s)")
    sub.add_argument("--seed", default="switchit", help="Changes which groups are held out (default: %(default)s)")
    sub.add_argument("--only", action="append", metavar="AGENT", help="Only this agent or importer; repeatable")
    sub.add_argument("--out", default=None, help="Output folder (default: <state-dir>/trajectories)")
    sub.add_argument("--prices", metavar="FILE",
                     help='JSON prices, {"model": {"input": 3.0, "output": 15.0}} in dollars per million tokens; '
                          'a model name may be a prefix. Without it, cost is in tokens only')
    sub.add_argument("--no-taxonomy", action="store_true",
                     help="Skip Roost: no categories, and the split is not balanced by category")
    sub.set_defaults(func=cmd_trajectories)

    sub = subparsers.add_parser("roost", aliases=["taxonomy"],
                                help="Show the task categories Roost found in the trajectories")
    add_state_args(sub)
    sub.set_defaults(func=cmd_roost)

    common_replay = argparse.ArgumentParser(add_help=False)
    common_replay.add_argument("--baseline", default="recorded", choices=["recorded"],
                               help="Baseline adapter for reference behavior (default: recorded history)")
    common_replay.add_argument("--target", default="mock", choices=TARGET_CHOICES,
                               help="Target adapter: mock (offline), openai, anthropic, bedrock, or a preset "
                                    "(grok, groq, deepseek, mistral, openrouter, together, fireworks, ollama, vllm)")
    common_replay.add_argument("--target-model", default=None, help="Model id for the target adapter")
    common_replay.add_argument("--base-url", default=None, help="Override the target endpoint (e.g. a local vLLM URL)")
    common_replay.add_argument("--mock-mode", default="mirror", choices=pv.MockAdapter.MODES,
                               help="Behavior of the mock adapter (default: mirror)")
    common_replay.add_argument("--mock-text", default=None, help="Canned text for mock canned/degrade modes")
    common_replay.add_argument("--timeout", type=int, default=pv.DEFAULT_TIMEOUT_SECONDS, help="HTTP timeout seconds")
    common_replay.add_argument("--remote", action="store_true",
                               help="EXPLICIT opt-in to send redacted case content to a live provider. "
                                    "Required for any live target; keys come from the environment.")
    common_replay.add_argument("--chain", action="store_true",
                               help="Chained replay: continue the target's tool proposals with recorded tool "
                                    "fixtures from history, so checks evaluate the workflow's final answer "
                                    "offline. No real business tool is ever executed.")
    common_replay.add_argument("--run-dir", default=None, help="Run directory (default: <state-dir>/run)")
    common_replay.add_argument("--fresh", action="store_true", help="Ignore any previous checkpoint in the run dir")

    sub = subparsers.add_parser("replay", parents=[common_replay], help="Replay cases through baseline and target adapters")
    add_state_args(sub)
    sub.set_defaults(func=cmd_replay)

    sub = subparsers.add_parser("report", help="Compare results and write the JSON + HTML migration report")
    add_state_args(sub)
    sub.add_argument("--run-dir", default=None, help="Run directory (default: <state-dir>/run)")
    sub.set_defaults(func=cmd_report)

    sub = subparsers.add_parser("run", parents=[common_import, common_replay],
                                help="One-command pipeline: import → map → cases → replay → report")
    add_state_args(sub)
    sub.add_argument("--demo", action="store_true", help="Use the bundled synthetic demo dataset")
    sub.set_defaults(func=cmd_run)
    from .proxy import register as register_proxy
    from .switchup.commands import register as register_switchup
    register_proxy(subparsers)
    register_switchup(subparsers)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except ImportError as error:  # e.g. parquet without pyarrow
        sys.exit(str(error))
    except pv.ProviderError as error:
        sys.exit(f"provider error: {error}")
    except RuntimeError as error:
        sys.exit(str(error))
    except OSError as error:
        sys.exit(f"filesystem error: {error}")
    except ValueError as error:
        sys.exit(f"input error: {error}")


if __name__ == "__main__":
    sys.exit(main())
