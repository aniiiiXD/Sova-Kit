"""Forge: raise your own model (a disciple) for one clan, from that clan's train kata.

`dataset` turns the clan's TRAIN kata into chat examples: the whole conversation
(system, user turns, assistant replies with their tool calls, tool results) with
the indexes of the assistant messages to learn from. The conversation is built
the way Shuriken builds a drill's context, so a disciple trains on the same shape
of request it is later tested on. Tools are inferred from the calls, as Shuriken
does. Repeated decisions are learned once (a fork repeats its parent's history),
examples are cut to a token budget at an assistant turn, and secrets are scrubbed
again without touching whitespace.

Nothing is written when any example shares a session, an opening request or a
decision point (the conversation so far and the action taken) with the sealed
holdout or the clan's shuriken drills: those decide whether the disciple earns
its belt, so it must never have seen them.

`plan` prints what a training run would cost and the exact command that stages
it through the existing bundle builder (`SwitchUp/LoRA-Route/prepare.py --forge`)
and worker. It never launches a job and never calls AWS.
"""

from __future__ import annotations

from collections import Counter
import importlib.util
import json
import math
from pathlib import Path
import shlex

from switchit import bench, roost
from switchit.contracts import ContractError, fingerprint, require, version
from switchit.data_paths import kit_data_dir
from switchit.redaction import redact_literal
from switchit.storage import atomic_write_json, digest_file

FORGE_VERSION = 1
DEFAULT_MAX_TOKENS = 4096
DEFAULT_VALIDATION = 0.1
CHARS_PER_TOKEN = 3.5  # a rough estimate: code and JSON tokenise denser than prose
MESSAGE_TOKENS = 6  # role markers and separators per message, roughly
METHODS = ("sft", "distill", "deepdream", "dpo")
LEAK_EXAMPLES = 5

# Planning assumptions (not measured here; see docs/retraining-deep-dive.md).
TRAIN_TOKENS_PER_SECOND = 2500  # rank-8 LoRA on a 1.5B model, bf16, one A10G, batch 1
GENERATE_TOKENS_PER_SECOND = 30  # unbatched greedy decoding with transformers on the same GPU
SETUP_SECONDS = 600  # image pull, checkpoint download, model load, adapter save
SFT_EPOCHS = 2
REPLAY_TOKENS = 256
REPLAY_CONTEXT_TOKENS = 16384
MIN_RUNTIME_SECONDS = 2700
MAX_RUNTIME_SECONDS = 4 * 3600
# On-demand SageMaker Training, us-east-1, AWS Price List published 2026-12-09.
DISTILL_INSTANCE = ("ml.g6e.xlarge", 2.61)  # one L40S, 48 GB: room for a 7B sensei and a 1.5B student
DISTILL_COMPUTE_FACTOR = 4  # student rollouts plus sensei scoring per token: a guess, not a measurement
MIN_DPO_PAIRS = 20  # fewer train pairs than this is too little to move a preference
DPO_EPOCHS = 2
DPO_COMPUTE_FACTOR = 3  # chosen and rejected passes plus one reference pass per pair: a guess, not a measurement


# ---------------------------------------------------------------------------
# Conversations and decision points
# ---------------------------------------------------------------------------


def _norm(text) -> str:
    return " ".join((text if isinstance(text, str) else "").casefold().split())


def _norm_message(message: dict) -> list:
    """A message without ids, case or spacing, so the same decision matches wherever it was cut."""
    calls = [[bench._tool_name(call.get("name")), json.dumps(bench._arguments(call.get("arguments")),
                                                             sort_keys=True, ensure_ascii=False, default=str)]
             for call in message.get("tool_calls") or [] if isinstance(call, dict)]
    return [message.get("role"), _norm(message.get("content")), calls,
            str(message.get("name") or "") if message.get("role") == "tool" else ""]


def chain(messages: list) -> list:
    """Running digests: entry k is the digest of messages[:k + 1], so entry i of an
    assistant message is the digest of its decision point (context and action)."""
    digests, current = [], fingerprint("forge-decision-v1")
    for message in messages:
        current = fingerprint([current, _norm_message(message)])
        digests.append(current)
    return digests


def decision_digests(messages: list) -> set:
    running = chain(messages)
    return {running[i] for i, message in enumerate(messages) if message.get("role") == "assistant"}


def opening_digest(text) -> str | None:
    opening = _norm(text)
    return fingerprint(opening) if opening else None


def conversation(trajectory: dict) -> tuple:
    """(messages, targets): the trajectory as canonical chat messages, and the indexes of
    the assistant messages worth learning (after a user request, with every call answered).

    Uses Shuriken's context builder, so ids, tool-result pairing and dropped steps match a drill."""
    context = bench._Context()
    targets, damaged, run, seen_user = [], set(), [], False
    steps = [step for step in trajectory.get("steps") or []
             if isinstance(step, dict) and not step.get("synthetic") and not step.get("error")]
    for step in steps + [None]:
        if step is not None and step.get("role") == "assistant":
            run.append(step)
            continue
        if run:
            before = len(context.messages)
            usable = bench._skip_reason(run, seen_user) is None
            context.add_action(run)
            if usable and len(context.messages) > before:
                targets.append(before)
            run = []
        if step is None:
            break
        role = step.get("role")
        if role == "user":
            seen_user = True
            context.add_text("user", bench._text(step))
        elif role == "system":
            context.add_text("system", bench._text(step))
        elif role == "tool":
            context.add_result(step)
    unanswered = {entry[0] for entry in context.open}
    messages, position = [], {}
    for index, message in enumerate(context.messages):
        message = json.loads(json.dumps(message, ensure_ascii=False, default=str))
        if unanswered and message.get("tool_calls"):
            calls = [call for call in message["tool_calls"] if call["id"] not in unanswered]
            if len(calls) != len(message["tool_calls"]):
                damaged.add(index)  # learning it would teach the action without the calls it made
                if calls:
                    message["tool_calls"] = calls
                else:
                    del message["tool_calls"]
                    if not message["content"]:
                        continue
        position[index] = len(messages)
        messages.append(message)
    return messages, [position[i] for i in targets if i in position and i not in damaged]


def _case_messages(case: dict) -> list:
    expected = case.get("expected") or {}
    action = {"role": "assistant", "content": expected.get("text") or ""}
    if expected.get("tool_calls"):
        action["tool_calls"] = expected["tool_calls"]
    return list(case.get("messages") or []) + [action]


# ---------------------------------------------------------------------------
# Tokens, scrubbing, splitting
# ---------------------------------------------------------------------------


def _chars(message: dict) -> int:
    content = message.get("content")
    size = len(content) if isinstance(content, str) else 0
    if message.get("tool_calls"):
        size += len(json.dumps(message["tool_calls"], ensure_ascii=False, default=str))
    return size


def estimate_tokens(messages: list, tools: list = ()) -> int:
    """Rough tokens of a conversation and its tool list (characters / CHARS_PER_TOKEN)."""
    size = sum(_chars(message) for message in messages)
    size += len(json.dumps(list(tools), ensure_ascii=False)) if tools else 0
    return math.ceil(size / CHARS_PER_TOKEN) + MESSAGE_TOKENS * len(messages)


def _fit(messages: list, targets: list, max_tokens: int, tools: list = ()) -> tuple:
    """Cut the conversation after the last target whose prompt, tool list included, fits the
    budget (as `estimate_tokens` counts it); (messages, targets, whether a target was cut off)."""
    size, fits = len(json.dumps(list(tools), ensure_ascii=False)) if tools else 0, None
    for index, message in enumerate(messages):
        size += _chars(message)
        if math.ceil(size / CHARS_PER_TOKEN) + MESSAGE_TOKENS * (index + 1) > max_tokens:
            break
        if index in targets:
            fits = index
    if fits is None:
        return [], [], True
    return messages[:fits + 1], [t for t in targets if t <= fits], any(t > fits for t in targets)


def _scrub(value, counter: list):
    """Secrets out again (imports already redact), keeping whitespace: code is evidence."""
    if isinstance(value, str):
        clean = redact_literal(value, limit=10 ** 9)
        if clean != value:
            counter[0] += 1
        return clean
    if isinstance(value, list):
        return [_scrub(item, counter) for item in value]
    if isinstance(value, dict):
        return {key: value[key] if key in ("id", "tool_call_id", "role") else _scrub(value[key], counter)
                for key in value}
    return value


def _validation_groups(groups: list, fraction: float, seed: str) -> set:
    """Whole session groups for validation: the lowest-ranked share, at least one when there are two."""
    ranked = sorted(set(groups), key=lambda group: (fingerprint([seed, "forge-validation", group]), group))
    if fraction <= 0 or len(ranked) < 2:
        return set()
    wanted = min(max(1, round(fraction * len(ranked))), len(ranked) - 1)
    return set(ranked[:wanted])


# ---------------------------------------------------------------------------
# Paths and inputs
# ---------------------------------------------------------------------------


def forge_dir(state_dir, clan: str) -> Path:
    return Path(state_dir) / "forge" / bench.category_slug(clan)


def resolve_clan(state_dir, clan: str) -> tuple:
    """(clan name, drills path, drills) for a clan name or its file slug; refused without drills."""
    bench_dir = Path(state_dir) / "bench"
    try:
        index = bench.load_index(bench_dir)
    except ContractError:
        raise ContractError(f"no shuriken drills in {bench_dir}. Run 'sova shuriken' first: Forge checks "
                            "every example against the clan's drills and gates the disciple on them") from None
    names = index["categories"]
    found = clan if clan in names else next((name for name, entry in names.items()
                                             if clan in (entry.get("slug"), bench.category_slug(name))), None)
    require(found is not None, f"no shuriken drills for clan {clan!r}; clans with drills: "
            + (", ".join(sorted(names)) or "none"))
    path = bench_dir / names[found]["file"]
    return found, path, bench.load_tests(path)


def _sealed(holdout_path: Path, drills: dict) -> dict:
    """What the disciple may never see: the whole sealed holdout and the clan's drills."""
    sealed = {"trajectories": set(), "sessions": set(), "openings": set(), "decisions": set()}
    holdout_count = 0
    for row in bench._read_jsonl(holdout_path):
        if not isinstance(row, dict) or not row.get("trajectory_id"):
            continue
        holdout_count += 1
        sealed["trajectories"].add(row["trajectory_id"])
        if row.get("session_id"):
            sealed["sessions"].add(row["session_id"])
        opening = opening_digest(row.get("first_request") or next(
            (s.get("text") for s in row.get("steps") or [] if isinstance(s, dict) and s.get("role") == "user"), ""))
        if opening:
            sealed["openings"].add(opening)
        sealed["decisions"] |= decision_digests(conversation(row)[0])
    for case in drills["cases"]:
        sealed["trajectories"].add(case.get("trajectory_id"))
        opening = opening_digest(next((m.get("content") for m in case.get("messages") or []
                                       if m.get("role") == "user"), ""))
        if opening:
            sealed["openings"].add(opening)
        sealed["decisions"].add(chain(_case_messages(case))[-1])
    sealed["trajectories"].discard(None)
    return {**sealed, "holdout_trajectories": holdout_count, "drill_cases": len(drills["cases"])}


def _leaks(row: dict, messages: list, sealed: dict) -> list:
    found = []
    if row["trajectory_id"] in sealed["trajectories"]:
        found.append("trajectory")
    if row.get("session_id") and row["session_id"] in sealed["sessions"]:
        found.append("session")
    opening = opening_digest(row.get("first_request") or next(
        (m.get("content") for m in messages if m.get("role") == "user"), ""))
    if opening and opening in sealed["openings"]:
        found.append("opening request")
    if decision_digests(messages) & sealed["decisions"]:
        found.append("decision point")
    return found


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


def _write_jsonl(path: Path, rows: list) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    tmp.replace(path)


def build_dataset(state_dir, clan: str, finished_only: bool = False, max_tokens: int = DEFAULT_MAX_TOKENS,
                  seed: str = "switchit", validation_fraction: float = DEFAULT_VALIDATION, out_dir=None) -> dict:
    """Write train.jsonl, validation.jsonl and manifest.json for one clan; return the manifest.

    Refuses, writing nothing, when any example could have seen the sealed holdout or the drills."""
    require(isinstance(max_tokens, int) and max_tokens >= 256, "max_tokens must be a whole number, 256 or more")
    require(0 <= validation_fraction < 1, "validation fraction must be at least 0 and below 1")
    state_dir = Path(state_dir)
    train_path = state_dir / "trajectories" / "train.jsonl"
    holdout_path = state_dir / "trajectories" / "holdout.jsonl"
    taxonomy_path = state_dir / "taxonomy.json"
    for path in (train_path, holdout_path):
        require(path.is_file(), f"no kata at {path}. Run 'sova trajectories' first")
    clan, drills_path, drills = resolve_clan(state_dir, clan)
    taxonomy = roost.load(taxonomy_path)
    categories = roost.categories(taxonomy) if taxonomy and taxonomy.get("groups") else None
    sealed = _sealed(holdout_path, drills)

    candidates, examples, kata, leaks, seen = [], [], [], [], set()
    counts = {"kata": 0, "unfinished": 0, "no_targets": 0, "duplicate_examples": 0, "duplicate_targets": 0,
              "over_max_tokens": 0, "truncated": 0}
    shapes = {}
    for row in bench._read_jsonl(train_path):
        bench._check_row(row, str(train_path))
        name = categories.get(row["trajectory_id"], row.get("category")) if categories else row.get("category")
        if name != clan:
            continue
        counts["kata"] += 1
        entry = {"trajectory_id": row["trajectory_id"], "digest": fingerprint(row)}
        kata.append(entry)
        messages, targets = conversation(row)
        found = _leaks(row, messages, sealed)
        if found:
            leaks.append(f"{row['trajectory_id']} ({', '.join(found)})")
            entry["status"] = "leak"
            continue
        if finished_only and not roost.measures(row)["finished"]:
            counts["unfinished"] += 1
            entry["status"] = "unfinished"
            continue
        running = chain(messages)
        kept = [t for t in targets if running[t] not in seen]
        counts["duplicate_targets"] += len(targets) - len(kept)
        seen.update(running[t] for t in kept)
        if not kept:
            status = "duplicate" if targets else "no_targets"
            counts["duplicate_examples" if targets else "no_targets"] += 1
            entry["status"] = status
            continue
        for message in messages:
            for call in message.get("tool_calls") or []:
                shapes.setdefault(call["name"], Counter())[bench._shape(call["arguments"])] += 1
        candidates.append((entry, {"example_id": "f" + fingerprint([clan, row["trajectory_id"]])[:12],
                                   "trajectory_id": row["trajectory_id"], "session_id": row.get("session_id"),
                                   "group": row.get("split_group") or row.get("session_id") or row["trajectory_id"],
                                   "messages": messages, "targets": kept}))
    if leaks:
        shown = "; ".join(leaks[:LEAK_EXAMPLES]) + (f"; and {len(leaks) - LEAK_EXAMPLES} more"
                                                     if len(leaks) > LEAK_EXAMPLES else "")
        raise ContractError(f"forge refused: {len(leaks)} train kata of clan {clan!r} share a session, opening "
                            f"request or decision point with the sealed holdout or its shuriken drills: {shown}. "
                            "Nothing was written. Re-run 'sova trajectories' and 'sova shuriken' with the same "
                            "seed so the split and the drills agree")
    tools = bench._tools(shapes)
    for entry, example in candidates:
        example["messages"], example["targets"], cut = _fit(example["messages"], example["targets"],
                                                            max_tokens, tools)
        if not example["targets"]:
            counts["over_max_tokens"] += 1
            entry["status"] = "over_max_tokens"
            continue
        counts["truncated"] += cut
        entry["status"] = "used"
        examples.append(example)
    require(examples, f"clan {clan!r} has no usable train kata ({counts})")

    redactions = [0]
    validation = _validation_groups([example["group"] for example in examples], validation_fraction, seed)
    sides = {"train": [], "validation": []}
    for example in examples:
        example["messages"] = _scrub(example["messages"], redactions)
        example["tokens_estimate"] = estimate_tokens(example["messages"], tools)
        side = "validation" if example["group"] in validation else "train"
        sides[side].append(example)
    side_of = {r["trajectory_id"]: side for side, rows in sides.items() for r in rows}
    for entry in kata:
        if entry["status"] == "used":
            entry["split"] = side_of[entry["trajectory_id"]]

    out = Path(out_dir) if out_dir else forge_dir(state_dir, clan) / "dataset"
    out.mkdir(parents=True, exist_ok=True)
    for side, rows in sides.items():
        _write_jsonl(out / f"{side}.jsonl", rows)
    tokens = {side: sum(r["tokens_estimate"] for r in rows) for side, rows in sides.items()}
    sizes = [r["tokens_estimate"] for rows in sides.values() for r in rows]
    settings = {"finished_only": finished_only, "max_tokens": max_tokens, "seed": seed,
                "validation_fraction": validation_fraction, "chars_per_token": CHARS_PER_TOKEN}
    files = {name: digest_file(out / name) for name in ("train.jsonl", "validation.jsonl")}
    drill_tools = {tool["name"] for tool in drills["tools"]}
    manifest = {
        "forge_version": FORGE_VERSION,
        "clan": clan,
        "slug": bench.category_slug(clan),
        "settings": settings,
        "sources": {
            "train_kata": {"path": str(train_path.resolve()), "sha256": digest_file(train_path)},
            "holdout": {"path": str(holdout_path.resolve()), "sha256": digest_file(holdout_path)},
            "taxonomy": {"path": str(taxonomy_path.resolve()),
                         "sha256": digest_file(taxonomy_path) if taxonomy_path.is_file() else None},
            "drills": {"path": str(drills_path.resolve()), "digest": drills["digest"],
                       "cases": len(drills["cases"])},
        },
        "counts": {**counts, "examples": {side: len(rows) for side, rows in sides.items()},
                   "target_turns": {side: sum(len(r["targets"]) for r in rows) for side, rows in sides.items()},
                   "tool_calls": sum(len(m.get("tool_calls") or []) for rows in sides.values()
                                     for r in rows for m in r["messages"]),
                   "groups": {side: len({r["group"] for r in rows}) for side, rows in sides.items()},
                   "redacted_strings": redactions[0]},
        "tokens": {**tokens, "max_example": max(sizes), "mean_example": round(sum(sizes) / len(sizes)),
                   "basis": f"estimate: characters / {CHARS_PER_TOKEN} plus {MESSAGE_TOKENS} per message"},
        "tools": tools,
        "tools_only_in_drills": sorted(drill_tools - {tool["name"] for tool in tools}),
        "leakage_check": {"holdout_trajectories": sealed["holdout_trajectories"],
                          "drill_cases": sealed["drill_cases"], "sessions": len(sealed["sessions"]),
                          "opening_requests": len(sealed["openings"]),
                          "decision_points": len(sealed["decisions"]), "leaks": 0},
        "kata": kata,
        "files": files,
    }
    manifest["dataset_digest"] = fingerprint({key: manifest[key] for key in
                                              ("clan", "settings", "tools", "files", "kata")})
    atomic_write_json(out / "manifest.json", manifest)
    return manifest


def load_dataset(dataset_dir) -> dict:
    """A dataset manifest, refused when a file changed since it was built."""
    dataset_dir = Path(dataset_dir)
    path = dataset_dir / "manifest.json"
    require(path.is_file(), f"no Forge dataset at {dataset_dir}. Run 'sova forge dataset' first")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise ContractError(f"{path}: not JSON ({error})") from None
    version(manifest, "forge_version", FORGE_VERSION)
    for name, expected in manifest["files"].items():
        require((dataset_dir / name).is_file() and digest_file(dataset_dir / name) == expected,
                f"{dataset_dir / name} changed since the dataset was built; run 'sova forge dataset' again")
    return manifest


def check_drills(manifest: dict) -> dict:
    """The drills the dataset was checked against, refused if they were rebuilt since."""
    drills = bench.load_tests(manifest["sources"]["drills"]["path"])
    require(drills["digest"] == manifest["sources"]["drills"]["digest"],
            "the clan's shuriken drills changed since the dataset was built; run 'sova forge dataset' again "
            "so the leakage check covers the drills the disciple is gated on")
    return drills


# ---------------------------------------------------------------------------
# Plan: cost and command, never a launch
# ---------------------------------------------------------------------------


def estimate_seconds(train_tokens: int, validation_tokens: int, drill_cases: int, epochs: int = SFT_EPOCHS,
                     replay_tokens: int = REPLAY_TOKENS) -> dict:
    """Seconds per phase of one SFT run, from the stated throughput assumptions."""
    training = math.ceil(epochs * (train_tokens + validation_tokens / 3) / TRAIN_TOKENS_PER_SECOND)
    replay = math.ceil(2 * drill_cases * replay_tokens / GENERATE_TOKENS_PER_SECOND)
    return {"setup": SETUP_SECONDS, "training": training, "paired_replay": replay,
            "total": SETUP_SECONDS + training + replay}


def runtime_cap(total_seconds: int) -> int:
    """The job's MaxRuntimeInSeconds: half again the estimate, in quarter hours, 45 minutes to 4 hours."""
    padded = math.ceil(1.5 * total_seconds / 900) * 900
    require(padded <= MAX_RUNTIME_SECONDS,
            f"the run is estimated at {total_seconds // 60} minutes, above the {MAX_RUNTIME_SECONDS // 3600}-hour "
            "cap; build a smaller dataset (--max-tokens, --finished-only) or split the clan")
    return max(MIN_RUNTIME_SECONDS, padded)


def kit_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_prepare(root: Path = None):
    """The bundle builder module, for its pinned model, instance and rate (one source of truth)."""
    path = (root or kit_root()) / "SwitchUp" / "LoRA-Route" / "prepare.py"
    require(path.is_file(), f"Forge plans need the Sova-Kit checkout with {path}")
    spec = importlib.util.spec_from_file_location("switchup_lora_prepare", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _job_name(clan: str, method: str) -> str:
    base = bench.category_slug(clan)
    return f"forge-{method}-{base}"[:63].strip("-")


def _command(prepare_path: Path, flags: list, variables: str = "") -> str:
    """The bundle builder's command; AWS settings stay shell variables you fill in yourself."""
    return (shlex.join(["python3", str(prepare_path), *flags]) + variables
            + ' --bucket "$SAGEMAKER_BUCKET" --prefix "$SAGEMAKER_PREFIX"'
            ' --role-arn "$SAGEMAKER_ROLE_ARN" --profile "$AWS_PROFILE"')


def build_plan(state_dir, clan: str, method: str, dataset_dir=None, job_name: str = None, root: Path = None) -> dict:
    """What a Forge run would be: the command that stages it, the machine, the cap and the cost."""
    require(method in METHODS, f"method must be one of {', '.join(METHODS)}")
    clan, _, _ = resolve_clan(state_dir, clan)
    root = root or kit_root()
    prepare = load_prepare(root)
    prepare_path = root / "SwitchUp" / "LoRA-Route" / "prepare.py"
    dataset_dir = Path(dataset_dir) if dataset_dir else (
        forge_dir(state_dir, clan) / ("distill/dataset" if method == "distill" else "dataset"))
    job = job_name or _job_name(clan, method)
    data_root = kit_data_dir(root)
    launch = (data_root / "runs" / "sagemaker" / job / "launch.sh") if data_root else None
    plan = {"forge_version": FORGE_VERSION, "clan": clan, "method": method, "job_name": job,
            "base_model": {"name": prepare.MODEL, "revision": prepare.REVISION},
            "launched": False,
            "approval": "Nothing was launched and no AWS API was called. Running launch.sh starts billable "
                        "SageMaker time: approve the exact command, instance, duration cap and cost first."}
    if method == "distill" and not (dataset_dir / "manifest.json").is_file():
        plan.update(runnable=False, instance=prepare.INSTANCE, rate_usd_per_hour=prepare.RATE,
                    requires=["run 'sova forge distill' first"],
                    note="No teacher data yet: 'sova forge distill' asks a teacher model at your decision points "
                         "and builds the dataset this plan stages.")
        return plan
    if method == "deepdream":
        hours = prepare.RUNTIME_SECONDS / 3600
        plan.update(runnable=False, instance=prepare.INSTANCE, rate_usd_per_hour=prepare.RATE,
                    runtime_cap_seconds=prepare.RUNTIME_SECONDS,
                    max_pending_seconds=prepare.PENDING_SECONDS,
                    cost_at_cap_usd=round(prepare.RATE * hours, 3),
                    command=_command(prepare_path, ["--job-name", job],
                                     ' --dream "$SWITCHUP_PROJECT" --round "$SWITCHUP_ROUND"'),
                    launch=f"bash {launch}" if launch else None,
                    requires=["a SwitchUp project for this clan's work, connected to the pinned model",
                              "at least one recorded correction or tool result with an outcome",
                              "a prepared round ('switchup improve prepare --project PROJECT')"],
                    note="Deep Dream reads a SwitchUp project's corrections, not Dojo kata, and gates on that "
                         "project's pinned suite rather than the clan's shuriken drills. Forge does not feed it yet.")
        return plan
    if method == "dpo":
        # The sft folder never holds pairs; by default dpo reads the best-of-N dataset beside it.
        if dataset_dir == forge_dir(state_dir, clan) / "dataset":
            dataset_dir = forge_dir(state_dir, clan) / "bestofn" / "dataset"
        manifest = load_dataset(dataset_dir) if (dataset_dir / "manifest.json").is_file() else None
        if manifest is not None:
            require(manifest["clan"] == clan, f"{dataset_dir} holds clan {manifest['clan']!r}, not {clan!r}")
        pairs = (manifest or {}).get("counts", {}).get("pairs") or {"train": 0, "validation": 0}
        plan.update(training_method="forge-dpo", instance=prepare.INSTANCE, rate_usd_per_hour=prepare.RATE,
                    pairs=pairs)
        if manifest is None or "pairs.jsonl" not in manifest["files"] or pairs["train"] < MIN_DPO_PAIRS:
            plan.update(runnable=False,
                        requires=[f"a dataset with pairs.jsonl and at least {MIN_DPO_PAIRS} train preference pairs "
                                  f"(this one has {pairs['train']}): run 'sova forge bestofn' first, or pass "
                                  "--dataset"],
                        note="Preference training learns from pairs of a better and a worse reply in the same "
                             "context. 'sova forge bestofn' makes them from the student's own tries.")
            return plan
        drills = check_drills(manifest)
        tokens = manifest["tokens"]["pairs"]
        seconds = estimate_seconds(tokens["train"] * DPO_COMPUTE_FACTOR, tokens["validation"] * DPO_COMPUTE_FACTOR,
                                   len(drills["cases"]), epochs=DPO_EPOCHS)
        cap = runtime_cap(seconds["total"])
        plan.update(runnable=True, estimate_seconds=seconds, runtime_cap_seconds=cap,
                    max_pending_seconds=prepare.PENDING_SECONDS,
                    expected_cost_usd=round(prepare.RATE * seconds["total"] / 3600, 3),
                    cost_at_cap_usd=round(prepare.RATE * cap / 3600, 3),
                    dataset={"path": str(dataset_dir.resolve()), "digest": manifest["dataset_digest"],
                             "pairs": pairs, "tokens": manifest["tokens"], "drill_cases": len(drills["cases"])},
                    assumptions={"train_tokens_per_second": TRAIN_TOKENS_PER_SECOND,
                                 "generate_tokens_per_second": GENERATE_TOKENS_PER_SECOND,
                                 "setup_seconds": SETUP_SECONDS, "epochs": DPO_EPOCHS,
                                 "replay_tokens": REPLAY_TOKENS, "dpo_compute_factor": DPO_COMPUTE_FACTOR,
                                 "token_counts": manifest["tokens"]["basis"],
                                 "status": "planning guesses, not measurements (the compute factor most of all); "
                                           "the first run's report is the measurement"},
                    command=_command(prepare_path, ["--forge", str(dataset_dir.resolve()), "--method", "dpo",
                                                    "--job-name", job]),
                    launch=f"bash {launch}" if launch else None,
                    gate="the same paired replay on the clan's shuriken drills as sft: adapter against the same base "
                         "weights, case by case; it passes only when the low end of the 95% range of the score gain "
                         "is above zero. Then duel the served disciple against the sensei under the belt.")
        return plan
    manifest = load_dataset(dataset_dir)
    require(manifest["clan"] == clan, f"{dataset_dir} holds clan {manifest['clan']!r}, not {clan!r}")
    drills = check_drills(manifest)
    seconds = estimate_seconds(manifest["tokens"]["train"], manifest["tokens"]["validation"], len(drills["cases"]))
    plan["dataset"] = {"path": str(dataset_dir.resolve()), "digest": manifest["dataset_digest"],
                       "examples": manifest["counts"]["examples"], "tokens": manifest["tokens"],
                       "drill_cases": len(drills["cases"])}
    plan["assumptions"] = {"train_tokens_per_second": TRAIN_TOKENS_PER_SECOND,
                           "generate_tokens_per_second": GENERATE_TOKENS_PER_SECOND,
                           "setup_seconds": SETUP_SECONDS, "epochs": SFT_EPOCHS, "replay_tokens": REPLAY_TOKENS,
                           "token_counts": manifest["tokens"]["basis"],
                           "status": "planning guesses, not measurements; the first run's report is the measurement"}
    sft_command = _command(prepare_path, ["--forge", str(dataset_dir.resolve()), "--job-name", job])
    if method == "sft":
        cap = runtime_cap(seconds["total"])
        plan.update(runnable=True, training_method="forge-sft", instance=prepare.INSTANCE,
                    rate_usd_per_hour=prepare.RATE, estimate_seconds=seconds, runtime_cap_seconds=cap,
                    max_pending_seconds=prepare.PENDING_SECONDS,
                    expected_cost_usd=round(prepare.RATE * seconds["total"] / 3600, 3),
                    cost_at_cap_usd=round(prepare.RATE * cap / 3600, 3),
                    command=sft_command, launch=f"bash {launch}" if launch else None,
                    gate="paired replay on the clan's shuriken drills: adapter against the same base weights, "
                         "case by case; it passes only when the low end of the 95% range of the score gain is "
                         "above zero. Then duel the served disciple against the sensei under the belt.")
        return plan
    # distill: SFT on the teacher's answers, staged and gated exactly like sft
    require(manifest.get("method") == "distill",
            f"{dataset_dir} is not teacher data; build it with 'sova forge distill'")
    staged = build_plan(state_dir, clan, "sft", dataset_dir=dataset_dir, job_name=job, root=root)
    staged.update(method="distill", teacher=manifest["distill"]["teacher"],
                  data_spend_usd=manifest["spend"]["usd"])
    return staged


# ---------------------------------------------------------------------------
# Command line (registered by cli._register_switchup_v1)
# ---------------------------------------------------------------------------


def cmd_dataset(args) -> int:
    manifest = build_dataset(args.state_dir, args.clan, finished_only=args.finished_only,
                             max_tokens=args.max_tokens, seed=args.seed, validation_fraction=args.validation,
                             out_dir=args.out)
    out = Path(args.out) if args.out else forge_dir(args.state_dir, manifest["clan"]) / "dataset"
    counts = manifest["counts"]
    print(f"Forge dataset for clan {manifest['clan']!r} written to {out}")
    print(f"  examples: train {counts['examples']['train']}, validation {counts['examples']['validation']}"
          f"  (assistant turns to learn: {counts['target_turns']['train']} + {counts['target_turns']['validation']})")
    print(f"  tokens (estimate): train {manifest['tokens']['train']}, validation {manifest['tokens']['validation']},"
          f" largest example {manifest['tokens']['max_example']}")
    print(f"  from {counts['kata']} train kata; set aside: unfinished {counts['unfinished']}, duplicates "
          f"{counts['duplicate_examples']}, over budget {counts['over_max_tokens']}, no targets "
          f"{counts['no_targets']}; truncated {counts['truncated']}")
    check = manifest["leakage_check"]
    print(f"  leakage check: 0 shared with {check['holdout_trajectories']} sealed kata and "
          f"{check['drill_cases']} drills ({check['decision_points']} decision points)")
    if manifest["tools_only_in_drills"]:
        print(f"  note: tools in the drills but never in train kata: {', '.join(manifest['tools_only_in_drills'])}")
    print(f"  Next: 'sova forge plan --clan {shlex.quote(manifest['clan'])} --method sft'")
    return 0


def cmd_plan(args) -> int:
    plan = build_plan(args.state_dir, args.clan, args.method, dataset_dir=args.dataset, job_name=args.job_name)
    path = forge_dir(args.state_dir, plan["clan"]) / f"plan-{args.method}.json"
    atomic_write_json(path, plan)
    print(f"Forge plan ({args.method}) for clan {plan['clan']!r}; NOT launched. Saved to {path}")
    print(f"  runnable now: {'yes' if plan['runnable'] else 'no'}")
    print(f"  instance: {plan['instance']} at ${plan['rate_usd_per_hour']}/hour (on-demand, us-east-1)")
    if "estimate_seconds" in plan:
        print(f"  estimate: {plan['estimate_seconds']['total'] // 60} minutes, about ${plan['expected_cost_usd']}")
    if "runtime_cap_seconds" in plan:
        print(f"  duration cap: {plan['runtime_cap_seconds'] // 60} minutes, at most ${plan['cost_at_cap_usd']}"
              " of instance time")
    for need in plan.get("requires", []):
        print(f"  needs: {need}")
    if plan.get("note"):
        print(f"  {plan['note']}")
    command = plan.get("command") or plan.get("closest_runnable", {}).get("command")
    if command:
        print(f"  stage the bundle (local files only):\n    {command}")
    if plan.get("runnable") and plan.get("launch"):
        print(f"  after approval, launch:\n    {plan['launch']}")
    print(f"  {plan['approval']}")
    return 0


def register(subparsers, add_state_args) -> None:
    forge = subparsers.add_parser("forge", help="Forge: raise your own disciple model for a clan from its train kata")
    actions = forge.add_subparsers(dest="forge_command", required=True)
    sub = actions.add_parser("dataset", help="Chat examples from a clan's train kata, checked against the sealed kata")
    add_state_args(sub)
    sub.add_argument("--clan", required=True, help="The clan (category) name or its file slug")
    sub.add_argument("--finished-only", action="store_true", help="Only kata that ended with a reply")
    sub.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS,
                     help="Token budget per example, estimated; longer ones are cut at an assistant turn "
                          "(default: %(default)s)")
    sub.add_argument("--validation", type=float, default=DEFAULT_VALIDATION,
                     help="Share of session groups kept for validation (default: %(default)s)")
    sub.add_argument("--seed", default="switchit", help="Changes which groups are kept for validation")
    sub.add_argument("--out", default=None, help="Output folder (default: <state-dir>/forge/<clan>/dataset)")
    sub.set_defaults(func=cmd_dataset)
    sub = actions.add_parser("plan", help="The command, machine, duration cap and cost of a run; never launches")
    add_state_args(sub)
    sub.add_argument("--clan", required=True, help="The clan (category) name or its file slug")
    sub.add_argument("--method", required=True, choices=METHODS)
    sub.add_argument("--dataset", default=None,
                     help="Dataset folder. Default by method, under <state-dir>/forge/<clan>/: sft dataset, "
                          "distill distill/dataset, dpo bestofn/dataset; deepdream reads a SwitchUp project, "
                          "not a dataset")
    sub.add_argument("--job-name", default=None, help="SageMaker job name (default: forge-METHOD-CLAN)")
    sub.set_defaults(func=cmd_plan)
