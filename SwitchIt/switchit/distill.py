"""Teacher data: ask a stronger model what to do at your own decision points, and keep its answers.

`sova forge distill` takes one clan's train kata and the decision points Forge would learn
from, asks a teacher model for the next assistant message at each (the recorded answer is
never shown to it), and writes a dataset in the same shape as `forge dataset`: each example is
the conversation up to that point plus the teacher's answer, and only that answer is learned.
`forge plan --method distill` then stages it through the same bundle builder as plain SFT.

Nothing is asked until the kata are checked against the sealed holdout and the clan's
shuriken drills. A teacher answer is cached on disk before it is used, so a second run asks
nothing, and a run stopped by the dollar cap resumes for free. A live teacher needs
`--remote`, a price and `--max-usd`.
"""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import shlex
import sys

from switchit import bar as bar_rules
from switchit import bench, forge, roost, trial
from switchit._run_utils import utc_now_iso
from switchit.contracts import ContractError, fingerprint, require
from switchit.storage import atomic_write_json, digest_file

CACHE_FILE = "teacher_cache.jsonl"
SPEND_FILE = "spend.json"
DEFAULT_POINTS_PER_KATA = 8
MAX_CONSECUTIVE_ERRORS = 5
ERROR_LIMIT = 300
PROVIDER_OVERHEAD_TOKENS = 200


def distill_dir(state_dir, clan: str) -> Path:
    return forge.forge_dir(state_dir, clan) / "distill"


# ---------------------------------------------------------------------------
# Cache and spend
# ---------------------------------------------------------------------------


def _read_cache(path: Path) -> dict:
    """Teacher answers by digest; the newest line wins and unreadable lines are skipped."""
    found = {}
    if not path.is_file():
        return found
    with path.open(encoding="utf-8") as stream:
        for raw in stream:
            try:
                line = json.loads(raw)
            except ValueError:
                continue
            if (isinstance(line, dict) and isinstance(line.get("digest"), str)
                    and isinstance(line.get("text"), str) and isinstance(line.get("tool_calls"), list)):
                found[line["digest"]] = line
    return found


def _append(path: Path, line: dict) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(line, ensure_ascii=False, sort_keys=True) + "\n")
        stream.flush()


def _read_spend(path: Path) -> dict:
    empty = {"usd": 0.0, "cap_usd": None, "calls": 0, "basis": "none"}
    if not path.is_file():
        return empty
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return empty
    return {**empty, **{key: stored[key] for key in empty if isinstance(stored, dict) and key in stored}}


def _basis(old: str, new: str) -> str:
    kinds = {kind for kind in (old, new) if kind in ("recorded", "estimated", "mixed")}
    if not kinds:
        return "none"
    return kinds.pop() if len(kinds) == 1 else "mixed"


def _price_of(candidate: dict, prices) -> dict | None:
    price = bar_rules.price_for(candidate.get("model"), prices)
    ok = isinstance(price, dict) and all(isinstance(price.get(side), (int, float))
                                         and not isinstance(price.get(side), bool) for side in ("input", "output"))
    return price if ok else None


# ---------------------------------------------------------------------------
# Decision points
# ---------------------------------------------------------------------------


def _teacher_message(answer: dict, digest: str) -> dict:
    """A cached answer as an assistant message, with call ids that do not depend on the run."""
    message = {"role": "assistant", "content": answer["text"]}
    calls = [{"id": "d" + fingerprint([digest, number])[:10], "name": str(call.get("name") or ""),
              "arguments": bench._arguments(call.get("arguments"))}
             for number, call in enumerate(answer["tool_calls"]) if isinstance(call, dict)]
    if calls:
        message["tool_calls"] = calls
    return message


def _clean(result) -> tuple:
    """(text, tool_calls, error): the teacher's answer, or why it is not one."""
    if not isinstance(result, dict):
        return "", [], "the teacher returned no result"
    if result.get("error"):
        return "", [], str(result["error"])[:ERROR_LIMIT]
    text = result.get("text") if isinstance(result.get("text"), str) else ""
    calls = [{"name": str(call["name"]), "arguments": bench._arguments(call.get("arguments"))}
             for call in result.get("tool_calls") or []
             if isinstance(call, dict) and call.get("name")]
    if not text.strip() and not calls:
        return "", [], "the teacher gave an empty answer"
    return text, calls, None


def _worst_input_tokens(context: list, tools: list) -> int:
    """A deliberately high count for the prompt: characters / 2.5 plus the tool list, plus room for
    the provider's own framing. Dearer than `forge.estimate_tokens`, so the cap errs on the safe side."""
    size = sum(forge._chars(message) for message in context)
    size += len(json.dumps(list(tools), ensure_ascii=False)) if tools else 0
    return max(forge.estimate_tokens(context, tools), math.ceil(size / 2.5)) + PROVIDER_OVERHEAD_TOKENS


def _ask(candidate: dict, context: list, tools: list, case_id: str, max_tokens: int):
    try:
        return candidate["adapter"].replay({"messages": context, "tools": tools, "max_tokens": max_tokens},
                                           {"case_id": case_id})
    except Exception as error:  # a provider failure is one unanswered point, not a dead run
        return {"error": f"{type(error).__name__}: {error}"}


def _points(rows: list, max_points: int, seed: str, tools: list, max_tokens: int, counts: dict) -> list:
    """The decision points to ask about, in kata order: at most `max_points` per kata, ranked by
    fingerprint; contexts met earlier (in any kata) are dropped; over-long ones are not asked."""
    points, seen = [], set()
    for entry, messages, targets in rows:
        running = forge.chain(messages)
        ranked = sorted(targets, key=lambda index: (fingerprint([seed, entry["trajectory_id"], index]), index))
        chosen = []
        for index in ranked[:max_points]:
            if running[index - 1] in seen:
                counts["duplicate_targets"] += 1
                continue
            seen.add(running[index - 1])
            context = messages[:index]
            probe = forge._fit(context + [{"role": "assistant", "content": ""}], [index], max_tokens, tools)
            if not probe[1]:
                counts["over_max_tokens"] += 1
                continue
            chosen.append({"trajectory_id": entry["trajectory_id"], "index": index, "context": context,
                           "context_digest": running[index - 1]})
        entry["points"] = len(chosen)  # read once for the kata's status, then removed
        points.extend(chosen)
    return points


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------


def build(state_dir, clan: str, teacher: dict, max_usd: float = None, prices: dict = None,
          max_tokens: int = forge.DEFAULT_MAX_TOKENS, max_points_per_kata: int = DEFAULT_POINTS_PER_KATA,
          validation_fraction: float = forge.DEFAULT_VALIDATION, seed: str = "switchit", partial: bool = False,
          out_dir=None, progress=None) -> dict:
    """Ask the teacher at the clan's decision points and write the dataset; return its manifest.

    `teacher` comes from `trial.build_candidate` (a mock one costs nothing; any other kind needs
    `max_usd` and a price). Refuses, asking nothing and writing nothing, when a train kata shares
    a session, opening request or decision point with the sealed holdout or the drills. Raises
    when a chosen point is left unanswered, unless `partial`, and says how many remain."""
    require(isinstance(max_tokens, int) and max_tokens >= 256, "max_tokens must be a whole number, 256 or more")
    require(isinstance(max_points_per_kata, int) and max_points_per_kata >= 1,
            "max_points_per_kata must be a whole number, 1 or more")
    require(0 <= validation_fraction < 1, "validation fraction must be at least 0 and below 1")
    require(isinstance(teacher, dict) and teacher.get("adapter") is not None and teacher.get("id"),
            "a teacher is needed: build one with trial.build_candidate")
    live = teacher.get("provider") != "mock"
    price = None
    if live:
        price = _price_of(teacher, prices)
        require(price is not None, f"teacher {teacher['id']!r} is live and has no price: give --prices with its "
                '"input" and "output" dollars per million tokens. Nothing was asked')
        require(isinstance(max_usd, (int, float)) and not isinstance(max_usd, bool) and 0 < max_usd < float("inf"),
                f"teacher {teacher['id']!r} is live: give --max-usd, the most you will spend on it. Nothing was asked")
    state_dir = Path(state_dir)
    train_path = state_dir / "trajectories" / "train.jsonl"
    holdout_path = state_dir / "trajectories" / "holdout.jsonl"
    taxonomy_path = state_dir / "taxonomy.json"
    for path in (train_path, holdout_path):
        require(path.is_file(), f"no kata at {path}. Run 'sova trajectories' first")
    clan, drills_path, drills = forge.resolve_clan(state_dir, clan)
    taxonomy = roost.load(taxonomy_path)
    categories = roost.categories(taxonomy) if taxonomy and taxonomy.get("groups") else None
    sealed = forge._sealed(holdout_path, drills)

    # 1. every train kata of the clan is checked before the teacher hears anything
    rows, kata, leaks, shapes, row_of = [], [], [], {}, {}
    counts = {"kata": 0, "unfinished": 0, "no_targets": 0, "duplicate_examples": 0, "duplicate_targets": 0,
              "over_max_tokens": 0, "truncated": 0}
    for row in bench._read_jsonl(train_path):
        bench._check_row(row, str(train_path))
        name = categories.get(row["trajectory_id"], row.get("category")) if categories else row.get("category")
        if name != clan:
            continue
        counts["kata"] += 1
        entry = {"trajectory_id": row["trajectory_id"], "digest": fingerprint(row)}
        kata.append(entry)
        row_of[row["trajectory_id"]] = row
        messages, targets = forge.conversation(row)
        found = forge._leaks(row, messages, sealed)
        if found:
            leaks.append(f"{row['trajectory_id']} ({', '.join(found)})")
            entry["status"] = "leak"
            continue
        if not targets:
            counts["no_targets"] += 1
            entry["status"] = "no_targets"
            continue
        for message in messages:
            for call in message.get("tool_calls") or []:
                shapes.setdefault(call["name"], Counter())[bench._shape(call["arguments"])] += 1
        rows.append((entry, messages, targets))
    if leaks:
        shown = "; ".join(leaks[:forge.LEAK_EXAMPLES]) + (
            f"; and {len(leaks) - forge.LEAK_EXAMPLES} more" if len(leaks) > forge.LEAK_EXAMPLES else "")
        raise ContractError(f"forge refused: {len(leaks)} train kata of clan {clan!r} share a session, opening "
                            f"request or decision point with the sealed holdout or its shuriken drills: {shown}. "
                            "Nothing was written and no teacher was asked. Re-run 'sova trajectories' and "
                            "'sova shuriken' with the same seed so the split and the drills agree")
    tools = bench._tools(shapes)
    tools_digest = fingerprint(tools)

    # 2. the decision points
    points = _points(rows, max_points_per_kata, seed, tools, max_tokens, counts)
    require(points, f"clan {clan!r} has no decision points to ask a teacher about ({counts})")

    folder = distill_dir(state_dir, clan)
    folder.mkdir(parents=True, exist_ok=True)
    cache_path, spend_path = folder / CACHE_FILE, folder / SPEND_FILE
    cache = _read_cache(cache_path)
    spend = _read_spend(spend_path)
    spend["cap_usd"] = max_usd if live else spend["cap_usd"]

    # 3-5. answers: from the cache when there is one, else ask, while the cap allows
    answered, from_cache, errors, asked_now, streak = {}, 0, 0, 0, 0
    stopped = None
    for number, point in enumerate(points, 1):
        digest = fingerprint([point["context_digest"], teacher["id"], teacher["model"], tools_digest])
        point["digest"] = digest
        if digest in cache:
            answered[digest] = cache[digest]
            from_cache += 1
            continue
        if stopped:
            continue
        request = {"messages": point["context"], "tools": tools, "max_tokens": max_tokens}
        worst = None
        if live:
            worst = bar_rules.cost_usd(_worst_input_tokens(point["context"], tools), max_tokens, price)
            if spend["usd"] + worst > max_usd:
                stopped = (f"the next call could cost up to ${worst:.4f} and ${spend['usd']:.4f} of the "
                           f"${max_usd} cap is spent")
                continue
        result = _ask(teacher, point["context"], tools, "d" + fingerprint([point["trajectory_id"], point["index"]])[:12],
                     max_tokens)
        asked_now += 1
        text, calls, error = _clean(result)
        used = trial._tokens(request, result if isinstance(result, dict) else {})
        cost = bar_rules.cost_usd(used["input_tokens"], used["output_tokens"], price) if live else 0.0
        if live:
            spend["usd"] = round(spend["usd"] + (cost or 0.0), 6)
            spend["calls"] += 1
            spend["basis"] = _basis(spend["basis"], used["usage_basis"])
            atomic_write_json(spend_path, spend)
            if not stopped and spend["usd"] > max_usd:
                stopped = (f"the cap was exceeded by ${spend['usd'] - max_usd:.4f}: the call cost more than its "
                           f"estimate (${spend['usd']:.4f} spent of a ${max_usd} cap)")
        if error:
            errors += 1
            streak += 1
            if streak >= MAX_CONSECUTIVE_ERRORS:
                stopped = f"{MAX_CONSECUTIVE_ERRORS} answers in a row failed (last: {error})"
            continue
        streak = 0
        line = {"digest": digest, "teacher": teacher["id"], "model": teacher["model"], "text": text,
                "tool_calls": calls, "input_tokens": used["input_tokens"], "output_tokens": used["output_tokens"],
                "usage_basis": used["usage_basis"], "cost_usd": cost, "time": utc_now_iso()}
        _append(cache_path, line)
        cache[digest] = line
        answered[digest] = line
        if progress:
            progress(number, len(points))
    atomic_write_json(spend_path, spend)
    remaining = [point for point in points if point["digest"] not in answered]
    if remaining and not partial:
        why = (stopped + "; " if stopped else "") + (f"{errors} answers failed or were empty; " if errors else "")
        raise ContractError(f"forge distill stopped with {len(remaining)} of {len(points)} decision points "
                            f"unanswered ({why}{len(answered)} answered are kept in the cache). Nothing was "
                            "written. Run it again (answered points cost nothing), raise --max-usd, or add "
                            "--partial to build from what is answered")
    require(answered, "the teacher answered no decision point; nothing was written")

    # 6. examples
    redactions, examples, by_kata = [0], [], {}
    for point in points:
        answer = answered.get(point["digest"])
        if answer is None:
            continue
        row = row_of[point["trajectory_id"]]
        context = point["context"]
        messages = context + [_teacher_message(answer, point["digest"])]
        messages, targets, _ = forge._fit(messages, [len(context)], max_tokens, tools)
        if not targets:
            counts["over_max_tokens"] += 1
            continue
        found = forge._leaks(row, messages, sealed)
        if found:
            raise ContractError(f"forge refused: an example from kata {row['trajectory_id']} shares its "
                                f"{', '.join(found)} with the sealed holdout or drills. Nothing was written")
        examples.append({"example_id": "d" + fingerprint([clan, point["trajectory_id"], point["index"], point["digest"]])[:12],
                         "trajectory_id": point["trajectory_id"], "session_id": row.get("session_id"),
                         "group": row.get("split_group") or row.get("session_id") or row["trajectory_id"],
                         "messages": messages, "targets": targets})
        by_kata[point["trajectory_id"]] = by_kata.get(point["trajectory_id"], 0) + 1
    require(examples, f"no teacher answer for clan {clan!r} fits {max_tokens} tokens ({counts})")
    validation = forge._validation_groups([example["group"] for example in examples], validation_fraction, seed)
    sides = {"train": [], "validation": []}
    for example in examples:
        example["messages"] = forge._scrub(example["messages"], redactions)
        example["tokens_estimate"] = forge.estimate_tokens(example["messages"], tools)
        sides["validation" if example["group"] in validation else "train"].append(example)
    side_of = {r["trajectory_id"]: side for side, group in sides.items() for r in group}
    for entry in kata:
        asked = entry.pop("points", 0)
        if "status" in entry:
            continue
        entry["status"] = "used" if entry["trajectory_id"] in by_kata else ("unanswered" if asked else "duplicate")
        if entry["status"] == "used":
            entry["split"] = side_of[entry["trajectory_id"]]
    counts["duplicate_examples"] = sum(1 for entry in kata if entry["status"] == "duplicate")

    out = Path(out_dir) if out_dir else folder / "dataset"
    out.mkdir(parents=True, exist_ok=True)
    for side, group in sides.items():
        forge._write_jsonl(out / f"{side}.jsonl", group)
    tokens = {side: sum(r["tokens_estimate"] for r in group) for side, group in sides.items()}
    sizes = [r["tokens_estimate"] for group in sides.values() for r in group]
    settings = {"finished_only": False, "max_tokens": max_tokens, "seed": seed,
                "validation_fraction": validation_fraction, "chars_per_token": forge.CHARS_PER_TOKEN}
    files = {name: digest_file(out / name) for name in ("train.jsonl", "validation.jsonl")}
    drill_tools = {tool["name"] for tool in drills["tools"]}
    manifest = {
        "forge_version": forge.FORGE_VERSION,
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
        "counts": {**counts, "examples": {side: len(group) for side, group in sides.items()},
                   "target_turns": {side: sum(len(r["targets"]) for r in group) for side, group in sides.items()},
                   "tool_calls": sum(len(m.get("tool_calls") or []) for group in sides.values()
                                     for r in group for m in r["messages"]),
                   "groups": {side: len({r["group"] for r in group}) for side, group in sides.items()},
                   "redacted_strings": redactions[0]},
        "tokens": {**tokens, "max_example": max(sizes), "mean_example": round(sum(sizes) / len(sizes)),
                   "basis": f"estimate: characters / {forge.CHARS_PER_TOKEN} plus {forge.MESSAGE_TOKENS} per message"},
        "tools": tools,
        "tools_only_in_drills": sorted(drill_tools - {tool["name"] for tool in tools}),
        "leakage_check": {"holdout_trajectories": sealed["holdout_trajectories"],
                          "drill_cases": sealed["drill_cases"], "sessions": len(sealed["sessions"]),
                          "opening_requests": len(sealed["openings"]),
                          "decision_points": len(sealed["decisions"]), "leaks": 0},
        "kata": kata,
        "files": files,
        "method": "distill",
        "distill": {"teacher": teacher["id"], "model": teacher["model"], "points_chosen": len(points),
                    "answered": len(answered), "from_cache": from_cache, "errors": errors,
                    "unanswered": len(remaining), "max_points_per_kata": max_points_per_kata,
                    "stopped": stopped},
        "spend": {"usd": spend["usd"], "cap_usd": spend["cap_usd"], "calls": spend["calls"],
                  "basis": spend["basis"]},
    }
    manifest["dataset_digest"] = fingerprint({key: manifest[key] for key in
                                              ("clan", "settings", "tools", "files", "kata")})
    atomic_write_json(out / "manifest.json", manifest)
    return manifest


# ---------------------------------------------------------------------------
# Command line (registered by cli._register_switchup_v1)
# ---------------------------------------------------------------------------


def cmd_distill(args) -> int:
    teacher = trial.build_candidate(args.teacher, remote=args.remote, timeout=args.timeout)
    prices = bar_rules.load_prices(args.prices) if args.prices else None
    manifest = build(args.state_dir, args.clan, teacher, max_usd=args.max_usd, prices=prices,
                     max_tokens=args.max_tokens, max_points_per_kata=args.max_points_per_kata,
                     validation_fraction=args.validation, seed=args.seed, partial=args.partial, out_dir=args.out)
    stopped = manifest["distill"]["stopped"]
    out = Path(args.out) if args.out else distill_dir(args.state_dir, manifest["clan"]) / "dataset"
    counts, block, spend = manifest["counts"], manifest["distill"], manifest["spend"]
    print(f"Teacher data for clan {manifest['clan']!r} written to {out}")
    print(f"  teacher: {block['teacher']}; decision points {block['points_chosen']}: answered {block['answered']} "
          f"({block['from_cache']} from the cache), failed {block['errors']}, unanswered {block['unanswered']}")
    print(f"  examples: train {counts['examples']['train']}, validation {counts['examples']['validation']}"
          f"; tokens (estimate): train {manifest['tokens']['train']}, validation {manifest['tokens']['validation']}")
    print(f"  not asked: over budget {counts['over_max_tokens']}, repeated {counts['duplicate_targets']}")
    cap = f" of a ${spend['cap_usd']} cap" if spend["cap_usd"] is not None else ""
    print(f"  spent so far: ${spend['usd']}{cap}, {spend['calls']} live calls (token counts: {spend['basis']})")
    if block["unanswered"]:
        print(f"  --partial: {block['unanswered']} points are not in this dataset" + (f" ({stopped})" if stopped else ""),
              file=sys.stderr)
    check = manifest["leakage_check"]
    print(f"  leakage check: 0 shared with {check['holdout_trajectories']} sealed kata and {check['drill_cases']} drills")
    print(f"  Next: 'sova forge plan --clan {shlex.quote(manifest['clan'])} --method distill'")
    return 0


def _attach(subparsers, add_state_args) -> None:
    """Add `distill` under `forge` without touching forge.py's own parser code."""
    import argparse
    parent = subparsers.choices["forge"]
    actions = next(a for a in parent._actions if isinstance(a, argparse._SubParsersAction))
    sub = actions.add_parser("distill", help="Ask a teacher model at your decision points; build a dataset from its answers")
    add_state_args(sub)
    sub.add_argument("--clan", "--category", dest="clan", required=True, help="The clan (category) name or its file slug")
    sub.add_argument("--teacher", required=True, metavar="SPEC",
                     help="The teacher model: KIND or KIND:MODEL, e.g. mock:canned, fireworks:MODEL (live needs --remote)")
    sub.add_argument("--max-usd", type=float, default=None,
                     help="The most to spend on a live teacher, in total for this clan's teacher data (required when live)")
    sub.add_argument("--prices", metavar="FILE",
                     help='JSON prices, {"model": {"input": 3.0, "output": 15.0}} in dollars per million tokens')
    sub.add_argument("--remote", action="store_true",
                     help="EXPLICIT opt-in to send your kata conversations to a live teacher; keys come from the environment")
    sub.add_argument("--max-tokens", type=int, default=forge.DEFAULT_MAX_TOKENS,
                     help="Token budget per example, estimated; also the output size priced in the worst case "
                          "(default: %(default)s)")
    sub.add_argument("--max-points-per-kata", type=int, default=DEFAULT_POINTS_PER_KATA,
                     help="Most decision points asked per kata (default: %(default)s)")
    sub.add_argument("--validation", type=float, default=forge.DEFAULT_VALIDATION,
                     help="Share of session groups kept for validation (default: %(default)s)")
    sub.add_argument("--seed", default="switchit", help="Changes which points are chosen and which groups validate")
    sub.add_argument("--partial", action="store_true",
                     help="Build the dataset from the answered points even if some are unanswered")
    sub.add_argument("--timeout", type=int, default=None, help="HTTP timeout seconds for a live teacher")
    sub.add_argument("--out", default=None, help="Output folder (default: <state-dir>/forge/<clan>/distill/dataset)")
    sub.set_defaults(func=cmd_distill)


def register(subparsers, add_state_args) -> None:
    _attach(subparsers, add_state_args)
