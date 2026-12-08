"""Turn the calls in a store into trajectories, then split them into train and holdout.

A trajectory is one trace's calls in order, as steps: what the user asked, what
the model replied or called, and what each tool returned. Importers record
those as calls of their own (`user-turn`, `tool-call`, `tool-result`) or only
inside a reply's request (a capture proxy sees the whole request each time);
both end up as the same steps, without repeats.

The split keeps related work on one side. Traces of one session (a fork or a
subagent shares its root's session) form one group, and so do sessions that
open with the same request, so a retried task cannot be in train and holdout.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path

from switchit.contracts import fingerprint

TRAJECTORIES_VERSION = 1
SPLITS = ("train", "holdout")
TOOL_CALL_MARKERS = ("tool-call", "custom-tool-call")
SYNTHETIC_MODELS = ("<synthetic>",)


def agent_of(call: dict) -> str:
    """The agent for coding-agent sessions (trace ids start with it), else the importer."""
    importer = (call.get("source") or {}).get("importer") or "unknown"
    if importer == "agents" and ":" in call["trace_id"]:
        return call["trace_id"].split(":", 1)[0]
    return importer


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "\n".join(part for part in parts if part)
    if isinstance(content, dict) and isinstance(content.get("text"), str):
        return content["text"]
    return ""


def _key(role: str, text: str, tool_call_id=None) -> tuple:
    return (role, tool_call_id or " ".join(text.casefold().split())[:500])


def _input_step(message: dict, call: dict):
    role = message.get("role")
    if role not in ("system", "user", "tool"):
        return None
    text = _text(message.get("content"))
    if not text and role != "tool":
        return None
    step = {"role": role, "text": text, "call_id": call["call_id"]}
    if role == "tool":
        step["name"] = message.get("name") or "unknown_tool"
        if message.get("tool_call_id"):
            step["tool_call_id"] = str(message["tool_call_id"])
    if call.get("timestamp") is not None:
        step["timestamp"] = call["timestamp"]
    return step


def build_trajectory(calls: list) -> dict:
    """One trace's calls, already in call order, as a trajectory."""
    first = calls[0]
    steps = []
    since_reply = set()  # inputs already shown since the last model step
    has_system = False
    models, errors = [], 0

    def add_input(step):
        nonlocal has_system
        key = _key(step["role"], step["text"], step.get("tool_call_id"))
        if step["role"] == "system":
            # Agents log the system prompt with the first reply; it still comes first.
            if not has_system:
                has_system = True
                steps.insert(0, step)
            return
        if key in since_reply:
            return
        since_reply.add(key)
        steps.append(step)

    for call in calls:
        marker = call["model"]
        messages = call["request"]["messages"]
        if marker in ("user-turn", "tool-result"):
            for message in messages:
                step = _input_step(message, call)
                if step:
                    add_input(step)
            continue
        if marker not in TOOL_CALL_MARKERS:
            # A full request repeats the history: only what follows its last reply is new.
            last_reply = max((i for i, m in enumerate(messages) if m.get("role") == "assistant"), default=-1)
            for index, message in enumerate(messages):
                if index > last_reply or message.get("role") == "system":
                    step = _input_step(message, call)
                    if step:
                        add_input(step)
        response = call["response"]
        step = {"role": "assistant", "text": response["text"], "tool_calls": response["tool_calls"],
                "call_id": call["call_id"]}
        if marker not in TOOL_CALL_MARKERS:
            step["model"] = marker
            if marker in SYNTHETIC_MODELS:
                step["synthetic"] = True
            elif marker not in models:
                models.append(marker)
            if call["usage"]["input_tokens"] is not None or call["usage"]["output_tokens"] is not None:
                step["usage"] = call["usage"]
        if response["error"]:
            step["error"] = response["error"]
            errors += 1
        if call.get("timestamp") is not None:
            step["timestamp"] = call["timestamp"]
        if not step["text"] and not step["tool_calls"] and "error" not in step:
            continue
        steps.append(step)
        since_reply = set()

    replies = [s for s in steps if s["role"] == "assistant" and "model" in s and not s.get("synthetic")]
    first_request = next((s["text"] for s in steps if s["role"] == "user"), "")
    return {
        "trajectory_id": first["trace_id"],
        "agent": agent_of(first),
        "session_id": first.get("session_id"),
        "models": models,
        "first_request": first_request,
        "counts": {
            "steps": len(steps),
            "user_turns": sum(s["role"] == "user" for s in steps),
            "replies": len(replies),
            "tool_calls": sum(len(s.get("tool_calls") or []) for s in steps),
            "tool_results": sum(s["role"] == "tool" for s in steps),
            "errors": errors,
        },
        "steps": steps,
    }


def build_trajectories(store: dict, agents=None) -> list:
    """Every trace in the store as a trajectory, optionally only for some agents."""
    grouped = defaultdict(list)
    for call in store["calls"]:
        if agents and agent_of(call) not in agents:
            continue
        grouped[call["trace_id"]].append(call)
    return [build_trajectory(sorted(grouped[trace_id], key=lambda c: (c["call_index"], c["call_id"])))
            for trace_id in sorted(grouped)]


def unusable_reason(trajectory: dict):
    """Why a trajectory cannot be learned from, or None."""
    counts = trajectory["counts"]
    if not counts["user_turns"]:
        return "no_user_request"
    if not counts["replies"]:
        return "no_model_reply"
    return None


def _groups(trajectories: list) -> dict:
    """Map each trajectory to its group: same session, or same opening request."""
    parent = {}

    def find(node):
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left, right):
        left, right = find(left), find(right)
        if left != right:
            parent[max(left, right)] = min(left, right)

    for trajectory in trajectories:
        node = ("trajectory", trajectory["trajectory_id"])
        find(node)
        if trajectory["session_id"]:
            union(node, ("session", trajectory["session_id"]))
        opening = " ".join(trajectory["first_request"].casefold().split())
        if opening:
            union(node, ("request", fingerprint(opening)))
    return {t["trajectory_id"]: fingerprint(list(find(("trajectory", t["trajectory_id"]))))[:16]
            for t in trajectories}


def segregate(trajectories: list, holdout_fraction: float = 0.2, seed: str = "switchit") -> dict:
    """Split usable trajectories into train and holdout by group; set the rest aside."""
    if not 0 <= holdout_fraction < 1:
        raise ValueError("holdout fraction must be at least 0 and below 1")
    usable, set_aside = [], []
    for trajectory in trajectories:
        reason = unusable_reason(trajectory)
        if reason:
            set_aside.append({"trajectory_id": trajectory["trajectory_id"], "agent": trajectory["agent"],
                              "reason": reason})
        else:
            usable.append(trajectory)
    group_of = _groups(usable)
    ranks = {group: int(fingerprint([seed, group])[:12], 16) / 16 ** 12 for group in set(group_of.values())}
    holdout = {group for group, rank in ranks.items() if rank < holdout_fraction}
    ordered = sorted(ranks, key=lambda group: (ranks[group], group))
    if holdout_fraction > 0 and len(ranks) > 1:
        if not holdout:
            holdout = {ordered[0]}
        if holdout == set(ranks):
            holdout.discard(ordered[-1])
    for trajectory in usable:
        group = group_of[trajectory["trajectory_id"]]
        trajectory["split_group"] = group
        trajectory["split"] = "holdout" if group in holdout else "train"
    check_separation(usable)
    return {"usable": usable, "set_aside": set_aside, "summary": summarize(usable, set_aside, holdout_fraction, seed)}


def check_separation(trajectories: list) -> None:
    """Refuse a split where a group, a session or an opening request is on both sides."""
    for field in ("split_group", "session_id", "first_request"):
        sides = defaultdict(set)
        for trajectory in trajectories:
            value = trajectory.get(field)
            if field == "first_request":
                value = " ".join((value or "").casefold().split())
            if value:
                sides[value].add(trajectory["split"])
        if any(len(found) > 1 for found in sides.values()):
            raise ValueError(f"split leaks: one {field} is in both train and holdout")


def summarize(usable: list, set_aside: list, holdout_fraction: float, seed: str) -> dict:
    by_agent = defaultdict(lambda: {"train": 0, "holdout": 0, "set_aside": 0, "replies": 0})
    for trajectory in usable:
        by_agent[trajectory["agent"]][trajectory["split"]] += 1
        by_agent[trajectory["agent"]]["replies"] += trajectory["counts"]["replies"]
    for entry in set_aside:
        by_agent[entry["agent"]]["set_aside"] += 1
    return {
        "trajectories_version": TRAJECTORIES_VERSION,
        "holdout_fraction": holdout_fraction,
        "seed": seed,
        "trajectories": {split: sum(t["split"] == split for t in usable) for split in SPLITS},
        "groups": {split: len({t["split_group"] for t in usable if t["split"] == split}) for split in SPLITS},
        "set_aside": dict(Counter(entry["reason"] for entry in set_aside)),
        "by_agent": {agent: by_agent[agent] for agent in sorted(by_agent)},
    }


def write_split(result: dict, out_dir) -> dict:
    """Write train.jsonl, holdout.jsonl, set_aside.json and summary.json; return the paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {name: out_dir / name for name in ("train.jsonl", "holdout.jsonl", "set_aside.json", "summary.json")}
    for split in SPLITS:
        tmp = paths[f"{split}.jsonl"].with_suffix(".jsonl.tmp")
        with open(tmp, "w", encoding="utf-8") as stream:
            for trajectory in result["usable"]:
                if trajectory["split"] == split:
                    stream.write(json.dumps(trajectory, ensure_ascii=False) + "\n")
        tmp.replace(paths[f"{split}.jsonl"])
    for name, document in (("set_aside.json", result["set_aside"]), ("summary.json", result["summary"])):
        tmp = paths[name].with_suffix(".json.tmp")
        tmp.write_text(json.dumps(document, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        tmp.replace(paths[name])
    return paths
