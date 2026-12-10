"""Turn the calls in a store into trajectories, then split them into train and holdout.

A trajectory is one trace's calls in order, as steps: what the user asked, what
the model replied or called, and what each tool returned. Importers record
those as calls of their own (`user-turn`, `tool-call`, `tool-result`) or only
inside a reply's request (a capture proxy sees the whole request each time);
both end up as the same steps, without repeats.

The split keeps related work on one side. Traces of one session (a fork or a
subagent shares its root's session) form one group, and so do sessions that
open with the same request, so a retried task cannot be in train and holdout.
Sessions whose opening requests share most of their words (`NEAR_DUPLICATE`, a
retry with a changed ending, or a short request with one word added at the
end) join one group too, by single linkage. Tagged context blocks (a Codex
`<environment_context>`) are left out first, as Roost leaves them out.
Given categories (from Roost, the taxonomy found in the data), each category
gives holdout its share of groups, so both sides hold the same mix of work.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
from pathlib import Path

from switchit import roost, storage
from switchit.contracts import fingerprint
from switchit.hierarchy import agent_of
from switchit.workflow_discovery import tokenize

TRAJECTORIES_VERSION = 2  # 2: near-duplicate opening requests share a group
NEAR_DUPLICATE = 0.8  # token overlap (Jaccard) of opening requests above which two are the same ask
NEAR_MIN_WORDS = 3  # shorter openings ("continue", "go on") say too little to join anything
NEAR_TAIL_WORDS = 1  # an opening that is another plus at most this many words at the end is the same ask
OPENING_CHARS = 4000  # as Roost: the words of an opening are read from its first 4000 characters, tags removed
NEAR_RARE_WORDS = 3  # candidates come from each opening's rarest words ...
NEAR_CANDIDATES = 300  # ... and at most this many openings per word
SPLITS = ("train", "holdout")
TOOL_CALL_MARKERS = ("tool-call", "custom-tool-call")
SYNTHETIC_MODELS = ("<synthetic>",)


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
    # The folder and git state import kept (the first call that has one), for the Verifier; absent in older stores.
    workspace = next((call["context"]["workspace"] for call in calls if isinstance(call.get("context"), dict)
                      and isinstance(call["context"].get("workspace"), dict)), None)
    trajectory = {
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
    if workspace is not None:
        trajectory["workspace"] = dict(workspace)
    return trajectory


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


def _opening_words(trajectory: dict) -> tuple:
    """The words of a trajectory's opening request in order, each once; reads only `first_request`.

    Tagged blocks (`<environment_context>`, `<user_instructions>`) are removed first and only the first
    `OPENING_CHARS` characters count, the text Roost reads words from: a Codex session's context block names
    its folder and settings, so two different asks would otherwise look alike."""
    text = roost._TAGGED.sub(" ", trajectory.get("first_request") or "")[:OPENING_CHARS]
    return tuple(dict.fromkeys(tokenize(text)))


def opening_tokens(trajectory: dict) -> frozenset:
    """The words of a trajectory's opening request (see `_opening_words`), so summaries without steps work."""
    return frozenset(_opening_words(trajectory))


def _same_ask(words: tuple, other: tuple, threshold: float) -> bool:
    """At least `threshold` of the words in either are in both, or one is the other with at most
    `NEAR_TAIL_WORDS` words added at the end ("Fix flaky parser" and "Fix flaky parser. Thanks.": 3 of 4 words,
    under 0.8). Only an added tail counts, not a word put in the middle, so a short opening does not join
    every longer ask that happens to hold its words."""
    shared = len(set(words) & set(other))
    if shared / len(set(words) | set(other)) >= threshold:
        return True
    short, longer = sorted((words, other), key=len)
    return (len(short) >= NEAR_MIN_WORDS and len(longer) - len(short) <= NEAR_TAIL_WORDS
            and longer[:len(short)] == short)


def _near_duplicate_sets(trajectories: list, threshold: float = NEAR_DUPLICATE) -> tuple:
    """(members, links): the ids sharing each distinct opening (sorted, at least `NEAR_MIN_WORDS` words), and
    the index pairs of openings that are the same ask (`_same_ask`).

    Identical openings collapse to one representative before pairing, and everything is ordered by id,
    so the answer does not depend on the order trajectories come in."""
    by_words = defaultdict(list)
    tokens = {t["trajectory_id"]: _opening_words(t) for t in trajectories}
    for tid in sorted(tokens):
        if len(tokens[tid]) >= NEAR_MIN_WORDS:
            by_words[tokens[tid]].append(tid)
    openings = sorted(by_words, key=lambda words: by_words[words][0])
    members = [by_words[words] for words in openings]
    postings = defaultdict(list)
    for index, words in enumerate(openings):
        for word in words:
            postings[word].append(index)
    links, seen = set(), set()
    for index, words in enumerate(openings):
        rare = sorted(words, key=lambda w: (len(postings[w]), w))[:NEAR_RARE_WORDS]
        for word in rare:
            for other in postings[word][:NEAR_CANDIDATES]:
                pair = (min(index, other), max(index, other))
                if other == index or pair in seen:
                    continue
                seen.add(pair)
                if _same_ask(words, openings[other], threshold):
                    links.add(pair)
    return members, sorted(links)


def near_duplicate_pairs(trajectories: list, threshold: float = NEAR_DUPLICATE) -> list:
    """Sorted pairs (a, b), a < b, of trajectories whose opening requests share at least `threshold` of their words,
    or where one opening is another plus at most `NEAR_TAIL_WORDS` words at the end.

    Candidates come from each request's rarest words, at most `NEAR_CANDIDATES` per word, so a large store
    costs far less than all pairs. Requests under `NEAR_MIN_WORDS` words are never paired."""
    members, links = _near_duplicate_sets(trajectories, threshold)
    pairs = set()
    for ids in members:
        pairs.update((a, b) for i, a in enumerate(ids) for b in ids[i + 1:])
    for left, right in links:
        pairs.update((min(a, b), max(a, b)) for a in members[left] for b in members[right])
    return sorted(pairs)


def _grouping(trajectories: list) -> tuple:
    """Each trajectory's group (same session, same opening request, or a near-duplicate opening) and what the
    near-duplicate rule changed: counts only."""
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
    before = {t["trajectory_id"]: find(("trajectory", t["trajectory_id"])) for t in trajectories}
    members, links = _near_duplicate_sets(trajectories)
    pairs = sum(len(ids) * (len(ids) - 1) // 2 for ids in members)
    pairs += sum(len(members[left]) * len(members[right]) for left, right in links)
    for ids in members:
        for tid in ids[1:]:
            union(("trajectory", ids[0]), ("trajectory", tid))
    for left, right in links:
        union(("trajectory", members[left][0]), ("trajectory", members[right][0]))
    group_of = {t["trajectory_id"]: fingerprint(list(find(("trajectory", t["trajectory_id"]))))[:16]
                for t in trajectories}
    earlier = defaultdict(set)
    for tid, group in group_of.items():
        earlier[group].add(before[tid])
    sizes = Counter(group_of.values())
    near = {"pairs": pairs, "joined_groups": sum(len(found) > 1 for found in earlier.values()),
            "largest_group": max(sizes.values(), default=0)}
    return group_of, near


def _groups(trajectories: list) -> dict:
    """Map each trajectory to its group: same session, same opening request, or a near-duplicate opening."""
    return _grouping(trajectories)[0]


def _stratified_holdout(ranks: dict, category_of_group: dict, holdout_fraction: float) -> set:
    """Each category's lowest-ranked groups, sized so every category gives its share (largest remainder)."""
    by_category = defaultdict(list)
    for group in sorted(ranks, key=lambda g: (ranks[g], g)):
        by_category[category_of_group[group]].append(group)
    total = len(ranks)
    wanted = min(max(round(holdout_fraction * total), 1 if holdout_fraction > 0 and total > 1 else 0), total - 1)
    quota = {c: math.floor(holdout_fraction * len(g)) for c, g in by_category.items()}
    # Spare places go first to categories that would otherwise have nothing held out, then by remainder.
    leftover = sorted(by_category, key=lambda c: (not (quota[c] == 0 and len(by_category[c]) > 1),
                                                  -(holdout_fraction * len(by_category[c]) - quota[c]), c))
    for category in leftover[:max(0, wanted - sum(quota.values()))]:
        quota[category] += 1
    return {group for category, groups in by_category.items() for group in groups[:quota[category]]}


def segregate(trajectories: list, holdout_fraction: float = 0.2, seed: str = "switchit",
              categories: dict = None) -> dict:
    """Split usable trajectories into train and holdout by group; set the rest aside.

    `categories` maps trajectory ids to a category; when given, each category
    gives holdout its share of groups, and every trajectory carries its category."""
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
    group_of, near = _grouping(usable)
    ranks = {group: int(fingerprint([seed, group])[:12], 16) / 16 ** 12 for group in set(group_of.values())}
    if categories is not None:
        for trajectory in usable:
            trajectory["category"] = categories.get(trajectory["trajectory_id"], "uncategorised")
        votes = defaultdict(Counter)
        for trajectory in usable:
            votes[group_of[trajectory["trajectory_id"]]][trajectory["category"]] += 1
        category_of_group = {g: min(v, key=lambda c: (-v[c], c)) for g, v in votes.items()}
        holdout = _stratified_holdout(ranks, category_of_group, holdout_fraction)
    else:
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
    return {"usable": usable, "set_aside": set_aside,
            "summary": summarize(usable, set_aside, holdout_fraction, seed, near=near)}


def check_separation(trajectories: list) -> None:
    """Refuse a split where a group, a session, an opening request or a near-duplicate opening is on both sides."""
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
    side = {t["trajectory_id"]: t["split"] for t in trajectories}
    members, links = _near_duplicate_sets(trajectories)
    for ids in members:
        if len({side[tid] for tid in ids}) > 1:
            raise ValueError("split leaks: near-duplicate opening requests are in both train and holdout")
    for left, right in links:
        if side[members[left][0]] != side[members[right][0]]:
            raise ValueError("split leaks: near-duplicate opening requests are in both train and holdout")


def summarize(usable: list, set_aside: list, holdout_fraction: float, seed: str, near: dict = None) -> dict:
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
        "near_duplicates": near if near is not None else _grouping(usable)[1],
        "by_agent": {agent: by_agent[agent] for agent in sorted(by_agent)},
        **({"by_category": _by_category(usable)} if any("category" in t for t in usable) else {}),
    }


def _by_category(usable: list) -> dict:
    counts = defaultdict(lambda: {"train": 0, "holdout": 0})
    for trajectory in usable:
        counts[trajectory.get("category", "uncategorised")][trajectory["split"]] += 1
    return {name: counts[name] for name in sorted(counts, key=lambda n: (-sum(counts[n].values()), n))}


def write_split(result: dict, out_dir, trajectories=None) -> dict:
    """Write train.jsonl, holdout.jsonl, set_aside.json and summary.json; return the paths.

    `trajectories`, when given, is an iterable of full trajectories (such as
    `from_store_file`) written to the side `result` assigned them; this lets
    the split be decided on summaries without holding every step in memory."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {name: out_dir / name for name in ("train.jsonl", "holdout.jsonl", "set_aside.json", "summary.json")}
    assigned = {t["trajectory_id"]: t for t in result["usable"]}
    tmp = {split: paths[f"{split}.jsonl"].with_suffix(".jsonl.tmp") for split in SPLITS}
    streams = {split: open(tmp[split], "w", encoding="utf-8") for split in SPLITS}
    try:
        for trajectory in result["usable"] if trajectories is None else trajectories:
            if trajectory["trajectory_id"] not in assigned:
                continue
            decided = assigned[trajectory["trajectory_id"]]
            for field in ("split_group", "split", "category"):
                if field in decided:
                    trajectory[field] = decided[field]
            streams[trajectory["split"]].write(json.dumps(trajectory, ensure_ascii=False) + "\n")
    finally:
        for stream in streams.values():
            stream.close()
    for split in SPLITS:
        tmp[split].replace(paths[f"{split}.jsonl"])
    for name, document in (("set_aside.json", result["set_aside"]), ("summary.json", result["summary"])):
        tmp_path = paths[name].with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(document, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        tmp_path.replace(paths[name])
    return paths


def from_store_file(path, agents=None):
    """Trajectories read from a saved store one trace at a time."""
    for calls in storage.iter_trace_calls(path, agents):
        yield build_trajectory(calls)


def split_store_file(path, out_dir, holdout_fraction: float = 0.2, seed: str = "switchit", agents=None,
                     taxonomy_path=None, prices: dict = None) -> dict:
    """Build and split a saved store's trajectories in two passes, holding only one trace's steps at a time.

    With `taxonomy_path`, Roost groups the usable trajectories first (keeping
    names given in the file there), saves the taxonomy, and the split is
    stratified by its categories. The taxonomy also records each category's
    cost and outcomes (`roost.profile`), in dollars where `prices` cover the models."""
    summaries = []
    for trajectory in from_store_file(path, agents):
        summary = {key: value for key, value in trajectory.items() if key != "steps"}
        if taxonomy_path is not None:
            summary["features"] = roost.features(trajectory)
            summary["measures"] = roost.measures(trajectory)
        summaries.append(summary)
    found = None
    if taxonomy_path is not None:
        usable = [s for s in summaries if not unusable_reason(s)]
        taxonomy = roost.build(usable, seed=seed, previous=roost.load(taxonomy_path))
        found = roost.categories(taxonomy)
        taxonomy["categories"] = roost.profile(usable, found, prices)
        roost.save(taxonomy, taxonomy_path)
        for summary in summaries:
            summary.pop("features")
            summary.pop("measures")
    result = segregate(summaries, holdout_fraction=holdout_fraction, seed=seed, categories=found)
    write_split(result, out_dir, from_store_file(path, agents))
    return result
