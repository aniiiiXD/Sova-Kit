"""Roost: a taxonomy of trajectories found in the data itself, not a fixed list.

Each trajectory is described by what was asked (words of its first user turns,
with tagged context blocks such as <environment_context> removed), the tools it
called, and the file types those calls touched. Similar trajectories are
grouped with spherical k-means; the number of groups is chosen by silhouette on
a sample, and each group is named after the features that set it apart.

Everything is local and deterministic for a given seed. Groups are review aids:
rename one in taxonomy.json and the name is kept on the next run (matched by
overlapping members); give two groups the same name to merge them.

Each category also gets what its work cost and how it went, overall and per
model: tokens and active time per task (dollars only from prices you supply), whether
the task ended with a reply, model errors, failed tool results, tool calls left
without a result, and follow-up turns. These are signals read from the
trajectories, not a judge's verdict: a failed command can be part of good work.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime
import json
import math
from pathlib import Path
import random
import re

from switchit.contracts import fingerprint
from switchit.storage import atomic_write_json
from switchit.workflow_discovery import tokenize

TAXONOMY_VERSION = 1
MAX_GROUPS = 16
SAMPLE = 600
USER_TURNS = 3
IDLE_GAP = 600  # seconds between steps after which the rest is idle, not work
WEIGHTS = {"w": 1.0, "t": 0.7, "x": 0.4}  # words, tools, file types
_TAGGED = re.compile(r"<([a-zA-Z][\w-]*)[^>]*>.*?</\1>", re.S)
_EXTENSION = re.compile(r"\.(py|ipynb|js|jsx|ts|tsx|go|rs|java|kt|swift|rb|php|c|cc|cpp|h|cs|sql|md|json|ya?ml"
                        r"|toml|html|css|scss|sh|tf|txt|csv)\b", re.I)


# Agents name the same action differently (exec_command, Bash, shell; apply_patch, Edit):
# one shared name per action, so tools say what was done rather than which agent did it.
ACTIONS = (
    ("mcp", r"^mcp__"),
    ("web", r"web|fetch|browse|url"),
    ("agents", r"agent|subagent|send_message|followup_task|^task$"),
    ("ask", r"request_user_input|ask_?user|askuserquestion|question"),
    ("plan", r"todo|plan"),
    ("wait", r"^(sleep|wait)"),
    ("edit", r"edit|write(?!_stdin)|patch|str_replace|create_file|notebook"),
    ("search", r"grep|glob|search|find|list_dir|^ls$|ripgrep"),
    ("read", r"read|view|^cat$|^open"),
    ("shell", r"exec|shell|bash|terminal|command|stdin|^js$|^python|run"),
)


def _tool_name(name: str) -> str:
    name = (name or "").lower()
    name = name.split(".", 1)[1] if name.startswith("functions.") else name
    return next((action for action, pattern in ACTIONS if re.search(pattern, name)), name)


def features(trajectory: dict) -> dict:
    """The words, tools and file types of one trajectory, as feature counts."""
    counts = Counter()
    asked = [s["text"] for s in trajectory["steps"] if s["role"] == "user"][:USER_TURNS]
    for text in asked:
        for token in tokenize(_TAGGED.sub(" ", text)[:4000]):
            counts["w:" + token] += 1
    for step in trajectory["steps"]:
        for call in step.get("tool_calls") or []:
            counts["t:" + _tool_name(call.get("name"))] += 1
            arguments = call.get("arguments")
            text = arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False)
            for extension in _EXTENSION.findall(text[:2000]):
                counts["x:" + extension.lower().replace("yml", "yaml")] += 1
    return dict(counts)


def _vectors(feature_maps: list) -> list:
    """TF-IDF per feature kind, each kind normalised then weighted, the whole normalised."""
    frequency = Counter(feature for features_ in feature_maps for feature in features_)
    total = len(feature_maps)
    vectors = []
    for features_ in feature_maps:
        parts = defaultdict(dict)
        for feature, count in features_.items():
            if frequency[feature] < 2:  # seen once: cannot make a group
                continue
            idf = math.log((1 + total) / (1 + frequency[feature])) + 1.0
            parts[feature[0]][feature] = (1.0 + math.log(count)) * idf
        vector = {}
        for kind, part in parts.items():
            norm = math.sqrt(sum(v * v for v in part.values()))
            for feature, value in part.items():
                vector[feature] = WEIGHTS[kind] * value / norm
        norm = math.sqrt(sum(v * v for v in vector.values()))
        vectors.append({f: v / norm for f, v in vector.items()} if norm else {})
    return vectors


def _cosine(a: dict, b: dict) -> float:
    if len(b) < len(a):
        a, b = b, a
    return sum(value * b.get(feature, 0.0) for feature, value in a.items())


def _centroid(vectors: list) -> dict:
    summed = defaultdict(float)
    for vector in vectors:
        for feature, value in vector.items():
            summed[feature] += value
    norm = math.sqrt(sum(v * v for v in summed.values()))
    return {f: v / norm for f, v in summed.items()} if norm else {}


def _kmeans(vectors: list, k: int, seed: str, tries: int = 4) -> list:
    """The tightest of a few k-means runs (most total similarity to the group centres)."""
    best, best_fit = None, None
    for attempt in range(tries):
        assignment = _kmeans_once(vectors, k, f"{seed}:{attempt}")
        members = defaultdict(list)
        for vector, group in zip(vectors, assignment):
            members[group].append(vector)
        centres = {g: _centroid(m) for g, m in members.items()}
        fit = sum(_cosine(v, centres[g]) for v, g in zip(vectors, assignment))
        if best_fit is None or fit > best_fit + 1e-9:
            best, best_fit = assignment, fit
    return best


def _kmeans_once(vectors: list, k: int, seed: str, rounds: int = 25) -> list:
    """Spherical k-means with k-means++ seeding; returns a group index per vector."""
    rng = random.Random(fingerprint([seed, k, len(vectors)]))
    centers = [vectors[rng.randrange(len(vectors))]]
    while len(centers) < k:
        weights = [1.0 - max(_cosine(v, c) for c in centers) for v in vectors]
        if sum(weights) <= 0:
            break
        centers.append(vectors[rng.choices(range(len(vectors)), weights=weights)[0]])
    assignment = None
    for _ in range(rounds):
        new = [max(range(len(centers)), key=lambda c: (_cosine(v, centers[c]), -c)) for v in vectors]
        if new == assignment:
            break
        assignment = new
        members = defaultdict(list)
        for vector, group in zip(vectors, assignment):
            members[group].append(vector)
        centers = [_centroid(members[g]) if members[g] else centers[g] for g in range(len(centers))]
    return assignment


def _silhouette(similarity: list, assignment: list) -> float:
    groups = defaultdict(list)
    for index, group in enumerate(assignment):
        groups[group].append(index)
    if len(groups) < 2:
        return -1.0
    scores = []
    for index, group in enumerate(assignment):
        own = [j for j in groups[group] if j != index]
        if not own:
            scores.append(0.0)
            continue
        inside = sum(1 - similarity[index][j] for j in own) / len(own)
        outside = min(sum(1 - similarity[index][j] for j in members) / len(members)
                      for other, members in groups.items() if other != group)
        scores.append((outside - inside) / max(inside, outside) if max(inside, outside) else 0.0)
    return sum(scores) / len(scores)


def choose_k(vectors: list, seed: str) -> int:
    """The group count with the best silhouette on a fixed sample.

    Work sessions rarely separate cleanly, so silhouette alone drifts to two
    groups that say little; counts are searched around sqrt(n/2), the usual
    rule of thumb, from half of it to twice it."""
    if len(vectors) < 8:
        return 1
    order = sorted(range(len(vectors)), key=lambda i: fingerprint([seed, i]))[:SAMPLE]
    sample = [vectors[i] for i in order]
    similarity = [[_cosine(a, b) for b in sample] for a in sample]
    middle = math.sqrt(len(vectors) / 2)
    low, high = max(2, round(middle / 2)), min(MAX_GROUPS, round(middle * 2), len(sample) // 4)
    best, best_score = 1, -1.0
    for k in range(low, max(low, high) + 1):
        score = _silhouette(similarity, _kmeans(sample, k, seed))
        if score > best_score + 1e-9:
            best, best_score = k, score
    return best


def _display(feature: str) -> str:
    kind, value = feature.split(":", 1)
    return "." + value if kind == "x" else value


def _terms(vectors: list, overall: dict, count: int = 3) -> list:
    centre = _centroid(vectors)
    lift = sorted(((value - overall.get(f, 0.0), f) for f, value in centre.items()), key=lambda p: (-p[0], p[1]))
    return [f for gain, f in lift[:count] if gain > 0]


def build(trajectories: list, seed: str = "switchit", previous: dict = None) -> dict:
    """Group trajectories (each needs `steps`, or a precomputed `features`) into a named taxonomy."""
    ordered = sorted(trajectories, key=lambda t: t["trajectory_id"])
    vectors = _vectors([t["features"] if "features" in t else features(t) for t in ordered])
    if not ordered:
        return {"taxonomy_version": TAXONOMY_VERSION, "seed": seed, "groups": [], "notes": []}
    k = choose_k(vectors, seed)
    assignment = _kmeans(vectors, k, seed) if k > 1 else [0] * len(ordered)
    # Fold groups too small to stand alone into the nearest larger one.
    smallest = max(3, len(ordered) // 100)
    members = defaultdict(list)
    for index, group in enumerate(assignment):
        members[group].append(index)
    large = [g for g, m in members.items() if len(m) >= smallest] or [max(members, key=lambda g: len(members[g]))]
    centres = {g: _centroid([vectors[i] for i in members[g]]) for g in large}
    for group in [g for g in members if g not in large]:
        for index in members.pop(group):
            target = max(large, key=lambda g: (_cosine(vectors[index], centres[g]), -g))
            members[target].append(index)
    overall = _centroid(vectors)
    groups = []
    for group in sorted(members, key=lambda g: (-len(members[g]), min(members[g]))):
        indexes = sorted(members[group])
        terms = _terms([vectors[i] for i in indexes], overall)
        name = " + ".join(_display(f) for f in terms) or "general"
        tools = Counter(f for i in indexes for f in vectors[i] if f.startswith("t:"))
        groups.append({
            "group_id": "g" + fingerprint(sorted(ordered[i]["trajectory_id"] for i in indexes))[:8],
            "name": name,
            "auto_name": name,
            "terms": [_display(f) for f in terms],
            "size": len(indexes),
            "agents": dict(sorted(Counter(ordered[i]["agent"] for i in indexes).items())),
            "top_tools": [_display(f) for f, _ in tools.most_common(5)],
            "trajectory_ids": [ordered[i]["trajectory_id"] for i in indexes],
        })
    seen = Counter()
    for group in groups:  # distinct automatic names, so categories do not merge by accident
        seen[group["auto_name"]] += 1
        if seen[group["auto_name"]] > 1:
            group["name"] = group["auto_name"] = f"{group['auto_name']} ({seen[group['auto_name']]})"
    taxonomy = {"taxonomy_version": TAXONOMY_VERSION, "seed": seed, "groups": groups,
                "notes": ["Rename a group by editing its name; the name is kept on the next run. "
                          "Give two groups the same name to make them one category."]}
    return keep_names(taxonomy, previous)


def keep_names(taxonomy: dict, previous: dict = None) -> dict:
    """Carry names a reviewer gave in an earlier taxonomy to the new group with the most shared members."""
    renamed = [g for g in (previous or {}).get("groups", []) if g.get("name") and g.get("name") != g.get("auto_name")]
    for old in renamed:
        old_ids = set(old.get("trajectory_ids") or [])
        best, best_overlap = None, 0.0
        for group in taxonomy["groups"]:
            ids = set(group["trajectory_ids"])
            overlap = len(ids & old_ids) / len(ids | old_ids) if ids | old_ids else 0.0
            if overlap > best_overlap:
                best, best_overlap = group, overlap
        if best is not None and best_overlap >= 0.3:
            best["name"] = old["name"]
    return taxonomy


def categories(taxonomy: dict) -> dict:
    """Each trajectory's category: the name of its group."""
    return {tid: group["name"] for group in taxonomy["groups"] for tid in group["trajectory_ids"]}


def load(path):
    path = Path(path)
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as stream:
        return json.load(stream)


def save(taxonomy: dict, path) -> None:
    atomic_write_json(path, taxonomy)


# --- What each category's work cost and how it went --------------------------------------------

_TOOL_FAILED = re.compile(
    r"^\s*error\b|<tool_use_error>|traceback \(most recent call last\)|command not found"
    r"|no such file or directory|(exit code|exited with code|exit_code\"?)\s*[:=]?\s*[1-9]", re.I)


def _seconds(value):
    if isinstance(value, (int, float)):
        return value / 1000 if value > 1e12 else float(value)
    if isinstance(value, str) and value:
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return None
    return None


def measures(trajectory: dict) -> dict:
    """Cost and outcome signals of one trajectory, from its steps."""
    steps = trajectory["steps"]
    tokens = defaultdict(lambda: [0, 0])
    replies = Counter()
    unknown_usage = 0
    for step in steps:
        if step["role"] != "assistant" or "model" not in step or step.get("synthetic"):
            continue
        replies[step["model"]] += 1
        usage = step.get("usage") or {}
        if usage.get("input_tokens") is None and usage.get("output_tokens") is None:
            unknown_usage += 1
            continue
        tokens[step["model"]][0] += usage.get("input_tokens") or 0
        tokens[step["model"]][1] += usage.get("output_tokens") or 0
    tool_steps = [s for s in steps if s["role"] == "tool"]
    called = {c.get("id") for s in steps for c in (s.get("tool_calls") or []) if c.get("id")}
    answered = {s.get("tool_call_id") for s in tool_steps}
    times = sorted(t for t in (_seconds(s.get("timestamp")) for s in steps) if t is not None)
    # Active time: a gap longer than IDLE_GAP is someone away, not work, and counts as IDLE_GAP.
    active = sum(min(later - earlier, IDLE_GAP) for earlier, later in zip(times, times[1:]))
    last = steps[-1] if steps else {}
    return {
        "model": min(replies, key=lambda m: (-replies[m], m)) if replies else None,
        "tokens": {model: list(pair) for model, pair in sorted(tokens.items())},
        "replies_without_usage": unknown_usage,
        "seconds": round(active, 1) if len(times) > 1 else None,
        "finished": last.get("role") == "assistant" and bool(last.get("text")) and not last.get("error"),
        "model_errors": sum(1 for s in steps if s["role"] == "assistant" and s.get("error")),
        "tool_results": len(tool_steps),
        "tool_failures": sum(1 for s in tool_steps if _TOOL_FAILED.search(s["text"][:400])),
        "unanswered_tool_calls": len(called - answered),
        "follow_ups": max(0, sum(s["role"] == "user" for s in steps) - 1),
    }


def _price(model, prices):
    if not prices or not model:
        return None
    if model in prices:
        return prices[model]
    matches = [name for name in prices if model.startswith(name)]
    return prices[max(matches, key=len)] if matches else None


def _cost(found: dict, prices):
    """Dollars for one trajectory when every model it used has a price, else None."""
    if not prices or not found["tokens"]:
        return None
    total = 0.0
    for model, (tokens_in, tokens_out) in found["tokens"].items():
        price = _price(model, prices)
        if price is None:
            return None
        total += tokens_in / 1e6 * price.get("input", 0) + tokens_out / 1e6 * price.get("output", 0)
    return total


def _median(values):
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    middle = len(values) // 2
    return values[middle] if len(values) % 2 else (values[middle - 1] + values[middle]) / 2


def _rate(part, whole):
    return round(part / whole, 3) if whole else None


def _roll_up(found: list, prices) -> dict:
    tokens = [sum(i + o for i, o in f["tokens"].values()) if f["tokens"] else None for f in found]
    costs = [_cost(f, prices) for f in found]
    tool_results = sum(f["tool_results"] for f in found)
    entry = {
        "trajectories": len(found),
        "median_tokens": _median(tokens),
        "total_tokens": sum(t for t in tokens if t is not None),
        "trajectories_without_usage": sum(t is None for t in tokens),
        "median_seconds": _median(f["seconds"] for f in found),
        "finished_rate": _rate(sum(f["finished"] for f in found), len(found)),
        "model_error_rate": _rate(sum(f["model_errors"] > 0 for f in found), len(found)),
        "tool_failure_rate": _rate(sum(f["tool_failures"] for f in found), tool_results),
        "unanswered_tool_calls": sum(f["unanswered_tool_calls"] for f in found),
        "mean_follow_ups": round(sum(f["follow_ups"] for f in found) / len(found), 2) if found else None,
    }
    if prices:
        priced = [c for c in costs if c is not None]
        entry["median_cost_usd"] = round(_median(priced), 4) if priced else None
        entry["total_cost_usd"] = round(sum(priced), 2)
        entry["trajectories_without_price"] = len(costs) - len(priced)
    return entry


def profile(summaries: list, found_categories: dict, prices: dict = None) -> dict:
    """Per category, overall and per main model: what the work cost and how it went.

    `summaries` carry `measures`; `found_categories` maps trajectory ids to categories."""
    by_category = defaultdict(list)
    for summary in summaries:
        category = found_categories.get(summary["trajectory_id"])
        if category is not None and "measures" in summary:
            by_category[category].append(summary["measures"])
    result = {}
    for category in sorted(by_category, key=lambda c: (-len(by_category[c]), c)):
        found = by_category[category]
        entry = _roll_up(found, prices)
        by_model = defaultdict(list)
        for item in found:
            by_model[item["model"] or "unknown"].append(item)
        entry["by_model"] = {model: _roll_up(items, prices)
                             for model, items in sorted(by_model.items(), key=lambda p: (-len(p[1]), p[0]))}
        result[category] = entry
    return result
