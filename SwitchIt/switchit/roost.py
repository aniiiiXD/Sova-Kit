"""Roost: a taxonomy of trajectories found in the data itself, not a fixed list.

Each trajectory is described by what was asked (words of its first user turns,
with tagged context blocks such as <environment_context> removed), the tools it
called, and the file types those calls touched. Similar trajectories are
grouped with spherical k-means; the number of groups is chosen by silhouette on
a sample, and each group is named after the features that set it apart.

Everything is local and deterministic for a given seed. Groups are review aids:
rename one in taxonomy.json and the name is kept on the next run (matched by
overlapping members); give two groups the same name to merge them.

A live request is sorted into one of these categories: `build` saves each
group's centre and the idf it used, and `Classifier` compares a request's words,
tools and file types with those centres. It answers `None` with a reason when the
request matches nothing well or two categories equally, so the caller can keep the
original model.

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
CLASSIFIER_VERSION = 1
CENTRE_FEATURES = 300
CLASSIFY_TEXT_CAP = 20_000
CLASSIFY_TOOL_CALLS = 50
MIN_SIMILARITY = 0.2
MIN_MARGIN = 0.05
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


def _idf(feature_maps: list) -> dict:
    """Inverse document frequency of every feature seen in at least two trajectories.

    A feature seen once cannot make a group, so it is left out of every vector."""
    frequency = Counter(feature for features_ in feature_maps for feature in features_)
    total = len(feature_maps)
    return {feature: math.log((1 + total) / (1 + seen)) + 1.0 for feature, seen in frequency.items() if seen >= 2}


def _vector(features_: dict, idf: dict) -> dict:
    """TF-IDF per feature kind, each kind normalised then weighted, the whole normalised.

    Features without an idf are skipped; shared by grouping and by sorting a live request."""
    parts = defaultdict(dict)
    for feature, count in features_.items():
        weight = idf.get(feature)
        if weight is None:
            continue
        parts[feature[0]][feature] = (1.0 + math.log(count)) * weight
    vector = {}
    for kind, part in parts.items():
        norm = math.sqrt(sum(v * v for v in part.values()))
        for feature, value in part.items():
            vector[feature] = WEIGHTS[kind] * value / norm
    norm = math.sqrt(sum(v * v for v in vector.values()))
    return {f: v / norm for f, v in vector.items()} if norm else {}


def _vectors(feature_maps: list) -> list:
    """Each trajectory's vector, with the idf of the whole set."""
    idf = _idf(feature_maps)
    return [_vector(features_, idf) for features_ in feature_maps]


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
    feature_maps = [t["features"] if "features" in t else features(t) for t in ordered]
    idf = _idf(feature_maps)
    vectors = [_vector(features_, idf) for features_ in feature_maps]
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
    groups, centres = [], {}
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
        centres[groups[-1]["group_id"]] = _centre([vectors[i] for i in indexes])
    seen = Counter()
    for group in groups:  # distinct automatic names, so categories do not merge by accident
        seen[group["auto_name"]] += 1
        if seen[group["auto_name"]] > 1:
            group["name"] = group["auto_name"] = f"{group['auto_name']} ({seen[group['auto_name']]})"
    taxonomy = {"taxonomy_version": TAXONOMY_VERSION, "seed": seed, "groups": groups,
                "classifier": _classifier_block(len(ordered), idf, centres),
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


# --- Sorting a live request into a category ----------------------------------------------------

def _centre(vectors: list) -> dict:
    """A group's centroid cut to its CENTRE_FEATURES heaviest features, normalised again, rounded.

    The cut keeps the saved taxonomy small and the per-request comparison quick."""
    heaviest = sorted(_centroid(vectors).items(), key=lambda p: (-p[1], p[0]))[:CENTRE_FEATURES]
    norm = math.sqrt(sum(v * v for _, v in heaviest))
    return {f: round(v / norm, 5) for f, v in heaviest} if norm else {}


def _classifier_block(documents: int, idf: dict, centres: dict) -> dict:
    """What `Classifier` needs to sort a live request, saved with the taxonomy.

    Centres are keyed by group id, so a name edited by hand needs no rebuild."""
    return {
        "classifier_version": CLASSIFIER_VERSION,
        "documents": documents,
        "min_similarity": MIN_SIMILARITY,
        "min_margin": MIN_MARGIN,
        "idf": {feature: round(value, 5) for feature, value in sorted(idf.items())},
        "centres": centres,
    }


def _clipped(value, limit: int = 2000):
    """`value` with long strings and lists cut so its JSON starts with the same `limit` characters.

    Tool arguments can hold whole files; only their start is read for file types."""
    if isinstance(value, str):
        return value[:limit]
    if isinstance(value, (list, tuple)):
        return [_clipped(item, limit) for item in value[:limit]]
    if isinstance(value, dict):
        return {key: _clipped(item, limit) for key, item in list(value.items())[:limit]}
    return value


def _argument_text(arguments) -> str:
    if isinstance(arguments, str):
        return arguments[:2000]
    try:
        return json.dumps(_clipped(arguments), ensure_ascii=False, default=str)[:2000]
    except (TypeError, ValueError, RecursionError):
        return ""


def _message_text(content) -> str:
    """Text of a message's content: a string, or the joined `text` of a list of blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [block if isinstance(block, str) else block.get("text") if isinstance(block, dict) else None
                 for block in content]
        return "\n".join(part for part in parts if isinstance(part, str) and part)
    if isinstance(content, dict) and isinstance(content.get("text"), str):
        return content["text"]
    return ""


def request_features(messages: list) -> dict:
    """The words, tools and file types of a live request, read the way `features` reads a trajectory.

    Takes canonical messages (role, content, tool_calls on assistant messages).
    Text and tool calls are capped so a long session costs no more than a short
    one; anything unusable is skipped."""
    counts = Counter()
    asked = calls = 0
    for message in messages if isinstance(messages, (list, tuple)) else ():
        if asked >= USER_TURNS and calls >= CLASSIFY_TOOL_CALLS:
            break
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        if role == "user" and asked < USER_TURNS:
            text = _message_text(message.get("content"))
            if text:
                asked += 1
                for token in tokenize(_TAGGED.sub(" ", text[:CLASSIFY_TEXT_CAP])[:4000]):
                    counts["w:" + token] += 1
        elif role == "assistant" and isinstance(message.get("tool_calls"), (list, tuple)):
            for call in message["tool_calls"]:
                if calls >= CLASSIFY_TOOL_CALLS:
                    break
                if not isinstance(call, dict):
                    continue
                calls += 1
                name = call.get("name")
                counts["t:" + _tool_name(name if isinstance(name, str) else None)] += 1
                for extension in _EXTENSION.findall(_argument_text(call.get("arguments"))):
                    counts["x:" + extension.lower().replace("yml", "yaml")] += 1
    return dict(counts)


def _number(value, default: float) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return default


def _floats(mapping) -> dict:
    """The entries of a feature map whose kind is known and whose value is a finite number."""
    if not isinstance(mapping, dict):
        return {}
    return {feature: float(value) for feature, value in mapping.items()
            if isinstance(feature, str) and feature[:1] in WEIGHTS and feature[1:2] == ":"
            and isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)}


def _unsorted(reason: str, confidence: float = 0.0, margin: float = 0.0, runner_up=None) -> dict:
    return {"category": None, "confidence": confidence, "margin": margin, "runner_up": runner_up, "reason": reason}


class Classifier:
    """Sorts live requests into the categories of one taxonomy.

    Built once per taxonomy: it reads the saved classifier block, takes each
    centre's category name from `groups` (so a renamed or merged group works
    without a rebuild) and precomputes each centre's squared weight per feature
    kind. `classify` only reads, so it is safe to call from several threads."""

    def __init__(self, taxonomy: dict):
        self.ready = False
        self.categories = []
        self.min_similarity, self.min_margin = MIN_SIMILARITY, MIN_MARGIN
        self._idf = {}
        self._centres = {}
        try:
            self._read(taxonomy)
        except Exception:  # an unusable taxonomy sorts nothing rather than stopping the proxy
            self.ready, self.categories, self._idf, self._centres = False, [], {}, {}

    def _read(self, taxonomy: dict) -> None:
        block = taxonomy.get("classifier") if isinstance(taxonomy, dict) else None
        if not isinstance(block, dict):
            return
        self.min_similarity = _number(block.get("min_similarity"), MIN_SIMILARITY)
        self.min_margin = _number(block.get("min_margin"), MIN_MARGIN)
        groups = taxonomy.get("groups")
        names = {group["group_id"]: group.get("name") for group in groups
                 if isinstance(group, dict) and isinstance(group.get("group_id"), str)} if isinstance(groups, list) else {}
        centres = block.get("centres") if isinstance(block.get("centres"), dict) else {}
        by_category = defaultdict(list)
        for group_id, raw in sorted(centres.items(), key=lambda p: str(p[0])):
            centre, name = _floats(raw), names.get(group_id)
            if not centre or not isinstance(name, str) or not name:
                continue
            squares = defaultdict(float)
            for feature, value in centre.items():
                squares[feature[0]] += value * value
            by_category[name].append((centre, dict(squares)))
        self._idf = {feature: value for feature, value in _floats(block.get("idf")).items() if value > 0}
        self._centres = dict(by_category)
        self.categories = sorted(self._centres)
        self.ready = bool(self._centres)

    def _similarity(self, vector: dict, kinds: set, centre: dict, squares: dict) -> float:
        """Cosine with the centre restricted to the feature kinds the request has."""
        weight = sum(squares.get(kind, 0.0) for kind in kinds)
        if weight <= 0:
            return 0.0
        return sum(value * centre.get(feature, 0.0) for feature, value in vector.items()) / math.sqrt(weight)

    def classify(self, messages: list) -> dict:
        """The category of a live request, with confidence, margin and runner-up; `None` when unsure."""
        if not self.ready:
            return _unsorted("no_classifier")
        try:
            return self._sort(messages)
        except Exception:  # odd messages are unknown features, never an error in the proxy
            return _unsorted("no_known_features")

    def _sort(self, messages: list) -> dict:
        vector = _vector(request_features(messages), self._idf)
        if not vector:
            return _unsorted("no_known_features")
        kinds = {feature[0] for feature in vector}
        scores = {name: max(self._similarity(vector, kinds, centre, squares) for centre, squares in centres)
                  for name, centres in self._centres.items()}
        ranked = sorted(scores.items(), key=lambda p: (-p[1], p[0]))
        best = min(1.0, max(0.0, ranked[0][1]))
        second = min(1.0, max(0.0, ranked[1][1])) if len(ranked) > 1 else 0.0
        confidence, margin = round(best, 4), round(best - second, 4)
        runner_up = ranked[1][0] if len(ranked) > 1 else None
        if confidence < self.min_similarity:
            return _unsorted("low_similarity", confidence, margin, runner_up)
        if len(ranked) > 1 and margin < self.min_margin:
            return _unsorted("ambiguous", confidence, margin, runner_up)
        return {"category": ranked[0][0], "confidence": confidence, "margin": margin,
                "runner_up": runner_up, "reason": "matched"}


def classify(messages: list, taxonomy: dict) -> dict:
    """`Classifier(taxonomy).classify(messages)`, for one-off use; build a `Classifier` to sort many."""
    return Classifier(taxonomy).classify(messages)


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
