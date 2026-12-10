"""Grading: how to tell whether trajectories, clans and retraining are any good.

The method is written in docs/testing-methodology.md; this module is the part
that runs offline, with the standard library only.

`grading clans` has two modes. With `--planted` it builds a deterministic corpus
of five kinds of coding work (distinct words, actions and file types, plus
noise, near-duplicate retries and forked sessions), runs the real pipeline
(trajectories, Roost, the split, the classifier) and scores what comes back
against the kinds that were planted. Without it, it reads a store in
`--state-dir` and reports only what needs no answer key: counts and scores,
never content, names or ids.

`grading retrain` compares two per-case result files, one from the base model
and one from the candidate, on the same cases. It reports repaired and
regressed cases, a paired bootstrap interval for the difference, the exact
McNemar p-value, and a gate verdict with reasons.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import sys

from switchit import roost, storage
from switchit.contracts import fingerprint
from switchit.normalization import make_call
from switchit.trajectories import build_trajectories, build_trajectory, segregate, unusable_reason
from switchit.workflow_discovery import tokenize

GRADING_VERSION = 1
MIN_HELD_BACK = 30  # fewer held-back requests than this say little about a classifier
NEAR_DUPLICATE = 0.8  # token overlap (Jaccard) of opening requests above which two are the same ask

# --- The planted corpus --------------------------------------------------------------------------

# Five kinds of work. Each has its own words, its own mix of actions and its own file types, with
# some overlap on purpose (python shows up in tests and data; shell in nearly all).
KINDS = {
    "tests": {
        "words": ("pytest", "failing", "assertion", "fixture", "parser", "unittest", "coverage", "traceback",
                  "mock", "flaky", "regression", "suite"),
        "verbs": ("Fix", "Debug", "Stabilise", "Investigate"),
        "plan": ("shell", "read", "edit", "shell"),
        "files": (".py",),
        "commands": ("pytest tests/test_{w}.py -x", "python -m unittest {w}", "pytest -k {w} --maxfail=1"),
    },
    "docs": {
        "words": ("readme", "documentation", "tutorial", "changelog", "section", "docstring", "guide",
                  "wording", "typo", "heading", "install", "overview"),
        "verbs": ("Write", "Rewrite", "Proofread", "Extend"),
        "plan": ("read", "edit", "web", "edit"),
        "files": (".md", ".txt"),
        "commands": ("cat docs/{w}.md", "grep -n {w} README.md"),
    },
    "deploy": {
        "words": ("deploy", "railway", "terraform", "kubernetes", "staging", "rollback", "pipeline",
                  "container", "healthcheck", "secrets", "release", "cluster"),
        "verbs": ("Deploy", "Roll back", "Provision", "Promote"),
        "plan": ("shell", "edit", "mcp", "shell"),
        "files": (".yaml", ".tf", ".sh"),
        "commands": ("railway up --service {w}", "terraform plan -target={w}", "kubectl rollout status {w}"),
    },
    "frontend": {
        "words": ("component", "react", "button", "layout", "stylesheet", "responsive", "modal", "tailwind",
                  "render", "hover", "sidebar", "navbar"),
        "verbs": ("Build", "Restyle", "Polish", "Add"),
        "plan": ("search", "read", "edit", "shell"),
        "files": (".tsx", ".css", ".html"),
        "commands": ("npm run build -- {w}", "npx vite --open {w}", "npm test -- {w}"),
    },
    "data": {
        "words": ("migration", "sqlite", "query", "schema", "index", "postgres", "csv", "pandas", "join",
                  "table", "column", "backfill"),
        "verbs": ("Write", "Optimise", "Migrate", "Backfill"),
        "plan": ("shell", "read", "search", "edit"),
        "files": (".sql", ".csv", ".py"),
        "commands": ("sqlite3 app.db '.schema {w}'", "psql -c 'explain {w}'", "python load_{w}.py"),
    },
}

# What a kind adds when it did not exist in the corpus the taxonomy was built from (drift).
NEW_KIND = {
    "words": ("audit", "vulnerability", "cve", "dependency", "scanner", "exploit", "sanitise", "advisory",
              "credential", "leak", "threat", "hardening"),
    "verbs": ("Audit", "Harden", "Triage", "Patch"),
    "plan": ("web", "read", "edit", "shell"),
    "files": (".lock", ".toml", ".json"),
    "commands": ("pip-audit --fix {w}", "npm audit --json {w}"),
}

GENERIC = ("project", "code", "issue", "update", "change", "thing", "module", "repo", "check", "latest")

# The same action goes by a different tool name in each agent; Roost maps both to one action.
TOOL_NAMES = {
    "claude-code": {"shell": "Bash", "read": "Read", "edit": "Edit", "search": "Grep", "web": "WebFetch",
                    "mcp": "mcp__railway__deploy"},
    "codex": {"shell": "exec_command", "read": "read_file", "edit": "apply_patch", "search": "grep_files",
              "web": "web_search", "mcp": "mcp__railway__deploy"},
}
REQUEST_FORMS = (
    "{verb} the {a} {b} in the {c} {d}",
    "{verb} {a} and {b}: the {c} {d} is wrong again",
    "{verb} our {a} {b}, then check the {c} {d} too",
)


def _stamp(seed: int, trace_index: int, step: int) -> str:
    base = 1_700_000_000 + seed * 100_000 + trace_index * 600 + step * 7
    return datetime.fromtimestamp(base, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _request(rng: random.Random, kind: dict, other_words: tuple, noise: float, vague: bool) -> str:
    if vague:
        words = [rng.choice(GENERIC) for _ in range(4)]
    else:
        words = [rng.choice(other_words if rng.random() < noise else kind["words"]) for _ in range(4)]
    return rng.choice(REQUEST_FORMS).format(verb=rng.choice(kind["verbs"]), a=words[0], b=words[1],
                                            c=words[2], d=words[3])


def _rounds(rng: random.Random, kind: dict, other_files: tuple, noise: float) -> list:
    """The (action, argument) rounds of one session: the kind's plan, trimmed, with an odd stray round."""
    plan = list(kind["plan"])
    if rng.random() < 0.5:
        plan.pop(rng.randrange(len(plan)))
    rounds = []
    for action in plan:
        extension = rng.choice(other_files if rng.random() < noise else kind["files"])
        word = rng.choice(kind["words"])
        if action == "shell":
            argument = rng.choice(kind["commands"]).format(w=word)
        elif action == "web":
            argument = f"https://example.org/{word}"
        elif action == "mcp":
            argument = f"service {word}"
        elif action == "search":
            argument = f"{word} src/{word}{extension}"
        else:
            argument = f"src/{word}{extension}"
        rounds.append((action, argument))
    if rng.random() < 0.2:
        rounds.insert(rng.randrange(len(rounds) + 1), ("read", f"notes/{rng.choice(GENERIC)}.md"))
    return rounds


def _session_calls(trace: str, session: str, agent: str, request: str, rounds: list, seed: int, number: int,
                   follow_up: str = None) -> list:
    """The calls a coding agent logs for one trace: the user turn, then reply, tool call and result per round."""
    names = TOOL_NAMES[agent]
    calls, index = [], 0

    def add(model, messages, response=None, usage=None):
        nonlocal index
        raw = {"trace_id": trace, "call_id": f"{trace}:{index}", "call_index": index, "model": model,
               "session_id": session, "request": {"messages": messages}, "response": response, "usage": usage,
               "timestamp": _stamp(seed, number, index)}
        calls.append(make_call(raw, "agents", "planted"))
        index += 1

    add("user-turn", [{"role": "user", "content": request}])
    for step, (action, argument) in enumerate(rounds):
        key = "cmd" if agent == "codex" else "command" if action == "shell" else "file_path"
        call = {"id": f"{trace}-t{step}", "name": names[action], "arguments": {key: argument}}
        add("planted-model", [], {"text": f"Step {step}.", "tool_calls": [call]},
            {"input_tokens": 100 + 10 * step, "output_tokens": 20})
        add("tool-result", [{"role": "tool", "name": names[action], "tool_call_id": call["id"],
                             "content": "ok"}])
    if follow_up:
        add("user-turn", [{"role": "user", "content": follow_up}])
    add("planted-model", [], {"text": "Done."}, {"input_tokens": 150, "output_tokens": 30})
    return calls


def planted_corpus(seed: int = 0, per_kind: int = 16, noise: float = 0.1, vague: float = 0.05,
                   retries: float = 0.12, forks: float = 0.1, drift: bool = False) -> dict:
    """A deterministic corpus of five kinds of work, as canonical calls, with the answer key.

    `noise` swaps a word or a file type for another kind's; `vague` makes a request out of generic words
    only (the tools still say what was done); `retries` adds a second session with the same ask, half
    of them only differing in case and spacing and half with a polite tail (a near-duplicate);
    `forks` adds a second trace in the same session. With `drift`, the docs kind loses part of its
    vocabulary and a sixth kind (security) appears.

    Returns calls, `truth` (trace id to kind), `expected` (trace id to the roles its trajectory must
    have and the call ids its tool results must answer), `session_of`, `retry_pairs`
    (exact, near) and `kinds`."""
    rng = random.Random(f"planted:{seed}:{drift}")
    kinds = dict(KINDS)
    if drift:
        kinds["docs"] = dict(KINDS["docs"], words=KINDS["docs"]["words"][:4] + NEW_KIND["words"][:4])
        kinds["security"] = NEW_KIND
    calls, truth, expected, session_of = [], {}, {}, {}
    exact_pairs, near_pairs = [], []
    number = 0
    for name in sorted(kinds):
        kind = kinds[name]
        others = tuple(w for other, spec in sorted(kinds.items()) if other != name for w in spec["words"])
        other_files = tuple(f for other, spec in sorted(kinds.items()) if other != name for f in spec["files"])
        count = per_kind if name in KINDS else max(4, per_kind // 2)
        for n in range(count):
            agent = ("claude-code", "codex")[(n + number) % 2]
            session = f"{name}-{n:03d}"
            trace = f"{agent}:{session}"
            request = _request(rng, kind, others, noise, rng.random() < vague)
            rounds = _rounds(rng, kind, other_files, noise)
            emitted = [(trace, session, agent, request, rounds)]
            if rng.random() < retries:
                retry_agent = ("claude-code", "codex")[(n + number + 1) % 2]
                retry_session = f"{name}-{n:03d}-retry"
                if rng.random() < 0.5:
                    changed = "  " + request.upper().replace(" ", "   ") + " "
                    exact_pairs.append((trace, f"{retry_agent}:{retry_session}"))
                else:
                    changed = request + " Thanks."
                    near_pairs.append((trace, f"{retry_agent}:{retry_session}"))
                emitted.append((f"{retry_agent}:{retry_session}", retry_session, retry_agent, changed,
                                _rounds(rng, kind, other_files, noise)))
            if rng.random() < forks:
                emitted.append((f"{agent}:{session}-fork", session, agent,
                                _request(rng, kind, others, noise, False), _rounds(rng, kind, other_files, noise)))
            for item in emitted:
                trace_id, session_id, agent_name, text, plan = item
                number += 1
                calls += _session_calls(trace_id, session_id, agent_name, text, plan, seed, number)
                truth[trace_id] = name
                session_of[trace_id] = session_id
                expected[trace_id] = {
                    "roles": ["user"] + ["assistant", "tool"] * len(plan) + ["assistant"],
                    "call_ids": [f"{trace_id}-t{i}" for i in range(len(plan))],
                    "tool_calls": len(plan),
                }
    # Arrival order must not matter: the corpus comes shuffled.
    rng.shuffle(calls)
    return {"calls": calls, "truth": truth, "expected": expected, "session_of": session_of,
            "retry_pairs": {"exact": exact_pairs, "near": near_pairs}, "kinds": sorted(kinds)}


# --- Metrics (pure functions; the tests hold hand-computed cases) ----------------------------------

def _contingency(left: list, right: list):
    cells = Counter(zip(left, right))
    return cells, Counter(left), Counter(right)


def _pairs(n: int) -> int:
    return n * (n - 1) // 2


def purity(predicted: list, truth: list) -> float:
    """Share of items that sit with the most common true label of their predicted group."""
    if not predicted:
        return 0.0
    cells, _, _ = _contingency(predicted, truth)
    best = defaultdict(int)
    for (group, _), count in cells.items():
        best[group] = max(best[group], count)
    return sum(best.values()) / len(predicted)


def adjusted_rand(predicted: list, truth: list) -> float:
    """Adjusted Rand index: 1 for the same grouping, about 0 for chance, negative for worse than chance."""
    n = len(predicted)
    if n < 2:
        return 1.0
    cells, left, right = _contingency(predicted, truth)
    index = sum(_pairs(c) for c in cells.values())
    left_sum, right_sum = sum(_pairs(c) for c in left.values()), sum(_pairs(c) for c in right.values())
    expected = left_sum * right_sum / _pairs(n)
    top = (left_sum + right_sum) / 2
    if top == expected:  # both sides one group or all singletons: the same grouping by construction
        return 1.0
    return (index - expected) / (top - expected)


def normalized_mutual_info(predicted: list, truth: list) -> float:
    """Mutual information over the mean of the two entropies (arithmetic): 1 same grouping, 0 independent."""
    n = len(predicted)
    if not n:
        return 0.0
    cells, left, right = _contingency(predicted, truth)
    entropy = lambda counts: -sum(c / n * math.log(c / n) for c in counts.values())  # noqa: E731
    h_left, h_right = entropy(left), entropy(right)
    information = sum(c / n * math.log(c * n / (left[a] * right[b])) for (a, b), c in cells.items())
    if h_left == 0 and h_right == 0:
        return 1.0
    mean = (h_left + h_right) / 2
    return max(0.0, min(1.0, information / mean)) if mean else 0.0


def per_clan_scores(predicted: list, truth: list) -> list:
    """For each predicted clan: its size, the true label most of it holds, and that label's precision and recall."""
    cells, groups, labels = _contingency(predicted, truth)
    result = []
    for group in sorted(groups, key=lambda g: (-groups[g], str(g))):
        in_group = {label: cells[(group, label)] for label in labels if cells.get((group, label))}
        label = min(in_group, key=lambda lab: (-in_group[lab], str(lab)))
        result.append({"clan": group, "size": groups[group], "label": label,
                       "precision": round(in_group[label] / groups[group], 3),
                       "recall": round(in_group[label] / labels[label], 3)})
    return result


def per_label_scores(predicted: list, truth: list) -> dict:
    """For each true label: the clan holding most of it, how pure that clan is, how much of the label it holds,
    and how many clans the label was spread over."""
    cells, groups, labels = _contingency(predicted, truth)
    result = {}
    for label in sorted(labels, key=str):
        holders = {group: cells[(group, label)] for group in groups if cells.get((group, label))}
        group = min(holders, key=lambda g: (-holders[g], str(g)))
        result[label] = {"items": labels[label], "clans": len(holders),
                         "precision": round(holders[group] / groups[group], 3),
                         "recall": round(holders[group] / labels[label], 3)}
    return result


def majority_map(predicted: list, labels: list) -> dict:
    """Each predicted clan's most common label."""
    cells, groups, label_counts = _contingency(predicted, labels)
    result = {}
    for group in groups:
        in_group = {label: cells[(group, label)] for label in label_counts if cells.get((group, label))}
        result[group] = min(in_group, key=lambda lab: (-in_group[lab], str(lab)))
    return result


def _mean(values: list):
    return round(sum(values) / len(values), 4) if values else None


# --- Trajectory correctness --------------------------------------------------------------------------

def check_trajectories(trajectories: list) -> dict:
    """Structural faults in built trajectories; counts only, so it is safe on real data.

    out_of_order: timestamps that go backwards. orphan_results: a tool result whose call id no earlier step
    made. unanswered_calls: tool calls with no result. repeated_steps: the same step twice in a row.
    count_mismatch: counts that disagree with the steps. mixed_sessions: one trace in two sessions."""
    faults = Counter()
    for trajectory in trajectories:
        seen_calls, answered, last = set(), set(), None
        previous_time = None
        for step in trajectory["steps"]:
            moment = roost._seconds(step.get("timestamp"))
            if moment is not None:
                if previous_time is not None and moment < previous_time:
                    faults["out_of_order"] += 1
                previous_time = moment
            for call in step.get("tool_calls") or []:
                if call.get("id"):
                    seen_calls.add(call["id"])
            if step["role"] == "tool":
                if step.get("tool_call_id") not in seen_calls:
                    faults["orphan_results"] += 1
                answered.add(step.get("tool_call_id"))
            key = (step["role"], step.get("text"), json.dumps(step.get("tool_calls"), sort_keys=True, default=str))
            if key == last:
                faults["repeated_steps"] += 1
            last = key
        faults["unanswered_calls"] += len(seen_calls - answered)
        counts = trajectory["counts"]
        steps = trajectory["steps"]
        if (counts["steps"] != len(steps) or counts["tool_results"] != sum(s["role"] == "tool" for s in steps)
                or counts["tool_calls"] != sum(len(s.get("tool_calls") or []) for s in steps)):
            faults["count_mismatch"] += 1
    return {"trajectories": len(trajectories), **{name: faults.get(name, 0) for name in (
        "out_of_order", "orphan_results", "unanswered_calls", "repeated_steps", "count_mismatch")}}


def check_against_key(trajectories: list, planted: dict) -> dict:
    """Each planted trace came out as the steps, call pairing and session it was made with."""
    wrong = Counter()
    by_id = {t["trajectory_id"]: t for t in trajectories}
    wrong["missing"] = sum(trace not in by_id for trace in planted["expected"])
    wrong["unexpected"] = sum(trace not in planted["expected"] for trace in by_id)
    for trace, want in planted["expected"].items():
        found = by_id.get(trace)
        if found is None:
            continue
        if [s["role"] for s in found["steps"]] != want["roles"]:
            wrong["wrong_order"] += 1
        called = [c["id"] for s in found["steps"] for c in (s.get("tool_calls") or [])]
        answered = [s["tool_call_id"] for s in found["steps"] if s["role"] == "tool"]
        follows = all(nxt["role"] != "tool" or nxt.get("tool_call_id") in [c.get("id") for c in (s.get("tool_calls") or [])]
                      for s, nxt in zip(found["steps"], found["steps"][1:]))
        if called != want["call_ids"] or answered != want["call_ids"] or not follows:
            wrong["unpaired_calls"] += 1
        if found["session_id"] != planted["session_of"][trace]:
            wrong["wrong_session"] += 1
    return {"traces": len(planted["expected"]), **{name: wrong.get(name, 0) for name in (
        "missing", "unexpected", "wrong_order", "unpaired_calls", "wrong_session")}}


# --- The split --------------------------------------------------------------------------------------

def _opening_tokens(trajectory: dict) -> frozenset:
    return frozenset(tokenize(trajectory.get("first_request") or ""))


def near_duplicate_pairs(trajectories: list, threshold: float = NEAR_DUPLICATE) -> list:
    """Pairs of trajectories whose opening requests share at least `threshold` of their words.

    Candidates come from each request's rarest words, so a large store costs far less than all pairs."""
    tokens = {t["trajectory_id"]: _opening_tokens(t) for t in trajectories}
    postings = defaultdict(list)
    for tid, words in tokens.items():
        for word in words:
            postings[word].append(tid)
    pairs = set()
    for tid, words in tokens.items():
        if len(words) < 3:
            continue
        rare = sorted(words, key=lambda w: (len(postings[w]), w))[:3]
        for word in rare:
            for other in postings[word][:300]:
                if other == tid or (other, tid) in pairs:
                    continue
                shared = len(words & tokens[other])
                if shared / len(words | tokens[other]) >= threshold:
                    pairs.add((tid, other))
    return sorted(pairs)


def split_leaks(trajectories: list) -> dict:
    """What the train/holdout split shares across its two sides; counts only (see `segregate`)."""
    sides = {t["trajectory_id"]: t["split"] for t in trajectories}
    leaks = {}
    for field in ("session_id", "split_group", "first_request"):
        found = defaultdict(set)
        for t in trajectories:
            value = t.get(field)
            if field == "first_request":
                value = " ".join((value or "").casefold().split())
            if value:
                found[value].add(t["split"])
        leaks[field] = sum(len(s) > 1 for s in found.values())
    near = near_duplicate_pairs(trajectories)
    leaks["near_duplicate_pairs"] = len(near)
    leaks["near_duplicate_pairs_across"] = sum(sides[a] != sides[b] for a, b in near)
    return leaks


# --- Clans ------------------------------------------------------------------------------------------

def _with_features(trajectories: list) -> list:
    """Trajectories carrying their Roost features, so repeated builds do not recompute them."""
    return [dict(t, features=roost.features(t)) for t in trajectories]


def _clans_of(summaries: list, seed: str) -> tuple:
    taxonomy = roost.build(summaries, seed=seed)
    return taxonomy, roost.categories(taxonomy)


def _aligned(first: dict, second: dict, ids: list) -> tuple:
    return [first[i] for i in ids], [second[i] for i in ids]


def _messages(trajectory: dict, first_turn_only: bool = False) -> list:
    """A trajectory's steps as the canonical messages a live request would carry."""
    messages = []
    for step in trajectory["steps"]:
        if step["role"] == "user":
            messages.append({"role": "user", "content": step["text"]})
        elif step["role"] == "assistant" and not first_turn_only:
            messages.append({"role": "assistant", "content": step["text"], "tool_calls": step.get("tool_calls") or []})
        if first_turn_only and messages and step["role"] != "user":
            break
    return messages


def classifier_report(train: list, held_back: list, labels: dict, seed: str) -> dict:
    """Build a taxonomy on `train`, sort `held_back` with its classifier, and score against `labels`.

    Each of the taxonomy's clans takes the most common label of its training members, so a clan stands for a
    label. Accuracy counts an unsure answer as a miss; `answered_accuracy` leaves unsure ones out. Run twice:
    on the whole session so far, and on the first request only (what a router sees before any tool runs)."""
    taxonomy, clans = _clans_of(train, seed)
    clan_label = majority_map([clans[t["trajectory_id"]] for t in train], [labels[t["trajectory_id"]] for t in train])
    classifier = roost.Classifier(taxonomy)
    report = {"train": len(train), "held_back": len(held_back), "clans": len(taxonomy["groups"]),
              "enough_held_back": len(held_back) >= MIN_HELD_BACK}
    for name, first_only in (("whole_session", False), ("first_request", True)):
        outcomes = Counter()
        reasons = Counter()
        confidence = []
        for t in held_back:
            answer = classifier.classify(_messages(t, first_only))
            if answer["category"] is None:
                outcomes["unsure"] += 1
                reasons[answer["reason"]] += 1
                continue
            confidence.append(answer["confidence"])
            right = clan_label.get(answer["category"]) == labels[t["trajectory_id"]]
            outcomes["right" if right else "wrong"] += 1
        total = len(held_back)
        answered = outcomes["right"] + outcomes["wrong"]
        report[name] = {
            "accuracy": round(outcomes["right"] / total, 3) if total else None,
            "answered_accuracy": round(outcomes["right"] / answered, 3) if answered else None,
            "unsure_rate": round(outcomes["unsure"] / total, 3) if total else None,
            "unsure_reasons": dict(sorted(reasons.items())),
            "mean_confidence": _mean(confidence),
        }
    report["_classifier"] = classifier
    report["_clan_label"] = clan_label
    return report


def drift_report(classifier, later: list, known_labels: set = None, label_of: dict = None) -> dict:
    """How a taxonomy copes with later work: the unsure rate, overall and for work whose label it never saw."""
    unsure = Counter()
    seen = Counter()
    for t in later:
        answer = classifier.classify(_messages(t, True))
        novel = known_labels is not None and label_of.get(t["trajectory_id"]) not in known_labels
        seen["novel" if novel else "familiar"] += 1
        if answer["category"] is None:
            unsure["novel" if novel else "familiar"] += 1
    total = sum(seen.values())
    report = {"later": total, "unsure_rate": round(sum(unsure.values()) / total, 3) if total else None}
    if known_labels is not None:
        for name in ("familiar", "novel"):
            report[f"{name}_items"] = seen[name]
            report[f"{name}_unsure_rate"] = round(unsure[name] / seen[name], 3) if seen[name] else None
    return report


def stability_report(summaries: list, full: dict, truth: dict = None, seeds: int = 4, resamples: int = 4,
                     keep: float = 0.8, seed: str = "grading") -> dict:
    """Does Roost find the same clans again? Across seeds on the same data, and on random 80% resamples.

    Agreement is the adjusted Rand index between two groupings of the trajectories both contain."""
    ids = [s["trajectory_id"] for s in summaries]
    runs = {}
    for n in range(seeds):
        _, runs[f"seed {n}"] = _clans_of(summaries, f"{seed}:{n}")
    names = sorted(runs)
    pair_scores = [adjusted_rand(*_aligned(runs[a], runs[b], ids)) for i, a in enumerate(names) for b in names[i + 1:]]
    resampled = []
    for n in range(resamples):
        rng = random.Random(f"{seed}:resample:{n}")
        chosen = sorted(rng.sample(ids, max(2, int(len(ids) * keep))))
        _, clans = _clans_of([s for s in summaries if s["trajectory_id"] in set(chosen)], f"{seed}:r{n}")
        resampled.append(adjusted_rand(*_aligned(clans, full, chosen)))
    result = {"seeds": seeds, "seed_pair_ari_mean": _mean(pair_scores), "seed_pair_ari_min": round(min(pair_scores), 3)
              if pair_scores else None, "resamples": resamples, "keep": keep,
              "resample_ari_mean": _mean(resampled), "resample_ari_min": round(min(resampled), 3) if resampled else None}
    if truth is not None:
        against = [adjusted_rand(*_aligned(runs[name], truth, ids)) for name in names]
        result["ari_vs_truth_by_seed"] = [round(v, 3) for v in against]
    return result


def k_sensitivity(summaries: list, truth: dict, chosen_k: int, ks=(2, 3, 4, 5, 6, 8, 10), seed: str = "grading") -> dict:
    """Quality when the number of clans is forced, beside the number Roost chose.

    The clustering is Roost's own (spherical k-means on the same vectors) without folding small clans."""
    ids = [s["trajectory_id"] for s in summaries]
    vectors = roost._vectors([s["features"] for s in summaries])
    rows = {}
    for k in ks:
        if k >= len(ids):
            continue
        assignment = roost._kmeans(vectors, k, seed)
        predicted = dict(zip(ids, assignment))
        guess, answer = _aligned(predicted, truth, ids)
        rows[k] = {"ari": round(adjusted_rand(guess, answer), 3), "nmi": round(normalized_mutual_info(guess, answer), 3),
                   "purity": round(purity(guess, answer), 3)}
    return {"chosen_k": chosen_k, "forced": rows}


def _signature(kind: str) -> set:
    spec = KINDS.get(kind)
    return set(spec["words"]) | {"." + f.lstrip(".") for f in spec["files"]} if spec else set()


def naming_report(taxonomy: dict, truth: dict) -> dict:
    """Planted only: does a clan's automatic name use a word or file type its kind was planted with?"""
    hits = 0
    rows = []
    for group in taxonomy["groups"]:
        kind = majority_map([0] * len(group["trajectory_ids"]), [truth[t] for t in group["trajectory_ids"]])[0]
        hit = bool(set(group["terms"]) & _signature(kind))
        hits += hit
        rows.append({"kind": kind, "name": group["name"], "uses_planted_signature": hit})
    return {"clans": len(rows), "named_from_signature": hits, "names": rows}


def _timestamp(trajectory: dict):
    for step in trajectory["steps"]:
        moment = roost._seconds(step.get("timestamp"))
        if moment is not None:
            return moment
    return None


def grade_clans(trajectories: list, truth: dict = None, seed: str = "grading", holdout: float = 0.2,
                planted: dict = None, drift: list = None, stability_seeds: int = 4, resamples: int = 4,
                sensitivity: bool = True) -> dict:
    """Run trajectories, Roost, the split and the classifier on `trajectories` and score them.

    `truth` maps trajectory ids to the planted kind; without it the clans of the whole data stand in as labels
    for the classifier check and no answer-key scores are given. `drift` is a later set of trajectories."""
    usable = [t for t in trajectories if not unusable_reason(t)]
    summaries = _with_features(usable)
    taxonomy, clans = _clans_of(summaries, seed)
    ids = [s["trajectory_id"] for s in summaries]
    report = {"grading_version": GRADING_VERSION, "seed": seed,
              "trajectories": {"built": len(trajectories), "usable": len(usable)},
              "trajectory_checks": check_trajectories(trajectories),
              "clans": {"found": len(taxonomy["groups"]), "sizes": sorted((g["size"] for g in taxonomy["groups"]),
                                                                          reverse=True)}}
    if planted is not None:
        report["trajectory_vs_key"] = check_against_key(trajectories, planted)
    if truth is not None:
        guess, answer = _aligned(clans, truth, ids)
        report["recovery"] = {
            "purity": round(purity(guess, answer), 3), "nmi": round(normalized_mutual_info(guess, answer), 3),
            "ari": round(adjusted_rand(guess, answer), 3), "kinds": len(set(answer)),
            "per_kind": per_label_scores(guess, answer), "per_clan": per_clan_scores(guess, answer)}
        report["naming"] = naming_report(taxonomy, truth)
        if sensitivity:
            report["k_sensitivity"] = k_sensitivity(summaries, truth, len(taxonomy["groups"]), seed=seed)
    report["stability"] = stability_report(summaries, clans, truth, stability_seeds, resamples, seed=seed)
    # The real pipeline's split, stratified by these clans, and what it shares across its two sides.
    split = segregate([dict(s) for s in summaries], holdout_fraction=holdout, seed=seed, categories=clans)
    report["split"] = {"summary": {k: split["summary"][k] for k in ("trajectories", "groups")},
                       "leaks": split_leaks(split["usable"])}
    if planted is not None:
        side = {t["trajectory_id"]: t["split"] for t in split["usable"]}
        report["split"]["planted_retries_across"] = {
            kind: sum(side.get(a) != side.get(b) for a, b in pairs if a in side and b in side)
            for kind, pairs in planted["retry_pairs"].items()}
        report["split"]["planted_retries"] = {kind: len(pairs) for kind, pairs in planted["retry_pairs"].items()}
    train = [dict(s) for s in split["usable"] if s["split"] == "train"]
    held = [s for s in split["usable"] if s["split"] == "holdout"]
    labels = truth if truth is not None else clans
    classifier = classifier_report(train, held, labels, seed)
    built = classifier.pop("_classifier")
    clan_label = classifier.pop("_clan_label")
    report["classifier"] = dict(classifier, labels="planted kinds" if truth is not None else "the clans found in all the data")
    if drift is not None:
        later = [t for t in drift if not unusable_reason(t)]
        report["drift"] = drift_report(built, later, set(clan_label.values()),
                                       {t["trajectory_id"]: t.get("kind") for t in later})
    return report


def timeline_split(trajectories: list, newest: float = 0.2):
    """(older, newer) by first timestamp, or None when too few trajectories carry one."""
    stamped = sorted(((_timestamp(t), t["trajectory_id"], t) for t in trajectories if _timestamp(t) is not None),
                     key=lambda p: p[:2])
    if len(stamped) < 2 * MIN_HELD_BACK:
        return None
    cut = len(stamped) - max(1, int(len(stamped) * newest))
    return [t for _, _, t in stamped[:cut]], [t for _, _, t in stamped[cut:]]


def grade_planted(seed: int = 0, per_kind: int = 30, **options) -> dict:
    """`grade_clans` on the planted corpus of this seed, drift included."""
    corpus = planted_corpus(seed, per_kind)
    trajectories = build_trajectories(storage.build_store(corpus["calls"]))
    later = planted_corpus(seed + 1, per_kind, drift=True)
    drifted = build_trajectories(storage.build_store(later["calls"]))
    for t in drifted:
        t["kind"] = later["truth"][t["trajectory_id"]]
    report = grade_clans(trajectories, corpus["truth"], seed=f"planted-{seed}", planted=corpus, drift=drifted, **options)
    report["corpus"] = {"seed": seed, "per_kind": per_kind, "traces": len(corpus["truth"]),
                        "kinds": corpus["kinds"], "retries": {k: len(v) for k, v in corpus["retry_pairs"].items()}}
    return report


def grade_store(path, seed: str = "grading", agents=None, **options) -> dict:
    """`grade_clans` on a saved store: counts and scores only, with no content, names or ids in the report."""
    trajectories = [build_trajectory(calls) for calls in storage.iter_trace_calls(path, agents)]
    report = grade_clans(trajectories, None, seed=seed, **options)
    # No later corpus exists here, so drift is the newest 20% against a taxonomy of the older 80%.
    parts = timeline_split([t for t in trajectories if not unusable_reason(t)])
    if parts is None:
        report["drift"] = {"note": "not enough timestamped trajectories for an older/newer comparison"}
    else:
        older, newer = parts
        clans_of_older = _with_features(older)
        taxonomy, clans = _clans_of(clans_of_older, seed)
        report["drift"] = dict(drift_report(roost.Classifier(taxonomy), newer), older=len(older),
                               note="newest 20% of trajectories sorted with a taxonomy of the older 80%")
    return report


# --- Paired comparison of retraining results ----------------------------------------------------------

BOOTSTRAP_ROUNDS = 5000


def mcnemar_exact(repaired: int, regressed: int) -> float:
    """Two-sided exact McNemar p-value from the discordant pairs: repaired (fail to pass) and regressed (pass to fail).

    Under no difference each discordant pair is a fair coin; the p-value doubles the smaller tail."""
    n = repaired + regressed
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(repaired, regressed) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_bootstrap(differences: list, seed: str = "retrain", rounds: int = BOOTSTRAP_ROUNDS, level: float = 0.95) -> dict:
    """Mean of per-case differences with a percentile bootstrap interval; a fixed seed repeats the interval."""
    if not differences:
        return {"mean": None, "low": None, "high": None, "cases": 0}
    pick = random.Random(seed).choices
    n = len(differences)
    means = sorted(sum(pick(differences, k=n)) / n for _ in range(rounds))
    tail = (1 - level) / 2
    return {"mean": round(sum(differences) / n, 4), "low": round(means[int(tail * (rounds - 1))], 4),
            "high": round(means[int((1 - tail) * (rounds - 1))], 4), "cases": n}


def digest(value) -> str:
    """A fingerprint of a case's text that ignores case and spacing, for leakage checks."""
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return fingerprint(" ".join(text.casefold().split()))


def digest_leakage(training: list, evaluation: list) -> dict:
    """Training digests that are also evaluation digests. Both lists hold digests (see `digest`)."""
    shared = sorted(set(training) & set(evaluation))
    return {"training": len(set(training)), "evaluation": len(set(evaluation)), "shared": len(shared),
            "shared_digests": shared[:20]}


def read_results(path) -> dict:
    """Per-case records by id from a results file.

    Accepts a JSON list of records, an object with `cases` or `results` holding that list, an object of id to
    record, or JSON lines. A record has `case_id` (or `id`) and `passed` (true/false, or `verdict`/`outcome` of
    pass/fail) and/or `score`; it may carry `suite` (heldout or regression), `digest`, `cost_usd`,
    `latency_ms`, `tokens`."""
    text = Path(path).read_text(encoding="utf-8")
    try:
        document = json.loads(text)
    except ValueError:
        document = [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(document, dict):
        for key in ("cases", "results"):
            if isinstance(document.get(key), list):
                document = document[key]
                break
        else:
            document = [dict(v, case_id=k) if isinstance(v, dict) else {"case_id": k, "passed": v}
                        for k, v in document.items()]
    if not isinstance(document, list):
        raise ValueError(f"{path}: expected a list of per-case results")
    records = {}
    for record in document:
        if not isinstance(record, dict):
            raise ValueError(f"{path}: a result is not an object")
        case_id = record.get("case_id", record.get("id"))
        if case_id is None:
            raise ValueError(f"{path}: a result has no case_id")
        if str(case_id) in records:
            raise ValueError(f"{path}: case id appears twice ({len(records)} cases read before it)")
        records[str(case_id)] = record
    return records


def _passed(record: dict, threshold: float):
    for key in ("passed", "pass"):
        if isinstance(record.get(key), bool):
            return record[key]
    for key in ("verdict", "outcome", "status"):
        if isinstance(record.get(key), str) and record[key].lower() in ("pass", "passed", "fail", "failed"):
            return record[key].lower().startswith("pass")
    score = record.get("score")
    if isinstance(score, (int, float)) and not isinstance(score, bool):
        return score >= threshold
    return None


def _ratio(base: list, candidate: list):
    """Candidate total over base total on the cases both have a number for, or None."""
    pairs = [(b, c) for b, c in zip(base, candidate) if isinstance(b, (int, float)) and isinstance(c, (int, float))]
    total = sum(b for b, _ in pairs)
    return (round(sum(c for _, c in pairs) / total, 4), len(pairs)) if pairs and total > 0 else (None, 0)


GATE_DEFAULTS = {"mode": "improve", "min_cases": 30, "alpha": 0.05, "margin": 0.05, "max_regression_set_regressions": 0,
                 "pass_threshold": 0.5, "max_cost_ratio": None, "max_latency_ratio": None, "seed": "retrain"}


def compare_results(base: dict, candidate: dict, training_digests: list = None, **options) -> dict:
    """Paired comparison of a base model and a candidate on the same cases, and the gate verdict.

    Modes. `improve`: the candidate must beat the base: more repaired than regressed, exact McNemar p at most
    `alpha`, and the paired bootstrap interval of the pass-rate difference above zero. `noninferior`: the
    interval's low end must stay above minus `margin` (for a cheaper or smaller candidate that should be as good).
    In both: the same cases in both files, at least `min_cases`, every case answered in both, no more than
    `max_regression_set_regressions` regressions among cases of the `regression` suite, no training digest shared
    with an evaluation case, and the cost and latency ratios within limits when limits are given."""
    config = dict(GATE_DEFAULTS, **{k: v for k, v in options.items() if v is not None})
    checks = []

    def check(name, ok, detail):
        checks.append({"check": name, "passed": bool(ok), "detail": detail})

    missing, extra = sorted(set(base) - set(candidate)), sorted(set(candidate) - set(base))
    check("same_cases", not missing and not extra,
          f"{len(missing)} cases only in the base file, {len(extra)} only in the candidate file")
    ids = sorted(set(base) & set(candidate))
    base_pass = {i: _passed(base[i], config["pass_threshold"]) for i in ids}
    cand_pass = {i: _passed(candidate[i], config["pass_threshold"]) for i in ids}
    unanswered = [i for i in ids if base_pass[i] is None or cand_pass[i] is None]
    check("every_case_answered", not unanswered, f"{len(unanswered)} cases have no pass/fail or score in one of the files")
    ids = [i for i in ids if i not in set(unanswered)]
    check("enough_cases", len(ids) >= config["min_cases"], f"{len(ids)} paired cases, at least {config['min_cases']} needed")
    repaired = [i for i in ids if not base_pass[i] and cand_pass[i]]
    regressed = [i for i in ids if base_pass[i] and not cand_pass[i]]
    differences = [int(cand_pass[i]) - int(base_pass[i]) for i in ids]
    interval = paired_bootstrap(differences, config["seed"])
    p_value = mcnemar_exact(len(repaired), len(regressed))
    summary = {"paired_cases": len(ids), "base_pass_rate": _mean([int(base_pass[i]) for i in ids]),
               "candidate_pass_rate": _mean([int(cand_pass[i]) for i in ids]),
               "repaired": len(repaired), "regressed": len(regressed),
               "unchanged_pass": sum(base_pass[i] and cand_pass[i] for i in ids),
               "unchanged_fail": sum(not base_pass[i] and not cand_pass[i] for i in ids),
               "difference": interval, "mcnemar_p": round(p_value, 6)}
    scored = [i for i in ids if all(isinstance(r[i].get("score"), (int, float)) and not isinstance(r[i].get("score"), bool)
                                    for r in (base, candidate))]
    if len(scored) == len(ids) and ids:
        summary["score_difference"] = paired_bootstrap([candidate[i]["score"] - base[i]["score"] for i in ids],
                                                       config["seed"] + ":score")
    if config["mode"] == "improve":
        check("repaired_more_than_regressed", len(repaired) > len(regressed),
              f"{len(repaired)} repaired, {len(regressed)} regressed")
        check("mcnemar_significant", p_value <= config["alpha"], f"exact McNemar p = {p_value:.4f}, alpha {config['alpha']}")
        check("interval_above_zero", interval["low"] is not None and interval["low"] > 0,
              f"pass-rate difference {interval['mean']} (95% {interval['low']} to {interval['high']})")
    else:
        check("interval_above_margin", interval["low"] is not None and interval["low"] >= -config["margin"],
              f"pass-rate difference {interval['mean']} (95% {interval['low']} to {interval['high']}), "
              f"may not be below -{config['margin']}")
    regression_ids = [i for i in ids if str(candidate[i].get("suite") or base[i].get("suite")) == "regression"]
    regressions_in_set = [i for i in regressed if i in set(regression_ids)]
    summary["regression_set"] = {"cases": len(regression_ids), "regressed": len(regressions_in_set)}
    check("regression_set_holds", len(regressions_in_set) <= config["max_regression_set_regressions"],
          f"{len(regressions_in_set)} of {len(regression_ids)} regression-suite cases regressed, "
          f"{config['max_regression_set_regressions']} allowed")
    if not regression_ids:
        check("regression_set_present", False, "no case is marked suite=regression, so old behaviour is not covered")
    for name, key, limit in (("cost", "cost_usd", config["max_cost_ratio"]), ("latency", "latency_ms", config["max_latency_ratio"])):
        ratio, used = _ratio([base[i].get(key) for i in ids], [candidate[i].get(key) for i in ids])
        summary[f"{name}_ratio"] = {"ratio": ratio, "cases": used}
        if limit is not None:
            check(f"{name}_within_limit", ratio is not None and ratio <= limit,
                  f"candidate/base {name} ratio {ratio} over {used} cases, limit {limit}")
    evaluation_digests = [r["digest"] for r in candidate.values() if isinstance(r.get("digest"), str)]
    if training_digests is not None:
        leak = digest_leakage(training_digests, evaluation_digests)
        summary["leakage"] = {k: v for k, v in leak.items() if k != "shared_digests"}
        check("no_training_case_in_evaluation", leak["shared"] == 0 and bool(evaluation_digests),
              f"{leak['shared']} of {leak['evaluation']} evaluation digests are in the training set"
              if evaluation_digests else "the candidate file carries no case digests to check")
    failed = [c for c in checks if not c["passed"]]
    return {"grading_version": GRADING_VERSION, "gate": {"passed": not failed, "mode": config["mode"],
            "reasons": [f"{c['check']}: {c['detail']}" for c in failed]}, "summary": summary, "checks": checks,
            "config": {k: v for k, v in config.items() if k != "seed"}}


def read_digests(path) -> list:
    """Digests from a JSON list of strings, or of objects with a `digest` field, or JSON lines of either."""
    text = Path(path).read_text(encoding="utf-8")
    try:
        document = json.loads(text)
    except ValueError:
        document = [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(document, dict):
        document = document.get("digests", document.get("cases", []))
    return [d if isinstance(d, str) else d.get("digest") for d in document if isinstance(d, (str, dict))
            and (isinstance(d, str) or isinstance(d.get("digest"), str))]


# --- Command line -------------------------------------------------------------------------------------

def _pct(value) -> str:
    return "-" if value is None else f"{value:.2f}"


def print_clans(report: dict, planted: bool) -> None:
    t = report["trajectories"]
    print(f"Grading clans ({'planted corpus' if planted else 'your store, counts and scores only'}), seed {report['seed']}")
    print(f"  trajectories: {t['built']} built, {t['usable']} usable; {report['clans']['found']} clans, sizes {report['clans']['sizes']}")
    checks = report["trajectory_checks"]
    print("  structure: " + ", ".join(f"{k} {v}" for k, v in checks.items() if k != "trajectories"))
    if "trajectory_vs_key" in report:
        print("  against the answer key: " + ", ".join(f"{k} {v}" for k, v in report["trajectory_vs_key"].items()))
    if "recovery" in report:
        r = report["recovery"]
        print(f"  recovery of {r['kinds']} planted kinds: purity {_pct(r['purity'])}  NMI {_pct(r['nmi'])}  ARI {_pct(r['ari'])}")
        for kind, row in r["per_kind"].items():
            print(f"    {kind:10s} items {row['items']:3d}  spread over {row['clans']} clans  "
                  f"best clan precision {_pct(row['precision'])} recall {_pct(row['recall'])}")
        names = report.get("naming", {})
        print(f"  naming: {names.get('named_from_signature')} of {names.get('clans')} clan names use a planted word or file type")
        sensitivity = report.get("k_sensitivity")
        if sensitivity:
            print(f"  forced k (Roost chose {sensitivity['chosen_k']}): " + "  ".join(
                f"k={k} ARI {_pct(v['ari'])}" for k, v in sensitivity["forced"].items()))
    s = report["stability"]
    print(f"  stability: ARI across {s['seeds']} seeds mean {_pct(s['seed_pair_ari_mean'])} min {_pct(s['seed_pair_ari_min'])}; "
          f"across {s['resamples']} resamples at {int(s['keep'] * 100)}% mean {_pct(s['resample_ari_mean'])} min {_pct(s['resample_ari_min'])}")
    sp = report["split"]
    print(f"  split: {sp['summary']['trajectories']} trajectories; shared across sides: "
          + ", ".join(f"{k} {v}" for k, v in sp["leaks"].items()))
    if "planted_retries" in sp:
        print(f"    planted retries separated: exact {sp['planted_retries_across']['exact']} of {sp['planted_retries']['exact']}, "
              f"near-duplicate {sp['planted_retries_across']['near']} of {sp['planted_retries']['near']}")
    c = report["classifier"]
    warning = "" if c["enough_held_back"] else f"  (fewer than {MIN_HELD_BACK} held back: read with care)"
    print(f"  classifier, {c['held_back']} held-back vs labels {c['labels']}{warning}")
    for name in ("whole_session", "first_request"):
        v = c[name]
        print(f"    {name:14s} accuracy {_pct(v['accuracy'])}  when answered {_pct(v['answered_accuracy'])}  "
              f"unsure {_pct(v['unsure_rate'])} {v['unsure_reasons'] or ''}")
    d = report.get("drift")
    if d and "unsure_rate" in d:
        extra = ""
        if "novel_unsure_rate" in d:
            extra = (f"; familiar work unsure {_pct(d['familiar_unsure_rate'])} ({d['familiar_items']}), "
                     f"new kind unsure {_pct(d['novel_unsure_rate'])} ({d['novel_items']})")
        print(f"  drift: later work unsure {_pct(d['unsure_rate'])} over {d['later']}{extra}")
    elif d:
        print(f"  drift: {d['note']}")


def print_retrain(result: dict) -> None:
    s, gate = result["summary"], result["gate"]
    print(f"Grading retraining ({gate['mode']}): {s['paired_cases']} paired cases")
    print(f"  pass rate {_pct(s['base_pass_rate'])} -> {_pct(s['candidate_pass_rate'])}; repaired {s['repaired']}, "
          f"regressed {s['regressed']}, kept passing {s['unchanged_pass']}, still failing {s['unchanged_fail']}")
    d = s["difference"]
    print(f"  difference {d['mean']} (95% paired bootstrap {d['low']} to {d['high']}); exact McNemar p = {s['mcnemar_p']}")
    if "score_difference" in s:
        d = s["score_difference"]
        print(f"  score difference {d['mean']} (95% {d['low']} to {d['high']})")
    print(f"  regression set: {s['regression_set']['regressed']} of {s['regression_set']['cases']} regressed; "
          f"cost ratio {s['cost_ratio']['ratio']}, latency ratio {s['latency_ratio']['ratio']}")
    print("  gate: " + ("PASS" if gate["passed"] else "FAIL"))
    for reason in gate["reasons"]:
        print(f"    - {reason}")


def cmd_clans(args) -> int:
    options = {"stability_seeds": args.seeds, "resamples": args.resamples}
    if args.planted:
        report = grade_planted(args.seed, args.per_kind, **options)
    else:
        path = Path(args.state_dir) / storage.STORE_FILE
        if not path.exists():
            sys.exit(f"No store at {path}. Import sessions first, or use --planted for the planted corpus.")
        report = grade_store(path, seed=f"grading-{args.seed}", **options)
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(report, indent=1))
    else:
        print_clans(report, args.planted)
    return 0


def cmd_retrain(args) -> int:
    try:
        base, candidate = read_results(args.base), read_results(args.candidate)
        digests = read_digests(args.train_digests) if args.train_digests else None
    except (OSError, ValueError) as error:
        sys.exit(f"grading retrain: {error}")
    result = compare_results(base, candidate, digests, mode=args.mode, min_cases=args.min_cases, alpha=args.alpha,
                             margin=args.margin, max_cost_ratio=args.max_cost_ratio,
                             max_latency_ratio=args.max_latency_ratio, pass_threshold=args.pass_threshold,
                             max_regression_set_regressions=args.max_regression_set_regressions)
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(result, indent=1))
    else:
        print_retrain(result)
    return 0 if result["gate"]["passed"] else 1


def register(subparsers, add_state_args) -> None:
    grading = subparsers.add_parser("grading", help="Grading: score trajectory building, clans and retraining (offline)")
    actions = grading.add_subparsers(dest="grading_command", required=True)
    sub = actions.add_parser("clans", help="Score trajectories, clans, the split and the classifier, on a planted corpus or your store")
    add_state_args(sub)
    sub.add_argument("--planted", action="store_true", help="Use the deterministic planted corpus instead of the store")
    sub.add_argument("--seed", type=int, default=0, help="Corpus and clustering seed (default: %(default)s)")
    sub.add_argument("--per-kind", type=int, default=30, help="Planted sessions per kind (default: %(default)s)")
    sub.add_argument("--seeds", type=int, default=4, help="Seeds compared for stability (default: %(default)s)")
    sub.add_argument("--resamples", type=int, default=4, help="80%% resamples compared for stability (default: %(default)s)")
    sub.add_argument("--json", action="store_true", help="Print the report as JSON")
    sub.add_argument("--out", help="Also write the JSON report here")
    sub.set_defaults(func=cmd_clans)
    sub = actions.add_parser("retrain", help="Compare a base and a candidate on the same cases and give a gate verdict (exit 1 on fail)")
    sub.add_argument("--base", required=True, help="Per-case results of the base model (JSON or JSON lines)")
    sub.add_argument("--candidate", required=True, help="Per-case results of the candidate, same case ids")
    sub.add_argument("--mode", choices=("improve", "noninferior"), default=GATE_DEFAULTS["mode"])
    sub.add_argument("--min-cases", type=int, default=GATE_DEFAULTS["min_cases"])
    sub.add_argument("--alpha", type=float, default=GATE_DEFAULTS["alpha"])
    sub.add_argument("--margin", type=float, default=GATE_DEFAULTS["margin"], help="Non-inferiority margin on the pass rate")
    sub.add_argument("--pass-threshold", type=float, default=GATE_DEFAULTS["pass_threshold"], help="Score that counts as a pass when a case has only a score")
    sub.add_argument("--max-regression-set-regressions", type=int, default=GATE_DEFAULTS["max_regression_set_regressions"])
    sub.add_argument("--max-cost-ratio", type=float, default=None, help="Candidate/base cost limit (needs cost_usd per case)")
    sub.add_argument("--max-latency-ratio", type=float, default=None, help="Candidate/base latency limit (needs latency_ms per case)")
    sub.add_argument("--train-digests", help="Digests of the training cases; any shared with an evaluation case fails the gate")
    sub.add_argument("--json", action="store_true", help="Print the result as JSON")
    sub.add_argument("--out", help="Also write the JSON result here")
    sub.set_defaults(func=cmd_retrain)
