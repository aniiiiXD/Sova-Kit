"""Best-of-N: training data from a student's own best attempts at one clan's train kata.

The student plays every TRAIN kata of the clan N times, each attempt a whole Kumite rollout
(`kumite.run_kata`) with a sampling temperature and its own seed. A judge decides which attempts
finished the task: the offline rules (default), a model behind any adapter, or the Verifier, which
runs the attempt for real in a throwaway copy of the kata's repo where it can be rebuilt and falls
back to the rules where it cannot.

Per kata, the best clean success becomes one chat example (every assistant turn learned), and each
failed attempt of the same kata against that winner becomes a preference pair: the messages they
share, then the winner's next message (chosen) and the failed one's (rejected).

"Clean" means no placeholder enters training: the attempt ran in the sandbox and every call got a
real answer (none refused, blocked or unsupported there), or it was played from the recording and
every call it made matched a recorded one (`off_script == 0`), so no tool answered
`[no recorded result for this call]`.

The sealed holdout is opened only through `forge._sealed`, and every train kata of the clan is
checked against it before the student hears anything. Attempts are kept one line each in
`forge/<clan>/bestofn/attempts.jsonl`, so a run resumes; a dollar cap stops a run cleanly with
every attempt kept, and a later run continues. Every live call carries `max_tokens`, the output
size its worst case was priced with, and a live adapter that cannot cap its output is refused.
The dataset (`bestofn/dataset/`) has the same files and manifest keys as `forge dataset`, plus
`pairs.jsonl`, so `forge plan` and the bundle builder take it unchanged.
"""

from __future__ import annotations

from collections import Counter
import contextlib
import copy
import json
import math
from pathlib import Path
import shlex
import sys

from switchit import bar as bar_rules
from switchit import bench, forge, kumite, providers, roost, shinpan, trial, verifier
from switchit._run_utils import utc_now_iso
from switchit.contracts import ContractError, fingerprint, require
from switchit.storage import atomic_write_json, digest_file

BESTOFN_VERSION = 1
ATTEMPTS_FILE = "attempts.jsonl"
SPEND_FILE = "spend.json"
PAIRS_FILE = "pairs.jsonl"
DEFAULT_N = 4
DEFAULT_TEMPERATURE = 0.8
DEFAULT_PAIRS_PER_KATA = 3
VERIFIER_JUDGE = "verifier"
PROVIDER_OVERHEAD_TOKENS = 200  # the provider's own framing around a prompt, priced in the worst case
MAX_ERROR_STREAK = 5
PAIR_SKIPS = ("no_divergence", "over_max_tokens")
# Sandbox answers that stand in for a result the tool never produced (see verifier.Sandbox).
PLACEHOLDER_PREFIXES = ("[refused", "[unsupported", "[blocked")
# Adapters that send request["max_tokens"] to the provider, so a live call's output is capped.
BOUNDED_ADAPTERS = (providers.OpenAICompatibleAdapter, providers.AnthropicAdapter, providers.BedrockConverseAdapter)


class SpendCapReached(Exception):
    """The next live call could take the spend past --max-usd; nothing more is asked."""


def bestofn_dir(state_dir, clan: str) -> Path:
    return forge.forge_dir(state_dir, clan) / "bestofn"


def attempt_seed(seed: str, kata_id: str, k: int) -> int:
    """The sampling seed of attempt k of a kata: the same for the same --seed, kata and k."""
    return int(fingerprint([seed, kata_id, k])[:8], 16)


def attempt_key(kata_id: str, kata_digest: str, k: int, student: str, temperature: float) -> str:
    return fingerprint(["bestofn-attempt", kata_id, kata_digest, k, student, temperature])


# ---------------------------------------------------------------------------
# Spend: one meter for the student and a model judge
# ---------------------------------------------------------------------------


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


def _price_of(model, prices) -> dict | None:
    price = bar_rules.price_for(model, prices)
    ok = isinstance(price, dict) and all(isinstance(price.get(side), (int, float))
                                         and not isinstance(price.get(side), bool) for side in ("input", "output"))
    return price if ok else None


def _worst_input_tokens(request: dict) -> int:
    """A deliberately high prompt count: characters / 2.5 with the tool list, plus the provider's framing."""
    messages = [m for m in (request or {}).get("messages") or [] if isinstance(m, dict)]
    tools = (request or {}).get("tools") or []
    size = sum(forge._chars(message) for message in messages)
    size += len(json.dumps(list(tools), ensure_ascii=False)) if tools else 0
    return max(forge.estimate_tokens(messages, tools), math.ceil(size / 2.5)) + PROVIDER_OVERHEAD_TOKENS


class _Spend:
    def __init__(self, path: Path, cap):
        self.path = path
        self.state = _read_spend(path)
        if cap is not None:
            self.state["cap_usd"] = cap
        self.over = None

    @property
    def usd(self) -> float:
        return self.state["usd"]

    def add(self, cost, basis: str) -> None:
        self.state["usd"] = round(self.state["usd"] + (cost or 0.0), 6)
        self.state["calls"] += 1
        self.state["basis"] = _basis(self.state["basis"], basis)
        atomic_write_json(self.path, self.state)
        cap = self.state["cap_usd"]
        if cap is not None and self.state["usd"] > cap and not self.over:
            self.over = (f"the cap was passed by ${self.state['usd'] - cap:.4f}: a call cost more than its "
                         f"estimate (${self.state['usd']:.4f} spent of a ${cap} cap)")

    def save(self) -> None:
        atomic_write_json(self.path, self.state)


def _bounds_output(adapter) -> bool:
    """True when the adapter sends request["max_tokens"] on, so the provider stops the reply there."""
    return isinstance(adapter, BOUNDED_ADAPTERS) or getattr(adapter, "bounds_output", False) is True


class _Metered:
    """An adapter whose live calls are priced: refused before a call that could pass the cap.

    Each live request carries the output cap it was priced with as `max_tokens`."""

    def __init__(self, adapter, spend: _Spend, price, live: bool, max_tokens: int):
        self.adapter, self.spend, self.price, self.live, self.max_tokens = adapter, spend, price, live, max_tokens

    def replay(self, request: dict, case: dict = None) -> dict:
        if self.live:
            asked = (request or {}).get("max_tokens")
            limit = min(asked, self.max_tokens) if isinstance(asked, int) and not isinstance(asked, bool) \
                and asked > 0 else self.max_tokens
            request = {**(request or {}), "max_tokens": limit}
            worst = bar_rules.cost_usd(_worst_input_tokens(request), limit, self.price)
            cap = self.spend.state["cap_usd"]
            if self.spend.over or self.spend.usd + worst > cap:
                raise SpendCapReached(self.spend.over or (
                    f"the next call could cost up to ${worst:.4f} and ${self.spend.usd:.4f} of the ${cap} cap "
                    "is spent"))
        result = self.adapter.replay(request, case)
        if self.live:
            used = trial._tokens(request, result if isinstance(result, dict) else {})
            self.spend.add(bar_rules.cost_usd(used["input_tokens"], used["output_tokens"], self.price),
                           used["usage_basis"])
        return result


class _Sampled:
    """The student's adapter with this attempt's sampling settings on every request.

    providers.py forwards `max_tokens` to a live provider but not yet `temperature` or `seed`:
    those ride on the request for adapters that read them (and for the fakes in the tests)."""

    def __init__(self, adapter, temperature: float, seed: int, max_tokens: int):
        self.adapter, self.temperature, self.seed, self.max_tokens = adapter, temperature, seed, max_tokens

    def replay(self, request: dict, case: dict = None) -> dict:
        return self.adapter.replay({**request, "temperature": self.temperature, "seed": self.seed,
                                    "max_tokens": self.max_tokens}, case)


# ---------------------------------------------------------------------------
# Attempts: one line each, resumable
# ---------------------------------------------------------------------------


def _usable(line) -> bool:
    rollout = line.get("rollout") if isinstance(line, dict) else None
    return (isinstance(line, dict) and line.get("bestofn_version") == BESTOFN_VERSION
            and isinstance(line.get("key"), str) and isinstance(line.get("k"), int)
            and isinstance(rollout, dict) and isinstance(rollout.get("rollout_id"), str)
            and rollout.get("stop") in kumite.STOPS and isinstance(line.get("transcript"), list))


def read_attempts(path) -> dict:
    """Stored attempts by key; the newest line per key wins and unreadable lines are skipped."""
    path = Path(path)
    found = {}
    if not path.is_file():
        return found
    with path.open(encoding="utf-8") as stream:
        for raw in stream:
            try:
                line = json.loads(raw)
            except ValueError:
                continue
            if _usable(line):
                found[line["key"]] = line
    return found


def _append(path: Path, line: dict) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(line, ensure_ascii=False) + "\n")
        stream.flush()


def _judge_model(judge) -> tuple:
    """(provider, model) of a model judge, read from its id `llm:PROVIDER:MODEL/rN`."""
    text = judge.id[len("llm:"):] if judge.id.startswith("llm:") else judge.id
    provider, _, rest = text.partition(":")
    return provider, rest.rsplit("/r", 1)[0]


def _verified_ok(verified) -> bool:
    """A verifier result that decides: this version, a true or false `passed`, no error, and not a pass
    with an empty diff (a student that changed nothing is left to the rules judge)."""
    if not (isinstance(verified, dict) and verified.get("verifier_version") == verifier.VERIFIER_VERSION
            and isinstance(verified.get("passed"), bool) and not verified.get("error")):
        return False
    diff = verified.get("diff")
    return not (verified["passed"] and isinstance(diff, dict) and not diff.get("files"))


def _success(line: dict) -> bool:
    verdict = line.get("verdict")
    return isinstance(verdict, dict) and verdict.get("success") is True and not verdict.get("error")


def _failure(line: dict) -> bool:
    verdict = line.get("verdict")
    return isinstance(verdict, dict) and verdict.get("success") is False and not verdict.get("error")


def _placeholder(outcome) -> bool:
    """A sandbox answer that is not a real tool result: refused, blocked or an unsupported tool."""
    if not isinstance(outcome, dict):
        return True
    content = outcome.get("content")
    return (bool(outcome.get("blocked")) or outcome.get("kind") == "unsupported"
            or (isinstance(content, str) and content.lstrip().startswith(PLACEHOLDER_PREFIXES)))


def _placeholders_in(transcript) -> int:
    return sum(1 for message in transcript or [] if isinstance(message, dict) and message.get("role") == "tool"
               and str(message.get("content") or "").lstrip().startswith(PLACEHOLDER_PREFIXES))


def _clean(line: dict) -> bool:
    """No placeholder in the transcript: a sandboxed try got only real answers, a replayed one only
    recorded ones."""
    if line.get("sandboxed"):
        count = line.get("placeholders")
        if not isinstance(count, int) or isinstance(count, bool):
            count = _placeholders_in(line.get("transcript"))
        return count == 0
    return line["rollout"].get("off_script") == 0


# ---------------------------------------------------------------------------
# Examples and pairs
# ---------------------------------------------------------------------------


def _same(a, b) -> bool:
    return json.dumps(a, sort_keys=True, ensure_ascii=False, default=str) == \
        json.dumps(b, sort_keys=True, ensure_ascii=False, default=str)


def common_prefix(a: list, b: list) -> int:
    """How many leading messages two transcripts share exactly."""
    p = 0
    while p < len(a) and p < len(b) and _same(a[p], b[p]):
        p += 1
    return p


def _targets(messages: list) -> list:
    return [i for i, m in enumerate(messages)
            if m.get("role") == "assistant" and ((m.get("content") or "").strip() or m.get("tool_calls"))]


def _winner(lines: list):
    """(winner, distinct attempts, unclean wins): the best clean success, by score, then turns, then k."""
    distinct = {}
    for line in sorted(lines, key=lambda item: item["k"]):
        if line["rollout"]["stop"] != "provider_error":
            distinct.setdefault(line["rollout"]["rollout_id"], line)
    distinct = list(distinct.values())
    wins = [line for line in distinct if _success(line)]
    clean = [line for line in wins if _clean(line)]
    best = min(clean, key=lambda line: (-(line["verdict"].get("score") or 0.0), line["rollout"]["turns"], line["k"]),
               default=None)
    return best, distinct, len(wins) - len(clean)


def _judged(a: str, b: str) -> str:
    return a if a == b else f"{a} / {b}"


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


def build(state_dir, clan: str, student: dict, n: int = DEFAULT_N, judge="rules",
          temperature: float = DEFAULT_TEMPERATURE, max_kata: int = None,
          pairs_per_kata: int = DEFAULT_PAIRS_PER_KATA, max_usd: float = None, prices: dict = None,
          max_tokens: int = forge.DEFAULT_MAX_TOKENS, validation_fraction: float = forge.DEFAULT_VALIDATION,
          seed: str = "switchit", fresh: bool = False, out_dir=None, verifier_options: dict = None,
          progress=None) -> dict:
    """Run N attempts per train kata of a clan, judge them, and write the dataset and pairs.

    `student` is a candidate from `trial.build_candidate`. `judge` is "rules", "verifier", or a model
    judge from `shinpan.build_judge`. Returns {clan, stopped, manifest, out, attempts, spend}: with
    `stopped` set (the cap, or provider errors in a row) no dataset is written and every attempt so
    far is kept. Refuses (ContractError), asking nothing, when a train kata shares anything with the
    sealed holdout or the drills, or when a live model has no price or there is no --max-usd."""
    require(isinstance(n, int) and n >= 1, "n must be a whole number, 1 or more")
    require(isinstance(temperature, (int, float)) and not isinstance(temperature, bool) and temperature >= 0,
            "temperature must be 0 or more")
    require(max_kata is None or (isinstance(max_kata, int) and max_kata >= 1), "max_kata must be 1 or more")
    require(isinstance(pairs_per_kata, int) and pairs_per_kata >= 0, "pairs per kata must be 0 or more")
    require(isinstance(max_tokens, int) and max_tokens >= 256, "max_tokens must be a whole number, 256 or more")
    require(0 <= validation_fraction < 1, "validation fraction must be at least 0 and below 1")
    require(isinstance(student, dict) and student.get("adapter") is not None and student.get("id"),
            "a student is needed: build one with trial.build_candidate")
    mode = judge if judge in ("rules", VERIFIER_JUDGE) else "model"
    require(mode != "model" or (hasattr(judge, "judge") and hasattr(judge, "adapter") and hasattr(judge, "id")),
            "judge must be 'rules', 'verifier' or a model judge from shinpan.build_judge")

    # 0. a live model needs a price and a cap before anything else
    student_live = student.get("provider") != "mock"
    judge_live = mode == "model" and bool(getattr(judge, "remote", False))
    student_price = _price_of(student.get("model"), prices) if student_live else None
    judge_price = _price_of(_judge_model(judge)[1], prices) if judge_live else None
    if student_live:
        require(student_price is not None, f"student {student['id']!r} is live and has no price: give --prices with "
                'its "input" and "output" dollars per million tokens. Nothing was asked')
    if judge_live:
        require(judge_price is not None, f"judge {judge.id!r} is live and has no price: give --prices with its "
                '"input" and "output" dollars per million tokens. Nothing was asked')
    if student_live:
        require(_bounds_output(student["adapter"]), f"student {student['id']!r} is live and its adapter cannot cap "
                "a reply's length, so the spend cap cannot hold. Nothing was asked")
    if judge_live:
        require(_bounds_output(judge.adapter), f"judge {judge.id!r} is live and its adapter cannot cap a reply's "
                "length, so the spend cap cannot hold. Nothing was asked")
    if student_live or judge_live:
        require(isinstance(max_usd, (int, float)) and not isinstance(max_usd, bool) and 0 < max_usd < float("inf"),
                "a live model is used: give --max-usd, the most to spend on this clan's attempts. Nothing was asked")

    # 1. train kata of the clan, every one checked against the sealed holdout and the drills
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
    rows, kata, leaks = [], [], []
    for row in bench._read_jsonl(train_path):
        bench._check_row(row, str(train_path))
        name = categories.get(row["trajectory_id"], row.get("category")) if categories else row.get("category")
        if name != clan:
            continue
        rows.append(row)
        kata.append({"trajectory_id": row["trajectory_id"], "digest": fingerprint(row)})
        found = forge._leaks(row, forge.conversation(row)[0], sealed)
        if found:
            leaks.append(f"{row['trajectory_id']} ({', '.join(found)})")
            kata[-1]["status"] = "leak"
    if leaks:
        shown = "; ".join(leaks[:forge.LEAK_EXAMPLES]) + (
            f"; and {len(leaks) - forge.LEAK_EXAMPLES} more" if len(leaks) > forge.LEAK_EXAMPLES else "")
        raise ContractError(f"forge refused: {len(leaks)} train kata of clan {clan!r} share a session, opening "
                            f"request or decision point with the sealed holdout or its shuriken drills: {shown}. "
                            "Nothing was written and no student was asked. Re-run 'sova trajectories' and "
                            "'sova shuriken' with the same seed so the split and the drills agree")
    require(rows, f"clan {clan!r} has no train kata")
    row_of = {row["trajectory_id"]: row for row in rows}

    # 2. the kata as Kumite plays them; the tools are the ones the student sees
    dojo = kumite.build_dojo(rows, {row["trajectory_id"]: clan for row in rows}, only=[clan], max_kata=None,
                             seed=seed)[clan]
    tools = dojo["tools"]
    chosen = dojo["kata"][:max_kata] if max_kata else dojo["kata"]
    status_of = {entry["trajectory_id"]: "skipped" for entry in kata}
    status_of.update({entry["kata_id"]: "not_run" for entry in dojo["kata"]})

    folder = bestofn_dir(state_dir, clan)
    folder.mkdir(parents=True, exist_ok=True)
    attempts_path, spend_path = folder / ATTEMPTS_FILE, folder / SPEND_FILE
    if fresh:
        for path in (attempts_path, spend_path):
            if path.exists():
                path.unlink()
    attempts = read_attempts(attempts_path)
    spend = _Spend(spend_path, max_usd if (student_live or judge_live) else None)
    metered_student = _Metered(student["adapter"], spend, student_price, student_live, max_tokens)
    rule = shinpan.RuleJudge()
    if mode == "model":  # a copy, so the caller's judge is not metered twice on a second build
        judge = copy.copy(judge)
        judge.adapter = _Metered(judge.adapter, spend, judge_price, judge_live, max_tokens)
    judge_id = rule.id if mode == "rules" else VERIFIER_JUDGE if mode == VERIFIER_JUDGE else judge.id
    options = dict(verifier.DEFAULT_OPTIONS, **(verifier_options or {})) if mode == VERIFIER_JUDGE else None
    rebuild_cache, rebuildable = {}, {}

    def can_rebuild(kata_id: str):
        if mode != VERIFIER_JUDGE:
            return None
        if kata_id not in rebuildable:
            rebuildable[kata_id] = verifier.rebuild_status(row_of[kata_id], check_local=True,
                                                           infer=bool(options.get("infer")), cache=rebuild_cache)
        return rebuildable[kata_id] if rebuildable[kata_id]["rebuildable"] else None

    def expected_judge(line: dict) -> str:
        if mode == VERIFIER_JUDGE:
            return VERIFIER_JUDGE if _verified_ok(line.get("verified")) else rule.id
        return judge_id

    def judge_line(line: dict) -> None:
        rollout = line["rollout"]
        if mode == VERIFIER_JUDGE:
            verdict = rule.judge(rollout)
            if _verified_ok(line.get("verified")):
                verdict = shinpan.apply_verified({rollout["rollout_id"]: verdict},
                                                 {rollout["rollout_id"]: line["verified"]})[rollout["rollout_id"]]
                line.update(verdict=verdict, judged_by=VERIFIER_JUDGE)
            else:
                line.update(verdict=verdict, judged_by=rule.id)
        else:
            line.update(verdict=(rule if mode == "rules" else judge).judge(rollout), judged_by=judge_id)

    def needs_run(line) -> bool:
        """Missing, a provider error, or played from the recording when the sandbox can now open. A
        sandbox that failed to open is tried again only for a new starting commit (or --fresh)."""
        if line is None or line["rollout"]["stop"] == "provider_error":
            return True
        if mode != VERIFIER_JUDGE or line.get("sandboxed"):
            return False
        status = can_rebuild(line["kata_id"])
        if status is None:
            return False
        return not (line.get("sandbox_error") and line.get("sandbox_commit") == status.get("commit"))

    def needs_judge(line) -> bool:
        verdict = line.get("verdict")
        return (not isinstance(verdict, dict) or bool(verdict.get("error"))
                or line.get("judged_by") != expected_judge(line))

    def play(entry: dict, k: int, key: str) -> dict:
        kata_id = entry["kata_id"]
        value = attempt_seed(seed, kata_id, k)
        candidate = {**student, "adapter": _Sampled(metered_student, temperature, value, max_tokens)}
        transcript, before = [], spend.usd
        line = {"bestofn_version": BESTOFN_VERSION, "key": key, "kata_id": kata_id, "kata_digest": entry["digest"],
                "k": k, "student": student["id"], "temperature": temperature, "seed": value, "sandboxed": False,
                "verified": None, "verdict": None, "judged_by": None}
        status = can_rebuild(kata_id)
        placeholders = [0]

        def run_tool(name, arguments):
            outcome = box(name, arguments)
            placeholders[0] += _placeholder(outcome)
            return outcome

        with contextlib.ExitStack() as stack:
            box = None
            if status is not None:
                try:
                    box = stack.enter_context(verifier.open_sandbox(row_of[kata_id], options, status))
                except ContractError as error:
                    line.update(sandbox_error=str(error)[:300], sandbox_commit=status.get("commit"))
            rollout = kumite.run_kata(candidate, entry, tools, executor=run_tool if box is not None else None,
                                      transcript=transcript)
            if box is not None:
                line.update(sandboxed=True, placeholders=placeholders[0],
                            verified=box.finish(rollout, row_of[kata_id]))
        line.update(rollout_id=rollout["rollout_id"], rollout=rollout, transcript=transcript)
        try:
            if rollout["stop"] != "provider_error":
                judge_line(line)
        finally:  # a cap reached while judging keeps the paid-for rollout; the next run judges it
            line.update(cost_usd=round(spend.usd - before, 6), time=utc_now_iso())
            _append(attempts_path, line)
            attempts[key] = line
        return line

    # 3-5. attempts: stored ones are kept, provider errors run again, the cap stops cleanly
    keys = {entry["kata_id"]: [attempt_key(entry["kata_id"], entry["digest"], k, student["id"], temperature)
                               for k in range(n)] for entry in chosen}
    ran, rejudged, stopped, streak, position = 0, 0, None, 0, 0
    total = len(chosen) * n
    try:
        for entry in chosen:
            for k, key in enumerate(keys[entry["kata_id"]]):
                position += 1
                stored = attempts.get(key)
                if not needs_run(stored):
                    if needs_judge(stored):
                        line = {**stored, "time": utc_now_iso()}
                        try:
                            judge_line(line)
                        finally:
                            if line.get("judged_by") != stored.get("judged_by") or line.get("verdict") != stored.get("verdict"):
                                _append(attempts_path, line)
                                attempts[key] = line
                        rejudged += 1
                    continue
                line = play(entry, k, key)
                ran += 1
                streak = streak + 1 if line["rollout"]["stop"] == "provider_error" else 0
                if progress is not None:
                    progress(position, total)
                if spend.over:
                    raise SpendCapReached(spend.over)
                if streak >= MAX_ERROR_STREAK:
                    stopped = f"{MAX_ERROR_STREAK} attempts in a row stopped on a provider error"
                    break
            if stopped:
                break
    except SpendCapReached as error:
        stopped = f"spend cap: {error}"
    spend.save()

    lines_of = {entry["kata_id"]: [attempts[key] for key in keys[entry["kata_id"]] if key in attempts]
                for entry in chosen}
    finished = [line for found in lines_of.values() for line in found if line["rollout"]["stop"] != "provider_error"]
    tally = {"kata_run": len(chosen), "planned": total, "ran_now": ran, "rejudged": rejudged,
             "stored": sum(len(found) for found in lines_of.values()),
             "finished": len(finished), "provider_errors": sum(len(found) for found in lines_of.values()) - len(finished),
             "distinct": len({line["rollout"]["rollout_id"] for line in finished}),
             "successes": sum(_success(line) for line in finished),
             "judged_by": dict(sorted(Counter(line.get("judged_by") for line in finished
                                              if line.get("judged_by")).items()))}
    report = {"clan": clan, "stopped": stopped, "manifest": None, "out": None, "attempts": tally,
              "spend": dict(spend.state)}
    if stopped:
        return report

    # 6-8. winners into examples, failed attempts against them into pairs
    counts = {"kata": len(kata), "unfinished": 0, "no_targets": 0, "duplicate_examples": 0, "duplicate_targets": 0,
              "over_max_tokens": 0, "truncated": 0, "not_run": 0, "skipped": 0, "no_winner": 0,
              "only_unclean_wins": 0}
    examples, pairs, leaked = [], [], []
    skips = dict.fromkeys(PAIR_SKIPS, 0)
    unclean, attempts_distinct = 0, 0
    for entry in chosen:
        kata_id = entry["kata_id"]
        row = row_of[kata_id]
        group = row.get("split_group") or row.get("session_id") or kata_id
        best, distinct, dirty = _winner(lines_of[kata_id])
        attempts_distinct += len(distinct)
        unclean += dirty
        if best is None:
            status_of[kata_id] = "only_unclean_wins" if dirty else "no_winner"
            continue
        messages, targets, cut = forge._fit(best["transcript"], _targets(best["transcript"]), max_tokens, tools)
        if targets:
            found = forge._leaks(row, messages, sealed)
            if found:
                leaked.append(f"{kata_id} ({', '.join(found)})")
            examples.append({"example_id": "b" + fingerprint([clan, kata_id, best["rollout"]["rollout_id"]])[:12],
                             "trajectory_id": kata_id, "session_id": row.get("session_id"), "group": group,
                             "messages": messages, "targets": targets})
            counts["truncated"] += cut
            status_of[kata_id] = "used"
        else:
            status_of[kata_id] = "over_max_tokens" if _targets(best["transcript"]) else "no_targets"
        made = 0
        for other in distinct:
            if made >= pairs_per_kata:
                break
            if not _failure(other) or other["rollout"]["rollout_id"] == best["rollout"]["rollout_id"]:
                continue
            a, b = best["transcript"], other["transcript"]
            p = common_prefix(a, b)
            if p >= len(a) or p >= len(b) or a[p].get("role") != "assistant" or b[p].get("role") != "assistant":
                skips["no_divergence"] += 1
                continue
            prompt = a[:p]
            sizes = [forge.estimate_tokens(prompt + [a[p]], tools), forge.estimate_tokens(prompt + [b[p]], tools)]
            if max(sizes) > max_tokens:
                skips["over_max_tokens"] += 1
                continue
            for side in (a[p], b[p]):
                found = forge._leaks(row, prompt + [side], sealed)
                if found:
                    leaked.append(f"{kata_id} pair ({', '.join(found)})")
            pairs.append({"pair_id": "p" + fingerprint([clan, kata_id, best["rollout"]["rollout_id"],
                                                         other["rollout"]["rollout_id"]])[:12],
                          "trajectory_id": kata_id, "group": group, "prompt": prompt, "chosen": a[p],
                          "rejected": b[p], "chosen_rollout": best["rollout"]["rollout_id"],
                          "rejected_rollout": other["rollout"]["rollout_id"],
                          "chosen_score": best["verdict"].get("score"), "rejected_score": other["verdict"].get("score"),
                          "judged_by": _judged(best["judged_by"], other["judged_by"])})
            made += 1
    if leaked:
        shown = "; ".join(leaked[:forge.LEAK_EXAMPLES]) + (
            f"; and {len(leaked) - forge.LEAK_EXAMPLES} more" if len(leaked) > forge.LEAK_EXAMPLES else "")
        raise ContractError(f"forge refused: {len(leaked)} best-of-N examples of clan {clan!r} share a session, "
                            f"opening request or decision point with the sealed holdout or its shuriken drills: "
                            f"{shown}. Nothing was written; the attempts are kept")
    require(examples, f"clan {clan!r} has no clean winning attempt that fits {max_tokens} tokens "
            f"({tally['successes']} successes in {tally['finished']} finished attempts); the attempts are kept")

    redactions = [0]
    validation = forge._validation_groups(sorted({item["group"] for item in examples + pairs}),
                                          validation_fraction, seed)
    sides = {"train": [], "validation": []}
    for example in examples:
        example["messages"] = forge._scrub(example["messages"], redactions)
        example["tokens_estimate"] = forge.estimate_tokens(example["messages"], tools)
        sides["validation" if example["group"] in validation else "train"].append(example)
    for pair in pairs:
        for field in ("prompt", "chosen", "rejected"):
            pair[field] = forge._scrub(pair[field], redactions)
        pair["split"] = "validation" if pair["group"] in validation else "train"
        pair["tokens_estimate"] = max(forge.estimate_tokens(pair["prompt"] + [pair["chosen"]], tools),
                                      forge.estimate_tokens(pair["prompt"] + [pair["rejected"]], tools))
    side_of = {r["trajectory_id"]: side for side, group in sides.items() for r in group}
    for entry in kata:
        entry["status"] = status_of[entry["trajectory_id"]]
        if entry["status"] == "used":
            entry["split"] = side_of[entry["trajectory_id"]]
    for name in ("not_run", "skipped", "no_winner", "only_unclean_wins", "no_targets"):
        counts[name] = sum(1 for entry in kata if entry["status"] == name)
    counts["over_max_tokens"] = sum(1 for entry in kata if entry["status"] == "over_max_tokens")

    out = Path(out_dir) if out_dir else folder / "dataset"
    out.mkdir(parents=True, exist_ok=True)
    for side, group in sides.items():
        forge._write_jsonl(out / f"{side}.jsonl", group)
    forge._write_jsonl(out / PAIRS_FILE, pairs)
    tokens = {side: sum(r["tokens_estimate"] for r in group) for side, group in sides.items()}
    sizes = [r["tokens_estimate"] for group in sides.values() for r in group]
    pair_sides = {side: [pair for pair in pairs if pair["split"] == side] for side in sides}
    settings = {"finished_only": False, "max_tokens": max_tokens, "seed": seed,
                "validation_fraction": validation_fraction, "chars_per_token": forge.CHARS_PER_TOKEN}
    files = {name: digest_file(out / name) for name in ("train.jsonl", "validation.jsonl", PAIRS_FILE)}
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
            "attempts": {"path": str(attempts_path.resolve()), "sha256": digest_file(attempts_path)},
        },
        "counts": {**counts, "examples": {side: len(group) for side, group in sides.items()},
                   "target_turns": {side: sum(len(r["targets"]) for r in group) for side, group in sides.items()},
                   "tool_calls": sum(len(m.get("tool_calls") or []) for group in sides.values()
                                     for r in group for m in r["messages"]),
                   "groups": {side: len({r["group"] for r in group}) for side, group in sides.items()},
                   "redacted_strings": redactions[0],
                   "pairs": {side: len(group) for side, group in pair_sides.items()}},
        "tokens": {**tokens, "max_example": max(sizes), "mean_example": round(sum(sizes) / len(sizes)),
                   "basis": f"estimate: characters / {forge.CHARS_PER_TOKEN} plus {forge.MESSAGE_TOKENS} per message",
                   "pairs": {side: sum(pair["tokens_estimate"] for pair in group)
                             for side, group in pair_sides.items()}},
        "tools": tools,
        "tools_only_in_drills": sorted(drill_tools - {tool["name"] for tool in tools}),
        "leakage_check": {"holdout_trajectories": sealed["holdout_trajectories"],
                          "drill_cases": sealed["drill_cases"], "sessions": len(sealed["sessions"]),
                          "opening_requests": len(sealed["openings"]),
                          "decision_points": len(sealed["decisions"]), "leaks": 0},
        "kata": kata,
        "files": files,
        "method": "bestofn",
        "bestofn": {"student": student["id"], "n": n, "judge": judge_id, "temperature": temperature,
                    "kata_run": len(chosen), "kata_won": len(examples), "attempts": attempts_distinct,
                    "pairs": len(pairs), "provider": student.get("provider"), "model": student.get("model"),
                    "seed": seed, "pairs_per_kata": pairs_per_kata, "judged_by": tally["judged_by"],
                    "successes": tally["successes"], "unclean_wins": unclean,
                    "provider_errors": tally["provider_errors"], "pairs_skipped": skips},
        "spend": {key: spend.state[key] for key in ("usd", "cap_usd", "calls", "basis")},
    }
    manifest["dataset_digest"] = fingerprint({key: manifest[key] for key in
                                              ("clan", "settings", "tools", "files", "kata")})
    atomic_write_json(out / "manifest.json", manifest)
    report.update(manifest=manifest, out=str(out))
    return report


# ---------------------------------------------------------------------------
# Command line: sova forge bestofn (registered by cli._register_switchup_v1)
# ---------------------------------------------------------------------------


def _progress(done, total) -> None:
    if sys.stderr.isatty():
        sys.stderr.write(f"\r  attempts: {done}/{total}" + ("\n" if done == total else ""))
        sys.stderr.flush()


def _print_spend(spend: dict) -> None:
    cap = f" of a ${spend['cap_usd']} cap" if spend.get("cap_usd") is not None else ""
    print(f"  spent so far: ${spend['usd']}{cap}, {spend['calls']} live calls (token counts: {spend['basis']})")


def cmd_bestofn(args) -> int:
    student = trial.build_candidate(args.student, remote=args.remote, timeout=args.timeout)
    prices = bar_rules.load_prices(args.prices) if args.prices else None
    if args.judge in ("rules", VERIFIER_JUDGE):
        judge = args.judge
    else:
        judge = shinpan.build_judge(args.judge, remote=args.remote, timeout=args.timeout)
    options = verifier.options_from(args) if args.judge == VERIFIER_JUDGE else None
    if options and verifier.runner_for(options) is None:
        print("No docker image (--image) and no --allow-host: shell commands are refused in the sandbox, "
              "and a try with a refused command is not used for training.")
    report = build(args.state_dir, args.clan, student, n=args.n, judge=judge, temperature=args.temperature,
                   max_kata=args.max_kata, pairs_per_kata=args.pairs_per_kata, max_usd=args.max_usd,
                   prices=prices, max_tokens=args.max_tokens, validation_fraction=args.validation, seed=args.seed,
                   fresh=args.fresh, out_dir=args.out, verifier_options=options, progress=_progress)
    tally = report["attempts"]
    print(f"Best-of-{args.n} for clan {report['clan']!r}: {tally['kata_run']} kata, {tally['stored']} of "
          f"{tally['planned']} attempts kept ({tally['ran_now']} run now, {tally['rejudged']} judged again)")
    print(f"  finished {tally['finished']} ({tally['distinct']} distinct), successes {tally['successes']}, "
          f"provider errors {tally['provider_errors']}; judged by: "
          + (", ".join(f"{name} {count}" for name, count in tally["judged_by"].items()) or "-"))
    _print_spend(report["spend"])
    if report["stopped"]:
        print(f"  STOPPED: {report['stopped']}. No dataset was written; every attempt is kept. Run it again "
              "(kept attempts cost nothing), or raise --max-usd.", file=sys.stderr)
        return 1
    manifest = report["manifest"]
    counts, block = manifest["counts"], manifest["bestofn"]
    print(f"  dataset written to {report['out']}")
    print(f"  kata won {block['kata_won']} of {block['kata_run']}; no winner {counts['no_winner']}, only unclean "
          f"wins {counts['only_unclean_wins']}, over budget {counts['over_max_tokens']}")
    print(f"  examples: train {counts['examples']['train']}, validation {counts['examples']['validation']}; pairs: "
          f"train {counts['pairs']['train']}, validation {counts['pairs']['validation']} (skipped: "
          + ", ".join(f"{name} {count}" for name, count in block["pairs_skipped"].items()) + ")")
    check = manifest["leakage_check"]
    print(f"  leakage check: 0 shared with {check['holdout_trajectories']} sealed kata and {check['drill_cases']} drills")
    print(f"  Next: 'sova forge plan --clan {shlex.quote(manifest['clan'])} --method sft "
          f"--dataset {shlex.quote(report['out'])}'")
    return 0


def register(subparsers, add_state_args) -> None:
    """Add `bestofn` under `forge` without touching forge.py's own parser code."""
    import argparse
    parent = subparsers.choices["forge"]
    actions = next(a for a in parent._actions if isinstance(a, argparse._SubParsersAction))
    sub = actions.add_parser("bestofn", help="The student tries each train kata N times; its best clean attempts "
                                             "become examples, its failures preference pairs")
    add_state_args(sub)
    sub.add_argument("--clan", "--category", dest="clan", required=True, help="The clan (category) name or its file slug")
    sub.add_argument("--student", required=True, metavar="SPEC",
                     help="The model that makes the attempts: KIND or KIND:MODEL (live needs --remote)")
    sub.add_argument("--n", type=int, default=DEFAULT_N, help="Attempts per kata (default: %(default)s)")
    sub.add_argument("--judge", default="rules", metavar="rules|verifier|SPEC",
                     help="rules (offline, default), verifier (run in a sandbox where the repo can be rebuilt, "
                          "else rules) or a model, e.g. fireworks:MODEL (needs --remote)")
    sub.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE,
                     help="Sampling temperature for the attempts (default: %(default)s)")
    sub.add_argument("--max-kata", type=int, default=None, help="Most train kata to try (default: all)")
    sub.add_argument("--pairs-per-kata", type=int, default=DEFAULT_PAIRS_PER_KATA,
                     help="Most preference pairs per kata (default: %(default)s)")
    sub.add_argument("--max-usd", type=float, default=None,
                     help="The most to spend on live models for this clan's attempts, in total (required when live)")
    sub.add_argument("--prices", metavar="FILE",
                     help='JSON prices, {"model": {"input": 3.0, "output": 15.0}} in dollars per million tokens')
    sub.add_argument("--remote", action="store_true",
                     help="EXPLICIT opt-in to send your kata conversations to live models; keys come from the environment")
    sub.add_argument("--max-tokens", type=int, default=forge.DEFAULT_MAX_TOKENS,
                     help="Token budget per example, estimated; also the output size priced in the worst case "
                          "(default: %(default)s)")
    sub.add_argument("--validation", type=float, default=forge.DEFAULT_VALIDATION,
                     help="Share of session groups kept for validation (default: %(default)s)")
    sub.add_argument("--seed", default="switchit", help="Changes the sampling seeds, kata order and validation groups")
    sub.add_argument("--fresh", action="store_true", help="Start over: drop the kept attempts and the spend tally")
    sub.add_argument("--timeout", type=int, default=None, help="HTTP timeout seconds for live models")
    sub.add_argument("--out", default=None, help="Output folder (default: <state-dir>/forge/<clan>/bestofn/dataset)")
    verifier.add_sandbox_args(sub)
    sub.set_defaults(func=cmd_bestofn)
