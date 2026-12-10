"""Training rounds: one folder per attempt to improve a clan's model, from the plan to the verdict.

A round ties together what was trained on (a Forge dataset), what the run would cost (a Forge plan),
and whether the result earned a keep (the paired gate of `grading.compare_results`). It never launches
anything and never calls AWS: `round new` records and prints the plan, you approve and run it yourself,
and `round results` reads the per-case results you bring back.

    <state>/rounds/<round_id>/{round.json, manifest.json, plan.json, gate.json, report.md}
    <state>/rounds/ledger.jsonl            (append-only, one flushed line per action)

`round_id` is `r<NNN>-<slug>-<method>`, NNN one more than the highest number among existing folders.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

from switchit import bench, forge, grading
from switchit.contracts import ContractError, require
from switchit.storage import atomic_write_json

ROUNDS_VERSION = 1
METHODS = ("sft", "distill", "bestofn", "dpo")
# What the training run is, by round method: bestofn trains on the winners like sft; dpo on the pairs.
PLAN_METHOD = {"sft": "sft", "distill": "distill", "bestofn": "sft", "dpo": "dpo"}
# Where each method's dataset lives under forge/<clan>/ (dpo reads the bestofn folder).
DATASET_FOLDER = {"sft": "dataset", "distill": "distill/dataset", "bestofn": "bestofn/dataset",
                  "dpo": "bestofn/dataset"}
BUILD_COMMAND = {"sft": "sova forge dataset", "distill": "sova forge distill", "bestofn": "sova forge bestofn",
                 "dpo": "sova forge bestofn"}
# The method a dataset's manifest must declare (absent means sft). dpo uses best-of-N pairs.
MANIFEST_METHOD = {"sft": "sft", "distill": "distill", "bestofn": "bestofn", "dpo": "bestofn"}
STATUSES = ("planned", "blocked", "kept", "discarded")
LEDGER = "ledger.jsonl"
MAX_JOB_NAME = 63


# ---------------------------------------------------------------------------
# Folders, ledger, ids
# ---------------------------------------------------------------------------


def rounds_dir(state_dir) -> Path:
    return Path(state_dir) / "rounds"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _append_ledger(state_dir, line: dict) -> None:
    """One flushed line at a time; the file is never rewritten."""
    path = rounds_dir(state_dir) / LEDGER
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as stream:
        stream.write(json.dumps({"time": _now(), **line}, ensure_ascii=False, sort_keys=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def read_ledger(state_dir) -> list:
    path = rounds_dir(state_dir) / LEDGER
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _round_folders(state_dir) -> list:
    root = rounds_dir(state_dir)
    if not root.is_dir():
        return []
    return sorted(path for path in root.iterdir() if path.is_dir() and _number(path.name) is not None)


def _number(name: str):
    head = name.split("-", 1)[0]
    return int(head[1:]) if head[:1] == "r" and head[1:].isdigit() else None


def _next_number(state_dir) -> int:
    return max((_number(path.name) for path in _round_folders(state_dir)), default=0) + 1


def round_id_for(number: int, clan: str, method: str) -> str:
    return f"r{number:03d}-{bench.category_slug(clan)}-{method}"


def load_round(state_dir, round_id: str) -> tuple:
    """(folder, round.json) for an id; a bare `r003` prefix works when only one round has it."""
    require(isinstance(round_id, str) and round_id, "give a round id (see 'sova forge round list')")
    folders = {path.name: path for path in _round_folders(state_dir)}
    if round_id not in folders:
        matches = [name for name in folders if name.startswith(round_id + "-")]
        require(len(matches) == 1, f"no round {round_id!r} in this state folder (see 'sova forge round list')"
                if not matches else f"{round_id!r} matches more than one round; give the full id")
        round_id = matches[0]
    path = folders[round_id] / "round.json"
    require(path.is_file(), f"round {round_id} has no round.json")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise ContractError(f"{path}: not JSON ({error})") from None
    require(document.get("rounds_version") == ROUNDS_VERSION, f"{path}: unsupported rounds_version")
    return folders[round_id], document


# ---------------------------------------------------------------------------
# round new
# ---------------------------------------------------------------------------


def _dataset_dir(state_dir, clan: str, method: str, dataset=None) -> Path:
    if dataset:
        return Path(dataset)
    return forge.forge_dir(state_dir, clan) / DATASET_FOLDER[method]


def _job_name(round_id: str) -> str:
    return f"forge-{round_id}"[:MAX_JOB_NAME].strip("-")


def _check_dataset(manifest: dict, method: str, dataset_dir: Path) -> None:
    declared = manifest.get("method", "sft")
    want = MANIFEST_METHOD[method]
    require(declared == want,
            f"{dataset_dir} holds a {declared!r} dataset, but a {method} round needs a {want!r} one; "
            f"build it with '{BUILD_COMMAND[method]}' or point --dataset at the right folder")
    if method == "dpo":
        require("pairs.jsonl" in manifest.get("files", {}),
                f"{dataset_dir} has no pairs.jsonl; a dpo round trains on best-of-N pairs. "
                "Run 'sova forge bestofn' with enough tries to get failed attempts to pair with the winners")


def _summarise_dataset(manifest: dict, dataset_dir: Path, method: str) -> dict:
    counts = manifest.get("counts", {})
    return {"path": str(dataset_dir.resolve()), "digest": manifest["dataset_digest"],
            "method": manifest.get("method", "sft"), "examples": counts.get("examples"),
            "pairs": counts.get("pairs")}


def _summarise_plan(plan: dict) -> dict:
    keys = ("runnable", "training_method", "instance", "rate_usd_per_hour", "runtime_cap_seconds",
            "expected_cost_usd", "cost_at_cap_usd", "command", "launch")
    summary = {key: plan.get(key) for key in keys}
    summary["runnable"] = bool(plan.get("runnable"))
    if plan.get("requires"):
        summary["requires"] = list(plan["requires"])
    return summary


def new_round(state_dir, clan: str, method: str, dataset=None, after: str = None, note: str = None,
              job_name: str = None) -> dict:
    """Record a round: check the dataset, plan the run, write the folder. Launches nothing."""
    require(method in METHODS, f"method must be one of {', '.join(METHODS)}")
    if method == "dpo":
        require("dpo" in forge.METHODS,
                "this Forge has no dpo method yet, so there is no run to plan; use --method bestofn to train "
                "on the winners (SFT), or update Sova Kit")
    clan, _, _ = forge.resolve_clan(state_dir, clan)
    parent = None
    if after:
        parent_folder, parent_round = load_round(state_dir, after)
        require(parent_round["clan"] == clan,
                f"round {parent_round['round_id']} is for clan {parent_round['clan']!r}, not {clan!r}")
        parent = parent_round["round_id"]
    dataset_dir = _dataset_dir(state_dir, clan, method, dataset)
    require((dataset_dir / "manifest.json").is_file(),
            f"no dataset for a {method} round at the expected place; build it with '{BUILD_COMMAND[method]}' "
            "or give --dataset")
    manifest = forge.load_dataset(dataset_dir)
    require(manifest["clan"] == clan, f"{dataset_dir} holds clan {manifest['clan']!r}, not {clan!r}")
    _check_dataset(manifest, method, dataset_dir)

    root = rounds_dir(state_dir)
    root.mkdir(parents=True, exist_ok=True)
    number = _next_number(state_dir)
    while True:
        round_id = round_id_for(number, clan, method)
        folder = root / round_id
        try:
            folder.mkdir()
            break
        except FileExistsError:
            number += 1
    try:
        plan = forge.build_plan(state_dir, clan, PLAN_METHOD[method], dataset_dir=dataset_dir,
                                job_name=job_name or _job_name(round_id))
        require(plan.get("launched") is False, "a plan must never be launched by recording a round")
        spend = manifest.get("spend") or {}
        document = {
            "rounds_version": ROUNDS_VERSION, "round_id": round_id, "clan": clan,
            "slug": bench.category_slug(clan), "method": method, "created_at": _now(),
            "status": "planned" if plan.get("runnable") else "blocked", "parent_round": parent, "note": note,
            "dataset": _summarise_dataset(manifest, dataset_dir, method), "plan": _summarise_plan(plan),
            "data_spend_usd": spend.get("usd") or 0,
        }
        atomic_write_json(folder / "manifest.json", manifest)
        atomic_write_json(folder / "plan.json", plan)
        atomic_write_json(folder / "round.json", document)
    except BaseException:
        for leftover in folder.iterdir():
            leftover.unlink()
        folder.rmdir()
        raise
    _append_ledger(state_dir, {"action": "new", "round_id": round_id, "clan": clan, "method": method,
                               "expected_cost_usd": document["plan"]["expected_cost_usd"],
                               "cost_at_cap_usd": document["plan"]["cost_at_cap_usd"],
                               "data_spend_usd": document["data_spend_usd"]})
    return {"round": document, "plan": plan, "folder": folder}


# ---------------------------------------------------------------------------
# round results
# ---------------------------------------------------------------------------


def drill_digests(state_dir, round_id: str) -> dict:
    """{case_id: digest} for the drills the round's dataset was checked against (manifest.json names them).

    A drill's digest is `grading.digest` of its opening request (the first user message), the text a
    training case would share if the drill leaked into training. Refused when the drills file is gone or
    changed since the dataset was built, since a replay could then not be matched to its drills."""
    folder, _ = load_round(state_dir, round_id)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    source = (manifest.get("sources") or {}).get("drills") or {}
    path = source.get("path")
    require(isinstance(path, str) and Path(path).is_file(),
            f"round {folder.name}: its drills file ({path or 'not recorded'}) is not here, so the replay's cases "
            "cannot be given digests for --train-digests")
    drills = bench.load_tests(path)
    require(drills["digest"] == source.get("digest"),
            f"round {folder.name}: the drills at {path} changed since the dataset was built; "
            "--train-digests cannot be checked against them")
    return {str(case["case_id"]): grading.digest(_opening(case)) for case in drills["cases"]}


def _opening(case: dict):
    for message in case.get("messages") or []:
        if isinstance(message, dict) and message.get("role") == "user" and isinstance(message.get("content"), str) \
                and message["content"].strip():
            return message["content"]
    return case.get("messages") or []


def read_replay(path, pass_threshold=None, digests: dict = None) -> tuple:
    """Split the worker's replay.json (`{case_id, base, adapter}` per drill) into base and candidate results.

    A case passes on its score, not on `same_action`: that flag is true for any non-empty text reply, which
    would pass every text drill whatever it says. A tool drill passes when score >= `pass_threshold`
    (default 0.5, the gate's own). A text drill's score starts at bench.TEXT_BASE for any reply, so only the
    part above that base is compared with the threshold (the reply must be at least that similar to the
    recorded one). A result with no score falls back to `same_action`. Drills the base already handled are
    marked suite=regression, so a candidate that breaks one fails the gate; the rest are suite=improve.

    The worker's lines carry no digest. With `digests` (`drill_digests`), each record gets its drill's
    digest so `--train-digests` can be checked; a case that is not one of those drills is refused."""
    threshold = grading.GATE_DEFAULTS["pass_threshold"] if pass_threshold is None else pass_threshold
    text = Path(path).read_text(encoding="utf-8")
    try:
        document = json.loads(text)
    except ValueError:
        document = [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(document, dict):
        document = document.get("cases") or document.get("lines") or document.get("replay")
    require(isinstance(document, list) and document, f"{path}: expected a list of {{case_id, base, adapter}} lines")
    base, candidate = {}, {}
    for line in document:
        require(isinstance(line, dict) and line.get("case_id") is not None
                and isinstance(line.get("base"), dict) and isinstance(line.get("adapter"), dict),
                f"{path}: every line needs case_id, base and adapter results")
        case_id = str(line["case_id"])
        require(case_id not in base, f"{path}: case id appears twice ({len(base)} cases read before it)")
        before, after = line["base"], line["adapter"]
        for side in (before, after):
            require(isinstance(side.get("same_action"), bool) or isinstance(side.get("score"), (int, float)),
                    f"{path}: a result has neither same_action nor score")
        suite = "regression" if _matched(before, threshold) else "improve"
        base[case_id] = _record(case_id, before, suite, threshold)
        candidate[case_id] = _record(case_id, after, suite, threshold)
        if digests is not None:
            require(case_id in digests, f"{path}: case {case_id!r} is not one of the round's drills")
            base[case_id]["digest"] = candidate[case_id]["digest"] = digests[case_id]
    return base, candidate


def _matched(result: dict, threshold: float) -> bool:
    score = result.get("score")
    if isinstance(score, (int, float)) and not isinstance(score, bool):
        if result.get("kind") != "tool" and result.get("kind") is not None:
            if result.get("outcome") in ("error", "empty", "unexpected_tool_call"):
                return False
            # a text reply is worth TEXT_BASE however wrong it is; compare only what it earned above that
            score = (score - bench.TEXT_BASE) / (1 - bench.TEXT_BASE)
        elif result.get("outcome") in ("error", "no_tool_call", "wrong_tool"):
            return False
        return score >= threshold
    return result["same_action"]


def _record(case_id: str, result: dict, suite: str, threshold: float) -> dict:
    record = {"case_id": case_id, "passed": _matched(result, threshold), "suite": suite}
    for key in ("score", "outcome", "latency_ms"):
        if isinstance(result.get(key), (int, float, str)) and not isinstance(result.get(key), bool):
            record[key] = result[key]
    return record


def _pct(value) -> str:
    return "-" if value is None else f"{value:.3f}"


def _money(value) -> str:
    return "not known" if value is None else f"${value:,.2f}"


def _sentence_reason(comparison: dict) -> str:
    gate = comparison["gate"]
    if gate["passed"]:
        return f"the gate passed: all {len(comparison['checks'])} checks held"
    return "the gate failed: " + "; ".join(gate["reasons"])


def build_report(document: dict, manifest: dict, comparison: dict, actual_cost_usd) -> str:
    """One page of markdown: what changed, the numbers, every failed check, the cost, the verdict."""
    summary, gate = comparison["summary"], comparison["gate"]
    kept = gate["passed"]
    verdict = "KEEP" if kept else "DISCARD"
    dataset, plan = document["dataset"], document["plan"]
    examples = dataset.get("examples") or {}
    reason = _sentence_reason(comparison)
    lines = [f"# Round {document['round_id']}", "",
             f"**Verdict: {verdict}.** {reason[0].upper() + reason[1:]}.",
             "", "## What changed", "",
             f"- Clan: {document['clan']}",
             f"- Method: {document['method']} (training run: {plan.get('training_method') or 'not planned'})",
             f"- Dataset digest: `{dataset['digest']}`",
             f"- Examples: train {examples.get('train', '-')}, validation {examples.get('validation', '-')}"]
    if dataset.get("pairs"):
        pairs = dataset["pairs"]
        lines.append(f"- Pairs: train {pairs.get('train', '-')}, validation {pairs.get('validation', '-')}")
    lines.append(f"- Parent round: {document.get('parent_round') or 'none'}")
    for block, fields in (("distill", (("teacher", "Teacher"),)),
                          ("bestofn", (("student", "Student"), ("judge", "Judge")))):
        for key, label in fields:
            value = (manifest.get(block) or {}).get(key)
            if value:
                lines.append(f"- {label}: {value}")
    if document.get("note"):
        lines.append(f"- Note: {document['note']}")
    difference = summary["difference"]
    regression = summary["regression_set"]
    lines += ["", "## Results", "",
              f"- Cases: {summary['paired_cases']} paired",
              f"- Pass rate: base {_pct(summary['base_pass_rate'])}, candidate {_pct(summary['candidate_pass_rate'])}",
              f"- Difference: {difference['mean']} (95% range {difference['low']} to {difference['high']}), "
              f"mode {gate['mode']}",
              f"- McNemar p: {summary['mcnemar_p']}",
              f"- Repaired {summary['repaired']}, regressed {summary['regressed']}, kept passing "
              f"{summary['unchanged_pass']}, still failing {summary['unchanged_fail']}",
              (f"- Regression set: not applicable (the base passed none of the {summary['paired_cases']} drills, "
               "so none can regress; behaviour outside the drills is not covered)"
               if regression.get("not_applicable") else
               f"- Regression set: {regression['regressed']} of {regression['cases']} regressed")]
    failed = [c for c in comparison["checks"] if not c["passed"]]
    lines += ["", "## Failed checks", ""]
    lines += [f"- {c['check']}: {c['detail']}" for c in failed] or ["- None"]
    lines += ["", "## Cost", "",
              f"- Expected: {_money(plan.get('expected_cost_usd'))}",
              f"- At the duration cap: {_money(plan.get('cost_at_cap_usd'))}",
              f"- Data spend: {_money(document.get('data_spend_usd'))}",
              f"- Actual: {_money(actual_cost_usd)}",
              "", "## Verdict", "",
              f"{verdict}: " + ("this round's result earned its keep: the gate passed." if kept else
                               "do not use this round's result; the reasons are the failed checks above."), ""]
    return "\n".join(lines)


def _regate(comparison: dict) -> None:
    failed = [check for check in comparison["checks"] if not check["passed"]]
    comparison["gate"]["passed"] = not failed
    comparison["gate"]["reasons"] = [f"{check['check']}: {check['detail']}" for check in failed]


def _replay_regression_set(comparison: dict) -> None:
    """With --replay the regression set is the drills the base passed. When it passed none, the set is
    empty by construction and no drill can regress (a regression needs a base pass), so a missing set is
    marked not applicable instead of failed. Every other check stands; the report says so."""
    summary = comparison["summary"]
    if summary["regression_set"]["cases"] or summary["unchanged_pass"] or summary["regressed"]:
        return
    for check in comparison["checks"]:
        if check["check"] == "regression_set_present" and not check["passed"]:
            check.update(passed=True, not_applicable=True,
                         detail=f"not applicable: the base passed none of the {summary['paired_cases']} drills, "
                                "so none can regress")
            summary["regression_set"]["not_applicable"] = True
    _regate(comparison)


def _check_score_difference(comparison: dict, mode, margin) -> None:
    """When every case has a score, the paired score difference must hold too (pass/fail alone hides a
    candidate whose answers got worse without crossing the line). Adds one check and updates the gate."""
    interval = comparison["summary"].get("score_difference")
    if not interval:
        return
    noninferior = (mode or grading.GATE_DEFAULTS["mode"]) == "noninferior"
    limit = -(grading.GATE_DEFAULTS["margin"] if margin is None else margin) if noninferior else 0.0
    low = interval["low"]
    ok = low is not None and (low >= limit if noninferior else low > limit)
    detail = (f"score difference {interval['mean']} (95% {low} to {interval['high']}), "
              f"low end must be {'at least' if noninferior else 'above'} {limit}")
    comparison["checks"].append({"check": "score_difference_holds", "passed": bool(ok), "detail": detail})
    if not ok:
        comparison["gate"]["passed"] = False
        comparison["gate"]["reasons"].append(f"score_difference_holds: {detail}")


def record_results(state_dir, round_id: str, base: dict, candidate: dict, *, mode: str = None,
                   min_cases: int = None, alpha: float = None, margin: float = None, train_digests=None,
                   actual_cost_usd=None, max_cost_ratio=None, max_latency_ratio=None, pass_threshold=None,
                   max_regression_set_regressions=None, inputs: dict = None, replay: bool = False) -> dict:
    """Compare, write gate.json and report.md, set the round's status and append a ledger line.

    `replay`: the results came from `read_replay`, whose regression set is the drills the base passed."""
    folder, document = load_round(state_dir, round_id)
    if actual_cost_usd is not None:
        require(isinstance(actual_cost_usd, (int, float)) and actual_cost_usd >= 0,
                "--actual-cost-usd must be a number of dollars, zero or more")
    comparison = grading.compare_results(
        base, candidate, train_digests, mode=mode, min_cases=min_cases, alpha=alpha, margin=margin,
        max_cost_ratio=max_cost_ratio, max_latency_ratio=max_latency_ratio, pass_threshold=pass_threshold,
        max_regression_set_regressions=max_regression_set_regressions)
    if replay:
        _replay_regression_set(comparison)
    _check_score_difference(comparison, mode, margin)
    passed = comparison["gate"]["passed"]
    if actual_cost_usd is None:
        actual_cost_usd = document.get("actual_cost_usd")
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    now = _now()
    verdict = "keep" if passed else "discard"
    gate = {"rounds_version": ROUNDS_VERSION, "round_id": document["round_id"], "time": now, "passed": passed,
            "verdict": verdict, "reason": _sentence_reason(comparison), "inputs": inputs or {},
            "comparison": comparison}
    summary = comparison["summary"]
    document.update(status="kept" if passed else "discarded", actual_cost_usd=actual_cost_usd,
                    result={"time": now, "gate_passed": passed, "verdict": verdict,
                            "paired_cases": summary["paired_cases"], "base_pass_rate": summary["base_pass_rate"],
                            "candidate_pass_rate": summary["candidate_pass_rate"],
                            "difference": summary["difference"], "mcnemar_p": summary["mcnemar_p"]})
    atomic_write_json(folder / "gate.json", gate)
    report = build_report(document, manifest, comparison, actual_cost_usd)
    tmp = folder / "report.md.tmp"
    tmp.write_text(report, encoding="utf-8")
    os.replace(tmp, folder / "report.md")
    atomic_write_json(folder / "round.json", document)
    _append_ledger(state_dir, {"action": "results", "round_id": document["round_id"], "clan": document["clan"],
                               "method": document["method"], "gate_passed": passed, "verdict": verdict,
                               "actual_cost_usd": actual_cost_usd})
    return {"round": document, "gate": gate, "comparison": comparison, "folder": folder, "report": report}


# ---------------------------------------------------------------------------
# round list
# ---------------------------------------------------------------------------


def list_rounds(state_dir, clan: str = None) -> dict:
    rows = []
    for folder in _round_folders(state_dir):
        path = folder / "round.json"
        if not path.is_file():
            continue
        document = json.loads(path.read_text(encoding="utf-8"))
        if clan and document["clan"] != clan and document.get("slug") != clan:
            continue
        counts = document["dataset"].get("pairs") if document["method"] == "dpo" else document["dataset"].get("examples")
        result = document.get("result") or {}
        rows.append({"round_id": document["round_id"], "clan": document["clan"], "method": document["method"],
                     "status": document["status"], "examples": sum((counts or {}).values()) if counts else None,
                     "expected_cost_usd": document["plan"].get("expected_cost_usd"),
                     "actual_cost_usd": document.get("actual_cost_usd"),
                     "difference": (result.get("difference") or {}).get("mean"),
                     "data_spend_usd": document.get("data_spend_usd") or 0})

    def total(key):
        return round(sum(row[key] for row in rows if isinstance(row[key], (int, float))), 4)

    return {"rounds": rows, "totals": {"rounds": len(rows), "data_spend_usd": total("data_spend_usd"),
                                       "expected_cost_usd": total("expected_cost_usd"),
                                       "actual_cost_usd": total("actual_cost_usd")}}


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def _print_plan(document: dict, plan: dict, folder: Path) -> None:
    print(f"Round {document['round_id']} recorded as {document['status']}; NOT launched. Saved to {folder}")
    print(f"  method: {document['method']} (training run: {plan.get('training_method') or 'none planned'})"
          + (f"; after {document['parent_round']}" if document.get("parent_round") else ""))
    dataset = document["dataset"]
    print(f"  dataset digest: {dataset['digest']}; examples {dataset['examples']}"
          + (f"; pairs {dataset['pairs']}" if dataset.get("pairs") else ""))
    print(f"  runnable now: {'yes' if plan.get('runnable') else 'no'}")
    if plan.get("instance"):
        print(f"  instance: {plan['instance']} at ${plan.get('rate_usd_per_hour')}/hour (on-demand, us-east-1)")
    if plan.get("expected_cost_usd") is not None:
        print(f"  estimate: about ${plan['expected_cost_usd']}")
    if plan.get("runtime_cap_seconds"):
        print(f"  duration cap: {plan['runtime_cap_seconds'] // 60} minutes, at most "
              f"${plan.get('cost_at_cap_usd')} of instance time")
    print(f"  data spend so far: ${document['data_spend_usd']}")
    for need in plan.get("requires", []):
        print(f"  needs: {need}")
    if plan.get("note"):
        print(f"  {plan['note']}")
    if plan.get("command"):
        print(f"  stage the bundle (local files only):\n    {plan['command']}")
    if plan.get("runnable") and plan.get("launch"):
        print(f"  after approval, launch:\n    {plan['launch']}")
    print(f"  {plan['approval']}")
    print(f"  Next: after the run, 'sova forge round results --round {document['round_id']} --replay replay.json'")
    print("  With --replay, the drills the base already passes are the regression set: by default one of them "
          "broken discards the round (--max-regression-set-regressions)")


def cmd_new(args) -> int:
    result = new_round(args.state_dir, args.clan, args.method, dataset=args.dataset, after=args.after,
                       note=args.note, job_name=args.job_name)
    _print_plan(result["round"], result["plan"], result["folder"])
    return 0


def cmd_results(args) -> int:
    both = args.base is not None and args.candidate is not None
    require(both != (args.replay is not None) and (args.base is None) == (args.candidate is None),
            "give either --base and --candidate, or --replay, not both")
    load_round(args.state_dir, args.round)  # an unknown round is refused before any file is read
    try:
        if args.replay:
            # the worker's lines carry no digest: with --train-digests, take each drill's from the round's drills
            digests = drill_digests(args.state_dir, args.round) if args.train_digests else None
            base, candidate = read_replay(args.replay, args.pass_threshold, digests)
        else:
            base, candidate = grading.read_results(args.base), grading.read_results(args.candidate)
        digests = grading.read_digests(args.train_digests) if args.train_digests else None
    except (OSError, ValueError) as error:
        sys.exit(f"forge round results: {error}")
    inputs = {"replay": bool(args.replay), "cases": len(base), "train_digests": bool(args.train_digests)}
    outcome = record_results(
        args.state_dir, args.round, base, candidate, mode=args.mode, min_cases=args.min_cases, alpha=args.alpha,
        margin=args.margin, train_digests=digests, actual_cost_usd=args.actual_cost_usd,
        max_cost_ratio=args.max_cost_ratio, max_latency_ratio=args.max_latency_ratio,
        pass_threshold=args.pass_threshold, max_regression_set_regressions=args.max_regression_set_regressions,
        inputs=inputs, replay=bool(args.replay))
    if args.json:
        print(json.dumps({"round_id": outcome["round"]["round_id"], "status": outcome["round"]["status"],
                          "gate": outcome["gate"]}, indent=1))
    else:
        print(outcome["report"])
        print(f"Report saved to {outcome['folder'] / 'report.md'}; round is now {outcome['round']['status']}.")
    return 0 if outcome["gate"]["passed"] else 1


def _cell(value, kind="text") -> str:
    if value is None:
        return "-"
    if kind == "money":
        return f"${value:,.2f}"
    if kind == "diff":
        return f"{value:+.3f}"
    return str(value)


def cmd_list(args) -> int:
    listing = list_rounds(args.state_dir, args.clan)
    if args.json:
        print(json.dumps(listing, indent=1))
        return 0
    rows = listing["rounds"]
    if not rows:
        print("No rounds yet. Start one with 'sova forge round new --clan CLAN --method sft'.")
        return 0
    header = ("round", "clan", "method", "status", "examples", "expected", "actual", "difference")
    table = [header] + [(r["round_id"], r["clan"], r["method"], r["status"], _cell(r["examples"]),
                         _cell(r["expected_cost_usd"], "money"), _cell(r["actual_cost_usd"], "money"),
                         _cell(r["difference"], "diff")) for r in rows]
    widths = [max(len(row[i]) for row in table) for i in range(len(header))]
    for row in table:
        print("  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip())
    totals = listing["totals"]
    print(f"{totals['rounds']} rounds; data spend ${totals['data_spend_usd']:,.2f}, expected cost "
          f"${totals['expected_cost_usd']:,.2f}, actual cost ${totals['actual_cost_usd']:,.2f}")
    return 0


def _forge_actions(subparsers):
    import argparse
    parent = subparsers.choices["forge"]
    return next(a for a in parent._actions if isinstance(a, argparse._SubParsersAction))


def register(subparsers, add_state_args) -> None:
    gate = grading.GATE_DEFAULTS
    forge_actions = _forge_actions(subparsers)
    top = forge_actions.add_parser("round", help="Training rounds: plan a run, then keep or discard it on its results")
    actions = top.add_subparsers(dest="round_command", required=True)

    sub = actions.add_parser("new", help="Record a round and print its plan; launches nothing")
    add_state_args(sub)
    sub.add_argument("--clan", "--category", dest="clan", required=True, help="The clan (category) name or its file slug")
    sub.add_argument("--method", required=True, choices=METHODS,
                     help="sft, distill (teacher data), bestofn (winners, trained as sft) or dpo (pairs)")
    sub.add_argument("--dataset", help="Dataset folder (default: the one this method builds for the clan)")
    sub.add_argument("--after", metavar="ROUND", help="The round this one follows")
    sub.add_argument("--note", help="A line for the report")
    sub.add_argument("--job-name", help="Name of the training job (default: from the round id)")
    sub.set_defaults(func=cmd_new)

    sub = actions.add_parser("results", help="Compare a run's results with its base, keep or discard (exit 1 on discard)")
    add_state_args(sub)
    sub.add_argument("--round", required=True, help="The round id (or its r003 prefix)")
    sub.add_argument("--base", help="Per-case results of the base model (with --candidate)")
    sub.add_argument("--candidate", help="Per-case results of the trained model, same case ids")
    sub.add_argument("--replay", help="The worker's replay.json instead of --base and --candidate")
    sub.add_argument("--mode", choices=("improve", "noninferior"), default=gate["mode"])
    sub.add_argument("--min-cases", type=int, default=gate["min_cases"])
    sub.add_argument("--alpha", type=float, default=gate["alpha"])
    sub.add_argument("--margin", type=float, default=gate["margin"], help="Non-inferiority margin on the pass rate")
    sub.add_argument("--pass-threshold", type=float, default=gate["pass_threshold"],
                     help="Score that counts as a pass when a case has only a score")
    sub.add_argument("--max-regression-set-regressions", type=int, default=gate["max_regression_set_regressions"])
    sub.add_argument("--max-cost-ratio", type=float, default=None, help="Candidate/base cost limit (needs cost_usd per case)")
    sub.add_argument("--max-latency-ratio", type=float, default=None, help="Candidate/base latency limit")
    sub.add_argument("--train-digests",
                     help="Digests of the training cases; any shared with an evaluation case fails the gate. With "
                          "--replay, each drill's digest is grading.digest of its opening request, taken from the "
                          "round's drills; give your training cases' digests the same way")
    sub.add_argument("--actual-cost-usd", type=float, default=None, help="What the run really cost")
    sub.add_argument("--json", action="store_true", help="Print the gate as JSON")
    sub.set_defaults(func=cmd_results)

    sub = actions.add_parser("list", help="Rounds with status, cost and difference, and the totals")
    add_state_args(sub)
    sub.add_argument("--clan", "--category", dest="clan", help="Only this clan")
    sub.add_argument("--json", action="store_true", help="Print as JSON")
    sub.set_defaults(func=cmd_list)
