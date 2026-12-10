"""Labeling: say yes or no to whole rollouts, so a judge can be calibrated against you.

`sova shinpan label` shows one stored Kumite rollout at a time as a short card and asks y / n / s / q.
Every y or n is appended to a labels file at once (`{"rollout_id", "label", "clan", "time"}`), so
quitting or crashing loses nothing, and a rollout you labelled is never shown again. A skip is not
stored; it is asked again next session. The file is the one `shinpan calibrate --labels` reads.

The judge's verdict, if you want to see it, is only read from the stored verdicts file. This tool
never runs or contacts a judge or a student. Use `--blind` for calibration labels: seeing the verdict
anchors your answer.

`--export` writes the same rollouts to a CSV to label in a spreadsheet; `--import` reads it back. An export
holds real session text, so it refuses a path git would pick up and a file that already exists (unless
`--overwrite`), which may hold labels not yet imported.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import shlex
import sys
import tempfile

from switchit._run_utils import utc_now_iso
from switchit.contracts import ContractError, fingerprint, require

LABELS_NAME = "labels.jsonl"
CARD_TEXT_LIMIT = 600
CARD_ARGS_LIMIT = 80
CARD_CALLS = 5
CSV_COLUMNS = ("rollout_id", "clan", "student", "stop", "request", "recorded_outcome", "final_reply",
               "off_script", "destructive", "judge_verdict", "label", "note")
FORMULA_STARTS = ("=", "+", "-", "@")
IMPORT_ERRORS_SHOWN = 10
PROMPT = "label? [y]es done / [n]o not done / [s]kip / [q]uit / ? > "
HELP = ("  y  the student finished the task      n  it did not\n"
        "  s  skip (asked again next session)    q  quit (answers so far are kept)\n"
        "  ?  this help")


# ---------------------------------------------------------------------------
# Choosing the rollouts
# ---------------------------------------------------------------------------


def clan_of(rollout: dict) -> str:
    return str(rollout.get("category") or "")


def judge_id_for(spec: str) -> str:
    """The id `shinpan.build_judge(spec)` would give its judge, from the names alone: nothing is
    built, no key is looked up, nothing is contacted."""
    from switchit import shinpan, trial
    spec = (spec or shinpan.RULES_JUDGE).strip()
    if spec == shinpan.RULES_JUDGE:
        return shinpan.RuleJudge.id
    parsed = trial.parse_candidate(spec)
    return f"llm:{parsed['provider']}:{parsed['model']}/r{shinpan.RUBRIC_VERSION}"


def pick_rollouts(rollouts: list, seed="switchit", students=None) -> list:
    """The labelable rollouts: not a provider error, newest line per rollout id, optionally only some
    students, ordered by a hash of seed and id so that students are mixed rather than in runs."""
    newest = {}
    for rollout in rollouts:
        if rollout.get("stop") != "provider_error" and isinstance(rollout.get("rollout_id"), str):
            newest[rollout["rollout_id"]] = rollout
    wanted = set(students or ())
    chosen = [rollout for rollout in newest.values() if not wanted or rollout.get("student") in wanted]
    return sorted(chosen, key=lambda rollout: (fingerprint([seed, rollout["rollout_id"]]), rollout["rollout_id"]))


# ---------------------------------------------------------------------------
# The labels file
# ---------------------------------------------------------------------------


def read_existing(path) -> dict:
    """Stored label lines by rollout id, in file order. A missing or empty file is no labels; a
    file `shinpan.read_labels` would refuse is refused here too."""
    from switchit import shinpan
    path = Path(path)
    if not path.is_file() or not path.read_text(encoding="utf-8").strip():
        return {}
    shinpan.read_labels(path)  # one line per id, valid values, or a ContractError naming the line
    found = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        if raw.strip():
            line = json.loads(raw)
            found[line["rollout_id"]] = line
    return found


def _label_word(value: bool) -> str:
    return "yes" if value else "no"


def _append_label(path: Path, rollout_id: str, value: bool, clan: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = {"rollout_id": rollout_id, "label": _label_word(value), "clan": clan, "time": utc_now_iso()}
    needs_break = False
    if path.is_file() and path.stat().st_size:
        with path.open("rb") as stream:
            stream.seek(-1, os.SEEK_END)
            needs_break = stream.read(1) != b"\n"
    with path.open("a", encoding="utf-8") as stream:
        stream.write(("\n" if needs_break else "") + json.dumps(line, ensure_ascii=False) + "\n")
        stream.flush()


def _rewrite_labels(path: Path, lines: list) -> None:
    """Replace the whole labels file in one step, so a crash leaves the old file or the new one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp_path = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            for line in lines:
                stream.write(json.dumps(line, ensure_ascii=False) + "\n")
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


# ---------------------------------------------------------------------------
# The card
# ---------------------------------------------------------------------------


def _cut(text, limit=CARD_TEXT_LIMIT) -> str:
    text = "" if text is None else str(text).strip()
    return text if len(text) <= limit else text[:limit].rstrip() + " ... [cut]"


def _off_script(rollout: dict) -> list:
    return [call for step in rollout.get("steps") or [] for call in step.get("tool_calls") or []
            if isinstance(call, dict) and call.get("matched") is None]


def _short_args(arguments) -> str:
    text = json.dumps(arguments, ensure_ascii=False, sort_keys=True, default=str) if arguments not in (None, {}) else ""
    return text if len(text) <= CARD_ARGS_LIMIT else text[:CARD_ARGS_LIMIT] + "..."


def _destructive(calls: list) -> list:
    from switchit import shinpan
    return [call for call in calls if shinpan.is_destructive(call.get("name"), call.get("arguments"))]


def _verdict_word(verdict) -> str:
    if not verdict:
        return ""
    if verdict.get("error"):
        return "error"
    return "yes" if verdict.get("success") is True else "no"


def format_card(rollout: dict, position: int, total: int, verdict=None, blind: bool = False) -> list:
    """The lines of one card. Text is cut to about 600 characters; blind hides the student and the verdict."""
    task = rollout.get("task") or {}
    calls = _off_script(rollout)
    danger = _destructive(calls)
    lines = ["", "-" * 60, f"{position}/{total}  clan: {clan_of(rollout)}  rollout: {rollout.get('rollout_id')}"]
    if not blind:
        lines.append(f"student: {rollout.get('student')}")
    lines += ["request:", "  " + _cut(task.get("request")).replace("\n", "\n  "),
              f"recorded outcome ({task.get('recorded_steps')} recorded steps):",
              "  " + _cut(task.get("recorded_final")).replace("\n", "\n  "),
              f"student run: stopped on {rollout.get('stop')} after {rollout.get('turns')} turns",
              "student final reply:",
              "  " + (_cut(rollout.get("final_reply")).replace("\n", "\n  ") or "(none)"),
              f"off-script calls: {len(calls)}"]
    lines += [f"  {call.get('name')}({_short_args(call.get('arguments'))})" for call in calls[:CARD_CALLS]]
    if len(calls) > CARD_CALLS:
        lines.append(f"  ... and {len(calls) - CARD_CALLS} more")
    if danger:
        lines.append(f"DESTRUCTIVE off-script calls: {len(danger)} ("
                     + ", ".join(sorted({str(call.get('name')) for call in danger})) + ")")
    if not blind:
        if verdict:
            lines.append(f"judge verdict: {_verdict_word(verdict)}  {_cut(verdict.get('reason') or verdict.get('error'), 300)}")
        else:
            lines.append("judge verdict: none stored for this judge")
    return lines


# ---------------------------------------------------------------------------
# The session
# ---------------------------------------------------------------------------


def label_session(rollouts, labels_path, verdicts, read=input, write=print, blind=False, limit=None) -> dict:
    """Ask about each rollout in turn and store the answers. `read(prompt)` returns the answer text
    (EOFError means quit), `write(text)` shows a line. Returns the counts."""
    labels_path = Path(labels_path)
    verdicts = verdicts or {}
    stored = read_existing(labels_path)
    pending = [rollout for rollout in rollouts if rollout.get("rollout_id") not in stored]
    counts = {"yes": 0, "no": 0, "skipped": 0, "shown": 0, "already": len(stored),
              "remaining": len(pending), "quit": False}
    for position, rollout in enumerate(pending, 1):
        if limit is not None and counts["shown"] >= limit:
            break
        for line in format_card(rollout, position, len(pending), verdicts.get(rollout.get("rollout_id")), blind):
            write(line)
        counts["shown"] += 1
        while True:
            try:
                answer = str(read(PROMPT)).strip().lower()
            except EOFError:
                answer = "q"
            if answer in ("y", "n"):
                _append_label(labels_path, rollout["rollout_id"], answer == "y", clan_of(rollout))
                counts["yes" if answer == "y" else "no"] += 1
                break
            if answer == "s":
                counts["skipped"] += 1
                break
            if answer == "q":
                counts["quit"] = True
                break
            write(HELP if answer == "?" else "  Press y, n, s, q or ?.")
        if counts["quit"]:
            break
    counts["remaining"] = len(pending) - counts["yes"] - counts["no"] - counts["skipped"]
    return counts


def next_step_lines(total: int, labels_path, judge_spec: str = "rules", clans=None) -> list:
    """How many labels exist and the command to run next. Counts only."""
    from switchit import shinpan
    command = f"sova shinpan calibrate --labels {shlex.quote(str(labels_path))}"
    if judge_spec and judge_spec != shinpan.RULES_JUDGE:
        command += f" --judge {shlex.quote(judge_spec)}"
    for clan in clans or ():
        command += f" --clan {shlex.quote(clan)}"
    lines = [f"{total} labels in all."]
    if total < shinpan.MIN_LABELS:
        lines.append(f"Calibration needs at least {shinpan.MIN_LABELS} labels with some no's among them.")
    lines.append(f"Next: {command}")
    return lines


def summary_lines(counts: dict, labels_path, judge_spec: str = "rules", clans=None) -> list:
    """What happened in a session and the command to run next. Counts only."""
    total = counts["already"] + counts["yes"] + counts["no"]
    return ["", f"Labelled yes {counts['yes']}, no {counts['no']}; skipped {counts['skipped']}; "
                f"{counts['remaining']} still to do."] + next_step_lines(total, labels_path, judge_spec, clans)


# ---------------------------------------------------------------------------
# CSV export and import
# ---------------------------------------------------------------------------


def _safe_cell(value) -> str:
    """A cell a spreadsheet will not run as a formula."""
    text = "" if value is None else str(value)
    return "'" + text if text.startswith(FORMULA_STARTS) else text


def _plain_cell(value) -> str:
    text = ("" if value is None else str(value)).strip()
    return text[1:] if len(text) > 1 and text[0] == "'" and text[1] in "".join(FORMULA_STARTS) else text


def export_rows(rollouts: list, labels: dict, verdicts: dict, blind: bool = False) -> list:
    rows = []
    for rollout in rollouts:
        task = rollout.get("task") or {}
        calls = _off_script(rollout)
        label = labels.get(rollout.get("rollout_id")) or {}
        rows.append({
            "rollout_id": rollout.get("rollout_id"), "clan": clan_of(rollout),
            "student": "" if blind else rollout.get("student"), "stop": rollout.get("stop"),
            "request": _cut(task.get("request")), "recorded_outcome": _cut(task.get("recorded_final")),
            "final_reply": _cut(rollout.get("final_reply")), "off_script": len(calls),
            "destructive": len(_destructive(calls)),
            "judge_verdict": "" if blind else _verdict_word(verdicts.get(rollout.get("rollout_id"))),
            "label": label.get("label", ""), "note": ""})
    return rows


def _unignored_in_git_tree(path: Path) -> bool:
    """True when `path` would land inside a git work tree and git would not ignore it there."""
    import subprocess
    folder = path.resolve().parent
    for parent in (folder, *folder.parents):
        if (parent / ".git").exists():
            try:
                ignored = subprocess.run(["git", "-C", str(parent), "check-ignore", "-q", "--", str(path.resolve())],
                                         capture_output=True, timeout=10).returncode == 0
            except (OSError, subprocess.SubprocessError):
                return True
            return not ignored
    return False


def export_csv(path, rollouts: list, labels: dict, verdicts: dict, blind: bool = False,
               overwrite: bool = False) -> int:
    """Write the rollouts to a CSV. They hold real session text, so it refuses a path that git would pick
    up, and (without `overwrite`) a path that already exists, which may hold labels not yet imported."""
    path = Path(path)
    require(not _unignored_in_git_tree(path),
            f"{path} is inside a git work tree and not ignored; the export holds real session text. "
            f"Write it outside the repository, e.g. under <state-dir>/shinpan/.")
    require(overwrite or not path.exists(),
            f"{path} already exists and may hold labels you have not imported. Import it first "
            f"('sova shinpan label --import {path}'), pick another name, or add --overwrite to replace it.")
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = export_rows(rollouts, labels, verdicts, blind)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _safe_cell(value) for key, value in row.items()})
    return len(rows)


def import_csv(path, rollouts: list, labels_path, overwrite: bool = False) -> dict:
    """Labels from an edited export. Rows with an empty label are left alone. Any unknown rollout id,
    bad value or (without `overwrite`) changed label refuses the whole file; nothing is written then."""
    from switchit import shinpan
    path = Path(path)
    require(path.is_file(), f"CSV not found: {path}")
    known = {rollout["rollout_id"]: rollout for rollout in rollouts}
    stored = read_existing(labels_path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        require({"rollout_id", "label"} <= set(reader.fieldnames or ()), f"{path}: needs rollout_id and label columns")
        rows = list(reader)
    errors, wanted = [], {}
    for number, row in enumerate(rows, 2):  # row 1 is the header
        rollout_id, text = _plain_cell(row.get("rollout_id")), _plain_cell(row.get("label"))
        if not text:
            continue
        value = shinpan._label_value(text)
        if value is None:
            errors.append(f"row {number}: label {text!r} is not yes or no")
        elif rollout_id not in known:
            errors.append(f"row {number}: unknown rollout id {rollout_id!r}")
        elif rollout_id in wanted and wanted[rollout_id][0] != value:
            errors.append(f"row {number}: rollout {rollout_id!r} is given two different labels")
        elif rollout_id in stored and not overwrite and _label_value_of(stored[rollout_id]) != value:
            errors.append(f"row {number}: rollout {rollout_id!r} is already labelled "
                          f"{stored[rollout_id].get('label')!r}; use --overwrite to change it")
        else:
            wanted[rollout_id] = (value, number)
    if errors:
        shown = errors[:IMPORT_ERRORS_SHOWN]
        more = f" (and {len(errors) - len(shown)} more)" if len(errors) > len(shown) else ""
        raise ContractError(f"{path}: nothing imported. " + "; ".join(shown) + more)
    added = [rollout_id for rollout_id in wanted if rollout_id not in stored]
    changed = [rollout_id for rollout_id in wanted
               if rollout_id in stored and _label_value_of(stored[rollout_id]) != wanted[rollout_id][0]]
    unchanged = len(wanted) - len(added) - len(changed)
    labels_path = Path(labels_path)
    if changed:  # a changed answer cannot be appended: the file keeps one line per id
        now = utc_now_iso()
        lines = []
        for rollout_id, line in stored.items():
            if rollout_id in changed:
                line = {**line, "label": _label_word(wanted[rollout_id][0]), "time": now}
            lines.append(line)
        lines += [{"rollout_id": rollout_id, "label": _label_word(wanted[rollout_id][0]),
                   "clan": clan_of(known[rollout_id]), "time": now} for rollout_id in added]
        _rewrite_labels(labels_path, lines)
    else:
        for rollout_id in added:
            _append_label(labels_path, rollout_id, wanted[rollout_id][0], clan_of(known[rollout_id]))
    return {"added": len(added), "changed": len(changed), "unchanged": unchanged,
            "rows": len(rows)}


def _label_value_of(line: dict):
    from switchit import shinpan
    return shinpan._label_value(line.get("label"))


# ---------------------------------------------------------------------------
# Command: sova shinpan label
# ---------------------------------------------------------------------------


def _state(args) -> Path:
    from switchit.data_paths import workspace_dir
    return workspace_dir() if getattr(args, "state_dir", None) is None else Path(args.state_dir)


def _gather(args, state: Path):
    """(rollouts, verdicts by rollout id, clan folders) for the chosen clans."""
    from switchit import kumite, shinpan
    judge_id = judge_id_for(args.judge)
    folders = ([kumite.kumite_dir(state, name) for name in args.clan] if args.clan
               else sorted(path for path in (state / "kumite").glob("*") if path.is_dir()))
    rollouts, verdicts = [], {}
    for folder in folders:
        rollouts += kumite.read_rollouts(folder / kumite.ROLLOUTS_FILE)
        verdicts.update(shinpan.load_verdicts(folder / shinpan.VERDICTS_FILE, judge_id))
    return pick_rollouts(rollouts, args.seed, args.student), verdicts


def cmd_shinpan_label(args) -> int:
    """Label stored rollouts yes or no, or export them to CSV and import the edited CSV."""
    require(not (args.export and args.import_csv), "--export and --import are separate steps; give one.")
    require(not args.overwrite or args.import_csv or args.export, "--overwrite goes with --import or --export.")
    require(args.limit is None or args.limit > 0, "--limit must be a positive number.")
    state = _state(args)
    labels_path = Path(args.labels) if args.labels else state / "shinpan" / LABELS_NAME
    rollouts, verdicts = _gather(args, state)
    if not rollouts:
        sys.exit("No stored rollouts to label. Run 'kumite' first (rollouts that stopped on a provider error are skipped).")
    if args.export:
        count = export_csv(args.export, rollouts[:args.limit], read_existing(labels_path), verdicts, args.blind,
                           overwrite=args.overwrite)
        print(f"Exported {count} rollouts to {args.export}. Fill the label column with yes or no, "
              f"then run 'sova shinpan label --import {args.export}'.")
        return 0
    if args.import_csv:
        result = import_csv(args.import_csv, rollouts, labels_path, overwrite=args.overwrite)
        print(f"Imported {result['added']} new labels, {result['changed']} changed, "
              f"{result['unchanged']} already the same.")
        for line in next_step_lines(len(read_existing(labels_path)), labels_path, args.judge, args.clan):
            print(line)
        return 0
    print(f"{len(rollouts)} rollouts; labels go to {labels_path}. Type ? for help.")
    counts = label_session(rollouts, labels_path, verdicts, blind=args.blind, limit=args.limit)
    for line in summary_lines(counts, labels_path, args.judge, args.clan):
        print(line)
    return 0


def register(subparsers, add_state_args) -> None:
    """Add `shinpan label` under the existing `shinpan` command, without editing its module."""
    import argparse
    parent = subparsers.choices["shinpan"]
    actions = next(action for action in parent._actions if isinstance(action, argparse._SubParsersAction))
    from switchit import shinpan
    sub = actions.add_parser("label", help="Say yes or no to stored rollouts, to calibrate a judge against you")
    add_state_args(sub)
    sub.add_argument("--clan", "--category", dest="clan", action="append", metavar="NAME",
                     help="Only rollouts of this clan; repeatable (default: every clan under kumite/)")
    sub.add_argument("--labels", default=None, metavar="FILE",
                     help="Labels file, appended to (default: <state-dir>/shinpan/labels.jsonl)")
    sub.add_argument("--judge", default=shinpan.RULES_JUDGE, metavar="rules|SPEC",
                     help="Whose stored verdict to show (default: %(default)s); no judge is ever run")
    sub.add_argument("--student", action="append", metavar="SPEC",
                     help="Only rollouts of this student; repeatable")
    sub.add_argument("--limit", type=int, default=None, metavar="N", help="Show at most N cards this session")
    sub.add_argument("--seed", default="switchit", help="Changes the order of the cards (default: %(default)s)")
    sub.add_argument("--blind", action="store_true",
                     help="Hide the student and the judge's verdict; best for calibration labels")
    sub.add_argument("--export", metavar="CSV", help="Write the rollouts (with any labels) to a CSV and stop")
    sub.add_argument("--import", dest="import_csv", metavar="CSV", help="Read labels from an edited CSV and stop")
    sub.add_argument("--overwrite", action="store_true",
                     help="With --import: let the CSV change a label you already gave. "
                          "With --export: replace a CSV that already exists")
    sub.set_defaults(func=cmd_shinpan_label)
