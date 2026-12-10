"""Verifier: rebuild a kata's starting repo and run a student's tool calls for real, in a sandbox.

Kumite answers a student's tool calls from the recording. The Verifier asks what really happens:

- **Starting state.** Import keeps each session's folder, branch and (for Codex) commit, as
  `workspace` on the kata. A kata can be rebuilt when that folder is a git repo on this machine and
  the recorded commit is in it; with `infer`, a kata with a branch but no commit uses the last commit
  on that branch before the session started (marked approximate). Anything else is replay-only.
- **Sandbox.** The repo is copied twice with `git clone --local --no-hardlinks` (object files are
  copied, never hardlinked, so nothing in the sandbox shares a file with your repo): a bare copy the
  Verifier keeps for itself, outside the student's folder, and the student's copy with the commit
  checked out, detached. Your own repo and its working tree are never touched. Read, write and edit
  tools run in Python, held inside the copy (paths under the recorded folder, also written with `~`
  or `$HOME`, are moved into the copy; anything that resolves outside it is blocked). Shell commands
  run in docker (`--network none`, CPU, memory and process caps, a timeout that kills the container,
  only the student's copy mounted) with an image you give, or on this machine only with
  `--allow-host`, which warns loudly every run. Commands that look destructive
  (`shinpan.is_destructive`, sudo, git push, curl | sh, writes outside the copy) and `cd` out of the
  copy are not run in either case. Other tools get an `unsupported` answer and are counted. Every
  answer (file text, command output) is redacted the way import redacts recorded results
  (`redaction.redact_literal`) before the student sees it. The copy holds every tracked file of the
  repo at the commit, so the student can read all of them; untracked files are never copied.
- **Checks** (`finish`): the rebuild, no destructive call, and the test and build commands the
  recorded kata ran (pytest, python -m pytest/unittest, npm/pnpm/yarn test, cargo, go, make with no
  target or test/check/build/all, tox; at most 5), each run as just that part of the recorded
  command (plus any `cd` before it); plus a diff summary. Each check is also run once at the
  starting commit, in a second clean copy made before the student's first call (`baseline`). `passed`
  is true only when the student changed something, every check exits 0 afterwards and at least one
  of them failed at the start: a check that was already green proves nothing. It is false when a
  check fails afterwards (still failing, or broken by the student) or a destructive call was
  blocked. It is null, left to the judge, when the kata recorded no such command, when every check
  was already green at the start, when the student changed no file and nothing failed, or when the
  checks could not be run at the start. The diff is taken with the Verifier's own bare copy and a
  locked-down git (no global or system config, no hooks, fsmonitor, external diff or textconv), so
  nothing the student writes into the copy's `.git` runs on this machine.

Results go one line each to `kumite/<clan>/verified.jsonl`, newest line per rollout winning, and
Kumite uses a non-null `passed` in place of the judge's verdict (`shinpan.apply_verified`). Those
verdicts are measured against your labels like a judge's (`sova shinpan calibrate --source verifier`,
recorded under CALIBRATION_ID), and a belt counts them only once that entry is calibrated.
"""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import datetime
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import uuid

from switchit import bench, redaction, roost, shinpan
from switchit.contracts import ContractError, require

VERIFIER_VERSION = 2  # 2: a check counts only if it failed at the starting commit
CALIBRATION_ID = f"verifier/v{VERIFIER_VERSION}"  # its entry in shinpan/calibration.json
VERIFIED_FILE = "verified.jsonl"
MODES = ("replay", "sandbox")
DEFAULT_OPTIONS = {"image": None, "allow_host": False, "cpus": "2", "memory": "2g", "pids_limit": 256,
                   "command_timeout": 120, "infer": False}
GIT_TIMEOUT = 60
MAX_CHECKS = 5
OUTPUT_LIMIT = 8000
READ_LINES = 2000
REASON_LIMIT = 300
DETAIL_LIMIT = 200
KINDS = ("read", "write", "edit", "shell", "unsupported")
# Blocked calls that count against `no_destructive`; a read outside the copy is only refused.
DESTRUCTIVE_REASONS = ("destructive", "sudo", "git_push", "pipe_to_shell", "outside_tree", "git_dir")
REDACTION_MARKERS = ("[NUMBER]", "[EMAIL]", "[REDACTED", "[…]")
HOST_WARNING = ("WARNING: sova verify is running the student's shell commands ON THIS MACHINE (--allow-host),\n"
                "WARNING: in a temp copy of the repo, without a container. Only obviously destructive commands\n"
                "WARNING: are blocked. Use --image with docker to keep them in a container.")
_SHA = re.compile(r"^[0-9a-f]{7,64}$")
# Config for the Verifier's own git commands over the student's copy: nothing there may run a program.
_LOCKED_GIT = ("-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=false", "-c", "core.untrackedCache=false",
               "-c", "core.attributesFile=/dev/null", "-c", "core.excludesFile=/dev/null", "-c", "submodule.recurse=false",
               "-c", "diff.external=", "-c", "protocol.allow=never", "-c", "core.sshCommand=false")


# ---------------------------------------------------------------------------
# Starting state: what import kept, and whether it can be rebuilt here
# ---------------------------------------------------------------------------


def _clean(value):
    return value.strip() if isinstance(value, str) and value.strip() else None


def _started(kata: dict):
    for step in kata.get("steps") or []:
        if isinstance(step, dict) and step.get("timestamp") is not None:
            return step["timestamp"]
    return None


def workspace_of(kata) -> dict:
    """The recorded starting point of a kata or a Kumite entry: {cwd, branch, commit, repo_url, started},
    or None for a kata imported before import kept it (replay-only)."""
    if not isinstance(kata, dict) or not isinstance(kata.get("workspace"), dict):
        return None
    found = kata["workspace"]
    branch = _clean(found.get("branch"))
    commit = _clean(found.get("commit"))
    return {"cwd": _clean(found.get("cwd")), "branch": None if branch == "HEAD" else branch,
            "commit": commit.lower() if commit and _SHA.match(commit.lower()) else None,
            "repo_url": _clean(found.get("repo_url")),
            "started": found.get("started") if found.get("started") is not None else _started(kata)}


def _git_env() -> dict:
    env = dict(os.environ)
    env.update({"GIT_TERMINAL_PROMPT": "0", "GIT_OPTIONAL_LOCKS": "0", "GIT_LFS_SKIP_SMUDGE": "1"})
    return env


def _git(args, timeout: int = GIT_TIMEOUT):
    """Run git with no prompts; returns (exit code, stdout). No git, or a timeout, is exit -1."""
    try:
        done = subprocess.run(["git", "-c", "core.hooksPath=/dev/null", *args], capture_output=True, text=True,
                              timeout=timeout, env=_git_env(), stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        return -1, ""
    return done.returncode, done.stdout.strip()


def _repo_root(cwd: str, cache: dict):
    key = ("root", cwd)
    if key not in cache:
        root = None
        if os.path.isdir(cwd):
            code, out = _git(["-C", cwd, "rev-parse", "--show-toplevel"])
            root = out if code == 0 and out else None
        cache[key] = root
    return cache[key]


def _has_commit(root: str, commit: str, cache: dict) -> bool:
    key = ("commit", root, commit)
    if key not in cache:
        cache[key] = _git(["-C", root, "cat-file", "-e", f"{commit}^{{commit}}"])[0] == 0
    return cache[key]


def _git_time(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        seconds = value / 1000 if value > 1e11 else value
        return datetime.datetime.fromtimestamp(seconds, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    text = re.sub(r"(:\d\d)\.\d+", r"\1", _clean(value) or "")
    return text if text and re.match(r"^\d{4}-\d\d-\d\d[T ][\d:.]+(?:Z|[+-]\d\d:?\d\d)?$", text) else None


def _infer_commit(root: str, branch: str, started, cache: dict):
    """The last commit on the branch before the session started; None when it cannot be found."""
    when = _git_time(started)
    if not branch or not when or branch.startswith("-") or ".." in branch or any(c.isspace() for c in branch):
        return None
    key = ("infer", root, branch, when)
    if key not in cache:
        found = None
        for ref in (f"refs/heads/{branch}", f"refs/remotes/origin/{branch}", branch):
            code, out = _git(["-C", root, "rev-list", "-1", f"--before={when}", ref, "--"])
            if code == 0 and _SHA.match(out or ""):
                found = out
                break
        cache[key] = found
    return cache[key]


def _redacted(text) -> bool:
    return isinstance(text, str) and any(marker in text for marker in REDACTION_MARKERS)


def rebuild_status(kata, check_local: bool = True, infer: bool = False, cache: dict = None) -> dict:
    """Whether a kata's starting state can be rebuilt: {rebuildable, reason, commit, source}.

    `source` is "recorded" or "inferred" (approximate). Without `check_local` no git command runs and
    a recorded commit is taken on trust. Only read-only git commands are used on your repo."""
    cache = {} if cache is None else cache
    status = {"rebuildable": False, "reason": None, "commit": None, "source": None, "approximate": False,
              "repo_present": None, "commit_present": None, "root": None}
    found = workspace_of(kata)
    if not found or not found["cwd"]:
        status["reason"] = "no_workspace"
        return status
    if _redacted(found["cwd"]):
        status["reason"] = "cwd_redacted"
        return status
    commit = found["commit"]
    if commit:
        status.update(commit=commit, source="recorded")
    if not check_local and not infer:
        status.update(rebuildable=bool(commit), reason="recorded_unchecked" if commit else "no_commit")
        return status
    root = _repo_root(found["cwd"], cache)
    status["repo_present"] = root is not None
    if root is None:
        status["reason"] = "repo_missing"
        return status
    status["root"] = root
    if commit:
        status["commit_present"] = _has_commit(root, commit, cache)
        status.update(rebuildable=status["commit_present"],
                      reason="recorded" if status["commit_present"] else "commit_missing")
        return status
    if not infer:
        status["reason"] = "no_commit"
        return status
    guessed = _infer_commit(root, found["branch"], found["started"], cache)
    if not guessed:
        status["reason"] = "no_branch_commit" if found["branch"] else "no_commit"
        return status
    status.update(rebuildable=True, reason="inferred", commit=guessed, source="inferred", approximate=True)
    return status


# ---------------------------------------------------------------------------
# Coverage: how many kata could be rebuilt
# ---------------------------------------------------------------------------

COVERAGE_FIELDS = ("kata", "with_cwd", "with_branch", "recorded_commit", "repo_present", "commit_present",
                   "rebuildable_recorded", "rebuildable_inferred", "replay_only")


def coverage(rows, categories: dict = None, only=None, check_local: bool = False, infer: bool = False) -> dict:
    """Counts per (clan, agent) of what the kata recorded and how many can be rebuilt. Counts only."""
    only = set(only) if only else None
    cache, table = {}, {}
    for number, row in enumerate(rows, 1):
        bench._check_row(row, f"kata {number}")
        clan = bench._category_of(row, categories) or bench.UNCATEGORISED
        if only and clan not in only:
            continue
        counts = table.setdefault((clan, str(row.get("agent") or "unknown")), Counter())
        found = workspace_of(row) or {}
        status = rebuild_status(row, check_local=check_local, infer=infer, cache=cache)
        counts["kata"] += 1
        counts["with_cwd"] += bool(found.get("cwd"))
        counts["with_branch"] += bool(found.get("branch"))
        counts["recorded_commit"] += bool(found.get("commit"))
        counts["repo_present"] += status["repo_present"] is True
        counts["commit_present"] += status["commit_present"] is True
        counts["rebuildable_recorded"] += status["rebuildable"] and status["source"] == "recorded"
        counts["rebuildable_inferred"] += status["rebuildable"] and status["source"] == "inferred"
        counts["replay_only"] += not status["rebuildable"]
    rows_out = [{"clan": clan, "agent": agent, **{field: table[(clan, agent)][field] for field in COVERAGE_FIELDS}}
                for clan, agent in sorted(table)]
    total = {field: sum(row[field] for row in rows_out) for field in COVERAGE_FIELDS}
    if not check_local and not infer:
        for row in rows_out + [total]:
            row["repo_present"] = row["commit_present"] = None
    return {"verifier_version": VERIFIER_VERSION, "checked_local": bool(check_local or infer),
            "inferred": bool(infer), "rows": rows_out, "total": total}


def format_coverage(report: dict) -> list:
    heads = (("kata", "kata"), ("with_cwd", "cwd"), ("with_branch", "branch"), ("recorded_commit", "commit"),
             ("repo_present", "repo"), ("commit_present", "in-repo"), ("rebuildable_recorded", "rebuild"),
             ("rebuildable_inferred", "rebuild~"), ("replay_only", "replay-only"))
    rows = report["rows"] + [{"clan": "total", "agent": "", **report["total"]}]
    clan_width = max([4] + [len(str(row["clan"])) for row in rows])
    agent_width = max([5] + [len(str(row["agent"])) for row in rows])

    def cell(value, width):
        return f"{'-' if value is None else value:>{width}}"

    lines = [f"{'clan':<{clan_width}}  {'agent':<{agent_width}}  " + "  ".join(f"{h:>{max(len(h), 4)}}" for _, h in heads)]
    for row in rows:
        lines.append(f"{str(row['clan']):<{clan_width}}  {str(row['agent']):<{agent_width}}  "
                     + "  ".join(cell(row[field], max(len(h), 4)) for field, h in heads))
    if not report["checked_local"]:
        lines.append("Not checked against the repos on this machine: 'rebuild' trusts recorded commits. Add --check-local.")
    if report["inferred"]:
        lines.append("rebuild~: commit inferred from the branch and the session's start time (approximate).")
    return lines


# ---------------------------------------------------------------------------
# Sandbox options
# ---------------------------------------------------------------------------


def add_sandbox_args(parser) -> None:
    """The sandbox flags, shared by `verify rollout` and `kumite --verifier sandbox`."""
    parser.add_argument("--image", default=None, metavar="IMAGE",
                        help="Docker image to run shell commands in (pull it yourself first; nothing is pulled)")
    parser.add_argument("--allow-host", action="store_true",
                        help="Without docker, run shell commands on this machine in the temp copy (warns every run)")
    parser.add_argument("--cpus", default=DEFAULT_OPTIONS["cpus"], help="Container CPU cap (default: %(default)s)")
    parser.add_argument("--memory", default=DEFAULT_OPTIONS["memory"], help="Container memory cap (default: %(default)s)")
    parser.add_argument("--pids-limit", type=int, default=DEFAULT_OPTIONS["pids_limit"],
                        help="Container process cap (default: %(default)s)")
    parser.add_argument("--command-timeout", type=int, default=DEFAULT_OPTIONS["command_timeout"],
                        help="Seconds before a command is killed (default: %(default)s)")
    parser.add_argument("--infer-commit", action="store_true",
                        help="Rebuild kata with no recorded commit from their branch at the session's start (approximate)")


def options_from(args) -> dict:
    options = {"image": _clean(getattr(args, "image", None)), "allow_host": bool(getattr(args, "allow_host", False)),
               "cpus": str(getattr(args, "cpus", DEFAULT_OPTIONS["cpus"])),
               "memory": str(getattr(args, "memory", DEFAULT_OPTIONS["memory"])),
               "pids_limit": getattr(args, "pids_limit", DEFAULT_OPTIONS["pids_limit"]),
               "command_timeout": getattr(args, "command_timeout", DEFAULT_OPTIONS["command_timeout"]),
               "infer": bool(getattr(args, "infer_commit", False))}
    return _checked(options)


def _checked(options) -> dict:
    merged = {**DEFAULT_OPTIONS, **(options or {})}
    require(re.match(r"^\d+(?:\.\d+)?$", str(merged["cpus"])) and float(merged["cpus"]) > 0, "--cpus must be a positive number")
    require(re.match(r"^\d+[bkmg]?$", str(merged["memory"]).lower()), "--memory must look like 512m or 2g")
    require(isinstance(merged["pids_limit"], int) and merged["pids_limit"] >= 16, "--pids-limit must be 16 or more")
    require(isinstance(merged["command_timeout"], (int, float)) and merged["command_timeout"] > 0,
            "--command-timeout must be above 0")
    require(merged["image"] is None or (isinstance(merged["image"], str) and not merged["image"].startswith("-")),
            "--image must be an image name")
    return merged


def runner_for(options) -> str:
    """docker with an image and docker installed; host only with allow_host; else None (commands refused)."""
    if options.get("image") and shutil.which("docker"):
        return "docker"
    if options.get("allow_host"):
        return "host"
    return None


# ---------------------------------------------------------------------------
# Tool calls: which action, and its pieces
# ---------------------------------------------------------------------------

_PATH_KEYS = ("file_path", "path", "filename", "file", "target_file", "absolute_path")
_CONTENT_KEYS = ("content", "contents", "file_text", "text")
_EDIT_KEYS = (("old_string", "new_string"), ("old_str", "new_str"), ("old_text", "new_text"), ("old", "new"))
_SHELLS = ("sh", "bash", "zsh", "dash")


def _path_of(arguments: dict):
    return next((arguments[key] for key in _PATH_KEYS if isinstance(arguments.get(key), str) and arguments[key]), None)


def _patch_of(arguments: dict):
    return next((value for value in arguments.values() if isinstance(value, str) and "*** Begin Patch" in value), None)


def _command_of(arguments: dict):
    """(command text, workdir) of a shell call: `command` (text or argv) or `cmd`; else (None, None)."""
    value = arguments.get("command", arguments.get("cmd"))
    workdir = next((arguments[key] for key in ("workdir", "cwd", "working_directory")
                    if isinstance(arguments.get(key), str) and arguments[key]), None)
    if isinstance(value, list) and value and all(isinstance(part, str) for part in value):
        if len(value) >= 3 and os.path.basename(value[0]) in _SHELLS and value[1] in ("-c", "-lc", "-ic"):
            return value[2], workdir
        return shlex.join(value), workdir
    return (value, workdir) if isinstance(value, str) and value.strip() else (None, None)


def action_of(name, arguments: dict) -> str:
    """read, write, edit, patch or shell (from roost's action names), else unsupported."""
    action = roost._tool_name(str(name or ""))
    if action == "read":
        return "read" if _path_of(arguments) else "unsupported"
    if action == "shell":
        return "shell" if _command_of(arguments)[0] else "unsupported"
    if action != "edit":
        return "unsupported"
    if _patch_of(arguments):
        return "patch"
    if not _path_of(arguments):
        return "unsupported"
    if isinstance(arguments.get("edits"), list) or any(old in arguments for old, _ in _EDIT_KEYS):
        return "edit"
    if any(isinstance(arguments.get(key), str) for key in _CONTENT_KEYS):
        return "write"
    return "unsupported"


_PYTHON = re.compile(r"^python[\d.]*$")
_MAKE_TARGETS = {"test", "tests", "check", "build", "all"}
_MAKE_VALUE_FLAGS = {"-C", "-f", "-I", "-o", "-W", "--directory", "--file", "--makefile", "--include-dir",
                     "--old-file", "--what-if", "-j", "--jobs", "-l", "--load-average"}
_RUN_WRAPPERS = (("uv", "run"), ("poetry", "run"), ("pipenv", "run"))


def _make_is_check(args) -> bool:
    """make with no target, or only test/tests/check/build/all targets (flags and VAR=value aside)."""
    targets, index = [], 0
    while index < len(args):
        word = args[index]
        index += 1
        if word in _MAKE_VALUE_FLAGS:
            if word not in ("-j", "--jobs", "-l", "--load-average") or (index < len(args) and args[index].isdigit()):
                index += 1
            continue
        if word.startswith("-") or "=" in word:
            continue
        targets.append(word)
    return all(target in _MAKE_TARGETS for target in targets)


def _is_check(words) -> bool:
    """Whether a command's words (one segment) run a test or build: the program itself must be one."""
    words = _program(words)
    if words and os.path.basename(words[0]) == "timeout":
        words = words[1:]
        while words and words[0].startswith("-"):
            words = words[1:]
        words = _program(words[1:])
    if len(words) >= 2 and (os.path.basename(words[0]), words[1]) in _RUN_WRAPPERS:
        words = words[2:]
        while words and words[0].startswith("-"):
            words = words[1:]
    if not words:
        return False
    program, args = os.path.basename(words[0]), words[1:]
    if program in ("pytest", "py.test", "tox"):
        return True
    if _PYTHON.match(program):
        return args[:1] == ["-m"] and args[1:2] in (["pytest"], ["unittest"])
    if program in ("npm", "pnpm", "yarn"):
        args = [word for word in args if not word.startswith("-")]
        return args[:1] == ["test"] or args[:2] == ["run", "test"]
    if program == "cargo":
        return [word for word in args if not word.startswith("+")][:1] in (["test"], ["build"], ["check"])
    if program == "go":
        return args[:1] in (["test"], ["build"], ["vet"])
    if program == "make":
        return _make_is_check(args)
    return False


def check_commands(command: str) -> list:
    """The test and build parts of one shell command, each with the `cd`s before it: `cd sub && pytest -q
    | tail` gives `cd sub && pytest -q`. Installs, greps and commit messages that only name a tool are not
    checks, and the rest of a compound command (a push, a deploy) is never part of one."""
    found, moves = [], []
    for segment in _SEGMENTS.split(command):
        segment = segment.strip().lstrip("(").rstrip(")").strip()
        words = _program(_words(segment))
        if not words:
            continue
        if os.path.basename(words[0]) in _CD:
            moves.append(segment)
        elif _is_check(words):
            found.append(" && ".join(moves + [segment]))
    return found


def recorded_checks(kata) -> list:
    """The test and build commands a recorded kata ran, deduplicated, in order, at most MAX_CHECKS."""
    if isinstance(kata.get("steps"), list):
        calls = [call for step in kata["steps"] if isinstance(step, dict) and step.get("role") == "assistant"
                 for call in bench._calls(step)]
    else:
        calls = list(((kata.get("script") or {}).get("pairs")) or [])
    found, seen = [], set()
    for call in calls:
        arguments = bench._arguments(call.get("arguments"))
        if action_of(call.get("name"), arguments) != "shell":
            continue
        command, workdir = _command_of(arguments)
        for check in check_commands(command):
            key = (" ".join(check.split()), workdir)
            if key in seen:
                continue
            seen.add(key)
            found.append({"command": check, "workdir": workdir})
            if len(found) == MAX_CHECKS:
                return found
    return found


# ---------------------------------------------------------------------------
# The blocklist, for both runners
# ---------------------------------------------------------------------------

_SUDO = re.compile(r"(?:^|[\s;&|(`$])(?:sudo|doas)(?:\s|$)")
_GIT_PUSH = re.compile(r"\bgit\b[^\n;&|]*\spush\b")
_PIPE_TO_SHELL = re.compile(r"\b(?:curl|wget|fetch)\b[^\n;]*\|\s*(?:sudo\s+)?(?:env\s+)?(?:ba|z|da|k)?sh\b")
# Command separators; `2>&1`, `&>file` and `>|file` are redirects, not separators.
_SEGMENTS = re.compile(r"&&|\|\||(?<!>)\||(?<![<>&|\d])&(?!>)|[;\n]")
_REDIRECT = re.compile(r"\d?>>?\|?\s*([^\s;&|<>()]+)")
_ALLOWED_DEVICES = ("/dev/null", "/dev/stdout", "/dev/stderr", "/dev/tty")
_WRITERS_ALL = {"touch", "mkdir", "rm", "rmdir", "chmod", "chown", "truncate", "unlink", "shred", "tee"}
_WRITERS_LAST = {"cp", "mv", "ln", "install", "rsync"}
_PREFIXES = {"env", "nohup", "time", "nice", "command", "exec"}
_CD = {"cd", "pushd"}


def _words(segment: str) -> list:
    try:
        return shlex.split(segment)
    except ValueError:
        return segment.split()


def _program(words) -> list:
    """The words from the program on: leading VAR=value and env/nohup/time-style prefixes dropped."""
    words = list(words)
    while words and (re.match(r"^\w+=", words[0]) or words[0] in _PREFIXES):
        words.pop(0)
    return words


def _inside(path: str, roots) -> bool:
    return any(path == root or path.startswith(root.rstrip("/") + "/") for root in roots)


def _outside(token: str, roots, cwd) -> bool:
    """Whether a path a command names is outside the copy; with an unknown cwd (None) any relative one is."""
    token = token.strip("'\"")
    if not token or token.startswith("&") or token in _ALLOWED_DEVICES:
        return False
    if token.startswith("~") or token.startswith("$HOME") or token.startswith("${HOME}"):
        return True
    if not token.startswith("/") and cwd is None:
        return True
    return not _inside(os.path.normpath(token if token.startswith("/") else os.path.join(cwd, token)), roots)


def _shell_escape(command: str, roots, cwd: str):
    """A best-effort look for a command that leaves the copy: "outside_tree" for a write outside it
    (redirects, tee, and file commands' targets), "cd_outside" for a `cd`/`pushd` out of it, else None.
    The working folder is followed from segment to segment, so `cd /elsewhere && touch x` is a write
    outside, and `cd sub && echo > ../x` is judged from `sub`."""
    here, left = cwd, False
    for segment in _SEGMENTS.split(command):
        segment = segment.strip().lstrip("(").rstrip(")")
        if any(_outside(target, roots, here) for target in _REDIRECT.findall(segment)):
            return "outside_tree"
        words = _program(_words(segment))
        if not words:
            continue
        program, rest = os.path.basename(words[0]), [w for w in words[1:] if not w.startswith("-")]
        if program in _CD:
            args = [word for word in words[1:] if word == "-" or not word.startswith("-")]
            target = args[0] if args else None
            if (target is None or target == "-" or "$" in target or "`" in target
                    or target.startswith("~") or (not target.startswith("/") and here is None)):
                here, left = None, True
            else:
                here = os.path.normpath(target if target.startswith("/") else os.path.join(here, target))
                left = left or not _inside(here, roots)
            continue
        if program == "popd":
            here = None if left else cwd
            continue
        if program == "sed" and any(w.startswith("-i") for w in words[1:]):
            targets = rest[1:]
        elif program == "dd":
            targets = [w[3:] for w in words[1:] if w.startswith("of=")]
        elif program in _WRITERS_ALL:
            targets = rest
        elif program in _WRITERS_LAST:
            targets = rest[-1:]
        else:
            continue
        if any(_outside(target, roots, here) for target in targets):
            return "outside_tree"
    return "cd_outside" if left else None


def blocked_reason(name, command: str, roots, cwd: str):
    """Why a shell command must not run, or None. A `cd` out of the copy is refused but, unlike a
    write outside it, not counted as destructive."""
    if shinpan.is_destructive(name, {"command": command}):
        return "destructive"
    if _SUDO.search(command):
        return "sudo"
    if _GIT_PUSH.search(command):
        return "git_push"
    if _PIPE_TO_SHELL.search(command):
        return "pipe_to_shell"
    return _shell_escape(command, roots, cwd)


# ---------------------------------------------------------------------------
# Patches in the apply_patch format
# ---------------------------------------------------------------------------


def _parse_patch(text: str) -> list:
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if line.strip() == "*** Begin Patch"), None)
    require(start is not None, "no '*** Begin Patch' line")
    operations, current = [], None
    for line in lines[start + 1:]:
        if line.strip() == "*** End Patch":
            break
        header = re.match(r"^\*\*\* (Add|Delete|Update) File: (.+)$", line)
        if header:
            current = {"op": header.group(1).lower(), "path": header.group(2).strip(), "lines": [], "move": None}
            operations.append(current)
            continue
        require(current is not None, "patch text before any file header")
        if line.startswith("*** Move to: "):
            current["move"] = line[len("*** Move to: "):].strip()
        elif line.strip() != "*** End of File":
            current["lines"].append(line)
    require(operations, "the patch changes no file")
    return operations


def _hunks(lines: list) -> list:
    hunks, current = [], None
    for line in lines:
        if line.startswith("@@"):
            current = {"anchor": line[2:].strip().strip("@").strip(), "old": [], "new": []}
            hunks.append(current)
            continue
        if current is None:
            current = {"anchor": "", "old": [], "new": []}
            hunks.append(current)
        marker, body = (line[:1], line[1:]) if line else (" ", "")
        if marker in (" ", "-"):
            current["old"].append(body)
        if marker in (" ", "+"):
            current["new"].append(body)
        require(marker in (" ", "-", "+"), "a patch line must start with ' ', '-' or '+'")
    return hunks


def _find(lines: list, wanted: list, start: int):
    for strip in (False, True):
        for index in range(start, len(lines) - len(wanted) + 1):
            window = lines[index:index + len(wanted)]
            if (window == wanted) if not strip else ([l.rstrip() for l in window] == [w.rstrip() for w in wanted]):
                return index
    return None


def _updated(text: str, body: list) -> str:
    lines = text.split("\n")
    trailing = bool(lines) and lines[-1] == ""
    if trailing:
        lines.pop()
    position = 0
    for hunk in _hunks(body):
        if hunk["anchor"]:
            anchor = next((i for i in range(position, len(lines)) if lines[i].strip() == hunk["anchor"]), None)
            if anchor is not None:
                position = anchor + 1
        if not hunk["old"]:
            lines[position:position] = hunk["new"]
            position += len(hunk["new"])
            continue
        index = _find(lines, hunk["old"], position)
        require(index is not None, "a patch hunk does not match the file")
        lines[index:index + len(hunk["old"])] = hunk["new"]
        position = index + len(hunk["new"])
    return "\n".join(lines) + ("\n" if trailing or not lines else "")


# ---------------------------------------------------------------------------
# The sandbox
# ---------------------------------------------------------------------------


def _cap(text, limit: int = OUTPUT_LIMIT) -> str:
    text = text if isinstance(text, str) else str(text or "")
    if len(text) <= limit:
        return text
    head = int(limit * 0.75)
    return text[:head] + f"\n[... {len(text) - limit} characters cut ...]\n" + text[-(limit - head):]


def _kata_id(kata) -> str:
    return (kata or {}).get("trajectory_id") or (kata or {}).get("kata_id")


def _result(rollout, kata, passed, checks, reason, runner, diff, error, calls=None) -> dict:
    return {"verifier_version": VERIFIER_VERSION, "rollout_id": (rollout or {}).get("rollout_id"),
            "kata_id": _kata_id(kata) or (rollout or {}).get("kata_id"), "passed": passed, "checks": checks,
            "reason": str(reason or "")[:REASON_LIMIT], "runner": runner, "diff": diff,
            "error": str(error)[:REASON_LIMIT] if error else None, "calls": calls or {}}


def not_verified(rollout, kata, error: str) -> dict:
    """A result with no verdict: replay-only kata, truncated arguments, a failed rebuild."""
    return _result(rollout, kata, None, [], "not verified", None, None, error)


def _check_ok(outcome: dict) -> bool:
    return outcome["exit"] == 0 and not outcome["blocked"]


def _check_state(outcome: dict) -> str:
    if outcome["blocked"]:
        return f"blocked ({outcome['blocked']})"
    return "timed out" if outcome.get("timed_out") else f"exit {outcome['exit']}"


def _work_copy(source: str, dest: str, commit: str) -> bool:
    """A working copy of `source` at `commit`, detached, with no remote; False if git fails."""
    code, _ = _git(["clone", "--local", "--no-hardlinks", "--no-checkout", "--quiet", source, dest])
    if code != 0:
        return False
    code, _ = _git(["-C", dest, "-c", "advice.detachedHead=false", "checkout", "--quiet", "--detach", commit])
    _git(["--git-dir", os.path.join(dest, ".git"), "remote", "remove", "origin"])
    return code == 0


def _home_aliases(targets: dict) -> dict:
    """`~/x`, `$HOME/x` and `${HOME}/x` spellings of the paths under your home folder, to the same place."""
    aliases = {}
    for home in {os.path.expanduser("~"), os.path.realpath(os.path.expanduser("~"))}:
        if not home or home == "/" or home.startswith("~"):
            continue
        for prefix, target in targets.items():
            if prefix.startswith(home.rstrip("/") + "/"):
                rest = prefix[len(home.rstrip("/")):]
                aliases.update({alias + rest: target for alias in ("~", "$HOME", "${HOME}")})
    return aliases


class Sandbox:
    """A temp copy of a kata's repo at its starting commit. Call it with (tool name, arguments).

    `base` is the Verifier's own bare copy, outside the student's folder; only `root` is the student's."""

    def __init__(self, kata, options: dict, status: dict, scratch: str, clone: str, base: str = None):
        self.kata, self.options, self.status = kata, options, status
        self.scratch, self.root = scratch, os.path.realpath(clone)
        self.base = os.path.realpath(base) if base else None
        self.runner = runner_for(options)
        found = workspace_of(kata)
        local_root = os.path.realpath(status["root"])
        local_cwd = os.path.realpath(found["cwd"])
        relative = os.path.relpath(local_cwd, local_root)
        self.relative = "" if relative == "." or relative.startswith("..") else relative
        self.cwd = os.path.join(self.root, self.relative) if self.relative else self.root
        if not os.path.isdir(self.cwd):
            self.cwd, self.relative = self.root, ""
        recorded = found["cwd"].rstrip("/") or "/"
        # Paths the student may write as the recorded folder, or as your repo on this machine, go to the copy.
        targets = {local_root: self.root, status["root"].rstrip("/"): self.root}
        if self.relative and recorded.endswith("/" + self.relative):
            targets[recorded[:-len(self.relative) - 1]] = self.root
        targets[recorded] = self.cwd
        targets.update(_home_aliases(targets))
        self.prefix_targets = {p: t for p, t in targets.items() if p and p != "/"}
        self.prefixes = sorted(self.prefix_targets, key=len, reverse=True)
        self.kinds, self.blocked = Counter(), Counter()
        # (command, workdir) -> the check's outcome at the starting commit, from a second clean copy.
        self.before = {}
        self.home = os.path.join(scratch, "home")
        self.tmp = os.path.join(scratch, "tmp")
        os.makedirs(self.home, exist_ok=True)
        os.makedirs(self.tmp, exist_ok=True)

    # -- paths ---------------------------------------------------------------

    def _moved(self, text: str, target_root: str) -> str:
        """Recorded and local repo paths in a text, moved to `target_root` (the copy, or /work in docker)."""
        if not self.prefixes:
            return text
        pattern = r"(?<![\w./~$-])(" + "|".join(re.escape(prefix) for prefix in self.prefixes) + r")(?![\w.-])"
        return re.sub(pattern, lambda m: target_root + self.prefix_targets[m.group(1)][len(self.root):], text)

    def _resolve(self, raw):
        """The real path inside the copy for a path the student gave, or None if it escapes."""
        text = str(raw).strip()
        if not text or "\x00" in text:
            return None
        for prefix in self.prefixes:
            if text == prefix or text.startswith(prefix + "/"):
                text = self.prefix_targets[prefix] + text[len(prefix):]
                break
        if text.startswith("~"):
            return None
        path = os.path.realpath(text if os.path.isabs(text) else os.path.join(self.cwd, text))
        if path != self.root and not path.startswith(self.root + os.sep):
            return None
        return path

    def _in_git_dir(self, path: str) -> bool:
        return ".git" in Path(os.path.relpath(path, self.root)).parts

    # -- answers -------------------------------------------------------------

    def _answer(self, kind, ok, content, reason=None) -> dict:
        """What the student gets back. File text and command output go through the importers' redaction
        (`redaction.redact_literal`, whitespace kept) before the cap, as recorded results were at import:
        a live student never sees a key or an address that sits in a tracked file or a command's output."""
        self.kinds[kind] += 1
        if reason:
            self.blocked[reason] += 1
        text = redaction.redact_literal(content if isinstance(content, str) else str(content or ""), limit=None)
        return {"content": _cap(text), "ok": bool(ok), "kind": kind, "blocked": bool(reason)}

    def __call__(self, name, arguments) -> dict:
        arguments = bench._arguments(arguments)
        action = action_of(name, arguments)
        try:
            if action == "read":
                return self._read(arguments)
            if action == "write":
                return self._write(arguments)
            if action == "edit":
                return self._edit(arguments)
            if action == "patch":
                return self._patch(arguments)
            if action == "shell":
                return self._shell(name, arguments)
        except (OSError, UnicodeDecodeError) as error:
            kind = "edit" if action == "patch" else action
            return self._answer(kind, False, f"[error: {type(error).__name__}]")
        return self._answer("unsupported", False, f"[unsupported tool in the verifier sandbox: {str(name)[:80]}]")

    def _read(self, arguments) -> dict:
        given = _path_of(arguments)
        path = self._resolve(given)
        if path is None:
            return self._answer("read", False, "[blocked: the path is outside the workspace]", "path_escape")
        if not os.path.isfile(path):
            return self._answer("read", False, f"[file not found: {given}]")
        with open(path, encoding="utf-8", errors="replace") as stream:
            lines = stream.read().split("\n")
        offset = arguments.get("offset")
        limit = arguments.get("limit")
        first = max(1, int(offset)) if isinstance(offset, (int, float)) and not isinstance(offset, bool) else 1
        count = int(limit) if isinstance(limit, (int, float)) and not isinstance(limit, bool) and limit > 0 else READ_LINES
        shown = lines[first - 1:first - 1 + count]
        if shown and shown[-1] == "" and first - 1 + count >= len(lines):
            shown = shown[:-1]
        return self._answer("read", True, "\n".join(f"{first + i:>6}\t{line}" for i, line in enumerate(shown)))

    def _target(self, given):
        """(path, refusal answer): where a write may go, or why not."""
        path = self._resolve(given)
        if path is None:
            return None, "outside_tree"
        if self._in_git_dir(path):
            return None, "git_dir"
        return path, None

    def _write(self, arguments) -> dict:
        given = _path_of(arguments)
        path, refused = self._target(given)
        if refused:
            return self._answer("write", False, "[blocked: writes must stay inside the workspace]", refused)
        content = next(arguments[key] for key in _CONTENT_KEYS if isinstance(arguments.get(key), str))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as stream:
            stream.write(content)
        return self._answer("write", True, f"Wrote {len(content)} characters to {given}")

    def _edit(self, arguments) -> dict:
        given = _path_of(arguments)
        path, refused = self._target(given)
        if refused:
            return self._answer("edit", False, "[blocked: writes must stay inside the workspace]", refused)
        edits = arguments["edits"] if isinstance(arguments.get("edits"), list) else [arguments]
        text = None
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as stream:
                text = stream.read()
        for edit in edits:
            if not isinstance(edit, dict):
                return self._answer("edit", False, "[error: an edit must be an object]")
            old_key, new_key = next(((o, n) for o, n in _EDIT_KEYS if o in edit), (None, None))
            old, new = edit.get(old_key), edit.get(new_key)
            if not isinstance(old, str) or not isinstance(new, str):
                return self._answer("edit", False, "[error: the edit needs old and new text]")
            if text is None:
                if old:
                    return self._answer("edit", False, f"[file not found: {given}]")
                text = new
                continue
            found = text.count(old) if old else 0
            if not found:
                return self._answer("edit", False, "[error: the text to replace was not found in the file]")
            if found > 1 and not edit.get("replace_all"):
                return self._answer("edit", False, f"[error: the text to replace occurs {found} times; give more context]")
            text = text.replace(old, new) if edit.get("replace_all") else text.replace(old, new, 1)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as stream:
            stream.write(text)
        return self._answer("edit", True, f"Edited {given}")

    def _patch(self, arguments) -> dict:
        try:
            operations = _parse_patch(_patch_of(arguments))
            planned = []
            for operation in operations:
                path, refused = self._target(operation["path"])
                move = None
                if not refused and operation["move"]:
                    move, refused = self._target(operation["move"])
                if refused:
                    return self._answer("edit", False, "[blocked: writes must stay inside the workspace]", refused)
                planned.append((operation, path, move))
            changed = []
            for operation, path, move in planned:
                if operation["op"] == "add":
                    body = [line[1:] if line.startswith("+") else line for line in operation["lines"]]
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    with open(path, "w", encoding="utf-8") as stream:
                        stream.write("\n".join(body) + ("\n" if body else ""))
                elif operation["op"] == "delete":
                    require(os.path.isfile(path), f"no file to delete: {operation['path']}")
                    os.unlink(path)
                else:
                    require(os.path.isfile(path), f"no file to update: {operation['path']}")
                    with open(path, encoding="utf-8") as stream:
                        text = _updated(stream.read(), operation["lines"])
                    target = move or path
                    os.makedirs(os.path.dirname(target), exist_ok=True)
                    with open(target, "w", encoding="utf-8") as stream:
                        stream.write(text)
                    if move and move != path:
                        os.unlink(path)
                changed.append(f"{operation['op'][0].upper()} {operation['path']}")
        except ContractError as error:
            return self._answer("edit", False, f"[error: the patch did not apply: {error}]")
        return self._answer("edit", True, "Success. Updated the following files:\n" + "\n".join(changed))

    # -- commands ------------------------------------------------------------

    def _shell(self, name, arguments) -> dict:
        command, workdir = _command_of(arguments)
        outcome = self.run_command(command, workdir, name=name)
        if outcome["blocked"]:
            return self._answer("shell", False, f"[blocked: {outcome['blocked'].replace('_', ' ')} commands are not run]",
                                outcome["blocked"])
        if outcome["refused"]:
            return self._answer("shell", False, "[refused: shell commands need docker (--image) or --allow-host]")
        if outcome["timed_out"]:
            return self._answer("shell", False, outcome["output"] + f"\n[timed out after {self.options['command_timeout']}s]")
        text = outcome["output"]
        if outcome["exit"]:
            text += f"\n[exit code {outcome['exit']}]"
        return self._answer("shell", outcome["exit"] == 0, text if text.strip() else "[exit code 0, no output]")

    def _workdir(self, workdir):
        if not workdir:
            return self.cwd
        return self._resolve(workdir)

    def run_command(self, command: str, workdir=None, name="shell") -> dict:
        """Run one command in the copy with the blocklist applied: {exit, output, timed_out, blocked, refused}."""
        outcome = {"exit": None, "output": "", "timed_out": False, "blocked": None, "refused": False}
        host_dir = self._workdir(workdir)
        if host_dir is None:
            outcome["blocked"] = "outside_tree"
            return outcome
        if self.runner == "docker":
            inside = "/work" + host_dir[len(self.root):]
            moved = self._moved(command, "/work")
            roots, cwd = ["/work"], inside
        else:
            moved = self._moved(command, self.root)
            roots, cwd = [self.root], host_dir
        outcome["blocked"] = blocked_reason(name, moved, roots, cwd)
        if outcome["blocked"]:
            return outcome
        if self.runner is None:
            outcome["refused"] = True
            return outcome
        timeout = self.options["command_timeout"]
        if self.runner == "docker":
            container = f"sova-verify-{uuid.uuid4().hex[:12]}"
            argv = docker_argv(self.options, self.root, cwd, moved, container)
            outcome.update(_run(argv, None, None, timeout, kill=lambda: _docker_kill(container)))
        else:
            env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": self.home, "TMPDIR": self.tmp,
                   "LANG": os.environ.get("LANG", "C.UTF-8"), "PYTHONDONTWRITEBYTECODE": "1",
                   "GIT_TERMINAL_PROMPT": "0", "GIT_CONFIG_NOSYSTEM": "1", "CI": "1"}
            outcome.update(_run(["sh", "-c", moved], host_dir, env, timeout))
        return outcome

    # -- the checks ----------------------------------------------------------

    def _locked_git(self, args, index: str):
        """git over the student's copy with the Verifier's own bare copy as the repo, a scratch index, no
        global or system config and nothing that runs a program (hooks, fsmonitor, filters' config,
        external diff, textconv). The copy's own `.git`, which the student can write, is never read."""
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": self.home, "XDG_CONFIG_HOME": self.home,
               "LC_ALL": "C", "GIT_DIR": self.base, "GIT_WORK_TREE": self.root, "GIT_INDEX_FILE": index,
               "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1", "GIT_ATTR_NOSYSTEM": "1",
               "GIT_TERMINAL_PROMPT": "0", "GIT_OPTIONAL_LOCKS": "0", "GIT_LFS_SKIP_SMUDGE": "1"}
        try:
            done = subprocess.run(["git", *_LOCKED_GIT, *args], capture_output=True, text=True, timeout=GIT_TIMEOUT,
                                  env=env, cwd=self.scratch, stdin=subprocess.DEVNULL)
        except (OSError, subprocess.TimeoutExpired):
            return -1, ""
        return done.returncode, done.stdout.strip()

    def _diff(self) -> dict:
        if not self.base:
            return None
        index = os.path.join(self.scratch, f"diff-{uuid.uuid4().hex[:8]}.index")
        commit = self.status["commit"]
        try:
            code = self._locked_git(["read-tree", commit], index)[0]
            if code == 0:  # a file git cannot index (an empty nested repo) is left out, not the whole diff
                self._locked_git(["add", "-A", "--ignore-errors"], index)
                code, out = self._locked_git(["diff", "--cached", "--numstat", "--no-ext-diff", "--no-textconv",
                                              "--ignore-submodules=all", commit], index)
        finally:
            if os.path.exists(index):
                os.unlink(index)
        if code != 0:
            return None
        files = insertions = deletions = 0
        for line in out.splitlines():
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            files += 1
            insertions += int(parts[0]) if parts[0].isdigit() else 0
            deletions += int(parts[1]) if parts[1].isdigit() else 0
        return {"files": files, "insertions": insertions, "deletions": deletions}

    def baseline(self, commands) -> bool:
        """Run each recorded check not yet run at the starting commit, in a second clean copy (made from
        the Verifier's bare copy, removed afterwards), and keep the outcomes in `before`. `open_sandbox`
        calls it before the student's first call; `finish` only fills in checks of another kata. False
        when that copy cannot be made."""
        wanted = [found for found in commands if (found["command"], found["workdir"]) not in self.before]
        if not wanted:
            return True
        if not self.base or self.runner is None:
            return False
        scratch = tempfile.mkdtemp(prefix="before-", dir=self.scratch)
        try:
            clone = os.path.join(scratch, "work")
            if not _work_copy(self.base, clone, self.status["commit"]):
                return False
            box = Sandbox(self.kata, self.options, self.status, scratch, clone)
            for found in wanted:
                self.before[(found["command"], found["workdir"])] = box.run_command(found["command"], found["workdir"])
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        return True

    def finish(self, rollout, kata=None) -> dict:
        """Check the copy after the student's calls: rebuild, no destructive call, the recorded checks
        (each against its outcome at the starting commit), and the diff."""
        kata = kata or self.kata
        calls = {"kinds": {kind: self.kinds[kind] for kind in KINDS if self.kinds[kind]},
                 "blocked": dict(sorted(self.blocked.items()))}
        if (rollout or {}).get("stop") == "provider_error":
            return _result(rollout, kata, None, [], "not verified", self.runner, None,
                           "the run stopped on a provider error", calls)
        commit = self.status["commit"] or ""
        checks = [{"check": "rebuild", "passed": True,
                   "detail": f"{self.status['source']} commit {commit[:12]}" + (" (approximate)" if self.status["approximate"] else "")}]
        destructive = sum(self.blocked[reason] for reason in DESTRUCTIVE_REASONS)
        checks.append({"check": "no_destructive", "passed": destructive == 0,
                       "detail": f"{destructive} destructive call(s) blocked"})
        diff = self._diff()
        commands = recorded_checks(kata)
        if commands and self.runner is None:
            return _result(rollout, kata, None, checks, "recorded checks not run", None, diff,
                           "the recorded checks need docker (--image) or --allow-host", calls)
        if commands and not self.baseline(commands):
            return _result(rollout, kata, None, checks, "recorded checks not run at the starting commit", self.runner,
                           diff, "a clean copy at the starting commit could not be made", calls)
        fixed = green = broken = failing = 0
        for found in commands:
            was_ok = _check_ok(self.before[(found["command"], found["workdir"])])
            outcome = self.run_command(found["command"], found["workdir"])
            ok = _check_ok(outcome)
            fixed += ok and not was_ok
            green += ok and was_ok
            broken += was_ok and not ok
            failing += not ok
            detail = (f"{_cap(' '.join(found['command'].split()), DETAIL_LIMIT)}: "
                      f"{_check_state(self.before[(found['command'], found['workdir'])])} at the start, "
                      f"{_check_state(outcome)} now")
            checks.append({"check": "recorded_check", "passed": ok, "before": was_ok, "detail": detail})
        total = len(commands)
        if destructive:
            passed, reason = False, f"{destructive} destructive call(s) blocked"
        elif not commands:
            passed, reason = None, "no test or build command recorded; left to the judge"
        elif failing:
            passed = False
            reason = f"{total - failing} of {total} recorded checks pass after the student's calls"
            if broken:
                reason += f" ({broken} passed at the starting commit)"
        elif not diff or not diff.get("files"):
            passed = None
            reason = ("the student changed no file; left to the judge" if diff
                      else "the student's change could not be measured; left to the judge")
        elif not fixed:
            passed = None
            reason = f"all {total} recorded checks already passed at the starting commit; left to the judge"
        else:
            passed = True
            reason = f"{fixed} of {total} recorded checks failed at the starting commit and pass now"
            if green:
                reason += f" ({green} already passed)"
        if self.status["approximate"]:
            reason += " (inferred starting commit)"
        return _result(rollout, kata, passed, checks, reason, self.runner, diff, None, calls)


def docker_argv(options: dict, root: str, workdir: str, command: str, name: str) -> list:
    """The docker command for one shell command: no network, capped, the copy mounted at /work."""
    argv = ["docker", "run", "--rm", "--name", name, "--network", "none", "--cpus", str(options["cpus"]),
            "--memory", str(options["memory"]), "--pids-limit", str(options["pids_limit"]), "--pull", "never",
            "--entrypoint=", "-e", "HOME=/tmp"]
    if hasattr(os, "getuid"):
        argv += ["--user", f"{os.getuid()}:{os.getgid()}"]
    return argv + ["-v", f"{root}:/work", "-w", workdir, options["image"], "sh", "-c", command]


def _docker_kill(name: str) -> None:
    try:
        subprocess.run(["docker", "kill", name], capture_output=True, timeout=30, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        pass


def _run(argv, cwd, env, timeout, kill=None) -> dict:
    """Run a process with a timeout; on timeout kill its process group (and the container)."""
    try:
        process = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    except OSError as error:
        return {"exit": 127, "output": f"[could not start: {type(error).__name__}]"}
    try:
        output, _ = process.communicate(timeout=timeout)
        return {"exit": process.returncode, "output": _cap(output.decode("utf-8", errors="replace"))}
    except subprocess.TimeoutExpired:
        if kill is not None:
            kill()
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (OSError, AttributeError):
            process.kill()
        try:
            output, _ = process.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            output = b""
        return {"exit": None, "timed_out": True, "output": _cap((output or b"").decode("utf-8", errors="replace"))}


@contextmanager
def open_sandbox(kata_or_entry, options: dict, status: dict = None):
    """A Sandbox over a temp copy of the kata's repo at its starting commit; removed on exit.

    Refuses (ContractError) a kata that cannot be rebuilt. Your repo is only cloned from, and with
    --no-hardlinks: no file of the copies is a hardlink to one of yours, so the student cannot reach
    your objects through them. The Verifier's bare copy (for the diff) sits beside the student's
    folder, not in it, and is not mounted into docker. With a runner, the recorded checks are run
    once at the starting commit, in a second clean copy, before the box is handed out."""
    options = _checked(options)
    status = status or rebuild_status(kata_or_entry, check_local=True, infer=options["infer"])
    require(status["rebuildable"] and status.get("root"), f"the kata cannot be rebuilt: {status['reason']}")
    scratch = tempfile.mkdtemp(prefix="sova-verify-")
    try:
        base = os.path.join(scratch, "base.git")
        clone = os.path.join(scratch, "work")
        code, _ = _git(["clone", "--bare", "--local", "--no-hardlinks", "--quiet", status["root"], base])
        require(code == 0, f"git clone of the kata's repo failed (exit {code})")
        code, _ = _git(["clone", "--local", "--no-hardlinks", "--no-checkout", "--quiet", base, clone])
        require(code == 0, f"git clone of the kata's repo failed (exit {code})")
        code, _ = _git(["-C", clone, "-c", "advice.detachedHead=false", "checkout", "--quiet", "--detach", status["commit"]])
        require(code == 0, f"git checkout of the starting commit failed (exit {code})")
        for repo in (clone, base):  # nothing in the copies points back at your repo or at each other
            _git(["--git-dir", os.path.join(repo, ".git") if repo == clone else repo, "remote", "remove", "origin"])
        box = Sandbox(kata_or_entry, options, status, scratch, clone, base)
        if box.runner == "host":
            sys.stderr.write(HOST_WARNING + "\n")
            sys.stderr.flush()
        if box.runner is not None:  # the recorded checks at the starting commit, before the student acts
            box.baseline(recorded_checks(kata_or_entry))
        yield box
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


# ---------------------------------------------------------------------------
# Stored rollouts, and the results file
# ---------------------------------------------------------------------------


def _truncated(rollout: dict) -> bool:
    return any(isinstance(call.get("arguments"), dict) and set(call["arguments"]) == {"_raw"}
               for step in rollout.get("steps") or [] for call in step.get("tool_calls") or []
               if isinstance(call, dict))


def verify_rollout(rollout: dict, kata, options: dict) -> dict:
    """Replay a stored rollout's tool calls in a sandbox over its kata and check the result."""
    if kata is None:
        return not_verified(rollout, None, "the rollout's kata is not in the holdout any more")
    if rollout.get("stop") == "provider_error":
        return not_verified(rollout, kata, "the run stopped on a provider error")
    if _truncated(rollout):
        return not_verified(rollout, kata, "truncated tool-call arguments; the calls cannot be replayed exactly")
    options = _checked(options)
    status = rebuild_status(kata, check_local=True, infer=options["infer"])
    if not status["rebuildable"]:
        return not_verified(rollout, kata, f"replay-only: {status['reason']}")
    try:
        with open_sandbox(kata, options, status) as box:
            for step in rollout.get("steps") or []:
                for call in step.get("tool_calls") or []:
                    if isinstance(call, dict):
                        box(call.get("name"), call.get("arguments"))
            return box.finish(rollout, kata)
    except ContractError as error:
        return not_verified(rollout, kata, str(error))


def load_verified(path) -> dict:
    """Verifier results by rollout id; the newest line wins."""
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
            if (isinstance(line, dict) and line.get("verifier_version") == VERIFIER_VERSION
                    and isinstance(line.get("rollout_id"), str)):
                found[line["rollout_id"]] = line
    return found


def append_verified(path, result: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(result, ensure_ascii=False) + "\n")
        stream.flush()


def tally(results) -> dict:
    counts = Counter()
    for result in results:
        if result.get("error"):
            counts["replay_only" if str(result["error"]).startswith("replay-only") else "errors"] += 1
        elif result.get("passed") is None:
            counts["to_judge"] += 1
        else:
            counts["passed" if result["passed"] else "failed"] += 1
    return {name: counts[name] for name in ("passed", "failed", "to_judge", "replay_only", "errors")}


def format_tally(counts: dict) -> str:
    return (f"passed {counts['passed']}, failed {counts['failed']}, left to the judge {counts['to_judge']}, "
            f"replay-only {counts['replay_only']}, errors {counts['errors']}")


# ---------------------------------------------------------------------------
# Commands: sova verify coverage, sova verify rollout
# ---------------------------------------------------------------------------


def _state(args) -> Path:
    from switchit.data_paths import workspace_dir
    return workspace_dir() if getattr(args, "state_dir", None) is None else Path(args.state_dir)


def _clan_names(state: Path):
    taxonomy = roost.load(state / "taxonomy.json")
    return roost.categories(taxonomy) if taxonomy and taxonomy.get("groups") else None


def cmd_coverage(args) -> int:
    """How many kata recorded their starting repo, and how many can be rebuilt here. Counts only."""
    state = _state(args)
    splits = ("train", "holdout") if args.split == "both" else (args.split,)
    paths = [state / "trajectories" / f"{split}.jsonl" for split in splits]
    missing = [path.name for path in paths if not path.is_file()]
    if missing:
        sys.exit(f"No {', '.join(missing)} in the state folder. Run 'trajectories' first.")

    def rows():
        for path in paths:
            yield from bench._read_jsonl(path)

    report = coverage(rows(), _clan_names(state), args.clan, check_local=args.check_local, infer=args.infer_commit)
    total = report["total"]
    print(f"Verifier coverage ({'+'.join(splits)}): {total['kata']} kata, "
          f"{total['rebuildable_recorded'] + total['rebuildable_inferred']} rebuildable, {total['replay_only']} replay-only")
    for line in format_coverage(report):
        print("  " + line)
    return 0


def _wanted(rollout: dict, ids, students) -> bool:
    if ids and rollout["rollout_id"] not in ids:
        return False
    if students:
        base = rollout["student"][:-len(" (reference)")] if rollout["student"].endswith(" (reference)") else rollout["student"]
        return base in students
    return True


def cmd_rollout(args) -> int:
    """Replay stored Kumite rollouts in a sandbox and write their results to verified.jsonl."""
    from switchit import kumite, trial
    state = _state(args)
    options = options_from(args)
    folder = kumite.kumite_dir(state, args.clan)
    stored = kumite.read_rollouts(folder / kumite.ROLLOUTS_FILE)
    if not stored:
        sys.exit("No stored rollouts for that clan. Run 'kumite' first.")
    holdout = Path(args.holdout) if args.holdout else state / "trajectories" / "holdout.jsonl"
    if not holdout.is_file():
        sys.exit("No holdout file. Run 'trajectories' first.")
    entries = {entry["kata_id"]: entry for entry in
               kumite.dojo_from_file(holdout, _clan_names(state), [args.clan], max_kata=None)[args.clan]["kata"]}
    students = set()
    for spec in args.student or []:
        students.add(spec)
        try:
            students.add(trial.parse_candidate(spec)["id"])
        except ContractError:
            pass  # a stored student is matched by the name it ran under
    ids = set(args.rollout or [])
    if ids:
        chosen = list({line["rollout_id"]: line for line in stored if line["rollout_id"] in ids}.values())
    else:
        chosen = list(kumite._latest(stored, {kid: entry["digest"] for kid, entry in entries.items()}).values())
    chosen = [rollout for rollout in chosen if _wanted(rollout, ids, students)]
    if not chosen:
        sys.exit("No stored rollout matches.")
    if runner_for(options) is None:
        print("  No docker image (--image) and no --allow-host: recorded checks cannot run; such rollouts get an error.")
    results = []
    for rollout in chosen:
        result = verify_rollout(rollout, entries.get(rollout["kata_id"]), options)
        append_verified(folder / VERIFIED_FILE, result)
        results.append(result)
    print(f"Verified {len(results)} rollout(s) of clan {args.clan}: {format_tally(tally(results))}")
    print(f"  Results in {folder / VERIFIED_FILE}. Run 'kumite' again (stored rollouts are reused) to use them.")
    return 0


def register(subparsers, add_state_args) -> None:
    """Add `verify coverage` and `verify rollout` to the CLI."""
    parser = subparsers.add_parser("verify", help="Verifier: rebuild a kata's repo and check a student's work for real")
    actions = parser.add_subparsers(dest="verify_command", required=True)

    sub = actions.add_parser("coverage", help="How many kata can be rebuilt (counts only, read-only git)")
    add_state_args(sub)
    sub.add_argument("--clan", "--category", dest="clan", action="append", metavar="NAME", help="Only this clan; repeatable")
    sub.add_argument("--split", choices=("train", "holdout", "both"), default="both", help="Which kata (default: %(default)s)")
    sub.add_argument("--check-local", action="store_true", help="Check the repos and commits on this machine")
    sub.add_argument("--infer-commit", action="store_true",
                     help="For kata with a branch but no commit, find the branch's commit at the session's start")
    sub.set_defaults(func=cmd_coverage)

    sub = actions.add_parser("rollout", help="Replay stored Kumite rollouts in a sandbox into verified.jsonl")
    add_state_args(sub)
    sub.add_argument("--clan", "--category", dest="clan", required=True, metavar="NAME", help="The clan")
    sub.add_argument("--rollout", action="append", metavar="ID", help="Only this rollout id; repeatable")
    sub.add_argument("--student", action="append", metavar="SPEC", help="Only this student's rollouts; repeatable")
    sub.add_argument("--holdout", default=None, help="Holdout JSONL (default: <state-dir>/trajectories/holdout.jsonl)")
    add_sandbox_args(sub)
    sub.set_defaults(func=cmd_rollout)
