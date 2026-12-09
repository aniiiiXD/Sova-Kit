"""Dispatch explicit source paths to their agent-specific parsers."""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import sqlite3
import sys

from switchit.importers.aider import import_aider
from switchit.importers.claude_code import import_claude_code
from switchit.importers.cline import import_cline
from switchit.importers.codex import import_codex
from switchit.importers.copilot_cli import import_copilot_cli
from switchit.importers.cursor import import_cursor
from switchit.importers.cursor_editor import import_cursor_editor
from switchit.importers.gemini_cli import import_gemini_cli
from switchit.importers.grok_build import import_grok_build
from switchit.importers.muse import import_muse_tree
from switchit.importers.openclaw import import_openclaw
from switchit.importers.opencode import import_opencode

IMPORTERS_BY_AGENT = {
    "codex": import_codex,
    "claude-code": import_claude_code,
    "opencode": import_opencode,
    "cursor": import_cursor,
    "cursor-editor": import_cursor_editor,
    "cline": import_cline,
    "gemini-cli": import_gemini_cli,
    "copilot-cli": import_copilot_cli,
    "muse": import_muse_tree,
    "grok-build": import_grok_build,
    "openclaw": import_openclaw,
    "aider": import_aider,
}


def iter_agent_sessions(sessions: list, *, importers=None):
    """Yield each named session file's raw calls, one file at a time."""
    importers = IMPORTERS_BY_AGENT if importers is None else importers
    for entry in sessions:
        kind = entry["agent"]
        importer = importers.get(kind)
        if importer is None:
            continue
        try:
            yield importer(entry["path"])
        except (OSError, sqlite3.Error) as error:
            # One unreadable session must not sink the import.
            print(f"switchit: skipping unreadable {kind} session {entry['path']}: {error}",
                  file=sys.stderr)


def import_agent_sessions(sessions: list, *, importers=None) -> list:
    """Run the per-agent importers over the session files the caller named."""
    raw_calls = []
    copies = CopyFinder()
    for found in iter_agent_sessions(sessions, importers=importers):
        copies.observe(found)
        raw_calls.extend(found)
    dropped = copies.dropped()
    return [call for call in raw_calls if call.get("trace_id") not in dropped] if dropped else raw_calls


def drop_imported_copies(raw_calls: list) -> list:
    """Drop an agent's imported copy of a session read from its own agent too.

    Codex Desktop can import Claude Code sessions as Codex threads; the calls
    carry `imported_from`. When the original session is in this import, the
    copy would count every reply twice, so the copy goes."""
    copies = CopyFinder()
    copies.observe(raw_calls)
    dropped = copies.imported_copies(set())
    if dropped:
        print(f"switchit: skipped {len(dropped)} imported session(s) whose original was read too", file=sys.stderr)
    return [call for call in raw_calls if call.get("trace_id") not in dropped] if dropped else raw_calls


def _content_key(call):
    """What a call said and when, without the ids a copy rewrites, as a short digest."""
    timestamp = call.get("timestamp")
    if timestamp is None:
        return None
    text = json.dumps([str(timestamp), call.get("model") in (None, "user-turn"),
                       call.get("request"), call.get("response")], sort_keys=True, default=str)
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()


def _preference(trace_id):
    """Which of two identical traces to keep: an id that is not a name-based
    (version 5) UUID, as copies get, then the smaller id, so the choice is stable."""
    session = trace_id.split(":", 1)[-1]
    name_based = len(session) == 36 and session[14:15] == "5"
    return (name_based, trace_id)


class CopyFinder:
    """Find sessions an import should drop, from digests seen one file at a time.

    Only a digest per timestamped call is kept, so calls can be written out as
    they are read and the duplicates removed afterwards."""

    def __init__(self):
        self.keys_by_trace = defaultdict(set)
        self.imported_from = defaultdict(set)
        self.present = set()

    def observe(self, raw_calls) -> None:
        for call in raw_calls:
            trace_id = call.get("trace_id")
            self.present.add(trace_id)
            key = _content_key(call)
            if key is not None and isinstance(trace_id, str):
                self.keys_by_trace[trace_id].add(key)
            source = call.get("imported_from")
            if isinstance(source, dict):
                self.imported_from[trace_id].add(f"{source.get('agent')}:{source.get('session_id')}")

    def copied_traces(self) -> set:
        """A trace whose timestamped calls all appear, same time and content, in a fuller trace of its agent."""
        traces_by_key = defaultdict(set)
        for trace_id, keys in self.keys_by_trace.items():
            for key in keys:
                traces_by_key[(trace_id.split(":", 1)[0], key)].add(trace_id)
        dropped = set()
        for trace_id in sorted(self.keys_by_trace, key=_preference):
            keys = self.keys_by_trace[trace_id]
            agent = trace_id.split(":", 1)[0]
            candidates = None
            for key in keys:
                holders = traces_by_key[(agent, key)] - {trace_id} - dropped
                candidates = holders if candidates is None else candidates & holders
                if not candidates:
                    break
            if not candidates:
                continue
            for other in candidates:
                if len(self.keys_by_trace[other]) > len(keys) or _preference(other) < _preference(trace_id):
                    dropped.add(trace_id)
                    break
        return dropped

    def imported_copies(self, already: set) -> set:
        present = self.present - already
        return {trace_id for trace_id, sources in self.imported_from.items()
                if trace_id in present and sources & present}

    def dropped(self) -> set:
        """Copies first, then imported copies of sessions still present; both reported once."""
        copies = self.copied_traces()
        if copies:
            print(f"switchit: skipped {len(copies)} session(s) stored twice under another id", file=sys.stderr)
        imported = self.imported_copies(copies)
        if imported:
            print(f"switchit: skipped {len(imported)} imported session(s) whose original was read too",
                  file=sys.stderr)
        return copies | imported


def drop_copied_traces(raw_calls: list) -> list:
    """Drop a session that is a copy of another session of the same agent.

    Some agents keep the same session twice under two ids (Codex rewrote
    threads with a second provider into name-based ids, with identical
    timestamps and content). A trace is dropped when every one of its
    timestamped calls also appears, same time and same content, in another
    trace of that agent that has at least as many calls."""
    copies = CopyFinder()
    copies.observe(raw_calls)
    dropped = copies.copied_traces()
    if not dropped:
        return raw_calls
    print(f"switchit: skipped {len(dropped)} session(s) stored twice under another id", file=sys.stderr)
    return [call for call in raw_calls if call.get("trace_id") not in dropped]
