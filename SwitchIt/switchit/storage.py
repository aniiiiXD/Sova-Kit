"""Canonical store assembly and local persistence.

The store is a SQLite file (`store.db`): one row per call, indexed by trace,
so a reader can walk it one trace at a time instead of loading every call.
A `.json` path still reads and writes the older single-document store."""

from __future__ import annotations

from pathlib import Path
import hashlib
import json
import os
import sqlite3
import tempfile

from switchit.hierarchy import agent_of, build_sessions, build_traces
from switchit.redaction import redact_value
from switchit.usage import merge_usage

STORE_VERSION = 1
STORE_FILE = "store.db"
META_KEYS = ("store_version", "app_config", "totals", "source_files", "notes")
SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE calls (seq INTEGER PRIMARY KEY, trace_id TEXT NOT NULL, call_index INTEGER NOT NULL,
                    call_id TEXT NOT NULL, agent TEXT NOT NULL, document TEXT NOT NULL);
CREATE INDEX calls_by_trace ON calls (trace_id, call_index, call_id);
CREATE TABLE traces (trace_id TEXT PRIMARY KEY, session_id TEXT, document TEXT NOT NULL);
CREATE TABLE sessions (session_id TEXT PRIMARY KEY, document TEXT NOT NULL);
"""


def build_store(calls: list, app_config=None, source_files=None, notes=None,
                session_meta: dict | None = None) -> dict:
    """Assemble the canonical store from canonical calls.

    ``session_meta`` optionally maps trace_id to {"title", "origin", "cwd"}
    (e.g. Codex's cloud/local thread catalog) and is merged into the traces.
    """
    traces = build_traces(calls, session_meta=session_meta)
    return {
        "store_version": STORE_VERSION,
        "app_config": redact_value(app_config) if app_config else None,
        "sessions": build_sessions(traces),
        "traces": traces,
        "calls": calls,
        "totals": {
            "traces": len(traces),
            "calls": len(calls),
            "usage": merge_usage(*[trace["usage"] for trace in traces]),
        },
        "source_files": list(source_files or []),
        "notes": list(notes or []),
    }


def atomic_write_json(path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp_path = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=1, sort_keys=False)
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def _dump(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def save_store(store: dict, path) -> None:
    """Write the store; a `.db` path is SQLite, replaced in one step when complete."""
    path = Path(path)
    if path.suffix != ".db":
        atomic_write_json(path, store)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp_path = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    os.close(handle)
    try:
        connection = sqlite3.connect(tmp_path)
        try:
            connection.execute("PRAGMA journal_mode = OFF")
            connection.executescript(SCHEMA)
            connection.executemany("INSERT INTO meta VALUES (?, ?)",
                                   [(key, _dump(store.get(key))) for key in META_KEYS])
            connection.executemany(
                "INSERT INTO calls (trace_id, call_index, call_id, agent, document) VALUES (?, ?, ?, ?, ?)",
                ((c["trace_id"], c["call_index"], c["call_id"], agent_of(c), _dump(c)) for c in store["calls"]))
            connection.executemany("INSERT INTO traces VALUES (?, ?, ?)",
                                   ((t["trace_id"], t.get("session_id"), _dump(t)) for t in store["traces"]))
            connection.executemany("INSERT INTO sessions VALUES (?, ?)",
                                   ((x["session_id"], _dump(x)) for x in store["sessions"]))
            connection.commit()
        finally:
            connection.close()
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


class StoreWriter:
    """Write a store.db as calls arrive, so an import never holds every call.

    Calls go into a temp file as they are read; `finish` drops the traces it is
    told to, puts the calls in trace order, builds traces, sessions and totals
    from the file one trace at a time, then swaps the file in. `abort` leaves
    the old store untouched."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle, self.tmp_path = tempfile.mkstemp(prefix=self.path.name + ".", suffix=".tmp", dir=str(self.path.parent))
        os.close(handle)
        self.connection = sqlite3.connect(self.tmp_path)
        self.connection.execute("PRAGMA journal_mode = OFF")
        self.connection.execute("PRAGMA synchronous = OFF")
        self.connection.execute("PRAGMA temp_store = FILE")
        self.connection.executescript(SCHEMA.replace("CREATE TABLE calls", "CREATE TABLE incoming", 1)
                                      .replace("CREATE INDEX calls_by_trace ON calls", "CREATE INDEX unused ON incoming", 1))
        self.connection.execute("DROP INDEX unused")

    def add(self, calls) -> int:
        rows = [(c["trace_id"], c["call_index"], c["call_id"], agent_of(c), _dump(c)) for c in calls]
        self.connection.executemany(
            "INSERT INTO incoming (trace_id, call_index, call_id, agent, document) VALUES (?, ?, ?, ?, ?)", rows)
        return len(rows)

    def finish(self, app_config=None, source_files=None, notes=None, drop_traces=()) -> dict:
        """Complete the store and swap it in; returns it without its calls."""
        connection = self.connection
        try:
            connection.execute("CREATE TEMP TABLE dropped (trace_id TEXT PRIMARY KEY)")
            connection.executemany("INSERT OR IGNORE INTO dropped VALUES (?)", [(t,) for t in drop_traces])
            connection.executescript("""
                CREATE TABLE calls (seq INTEGER PRIMARY KEY, trace_id TEXT NOT NULL, call_index INTEGER NOT NULL,
                                    call_id TEXT NOT NULL, agent TEXT NOT NULL, document TEXT NOT NULL);
                INSERT INTO calls (trace_id, call_index, call_id, agent, document)
                    SELECT trace_id, call_index, call_id, agent, document FROM incoming
                    WHERE trace_id NOT IN (SELECT trace_id FROM dropped)
                    ORDER BY trace_id, call_index, call_id, seq;
                DROP TABLE incoming;
                CREATE INDEX calls_by_trace ON calls (trace_id, call_index, call_id);
            """)
            traces, calls_total = [], 0
            current, members = None, []
            for trace_id, document in connection.execute("SELECT trace_id, document FROM calls ORDER BY seq"):
                if trace_id != current and members:
                    traces.extend(build_traces(members))
                    members = []
                current = trace_id
                members.append(json.loads(document))
                calls_total += 1
            if members:
                traces.extend(build_traces(members))
            store = {
                "store_version": STORE_VERSION,
                "app_config": redact_value(app_config) if app_config else None,
                "sessions": build_sessions(traces),
                "traces": traces,
                "totals": {"traces": len(traces), "calls": calls_total,
                           "usage": merge_usage(*[trace["usage"] for trace in traces])},
                "source_files": list(source_files or []),
                "notes": list(notes or []),
            }
            connection.executemany("INSERT INTO meta VALUES (?, ?)", [(key, _dump(store.get(key))) for key in META_KEYS])
            connection.executemany("INSERT INTO traces VALUES (?, ?, ?)",
                                   ((t["trace_id"], t.get("session_id"), _dump(t)) for t in traces))
            connection.executemany("INSERT INTO sessions VALUES (?, ?)", ((x["session_id"], _dump(x)) for x in store["sessions"]))
            connection.commit()
            connection.execute("VACUUM")
            connection.close()
            os.replace(self.tmp_path, self.path)
            return store
        except BaseException:
            self.abort()
            raise

    def abort(self) -> None:
        try:
            self.connection.close()
        except sqlite3.Error:
            pass
        if os.path.exists(self.tmp_path):
            os.unlink(self.tmp_path)


def _connect(path):
    connection = sqlite3.connect(f"file:{Path(path).resolve()}?mode=ro", uri=True)
    return connection


def load_store(path) -> dict:
    """The whole store as one dictionary, from either format."""
    path = Path(path)
    if path.suffix != ".db":
        with open(path, "r", encoding="utf-8") as stream:
            return json.load(stream)
    connection = _connect(path)
    try:
        store = {key: json.loads(value) for key, value in connection.execute("SELECT key, value FROM meta")}
        store["sessions"] = [json.loads(row[0]) for row in connection.execute(
            "SELECT document FROM sessions ORDER BY session_id")]
        store["traces"] = [json.loads(row[0]) for row in connection.execute(
            "SELECT document FROM traces ORDER BY trace_id")]
        store["calls"] = [json.loads(row[0]) for row in connection.execute("SELECT document FROM calls ORDER BY seq")]
    finally:
        connection.close()
    return {key: store.get(key) for key in ("store_version", "app_config", "sessions", "traces", "calls",
                                            "totals", "source_files", "notes")}


def iter_trace_calls(path, agents=None):
    """Yield each trace's calls in call order, one trace at a time."""
    path = Path(path)
    if path.suffix != ".db":
        grouped = {}
        for call in load_store(path)["calls"]:
            if not agents or agent_of(call) in agents:
                grouped.setdefault(call["trace_id"], []).append(call)
        for trace_id in sorted(grouped):
            yield sorted(grouped[trace_id], key=lambda c: (c["call_index"], c["call_id"]))
        return
    connection = _connect(path)
    try:
        query = "SELECT trace_id, document FROM calls"
        parameters = []
        if agents:
            query += f" WHERE agent IN ({','.join('?' * len(agents))})"
            parameters = sorted(agents)
        current, calls = None, []
        for trace_id, document in connection.execute(query + " ORDER BY trace_id, call_index, call_id", parameters):
            if trace_id != current and calls:
                yield calls
                calls = []
            current = trace_id
            calls.append(json.loads(document))
        if calls:
            yield calls
    finally:
        connection.close()


def digest_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def digest_data(data) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
