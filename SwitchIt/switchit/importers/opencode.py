"""Parse opencode session records into raw calls."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import json

from switchit.importers.common import _iso_from_millis, _sqlite_snapshot, _usage_recorded


def _opencode_usage(tokens) -> dict:
    """OpenCode tokens: {input, output, reasoning, cache: {read, write}}.

    `input` excludes the prompt cache, as in Anthropic usage, so it goes
    through `_usage_recorded`, which adds cache reads and writes back."""
    if not isinstance(tokens, dict):
        return None
    if "input_tokens" in tokens or "output_tokens" in tokens:
        return _usage_recorded(tokens)
    if tokens.get("input") is None and tokens.get("output") is None:
        return None
    cache = tokens.get("cache") if isinstance(tokens.get("cache"), dict) else {}
    shaped = {"input_tokens": tokens.get("input"), "output_tokens": tokens.get("output")}
    if cache.get("read") is not None:
        shaped["cache_read_input_tokens"] = cache["read"]
    if cache.get("write") is not None:
        shaped["cache_creation_input_tokens"] = cache["write"]
    return _usage_recorded(shaped)


def _tables(connection) -> set:
    return {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def import_opencode(path) -> list:
    """Parse an OpenCode storage database.

    Newer OpenCode keeps every session in `session_v2` / `session_message`
    (one row per message, parts inline in `content`). Older versions use
    `message` + `part`, and a migrated database keeps those rows too, with
    the same message ids. Both are read; a message id seen in the new table
    is not read again from the old one.
    """
    path = Path(path)
    if not path.exists():
        return []
    with _sqlite_snapshot(path) as connection:
        tables = _tables(connection)
        raw_calls = []
        counters = defaultdict(int)
        seen = set()
        if "session_message" in tables:
            raw_calls.extend(_read_session_messages(connection, counters, seen))
        if "message" in tables:
            raw_calls.extend(_read_legacy_messages(connection, tables, counters, seen))
    return raw_calls


def _read_session_messages(connection, counters, seen) -> list:
    raw_calls = []
    rows = connection.execute(
        "SELECT id, session_id, type, data FROM session_message ORDER BY session_id, seq")
    for row in rows:
        message_id, session_id, kind = row["id"], row["session_id"], row["type"]
        if kind not in ("assistant", "user"):
            continue  # idle, system, synthetic, switches and compaction are not replies
        try:
            data = json.loads(row["data"])
        except (TypeError, ValueError):
            continue
        seen.add(message_id)
        trace_id = f"opencode:{session_id}"
        if kind == "assistant":
            content = data.get("content") if isinstance(data.get("content"), list) else []
            model = data.get("model") if isinstance(data.get("model"), dict) else {}
            text = "\n".join(part.get("text", "") for part in content
                             if isinstance(part, dict) and part.get("type") == "text" and part.get("text"))
            tool_calls = [
                {"id": part.get("id"), "name": part.get("name") or part.get("tool") or "",
                 "arguments": (part.get("state") or {}).get("input") or part.get("input") or {}}
                for part in content if isinstance(part, dict) and part.get("type") == "tool"
            ]
            raw_calls.append({
                "trace_id": trace_id,
                "call_id": message_id,
                "session_id": session_id,
                "call_index": counters[session_id],
                "provider": model.get("providerID") or "opencode",
                "model": model.get("id"),
                "request": {"messages": []},
                "response": {"text": text, "tool_calls": tool_calls, "finish_reason": data.get("finish")},
                "usage": _opencode_usage(data.get("tokens")),
                "timestamp": _iso_from_millis((data.get("time") or {}).get("created")),
            })
            counters[session_id] += 1
        else:
            text = data.get("text") if isinstance(data.get("text"), str) else ""
            if text:
                raw_calls.append(_user_turn(trace_id, message_id, session_id, counters, text))
    return raw_calls


def _read_legacy_messages(connection, tables, counters, seen) -> list:
    raw_calls = []
    parts_by_message = defaultdict(list)
    if "part" in tables:
        for row in connection.execute("SELECT message_id, data FROM part ORDER BY rowid"):
            if row["message_id"] in seen:
                continue
            try:
                parts_by_message[row["message_id"]].append(json.loads(row["data"]))
            except (TypeError, ValueError):
                continue
    for row in connection.execute("SELECT id, session_id, data FROM message ORDER BY rowid"):
        if row["id"] in seen:
            continue
        try:
            data = json.loads(row["data"])
        except (TypeError, ValueError):
            continue
        role = data.get("role")
        session_id = row["session_id"]
        trace_id = f"opencode:{session_id}"
        parts = parts_by_message.get(row["id"]) or data.get("parts") or []
        text = "\n".join(part.get("text", "") for part in parts
                         if isinstance(part, dict) and part.get("type") == "text" and part.get("text"))
        if role == "assistant":
            tool_calls = [
                {"name": part.get("tool") or part.get("name", ""),
                 "arguments": (part.get("state") or {}).get("input") or part.get("input") or {}}
                for part in parts
                if isinstance(part, dict) and part.get("type") in ("tool", "tool-invocation")
            ]
            raw_calls.append({
                "trace_id": trace_id,
                "call_id": row["id"],
                "session_id": session_id,
                "call_index": counters[session_id],
                "provider": data.get("providerID") or (data.get("model") or {}).get("providerID") or "opencode",
                "model": data.get("modelID") or (data.get("model") or {}).get("modelID"),
                "request": {"messages": []},
                "response": {"text": text, "tool_calls": tool_calls, "finish_reason": data.get("finish")},
                "usage": _opencode_usage(data.get("tokens")),
            })
            counters[session_id] += 1
        elif role == "user" and text:
            raw_calls.append(_user_turn(trace_id, row["id"], session_id, counters, text))
    return raw_calls


def _user_turn(trace_id, message_id, session_id, counters, text) -> dict:
    call = {
        "trace_id": trace_id,
        "call_id": message_id,
        "session_id": session_id,
        "call_index": counters[session_id],
        "provider": "opencode",
        "model": "user-turn",
        "request": {"messages": [{"role": "user", "content": text}]},
        "response": None,
        "usage": None,
    }
    counters[session_id] += 1
    return call

