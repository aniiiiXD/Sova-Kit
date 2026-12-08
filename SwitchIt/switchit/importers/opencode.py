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
            provider = model.get("providerID") or "opencode"
            raw_calls.append({
                "trace_id": trace_id,
                "call_id": message_id,
                "session_id": session_id,
                "call_index": counters[session_id],
                "provider": provider,
                "model": model.get("id"),
                "request": {"messages": []},
                "response": {"text": text, "tool_calls": tool_calls, "finish_reason": data.get("finish")},
                "usage": _opencode_usage(data.get("tokens")),
                "timestamp": _iso_from_millis((data.get("time") or {}).get("created")),
            })
            counters[session_id] += 1
            for part in content:
                if isinstance(part, dict) and part.get("type") == "tool":
                    raw_calls.extend(_tool_results(trace_id, session_id, counters, provider, part.get("id"),
                                                   part.get("name") or part.get("tool"), part.get("state")))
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
            tools = [part for part in parts
                     if isinstance(part, dict) and part.get("type") in ("tool", "tool-invocation")]
            tool_calls = [
                {"id": part.get("callID") or part.get("id"), "name": part.get("tool") or part.get("name", ""),
                 "arguments": (part.get("state") or {}).get("input") or part.get("input") or {}}
                for part in tools
            ]
            provider = data.get("providerID") or (data.get("model") or {}).get("providerID") or "opencode"
            raw_calls.append({
                "trace_id": trace_id,
                "call_id": row["id"],
                "session_id": session_id,
                "call_index": counters[session_id],
                "provider": provider,
                "model": data.get("modelID") or (data.get("model") or {}).get("modelID"),
                "request": {"messages": []},
                "response": {"text": text, "tool_calls": tool_calls, "finish_reason": data.get("finish")},
                "usage": _opencode_usage(data.get("tokens")),
            })
            counters[session_id] += 1
            for part in tools:
                raw_calls.extend(_tool_results(trace_id, session_id, counters, provider,
                                               part.get("callID") or part.get("id"),
                                               part.get("tool") or part.get("name"), part.get("state")))
        elif role == "user" and text:
            raw_calls.append(_user_turn(trace_id, row["id"], session_id, counters, text))
    return raw_calls


def _tool_output(state) -> str:
    """What a finished tool returned: newer stores keep content blocks, older ones a string."""
    if state.get("status") == "error" or state.get("error") is not None:
        error = state.get("error")
        message = error.get("message") if isinstance(error, dict) else error
        return f"Error: {message}" if message else "Error"
    if isinstance(state.get("output"), str):
        return state["output"]
    parts = []
    for block in state.get("content") or []:
        if isinstance(block, dict) and isinstance(block.get("text"), str):
            parts.append(block["text"])
        elif isinstance(block, dict) and block.get("type") == "file":
            parts.append(f"[file {block.get('name') or block.get('mime') or ''}]".replace(" ]", "]"))
    return "\n".join(parts)


def _tool_results(trace_id, session_id, counters, provider, tool_call_id, name, state) -> list:
    """The result OpenCode stored inside a tool part, as its own call; none while still running."""
    if not isinstance(state, dict) or state.get("status") not in ("completed", "error"):
        return []
    call = {
        "trace_id": trace_id,
        "call_id": f"{trace_id}:tool:{tool_call_id or counters[session_id]}",
        "session_id": session_id,
        "call_index": counters[session_id],
        "provider": provider,
        "model": "tool-result",
        "request": {"messages": [{"role": "tool", "name": name or "unknown_tool", "content": _tool_output(state),
                                  **({"tool_call_id": str(tool_call_id)} if tool_call_id else {})}]},
        "response": None,
        "usage": None,
    }
    counters[session_id] += 1
    return [call]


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

