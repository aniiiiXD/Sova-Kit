"""Parse cursor session records into raw calls."""

from __future__ import annotations

from pathlib import Path
import json
import sqlite3

from switchit.importers.common import _content_text, _safe_json, _sqlite_snapshot


def import_cursor(path) -> list:
    """Parse one Cursor chat (a folder containing store.db + meta.json).

    Blobs are JSON messages {role, content}; usage is not reported, so these
    calls land in the `unknown` provenance bucket. Tool calls appear only in
    agentic chats and are extracted tolerantly from whatever block shape the
    version used (current versions write AI SDK `tool-call` blocks, and
    `tool` messages with `tool-result` blocks, which become tool-result calls).
    """
    path = Path(path)
    store_db = path if path.name == "store.db" else path / "store.db"
    if not store_db.exists():
        return []
    chat_id = store_db.parent.name
    trace_id = f"cursor:{chat_id}"
    with _sqlite_snapshot(store_db) as connection:
        return _read_blobs(connection, chat_id, trace_id)


def _read_blobs(connection, chat_id, trace_id) -> list:
    raw_calls = []
    system_text = None
    index = 0
    seen_ids = set()
    try:
        rows = connection.execute("SELECT data FROM blobs ORDER BY rowid")
        for (blob,) in rows:
            try:
                message = json.loads(blob)
            except (ValueError, TypeError):
                continue
            if not isinstance(message, dict):
                continue
            role = message.get("role")
            content = message.get("content")
            if role == "system":
                system_text = _content_text(content)
                continue
            if role == "assistant":
                text, tool_calls = _cursor_assistant_content(content)
                request_messages = []
                if system_text:
                    request_messages.append({"role": "system", "content": system_text})
                    system_text = None  # attach once, to the first assistant call
                # Cursor message ids can repeat inside one chat (every reply "1"),
                # so a repeated id falls back to the reply's position.
                message_id = message.get("id")
                if message_id and message_id not in seen_ids:
                    seen_ids.add(message_id)
                    call_id = f"{chat_id}:{message_id}"
                else:
                    call_id = f"{chat_id}:assistant:{index}"
                raw_calls.append(
                    {
                        "trace_id": trace_id,
                        "call_id": call_id,
                        "session_id": chat_id,
                        "call_index": index,
                        "provider": "cursor",
                        "model": message.get("model") or None,
                        "request": {"messages": request_messages},
                        "response": {
                            "text": text,
                            "tool_calls": tool_calls,
                            "finish_reason": "stop" if not tool_calls else "tool_calls",
                        },
                        "usage": None,
                    }
                )
                index += 1
            elif role == "tool":
                for tool_call_id, name, text in _tool_results(content):
                    raw_calls.append(
                        {
                            "trace_id": trace_id,
                            "call_id": f"{chat_id}:tool:{tool_call_id or index}",
                            "session_id": chat_id,
                            "call_index": index,
                            "provider": "cursor",
                            "model": "tool-result",
                            "request": {"messages": [{"role": "tool", "name": name or "unknown_tool",
                                                      "content": text,
                                                      **({"tool_call_id": str(tool_call_id)} if tool_call_id else {})}]},
                            "response": None,
                            "usage": None,
                        }
                    )
                    index += 1
            elif role == "user":
                text = _content_text(content)
                if text.strip():
                    raw_calls.append(
                        {
                            "trace_id": trace_id,
                            "call_id": f"{chat_id}:user:{index}",
                            "session_id": chat_id,
                            "call_index": index,
                            "provider": "cursor",
                            "model": "user-turn",
                            "request": {"messages": [{"role": "user", "content": text}]},
                            "response": None,
                            "usage": None,
                        }
                    )
                    index += 1
    except sqlite3.Error:
        return raw_calls
    return raw_calls


def _cursor_assistant_content(content) -> tuple:
    """Extract (text, tool_calls) tolerantly from a Cursor assistant blob."""
    tool_calls = []
    if isinstance(content, str):
        return content, tool_calls
    texts = []
    for block in content or []:
        if isinstance(block, str):
            texts.append(block)
            continue
        if not isinstance(block, dict):
            continue
        if isinstance(block.get("text"), str):
            texts.append(block["text"])
        wrapped = block.get("toolCall") or block.get("tool_use") or block.get("function_call")
        candidate = wrapped if isinstance(wrapped, dict) else block
        name = (candidate.get("name") or candidate.get("toolName")
                or (candidate.get("function") or {}).get("name"))
        if name:
            arguments = (candidate.get("arguments") or candidate.get("input") or candidate.get("args")
                         or (candidate.get("function") or {}).get("arguments") or {})
            if isinstance(arguments, str):
                arguments = _safe_json(arguments)
            call = {"name": name, "arguments": arguments if isinstance(arguments, dict) else {}}
            identity = candidate.get("toolCallId") or candidate.get("id")
            if identity:
                call["id"] = str(identity)
            tool_calls.append(call)
    return "\n".join(t for t in texts if t), tool_calls


def _tool_results(content) -> list:
    """(tool_call_id, name, text) for each `tool-result` block of a tool message."""
    found = []
    for block in content if isinstance(content, list) else []:
        if isinstance(block, dict) and block.get("type") == "tool-result":
            result = block.get("result")
            text = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
            found.append((block.get("toolCallId"), block.get("toolName"), text))
    return found
