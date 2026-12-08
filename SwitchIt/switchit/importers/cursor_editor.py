"""Parse the Cursor editor's chat database (state.vscdb) into raw calls."""

from __future__ import annotations

from pathlib import Path
import json
import sqlite3

from switchit.importers.common import _safe_json, _sqlite_snapshot


def import_cursor_editor(path) -> list:
    """Parse Cursor's global `state.vscdb` key-value store.

    Each chat ("composer") is a `composerData:<composerId>` row whose
    `fullConversationHeadersOnly` lists its messages in order. Each message
    is a `bubbleId:<composerId>:<bubbleId>` row: type 1 is the user, type 2
    the assistant. An assistant bubble holds text or one tool call; bubbles
    that hold only thinking, or nothing, are not replies. Bubbles no header
    lists (superseded turns) are not read. A finished tool call's result
    (or error) follows it as a tool-result call. Cursor writes token counts
    as zero, so usage is recorded only when a count is non-zero.
    """
    path = Path(path)
    if not path.exists():
        return []
    raw_calls = []
    with _sqlite_snapshot(path) as connection:
        try:
            composers = connection.execute(
                "SELECT key, value FROM cursorDiskKV WHERE key LIKE 'composerData:%'").fetchall()
        except sqlite3.OperationalError:
            return []
        for row in composers:
            data = _json(row["value"])
            if not isinstance(data, dict):
                continue
            headers = data.get("fullConversationHeadersOnly")
            if not isinstance(headers, list) or not headers:
                continue
            composer_id = data.get("composerId") or row["key"].split(":", 1)[1]
            bubbles = {}
            for bubble_row in connection.execute(
                    "SELECT key, value FROM cursorDiskKV WHERE key >= ? AND key < ?",
                    (f"bubbleId:{composer_id}:", f"bubbleId:{composer_id};")):
                bubbles[bubble_row["key"].rsplit(":", 1)[1]] = bubble_row["value"]
            default_model = (data.get("modelConfig") or {}).get("modelName")
            raw_calls.extend(_composer_calls(composer_id, headers, bubbles, default_model))
    return raw_calls


def _json(value):
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return None


def _composer_calls(composer_id, headers, bubbles, default_model) -> list:
    trace_id = f"cursor-editor:{composer_id}"
    calls = []
    listed = set()
    for header in headers:
        if not isinstance(header, dict):
            continue
        bubble_id = header.get("bubbleId")
        if bubble_id in listed:
            continue  # a header can list the same bubble twice; it is one message
        listed.add(bubble_id)
        bubble = _json(bubbles.get(bubble_id))
        if not isinstance(bubble, dict):
            continue
        text = bubble.get("text") if isinstance(bubble.get("text"), str) else ""
        base = {
            "trace_id": trace_id,
            "call_id": f"{composer_id}:{bubble_id}",
            "session_id": composer_id,
            "call_index": len(calls),
            "provider": "cursor",
            "timestamp": bubble.get("createdAt"),
        }
        if bubble.get("type") == 1:
            if text.strip():
                calls.append({**base, "model": "user-turn",
                              "request": {"messages": [{"role": "user", "content": text}]},
                              "response": None, "usage": None})
            continue
        if bubble.get("type") != 2:
            continue
        tool = bubble.get("toolFormerData") if isinstance(bubble.get("toolFormerData"), dict) else {}
        tool_calls = []
        if tool.get("name"):
            arguments = tool.get("params") if tool.get("params") is not None else tool.get("rawArgs")
            tool_calls.append({"id": tool.get("toolCallId"), "name": tool["name"],
                               "arguments": _safe_json(arguments) if arguments is not None else {}})
        if not text.strip() and not tool_calls:
            continue  # thinking-only or empty bubble
        model_info = bubble.get("modelInfo") if isinstance(bubble.get("modelInfo"), dict) else {}
        counts = bubble.get("tokenCount") if isinstance(bubble.get("tokenCount"), dict) else {}
        usage = None
        if counts.get("inputTokens") or counts.get("outputTokens"):
            usage = {"input_tokens": counts.get("inputTokens"), "output_tokens": counts.get("outputTokens"),
                     "basis": "recorded"}
        calls.append({
            **base,
            "model": model_info.get("modelName") or default_model,
            "request": {"messages": []},
            "response": {"text": text, "tool_calls": tool_calls,
                         "finish_reason": "tool_calls" if tool_calls else "stop"},
            "usage": usage,
        })
        result = _tool_result(tool)
        if result is not None:
            calls.append({**base, "call_id": f"{composer_id}:{bubble_id}:result", "call_index": len(calls),
                          "model": "tool-result",
                          "request": {"messages": [{"role": "tool", "name": tool["name"], "content": result,
                                                    **({"tool_call_id": str(tool["toolCallId"])}
                                                       if tool.get("toolCallId") else {})}]},
                          "response": None, "usage": None})
    return calls


def _tool_result(tool):
    """What a finished tool returned, as text; None while it runs, when cancelled, or when nothing was kept."""
    if not tool.get("name"):
        return None
    if tool.get("status") == "error":
        error = tool.get("error")
        if isinstance(error, dict):
            error = error.get("message") or json.dumps(error, ensure_ascii=False)
        return f"Error: {error}" if error else "Error"
    if tool.get("status") != "completed" or tool.get("result") is None:
        return None
    result = tool["result"]
    return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
