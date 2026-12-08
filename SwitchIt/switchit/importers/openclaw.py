"""Parse OpenClaw agent sessions (pi-agent JSONL) into raw calls."""

from __future__ import annotations

from pathlib import Path

from switchit.importers.common import (
    _content_text,
    _iter_jsonl,
    _tool_result_call,
    _usage_recorded,
)


def _usage(usage) -> dict:
    """pi-agent usage {input, output, cacheRead, cacheWrite}; `input` excludes the cache."""
    if not isinstance(usage, dict) or (usage.get("input") is None and usage.get("output") is None):
        return None
    shaped = {"input_tokens": usage.get("input"), "output_tokens": usage.get("output")}
    if usage.get("cacheRead") is not None:
        shaped["cache_read_input_tokens"] = usage["cacheRead"]
    if usage.get("cacheWrite") is not None:
        shaped["cache_creation_input_tokens"] = usage["cacheWrite"]
    return _usage_recorded(shaped)


def import_openclaw(path) -> list:
    """Parse one OpenClaw session file: `<id>.jsonl`, or `<id>.jsonl.reset.<time>`
    for a session the user reset (OpenClaw keeps the old file under that name)."""
    path = Path(path)
    session_id = path.name.split(".jsonl", 1)[0]
    trace_id = f"openclaw:{session_id}"
    raw_calls = []
    provider = model = None
    tool_names = {}
    for line in _iter_jsonl(path):
        kind = line.get("type")
        if kind == "session":
            continue
        if kind == "model_change":
            provider = line.get("provider") or provider
            model = line.get("modelId") or model
            continue
        if kind != "message" or not isinstance(line.get("message"), dict):
            continue
        message = line["message"]
        role = message.get("role")
        content = message.get("content")
        base = {"trace_id": trace_id, "session_id": session_id, "call_index": len(raw_calls),
                "timestamp": line.get("timestamp"), "source_record_id": line.get("id")}
        if role == "assistant":
            blocks = content if isinstance(content, list) else []
            text = content if isinstance(content, str) else _content_text(
                [b for b in blocks if isinstance(b, dict) and b.get("type") == "text"])
            tool_calls = [
                {"id": b.get("id"), "name": b.get("name", ""), "arguments": b.get("arguments") or b.get("input") or {}}
                for b in blocks if isinstance(b, dict) and b.get("type") in ("toolCall", "tool_use")
            ]
            tool_names.update({call["id"]: call["name"] for call in tool_calls if call["id"]})
            raw_calls.append({
                **base,
                "call_id": f"{session_id}:{line.get('id') or len(raw_calls)}",
                "provider": message.get("provider") or provider or "openclaw",
                "model": message.get("model") or model,
                "request": {"messages": []},
                "response": {"text": text, "tool_calls": tool_calls,
                             "finish_reason": message.get("stopReason")},
                "usage": _usage(message.get("usage")),
            })
        elif role == "user":
            text = _content_text(content)
            if text:
                raw_calls.append({**base, "call_id": f"{session_id}:user:{line.get('id') or len(raw_calls)}",
                                  "provider": "openclaw", "model": "user-turn",
                                  "request": {"messages": [{"role": "user", "content": text}]},
                                  "response": None, "usage": None})
        elif role == "toolResult":
            call_id = message.get("toolCallId")
            result = _tool_result_call(trace_id, session_id, len(raw_calls),
                                       message.get("toolName") or tool_names.get(call_id),
                                       _content_text(content), call_id)
            result["provider"] = "openclaw"
            raw_calls.append(result)
    return raw_calls
