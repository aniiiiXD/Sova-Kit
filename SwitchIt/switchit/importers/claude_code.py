"""Parse claude code session records into raw calls."""

from __future__ import annotations

from pathlib import Path

from switchit.importers.common import (
    attach_record_metadata,
    _content_text,
    _iter_jsonl,
    _parse_time,
    _tool_result_call,
    _usage_recorded,
)


def import_claude_code(path) -> list:
    """Parse one Claude Code session transcript (.jsonl)."""
    raw_calls = []
    session_id = Path(path).stem
    pending_tools = []  # tool_use proposals awaiting their results
    tools_by_id = {}
    messages = {}  # reply id -> its call, to merge the lines of one reply
    last_time = None
    for line in _iter_jsonl(Path(path)):
        record_start = len(raw_calls)
        line_type = line.get("type")
        if line_type not in ("user", "assistant"):
            continue
        session_id = line.get("sessionId") or session_id
        # Subagent transcripts share the parent's sessionId; agentId tells them apart.
        id_prefix = f"{session_id}:{line['agentId']}" if line.get("agentId") else session_id
        message = line.get("message") or {}
        role = message.get("role") or line_type
        timestamp = _parse_time(line.get("timestamp"))
        if role == "assistant":
            blocks = message.get("content")
            if isinstance(blocks, str):
                text, tool_blocks = blocks, []
            else:
                text = _content_text(
                    [b for b in (blocks or []) if isinstance(b, dict) and b.get("type") == "text"]
                )
                tool_blocks = [b for b in (blocks or [])
                               if isinstance(b, dict) and b.get("type") == "tool_use"]
            tool_calls = [
                {"id": block.get("id"), "name": block.get("name", ""), "arguments": block.get("input") or {}}
                for block in tool_blocks
            ]
            tools_by_id.update({call["id"]: call["name"] for call in tool_calls if call.get("id")})
            usage = _usage_recorded(message.get("usage"))
            message_id = message.get("id")
            earlier = messages.get(message_id) if message_id else None
            if earlier is not None:
                # Claude Code writes one line per content block of a reply, each
                # repeating the reply's id and usage. They are one model call.
                response = earlier["response"]
                if text:
                    response["text"] = "\n".join(part for part in (response["text"], text) if part)
                response["tool_calls"].extend(tool_calls)
                response["finish_reason"] = message.get("stop_reason") or response["finish_reason"]
                if usage is not None:
                    earlier["usage"] = usage
                pending_tools.extend(call["name"] for call in tool_calls if call["name"])
                continue
            pending_tools = [call["name"] for call in tool_calls if call["name"]]
            raw_calls.append(
                {
                    "trace_id": f"claude-code:{session_id}",
                    "call_id": message_id,
                    "session_id": session_id,
                    "call_index": len(raw_calls),
                    "provider": "anthropic",
                    "model": message.get("model"),
                    "request": {"messages": []},
                    "response": {
                        "text": text,
                        "tool_calls": tool_calls,
                        "finish_reason": message.get("stop_reason"),
                    },
                    "latency_ms": int((timestamp - last_time) * 1000)
                    if timestamp and last_time and timestamp > last_time else None,
                    "usage": usage,
                }
            )
            if message_id:
                messages[message_id] = raw_calls[-1]
            last_time = timestamp or last_time
        elif role == "user":
            blocks = message.get("content")
            if isinstance(blocks, list):
                for block in blocks:
                    if isinstance(block, dict) and block.get("type") == "tool_result":
                        result_text = _content_text(block.get("content")) or _non_text_result(block.get("content"))
                        if result_text:
                            raw_calls.append(_tool_result_call(
                                f"claude-code:{session_id}", id_prefix, len(raw_calls),
                                tools_by_id.get(block.get("tool_use_id")) or (pending_tools.pop(0) if pending_tools else None), result_text,
                                block.get("tool_use_id"),
                            ))
            elif isinstance(blocks, str) and blocks.strip():
                raw_calls.append(
                    {
                        "trace_id": f"claude-code:{session_id}",
                        "call_id": f"{id_prefix}:user:{len(raw_calls)}",
                        "session_id": session_id,
                        "call_index": len(raw_calls),
                        "provider": "anthropic",
                        "model": "user-turn",
                        "request": {"messages": [{"role": "user", "content": blocks}]},
                        "response": None,
                        "usage": None,
                    }
                )
        attach_record_metadata(raw_calls[record_start:], line)
        workspace = _workspace(line)
        for call in raw_calls[record_start:]:
            call["session_id"] = session_id
            if workspace:
                call.setdefault("context", {})["workspace"] = dict(workspace)
    return raw_calls


def _workspace(line) -> dict:
    """The folder and git branch a line was written in, for the Verifier; Claude Code records no commit."""
    cwd = line.get("cwd") if isinstance(line.get("cwd"), str) and line["cwd"].strip() else None
    branch = line.get("gitBranch") if isinstance(line.get("gitBranch"), str) and line["gitBranch"].strip() else None
    if cwd is None and branch is None:
        return None
    return {"cwd": cwd, "branch": None if branch == "HEAD" else branch, "commit": None, "repo_url": None}


def _non_text_result(content) -> str:
    """Name what a result held when it held no text: an image a file read returned, or
    the tools a tool search loaded. The image data itself is not kept."""
    labels = []
    for block in content if isinstance(content, list) else []:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "tool_reference" and block.get("tool_name"):
            labels.append(f"[tool {block['tool_name']}]")
        elif block.get("type") in ("image", "document"):
            labels.append(f"[{block['type']}]")
    return "\n".join(labels)
