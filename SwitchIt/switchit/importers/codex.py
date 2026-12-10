"""Parse codex session records into raw calls."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import json

from switchit.importers.common import (
    attach_record_metadata,
    _content_text,
    _iter_jsonl,
    _openai_usage,
    _parse_time,
    _safe_json,
    _tool_result_call,
)

_MODEL_OUTPUTS = ("message", "function_call", "custom_tool_call")


@lru_cache(maxsize=8)
def _imported_threads(codex_home: str) -> dict:
    """Threads Codex Desktop imported from another agent: thread id -> source file.

    Codex records each import in `external_agent_session_imports.json` beside
    its `sessions` folder. An imported thread is the other agent's transcript
    rewritten as a rollout, with no model and no real token counts."""
    manifest = Path(codex_home) / "external_agent_session_imports.json"
    try:
        records = json.loads(manifest.read_text(encoding="utf-8")).get("records") or []
    except (OSError, ValueError, AttributeError):
        return {}
    return {record["imported_thread_id"]: record.get("source_path") for record in records
            if isinstance(record, dict) and record.get("imported_thread_id")}


def _import_source(path, thread_id):
    folder = Path(path).resolve().parent
    for parent in (folder, *folder.parents):
        if parent.name == "sessions":
            source = _imported_threads(str(parent.parent)).get(thread_id)
            if source is None:
                return None
            agent = "claude-code" if "/.claude/" in source.replace("\\", "/") else "unknown"
            return {"agent": agent, "session_id": Path(source).stem, "source_path": source}
    return None


def _continuation_segment(path, thread_id):
    """A thread continued in a new file is named `rollout-<time>-<thread>_<segment>`;
    the segment keeps that file's position-based call ids apart from the first file's."""
    stem = Path(path).name.split(".jsonl", 1)[0]
    marker = f"{thread_id}_"
    return stem.split(marker, 1)[1] if thread_id and marker in stem else None


def _no_tokens(usage) -> bool:
    """Imported threads end with a report whose token counts are all zero."""
    return isinstance(usage, dict) and not usage.get("input_tokens") and not usage.get("output_tokens")


def _usage_delta(total, previous):
    """Per-request usage from two running totals, for rollouts without last_token_usage."""
    if not isinstance(total, dict):
        return None
    if not isinstance(previous, dict):
        return total
    delta = {}
    for key, value in total.items():
        before = previous.get(key)
        if isinstance(value, (int, float)) and isinstance(before, (int, float)):
            delta[key] = value - before
        else:
            delta[key] = value
    return delta


_REPLAY_SECONDS = 1.0


def _replay_ended(line, line_type, payload, replay_started) -> bool:
    """True at the first line a fork writes for itself after the copied history.

    Codex marks it with a `thread_settings_applied` event. Copied history never
    holds usage records or completed-item events, and is written within
    milliseconds, so those end the copy too in rollouts without the marker."""
    if line_type == "event_msg" and payload.get("type") in ("thread_settings_applied", "item_completed"):
        return True
    if line_type == "token_usage_record" or (line_type == "event_msg" and payload.get("type") == "token_count"):
        return True
    moment = _parse_time(line.get("timestamp"))
    return moment is not None and replay_started is not None and moment - replay_started > _REPLAY_SECONDS


def import_codex(path) -> list:
    """Parse one Codex rollout file (.jsonl)."""
    raw_calls = []
    session_id = None
    id_prefix = None
    thread_meta = {}
    system_text = ""
    # Codex reports usage once per model request, after the request's outputs:
    # `last_token_usage` is that request, `total_token_usage` the running sum
    # for the session. Only the per-request figure belongs on a call.
    pending_usage = None  # usage seen before any output it could describe
    awaiting = []  # outputs of the current request that have no usage yet
    previous_total = None
    usage_records = False  # newer rollouts also write token_usage_record lines
    model = None
    index = 0
    tool_names = {}

    def _scoped(identity):
        """Source call ids are unique per thread; a fork reuses its parent's."""
        if not identity or id_prefix == session_id:
            return identity
        return f"{id_prefix}:{identity}"

    def settle(usage):
        nonlocal pending_usage, awaiting
        if usage is None:
            return
        if awaiting:
            target = next((call for call in awaiting if call.get("model") not in ("tool-call", "custom-tool-call")),
                          awaiting[0])
            target["usage"] = usage
            awaiting = []
        else:
            pending_usage = usage
    provider = "openai"
    imported = None  # set when Codex Desktop imported this thread from another agent
    replaying = False  # inside a fork's copy of its parent's history
    replay_started = None
    workspace = None  # the session's folder and git state, for the Verifier
    for line in _iter_jsonl(Path(path)):
        record_start = len(raw_calls)
        line_type = line.get("type")
        payload = line.get("payload") or {}
        if replaying:
            if not _replay_ended(line, line_type, payload, replay_started):
                continue
            replaying = False
        if line_type == "session_meta":
            if session_id is not None:
                # A fork writes its own meta, then its parent's meta followed by
                # the parent's history (compacted) as one burst. Those items
                # are the parent's replies, already read from the parent's file.
                replaying = True
                replay_started = _parse_time(line.get("timestamp"))
                continue
            # A subagent or fork writes its own file (`id`) under the root
            # session (`session_id`). Calls stay in the root session's trace but
            # take their ids from this file's thread, so two files never collide.
            thread_id = payload.get("id") or Path(path).stem
            session_id = payload.get("session_id") or thread_id
            id_prefix = session_id if thread_id == session_id else f"{session_id}:{thread_id}"
            segment = _continuation_segment(path, thread_id)
            if segment:
                id_prefix = f"{id_prefix}:{segment}"
            spawn = ((payload.get("source") or {}).get("subagent") or {}).get("thread_spawn") \
                if isinstance(payload.get("source"), dict) else None
            if thread_id != session_id:
                thread_meta = {"agent_id": thread_id,
                               "parent_agent_id": (spawn or {}).get("parent_thread_id")
                               or payload.get("forked_from_id") or session_id}
            imported = _import_source(path, thread_id)
            workspace = _workspace(payload)
            if imported:
                provider = "anthropic" if imported["agent"] == "claude-code" else provider
            instructions = payload.get("base_instructions")
            if isinstance(instructions, dict):
                instructions = instructions.get("text")
            system_text = instructions or ""
            continue
        if line_type == "turn_context":
            model = payload.get("model") or model
            continue
        if line_type == "token_usage_record":
            usage_records = True
            if not _no_tokens(payload.get("usage")):
                settle(_openai_usage(payload.get("usage")))
            continue
        if line_type == "event_msg":
            info = payload.get("info") or {}
            total = info.get("total_token_usage")
            if usage_records or (total is not None and total == previous_total):
                continue  # already counted, or a repeated report of the same request
            per_request = info.get("last_token_usage") or info.get("token_usage") or _usage_delta(total, previous_total)
            if total is not None:
                previous_total = total
            if not _no_tokens(per_request):
                settle(_openai_usage(per_request))
            continue
        if line_type != "response_item":
            continue
        payload_type = payload.get("type")
        trace_id = f"codex:{session_id or Path(path).stem}"
        if payload_type == "message":
            role = payload.get("role") or "user"
            text = _content_text(payload.get("content"))
            if not text:
                continue
            if role == "assistant":
                raw_calls.append(
                    {
                        "trace_id": trace_id,
                        "call_id": f"{id_prefix}:assistant:{index}",
                        "session_id": str(session_id) if session_id else None,
                        "call_index": index,
                        "provider": provider,
                        "model": model,
                        "request": {"messages": (
                            [{"role": "system", "content": system_text}]
                            if system_text and not any(
                                c["response"] and c["response"].get("text") for c in raw_calls
                            )
                            else []
                        )},
                        "response": {"text": text, "tool_calls": [], "finish_reason": "stop"},
                        "usage": pending_usage,
                    }
                )
                index += 1
                if pending_usage is None:
                    awaiting.append(raw_calls[-1])
                pending_usage = None
            elif role == "user" and raw_calls is not None:
                # Record the user turn as its own lightweight call so requests
                # stay linked to the answers that followed them.
                raw_calls.append(
                    {
                        "trace_id": trace_id,
                        "call_id": f"{id_prefix}:user:{index}",
                        "session_id": str(session_id) if session_id else None,
                        "call_index": index,
                        "provider": provider,
                        "model": "user-turn",
                        "request": {"messages": [{"role": "user", "content": text}]},
                        "response": None,
                        "usage": None,
                    }
                )
                index += 1
        elif payload_type == "function_call":
            tool_names[payload.get("call_id")] = payload.get("name", "")
            raw_calls.append(
                {
                    "trace_id": trace_id,
                    "call_id": _scoped(payload.get("call_id")) or f"{id_prefix}:fn:{index}",
                    "session_id": str(session_id) if session_id else None,
                    "call_index": index,
                    "provider": provider,
                    "model": "tool-call",
                    "request": {"messages": []},
                    "response": {"text": "", "finish_reason": "tool_calls",
                                 "tool_calls": [{"id": payload.get("call_id"), "name": payload.get("name", ""),
                                                 "arguments": _safe_json(payload.get("arguments"))}]},
                    "usage": None,
                }
            )
            awaiting.append(raw_calls[-1])
            index += 1
        elif payload_type == "custom_tool_call":
            identity = payload.get("call_id")
            tool_names[identity] = payload.get("name", "")
            raw_calls.append({
                "trace_id": trace_id,
                "call_id": _scoped(identity) or f"{id_prefix}:custom:{index}",
                "source_record_id": payload.get("id"),
                "session_id": str(session_id) if session_id else None,
                "call_index": index, "provider": provider, "model": "custom-tool-call",
                "request": {"messages": []},
                "response": {"text": "", "finish_reason": "tool_calls", "tool_calls": [{
                    "id": identity, "name": payload.get("name", ""),
                    "type": "custom", "input": payload.get("input"),
                }]},
                "usage": None,
                "context": {"source_record_type": "custom_tool_call", "custom_tool_requires_adapter": True},
            })
            awaiting.append(raw_calls[-1])
            index += 1
        elif payload_type in ("function_call_output", "custom_tool_call_output"):
            output = payload.get("output")
            custom = payload_type == "custom_tool_call_output"
            text = _content_text(output) if custom and isinstance(output, list) else str(output or "")
            result = _tool_result_call(trace_id, str(id_prefix), index, tool_names.get(payload.get("call_id")),
                                       text, payload.get("call_id"))
            result["provider"] = provider
            if payload.get("id"):
                result["source_record_id"] = payload["id"]
            if custom:
                message = result["request"]["messages"][0]
                message.update(tool_format="custom", output_format="content_blocks" if isinstance(output, list) else "text")
                message["content"] = output
                if isinstance(output, list):
                    message["content_blocks"] = output
                result["context"] = {"source_record_type": "custom_tool_call_output"}
            raw_calls.append(result)
            index += 1
        attach_record_metadata(raw_calls[record_start:], line)
        for call in raw_calls[record_start:]:
            call["session_id"] = str(session_id) if session_id else None
            if imported:
                call["imported_from"] = imported
            for key, value in thread_meta.items():
                call.setdefault(key, value)
            if workspace:
                call.setdefault("context", {})["workspace"] = dict(workspace)
    return raw_calls


def _text(value):
    return value.strip() if isinstance(value, str) and value.strip() else None


def _plain_url(url):
    """A repository URL without any user name or token in it."""
    url = _text(url)
    if url is None:
        return None
    if "://" in url:
        scheme, rest = url.split("://", 1)
        host, slash, tail = rest.partition("/")
        return f"{scheme}://{host.rsplit('@', 1)[-1]}{slash}{tail}"
    head, colon, tail = url.partition(":")
    return f"{head.rsplit('@', 1)[-1]}{colon}{tail}" if colon and "/" not in head else url


def _workspace(payload) -> dict:
    """`session_meta` keeps the folder (`cwd`) and `git` {commit_hash, branch, repository_url}."""
    git = payload.get("git") if isinstance(payload.get("git"), dict) else {}
    found = {"cwd": _text(payload.get("cwd")), "branch": _text(git.get("branch")),
             "commit": _text(git.get("commit_hash")), "repo_url": _plain_url(git.get("repository_url"))}
    return found if any(found.values()) else None
