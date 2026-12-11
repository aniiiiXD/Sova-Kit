"""Small request builders shared by the tests."""
import copy

SYSTEM = """You are a coding agent.
Current date: 2026-12-12T10:00:03Z
<env>
Working directory: /tmp/agent-1a2b3c4d/repo
Session ID: 3f2a8c1e-9b7d-4e2f-8a1b-2c3d4e5f6a7b
</env>

Read files before you edit them.
Run the tests you touched.

gitStatus: snapshot
Current branch: main

Status:
 M src/cache.py
?? notes.txt

Recent commits:
abc1234 Fix cache trim
def5678 Add router

Say what you ran."""


def tool_openai(name, reverse=False):
    schema = {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}
    if reverse:
        schema = {key: schema[key] for key in reversed(list(schema))}
    return {"type": "function", "function": {"name": name, "description": f"The {name} tool.", "parameters": schema}}


def tool_anthropic(name, reverse=False):
    schema = {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}
    if reverse:
        schema = {key: schema[key] for key in reversed(list(schema))}
    return {"name": name, "description": f"The {name} tool.", "input_schema": schema}


def openai_request(system=SYSTEM, tools=("read_file", "grep", "run_shell"), reverse=(), last="tool"):
    messages = []
    if system is not None:
        messages.append({"role": "system", "content": system})
    messages += [
        {"role": "user", "content": "Fix the cache trim bug."},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"a.py\"}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "def trim(x):\n    return x[:8]  # took 0.4s"},
    ]
    if last == "user":
        messages.append({"role": "user", "content": "Also add a test."})
    request = {"model": "m", "messages": messages, "temperature": 0}
    if tools is not None:
        request["tools"] = [tool_openai(name, name in reverse) for name in tools]
    return request


def anthropic_request(system=SYSTEM, tools=("read_file", "grep", "run_shell"), reverse=(), as_blocks=False,
                      prefill=False):
    request = {"model": "m", "max_tokens": 100, "messages": [
        {"role": "user", "content": "Fix the cache trim bug."},
        {"role": "assistant", "content": [
            {"type": "text", "text": "Reading."},
            {"type": "tool_use", "id": "t1", "name": "read_file", "input": {"path": "a.py"}}]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "t1", "content": "def trim(x):\n    return x[:8]"}]},
    ]}
    if prefill:
        request["messages"].append({"role": "assistant", "content": "Here is"})
    if system is not None:
        request["system"] = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}] \
            if as_blocks else system
    if tools is not None:
        request["tools"] = [tool_anthropic(name, name in reverse) for name in tools]
        if request["tools"]:
            request["tools"][-1]["cache_control"] = {"type": "ephemeral"}
    return request


def with_date(request, stamp, provider):
    request = copy.deepcopy(request)
    if provider == "anthropic":
        system = request["system"]
        if isinstance(system, list):
            system[0]["text"] = system[0]["text"].replace("2026-12-12T10:00:03Z", stamp)
        else:
            request["system"] = system.replace("2026-12-12T10:00:03Z", stamp)
    else:
        message = request["messages"][0]
        message["content"] = message["content"].replace("2026-12-12T10:00:03Z", stamp)
    return request
