"""Provider request shapes and a flat rendering for prefix comparison.

``render`` lays a request out in the order a prefix cache sees it. It is a
stand-in for the real prompt: Anthropic documents the cache order as tools,
then system, then messages. For OpenAI-style requests served by vLLM, the chat
template decides; most templates put the system prompt first and the tool list
right after it, which is the order used here. Tool JSON keeps the caller's key
order, because that is what reaches the template or the wire.
"""
import json
from bisect import bisect_right
from dataclasses import dataclass

PROVIDERS = ("openai", "anthropic")
SYSTEM_ROLES = ("system", "developer")
TOOL_KEYS = ("tools", "functions")


def check_provider(provider):
    if provider not in PROVIDERS:
        raise ValueError(f"provider must be one of {PROVIDERS}, got {provider!r}")
    return provider


def raw_json(value):
    """Compact JSON that keeps the caller's key order."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def canonical_json(value):
    """Compact JSON with sorted keys: byte-identical for equal values."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def tool_name(tool):
    if isinstance(tool, dict):
        function = tool.get("function")
        if isinstance(function, dict) and isinstance(function.get("name"), str):
            return function["name"]
        if isinstance(tool.get("name"), str):
            return tool["name"]
    return ""


def messages_of(request):
    messages = request.get("messages")
    return messages if isinstance(messages, list) else []


def leading_system_count(messages):
    """Number of OpenAI-style system or developer messages before the first other turn."""
    count = 0
    for message in messages:
        if isinstance(message, dict) and message.get("role") in SYSTEM_ROLES:
            count += 1
        else:
            break
    return count


def content_text(content):
    """Flatten message content to text; non-text parts render as their JSON."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        pieces = []
        for part in content:
            if isinstance(part, str):
                pieces.append(part)
            elif isinstance(part, dict) and part.get("type") in ("text", "input_text") \
                    and isinstance(part.get("text"), str):
                pieces.append(part["text"])
            else:
                pieces.append(raw_json(part))
        return "\n".join(pieces)
    return raw_json(content)


def _message_text(message):
    if not isinstance(message, dict):
        return raw_json(message)
    extras = {key: value for key, value in message.items() if key not in ("role", "content")}
    head = f"<|{message.get('role', '?')}|>"
    if extras:
        head += raw_json(extras)
    return f"{head}\n{content_text(message.get('content'))}\n"


@dataclass(frozen=True)
class Rendered:
    """Flat prompt text plus ``(start, end, label)`` segments in order."""

    text: str
    segments: tuple

    def location(self, position):
        """Label of the segment holding ``position`` (or the last one at the end)."""
        if not self.segments:
            return ""
        starts = [segment[0] for segment in self.segments]
        index = max(0, bisect_right(starts, position) - 1)
        return self.segments[index][2]

    def segment_text(self, label):
        for start, end, name in self.segments:
            if name == label:
                return self.text[start:end]
        return None


def render(request, *, provider="openai"):
    """Render a chat request to the flat text a prefix cache would compare."""
    check_provider(provider)
    parts = []

    def add(label, text):
        parts.append((label, text))

    def add_tools():
        for key in TOOL_KEYS:
            tools = request.get(key)
            if isinstance(tools, list):
                for index, tool in enumerate(tools):
                    add(f"{key}[{index}]", "<|tool|>" + raw_json(tool) + "\n")

    messages = messages_of(request)
    if provider == "anthropic":
        add_tools()
        system = request.get("system")
        if isinstance(system, list):
            for index, block in enumerate(system):
                add(f"system[{index}]", "<|system|>\n" + content_text([block]) + "\n")
        elif system is not None:
            add("system", "<|system|>\n" + content_text(system) + "\n")
        first = 0
    else:
        first = leading_system_count(messages)
        for index in range(first):
            add(f"messages[{index}]", _message_text(messages[index]))
        add_tools()
    for index in range(first, len(messages)):
        add(f"messages[{index}]", _message_text(messages[index]))

    text, segments, cursor = [], [], 0
    for label, piece in parts:
        text.append(piece)
        segments.append((cursor, cursor + len(piece), label))
        cursor += len(piece)
    return Rendered("".join(text), tuple(segments))
