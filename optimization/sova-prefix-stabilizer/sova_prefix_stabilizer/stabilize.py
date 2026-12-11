"""Rewrite one chat request so its stable parts come first and stay byte-identical.

Every transform is deterministic and can be switched off in ``Rules``. Nothing
is deleted: volatile system-prompt lines move, verbatim, into one
``<context_update>`` block at the end of the latest user turn, and the report
lists each move. Conversation turns are never reordered.
"""
import copy
import re
from dataclasses import asdict, dataclass, field, fields

from .formats import (
    SYSTEM_ROLES, TOOL_KEYS, canonical_json, check_provider, leading_system_count, raw_json,
    tool_name,
)
from .volatile import (
    DEFAULT_BLOCK_HEADERS, DEFAULT_BLOCK_TAGS, DEFAULT_LINE_LABELS, find_movable_fragments,
    find_pattern_spans, merge_ranges,
)

PLACEMENTS = ("latest_user", "tail")
DEFAULT_NOTE = (
    "Moved here from earlier in the prompt so the stable part can be cached. "
    "These details are current for this turn."
)
_FRONT_KEYS = {
    "anthropic": ("model", "tools", "system", "messages"),
    "openai": ("model", "tools", "functions", "messages"),
}


@dataclass(frozen=True)
class Rules:
    """Switches for each transform. The defaults are the safe set."""

    sort_tools: bool = True
    canonical_tool_json: bool = True
    hoist: bool = True
    move_volatile_system: bool = True
    normalize_whitespace: bool = True
    placement: str = "latest_user"
    line_labels: tuple = DEFAULT_LINE_LABELS
    block_tags: tuple = DEFAULT_BLOCK_TAGS
    block_headers: tuple = DEFAULT_BLOCK_HEADERS
    system_patterns: tuple = ()
    message_patterns: tuple = ()
    message_roles: tuple = ("user",)
    update_tag: str = "context_update"
    update_note: str = DEFAULT_NOTE

    def __post_init__(self):
        if self.placement not in PLACEMENTS:
            raise ValueError(f"placement must be one of {PLACEMENTS}, got {self.placement!r}")
        if not re.fullmatch(r"[A-Za-z_][\w.-]*", self.update_tag or ""):
            raise ValueError("update_tag must be a plain tag name")
        for item in fields(self):
            value = getattr(self, item.name)
            if isinstance(value, (list, set, frozenset)):
                object.__setattr__(self, item.name, tuple(value))

    def to_dict(self):
        out = asdict(self)
        for key in ("system_patterns", "message_patterns"):
            out[key] = [getattr(pattern, "pattern", pattern) for pattern in getattr(self, key)]
        for key, value in out.items():
            if isinstance(value, tuple):
                out[key] = list(value)
        return out


def coerce_rules(rules):
    if rules is None:
        return Rules()
    if isinstance(rules, Rules):
        return rules
    if isinstance(rules, dict):
        return Rules(**rules)
    raise TypeError("rules must be a Rules, a dict of Rules fields, or None")


@dataclass
class StabilizeReport:
    """What ``stabilize`` changed. ``from`` paths refer to the input, ``to`` paths to the output."""

    provider: str
    moved: list = field(default_factory=list)
    tool_order: dict = None
    canonical_tools: list = field(default_factory=list)
    whitespace: list = field(default_factory=list)
    hoisted: dict = None
    removed_empty: list = field(default_factory=list)
    notes: list = field(default_factory=list)

    @property
    def changed(self):
        return bool(self.moved or self.tool_order or self.canonical_tools or self.whitespace
                    or self.hoisted or self.removed_empty)

    def to_dict(self):
        out = asdict(self)
        out["changed"] = self.changed
        return out


# --- Text helpers ----------------------------------------------------------------------

def normalize_text(text):
    """Unify line endings and drop trailing spaces on each line and at the end."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return re.sub(r"[ \t]+(?=\n)", "", text).rstrip()


def _cut(text, ranges):
    kept, fragments, cursor = [], [], 0
    for start, end, kind in ranges:
        kept.append(text[cursor:start])
        fragment = text[start:end].strip("\n")
        if fragment.strip():
            fragments.append((kind, fragment))
        cursor = end
    kept.append(text[cursor:])
    rest = re.sub(r"\n{3,}", "\n\n", "".join(kept)).strip("\n")
    return rest, fragments


def _update_block_ranges(text, tag):
    pattern = re.compile(rf"<{re.escape(tag)}\b[^>]*>[\s\S]*?</{re.escape(tag)}\s*>")
    return [(match.start(), match.end()) for match in pattern.finditer(text)]


def _sorted_keys(value):
    if isinstance(value, dict):
        return {key: _sorted_keys(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [_sorted_keys(item) for item in value]
    return value


def _normalize_descriptions(value):
    if isinstance(value, dict):
        return {
            key: normalize_text(item) if key == "description" and isinstance(item, str)
            else _normalize_descriptions(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_normalize_descriptions(item) for item in value]
    return value


# --- Transforms --------------------------------------------------------------------------

def _stabilize_tools(request, provider, rules, report):
    for key in TOOL_KEYS:
        tools = request.get(key)
        if not isinstance(tools, list) or not tools:
            continue
        if rules.sort_tools:
            order = sorted(range(len(tools)), key=lambda i: (tool_name(tools[i]), canonical_json(tools[i])))
            if order != list(range(len(tools))):
                before = [tool_name(tool) for tool in tools]
                marked = [i for i, tool in enumerate(tools) if isinstance(tool, dict) and "cache_control" in tool]
                tools = [tools[i] for i in order]
                report.tool_order = {"key": key, "before": before, "after": [tool_name(t) for t in tools]}
                if provider == "anthropic" and marked:
                    if marked == [len(tools) - 1] and isinstance(tools[-1], dict):
                        old = tools[order.index(len(tools) - 1)]
                        tools[-1] = dict(tools[-1], cache_control=old.pop("cache_control"))
                        report.notes.append(f"{key}: cache_control moved to the new last tool")
                    else:
                        report.notes.append(f"{key}: cache_control markers stayed on their tools; "
                                            "check which tools each breakpoint now covers")
        rewritten = []
        for tool in tools:
            new = tool
            if rules.normalize_whitespace:
                new = _normalize_descriptions(new)
                if new != tool:
                    report.whitespace.append(f"{key}:{tool_name(tool)}")
            if rules.canonical_tool_json:
                ordered = _sorted_keys(new)
                if raw_json(ordered) != raw_json(new):
                    report.canonical_tools.append(tool_name(tool))
                new = ordered
            rewritten.append(new)
        request[key] = rewritten


def _system_units(request, provider):
    """Yield ``(path, get, set)`` for each system text unit, in prompt order."""
    units = []
    if provider == "anthropic":
        system = request.get("system")
        if isinstance(system, str):
            units.append(("system", lambda: request["system"],
                          lambda value: request.__setitem__("system", value)))
        elif isinstance(system, list):
            for index, block in enumerate(system):
                if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str):
                    units.append((f"system[{index}]", lambda b=block: b["text"],
                                  lambda value, b=block: b.__setitem__("text", value)))
        return units
    messages = request.get("messages") if isinstance(request.get("messages"), list) else []
    for index in range(leading_system_count(messages)):
        message = messages[index]
        content = message.get("content")
        if isinstance(content, str):
            units.append((f"messages[{index}]", lambda m=message: m["content"],
                          lambda value, m=message: m.__setitem__("content", value)))
        elif isinstance(content, list):
            for part_index, part in enumerate(content):
                if isinstance(part, dict) and part.get("type") in ("text", "input_text") \
                        and isinstance(part.get("text"), str):
                    units.append((f"messages[{index}].content[{part_index}]", lambda p=part: p["text"],
                                  lambda value, p=part: p.__setitem__("text", value)))
    return units


def _stabilize_system(request, provider, rules, report, can_move):
    fragments = []
    for path, get, put in _system_units(request, provider):
        original = get()
        text = normalize_text(original) if rules.normalize_whitespace else original
        if rules.normalize_whitespace and text != original:
            report.whitespace.append(path)
        if rules.move_volatile_system:
            ranges = find_movable_fragments(
                text, line_labels=rules.line_labels, block_tags=rules.block_tags,
                block_headers=rules.block_headers, patterns=rules.system_patterns,
            )
            if ranges and can_move:
                text, cut = _cut(text, ranges)
                if rules.normalize_whitespace:
                    text = normalize_text(text)
                fragments.extend((kind, value, path) for kind, value in cut)
            elif ranges:
                report.notes.append(f"{path}: volatile lines left in place (no user turn to move them to)")
        put(text)
    _drop_empty_system(request, provider, report)
    return fragments


def _drop_empty_system(request, provider, report):
    if provider == "anthropic":
        system = request.get("system")
        if system == "":
            del request["system"]
            report.removed_empty.append("system")
        elif isinstance(system, list):
            kept, orphan_marker = [], None
            for index, block in enumerate(system):
                if isinstance(block, dict) and block.get("type") == "text" and block.get("text") == "":
                    report.removed_empty.append(f"system[{index}]")
                    orphan_marker = block.get("cache_control", orphan_marker)
                else:
                    kept.append(block)
            if orphan_marker is not None:
                holder = next((b for b in reversed(kept) if isinstance(b, dict) and "cache_control" not in b), None)
                if holder is not None:
                    holder["cache_control"] = orphan_marker
                    report.notes.append("system: cache_control moved to the last remaining system block")
                else:
                    report.notes.append("system: a cache_control marker had no system block left to sit on")
            if kept:
                request["system"] = kept
            elif len(kept) != len(system):
                del request["system"]
        return
    messages = request.get("messages")
    if not isinstance(messages, list):
        return
    leading = leading_system_count(messages)
    kept = []
    for index, message in enumerate(messages):
        if index < leading:
            content = message.get("content")
            if isinstance(content, list):
                content[:] = [part for part in content if not (
                    isinstance(part, dict) and part.get("type") in ("text", "input_text") and part.get("text") == "")]
            if content == "" or content == []:
                report.removed_empty.append(f"messages[{index}]")
                continue
        kept.append(message)
    messages[:] = kept


def _find_target(messages, placement):
    """Return ``("existing", index)``, ``("new", index)`` or ``None``."""
    def appendable(message):
        return isinstance(message, dict) and (message.get("content") is None
                                              or isinstance(message.get("content"), (str, list)))

    users = [i for i, m in enumerate(messages) if isinstance(m, dict) and m.get("role") == "user" and appendable(m)]
    latest_user = ("existing", users[-1]) if users else None
    if placement == "latest_user" or not messages:
        return latest_user
    role = messages[-1].get("role") if isinstance(messages[-1], dict) else None
    if role == "user":
        return latest_user if appendable(messages[-1]) else None
    if role == "assistant":
        return latest_user  # keep an assistant prefill last
    return ("new", len(messages))


def _cut_messages(messages, rules, report, target_index):
    fragments = []
    if not rules.message_patterns:
        return fragments
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or message.get("role") not in rules.message_roles:
            continue
        content = message.get("content")
        if isinstance(content, str):
            units = [(f"messages[{index}]", None)]
        elif isinstance(content, list):
            units = [(f"messages[{index}].content[{j}]", j) for j, part in enumerate(content)
                     if isinstance(part, dict) and part.get("type") in ("text", "input_text")
                     and isinstance(part.get("text"), str)]
        else:
            continue
        pending = []
        for path, part_index in units:
            text = content if part_index is None else content[part_index]["text"]
            ranges = merge_ranges(find_pattern_spans(
                text, rules.message_patterns, exclude=_update_block_ranges(text, rules.update_tag)))
            if ranges:
                rest, cut = _cut(text, ranges)
                pending.append((path, part_index, rest, cut))
        if not pending:
            continue
        leftover = {part_index: rest for _path, part_index, rest, _cut_list in pending}
        if index != target_index and _would_be_empty(content, leftover):
            report.notes.append(f"messages[{index}]: pattern matches left in place (moving them would empty the turn)")
            continue
        if isinstance(content, str):
            message["content"] = leftover[None]
        else:
            for part_index, rest in leftover.items():
                content[part_index]["text"] = rest
            content[:] = [part for j, part in enumerate(content)
                          if not (j in leftover and leftover[j] == "")]
        for path, _part_index, _rest, cut in pending:
            fragments.extend((kind, value, path) for kind, value in cut)
    return fragments


def _would_be_empty(content, leftover):
    if isinstance(content, str):
        return leftover[None] == ""
    return all(leftover.get(j, "x") == "" for j in range(len(content)))


def _append_update(messages, target, block):
    kind, index = target
    if kind == "new":
        messages.append({"role": "user", "content": block})
        return f"messages[{index}]"
    message = messages[index]
    content = message.get("content")
    if content is None or content == "":
        message["content"] = block
        return f"messages[{index}]"
    if isinstance(content, str):
        message["content"] = content + "\n\n" + block
        return f"messages[{index}]"
    content.append({"type": "text", "text": block})
    return f"messages[{index}].content[{len(content) - 1}]"


def _hoist(request, provider, report):
    front = [key for key in _FRONT_KEYS[provider] if key in request]
    order = front + [key for key in request if key not in front]
    if order != list(request):
        report.hoisted = {"before": list(request), "after": order}
    return {key: request[key] for key in order}


def stabilize(request, *, provider="openai", rules=None):
    """Return ``(new_request, report)``. The input request is never modified.

    ``provider`` is ``"openai"`` (messages with system/developer roles, ``tools``)
    or ``"anthropic"`` (top-level ``system``, ``tools``, ``messages``).
    """
    check_provider(provider)
    rules = coerce_rules(rules)
    if not isinstance(request, dict):
        raise TypeError("request must be a dict")
    request = copy.deepcopy(request)
    report = StabilizeReport(provider=provider)

    _stabilize_tools(request, provider, rules, report)

    messages = request.get("messages")
    has_messages = isinstance(messages, list)
    can_move = has_messages and _find_target(messages, rules.placement) is not None
    fragments = _stabilize_system(request, provider, rules, report, can_move)
    if has_messages:
        messages = request["messages"]
        target = _find_target(messages, rules.placement)
        target_index = target[1] if target and target[0] == "existing" else None
        if target is not None:
            fragments += _cut_messages(messages, rules, report, target_index)
        elif rules.message_patterns:
            report.notes.append("message patterns not applied: no user turn to move them to")
        if fragments:
            body = "\n\n".join(value for _kind, value, _path in fragments)
            note = f"{rules.update_note}\n\n" if rules.update_note else ""
            block = f"<{rules.update_tag}>\n{note}{body}\n</{rules.update_tag}>"
            destination = _append_update(messages, target, block)
            if target[0] == "new":
                report.notes.append(f"added a user turn at {destination} to hold the context update")
            report.moved = [{"kind": kind, "from": path, "to": destination, "text": value}
                            for kind, value, path in fragments]

    if rules.hoist:
        request = _hoist(request, provider, report)
    return request, report


# --- Checks --------------------------------------------------------------------------------

def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def missing_text(original, stabilized, report=None):
    """Return the lines of ``original`` whose text cannot be found in ``stabilized``.

    Every string in the request is checked line by line, ignoring leading and
    trailing spaces. A line split by a caller pattern is found if its pieces
    are. An empty list means nothing was lost.
    """
    output = "\n".join(_strings(stabilized))
    present = {line.strip() for line in output.split("\n")}
    moved = [entry["text"] for entry in (report.moved if report else [])]
    missing = []
    for text in _strings(original):
        for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
            line = line.strip()
            if not line or line in present or line in output:
                continue
            pieces = [line]
            for value in moved:
                pieces = [part for piece in pieces for part in piece.split(value)]
            if all(not piece.strip() or piece.strip() in output for piece in pieces) and len(pieces) > 1:
                continue
            missing.append(line)
    return missing
