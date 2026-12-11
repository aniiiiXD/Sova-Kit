"""Find text that changes between otherwise identical agent requests.

Two layers live here:

* ``find_volatile_spans`` marks short inline spans (timestamps, ids, temp paths,
  durations, git lines). The analyzer uses it to explain why two prompts differ.
* ``find_movable_fragments`` finds whole lines or line blocks in a system prompt
  that the stabilizer may move to the end of the request: labelled date lines,
  environment tags, git status blocks, and caller patterns.
"""
import re
from dataclasses import dataclass

_MONTHS = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?"
    r"|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)
_DAYS = r"(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)[a-z]*"
_PATH_CHARS = r"[^\s\"'<>,;)\]}]"


@dataclass(frozen=True)
class Span:
    """A volatile region of a text: ``text[start:end]``."""

    kind: str
    start: int
    end: int
    text: str


# Order breaks ties: at the same start the longer match wins, then the earlier entry.
_INLINE = tuple(
    (kind, re.compile(pattern))
    for kind, pattern in (
        ("uuid", r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"),
        ("timestamp", r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?"),
        ("timestamp", rf"\b{_DAYS},? \d{{1,2}} {_MONTHS} \d{{4}} \d{{2}}:\d{{2}}(?::\d{{2}})?(?: ?(?:GMT|UTC|[+-]\d{{4}}))?"),
        ("timestamp", r"\b\d{1,2}:\d{2}:\d{2}(?:\.\d+)?\b"),
        ("timestamp", r"\b1[6-9]\d{8}(?:\d{3})?\b"),
        ("date", r"\b\d{4}-\d{2}-\d{2}\b"),
        ("date", r"\b\d{1,2}/\d{1,2}/\d{2,4}\b"),
        ("date", rf"\b(?:{_DAYS},? )?{_MONTHS}\.? \d{{1,2}}(?:st|nd|rd|th)?,? \d{{4}}\b"),
        ("date", rf"\b(?:{_DAYS},? )?\d{{1,2}} {_MONTHS},? \d{{4}}\b"),
        ("temp_path", rf"(?:/private)?/var/folders/{_PATH_CHARS}+|/(?:var/)?tmp/{_PATH_CHARS}+"
                      r"|[A-Za-z]:\\Users\\[^\\\s]+\\AppData\\Local\\Temp\\[^\s\"']*"),
        ("git_status", r"(?m)^[0-9a-f]{7,40} \S.*$"),
        ("git_status", r"(?m)^(?:\?\?|[MADRCU][MADRCU ]| [MADRCU]) \S.*$"),
        ("hex_id", r"\b(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])[0-9a-f]{12,64}\b"),
        ("duration", r"\b\d+(?:\.\d+)?\s?(?:ms|s|secs?|seconds?|mins?|minutes?|h|hrs?|hours?)\b"),
        ("counter", r"(?i)\b(?:turn|step|iteration|attempt|request|run|tokens?(?: used| left| remaining)?)"
                    r"\s*[#:=]?\s*\d+\b"),
    )
)

VOLATILE_KINDS = (
    "timestamp", "date", "uuid", "hex_id", "temp_path", "duration", "counter", "git_status",
)


def find_volatile_spans(text):
    """Return non-overlapping volatile spans in ``text``, in order of position."""
    if not isinstance(text, str) or not text:
        return []
    found = []
    for rank, (kind, pattern) in enumerate(_INLINE):
        for match in pattern.finditer(text):
            if match.end() > match.start():
                found.append((match.start(), -(match.end() - match.start()), rank, kind, match.end()))
    found.sort()
    spans, cursor = [], 0
    for start, _negative_length, _rank, kind, end in found:
        if start >= cursor:
            spans.append(Span(kind, start, end, text[start:end]))
            cursor = end
    return spans


# --- Whole-line fragments that the stabilizer may move ---------------------------------

DEFAULT_LINE_LABELS = (
    "current date", "date", "today", "today's date", "current time", "time", "local time",
    "utc time", "timestamp", "now", "current datetime", "date and time", "session id", "session",
    "request id", "run id", "trace id", "conversation id", "uptime", "elapsed", "turn", "step",
    "iteration", "tokens used", "tokens remaining", "budget remaining", "context remaining",
    "last updated", "generated at",
)
DEFAULT_BLOCK_TAGS = (
    "env", "environment", "git_status", "gitStatus", "git-status", "workspace_snapshot",
    "directory_listing", "current_time",
)
DEFAULT_BLOCK_HEADERS = (
    "gitStatus", "git status", "current git status", "recent commits", "current branch",
    "directory listing", "files in workspace", "working tree",
)
# Lines that continue a header block after a blank line, but never start one.
CONTINUATION_HEADERS = ("status", "main branch")

_SENTENCE = re.compile(
    r"(?im)^[ \t]*(?:today's date is|today is|the current date is|the current time is"
    r"|the current date and time is|it is currently|current date and time)\b.*$"
)
_HAS_TIME_VALUE = re.compile(rf"\d|\b{_MONTHS}\b|\b{_DAYS}\b", re.IGNORECASE)


def _alternation(words):
    ordered = sorted(words, key=len, reverse=True)
    return "|".join(r"[ \t]+".join(re.escape(part) for part in word.split()) for word in ordered)


def _header_pattern(words):
    return re.compile(
        rf"^[ \t]*(?:#{{1,6}}[ \t]+)?(?:{_alternation(words)})[ \t]*(?:\([^)\n]*\))?[ \t]*(?::|$)",
        re.IGNORECASE,
    )


def _label_pattern(labels):
    return re.compile(
        rf"(?im)^[ \t]*(?:[-*•][ \t]+)?(?:{_alternation(labels)})[ \t]*(?:\([^)\n]*\))?[ \t]*[:=]"
        r"[ \t]*(?P<value>\S.*)$"
    )


def _line_starts(text):
    starts = [0]
    for match in re.finditer(r"\n", text):
        starts.append(match.end())
    return starts


def _line_end(text, position):
    """Offset just past the newline that ends the line holding ``position``."""
    newline = text.find("\n", position)
    return len(text) if newline < 0 else newline + 1


def _line_start(text, position):
    return text.rfind("\n", 0, position) + 1


def _tag_blocks(text, tags):
    ranges = []
    for tag in tags:
        pattern = re.compile(rf"<{re.escape(tag)}(?:\s[^>]*)?>[\s\S]*?</{re.escape(tag)}\s*>")
        for match in pattern.finditer(text):
            start, end = _line_start(text, match.start()), _line_end(text, match.end())
            # Move only tags that own their lines; an inline tag stays with its sentence.
            if text[start:match.start()].strip() or text[match.end():end].strip():
                continue
            ranges.append((start, end, "env_block" if "git" not in tag.lower() else "git_status"))
    return ranges


def _header_blocks(text, headers):
    if not headers:
        return []
    start_header = _header_pattern(headers)
    continuation = _header_pattern(tuple(headers) + CONTINUATION_HEADERS)
    lines = text.split("\n")
    starts = _line_starts(text)
    ranges, index = [], 0
    while index < len(lines):
        if not start_header.match(lines[index]):
            index += 1
            continue
        first, cursor = index, index
        while True:
            while cursor < len(lines) and lines[cursor].strip():
                cursor += 1
            ahead = cursor
            while ahead < len(lines) and not lines[ahead].strip():
                ahead += 1
            if ahead < len(lines) and continuation.match(lines[ahead]):
                cursor = ahead
                continue
            break
        last = cursor - 1
        end = starts[last] + len(lines[last])
        end = end + 1 if end < len(text) else end
        kind = "git_status" if re.search(r"git|commit|branch", lines[first], re.IGNORECASE) else "workspace_block"
        ranges.append((starts[first], end, kind))
        index = cursor
    return ranges


def _labelled_lines(text, labels):
    ranges = []
    if labels:
        for match in _label_pattern(labels).finditer(text):
            if _HAS_TIME_VALUE.search(match.group("value")):
                ranges.append((match.start(), _line_end(text, match.end()), "labelled_line"))
    for match in _SENTENCE.finditer(text):
        if _HAS_TIME_VALUE.search(match.group(0)):
            ranges.append((match.start(), _line_end(text, match.end()), "date_sentence"))
    return ranges


def merge_ranges(ranges):
    """Merge overlapping ``(start, end, kind)`` ranges; the earliest range names the result."""
    merged = []
    for start, end, kind in sorted(ranges, key=lambda item: (item[0], -item[1])):
        if merged and start < merged[-1][1]:
            previous = merged[-1]
            merged[-1] = (previous[0], max(previous[1], end), previous[2])
        else:
            merged.append((start, end, kind))
    return merged


def find_movable_fragments(text, *, line_labels=DEFAULT_LINE_LABELS, block_tags=DEFAULT_BLOCK_TAGS,
                           block_headers=DEFAULT_BLOCK_HEADERS, patterns=()):
    """Return merged ``(start, end, kind)`` ranges of ``text`` that are safe to move.

    Built-in rules cover whole lines only. Caller ``patterns`` (regex strings or
    compiled patterns) move exactly what they match.
    """
    if not isinstance(text, str) or not text:
        return []
    ranges = _tag_blocks(text, block_tags) + _header_blocks(text, block_headers)
    ranges += _labelled_lines(text, line_labels)
    ranges += find_pattern_spans(text, patterns, kind="pattern")
    return merge_ranges(ranges)


def find_pattern_spans(text, patterns, *, kind="pattern", exclude=()):
    """Return ``(start, end, kind)`` for every match of the caller's patterns.

    Matches that overlap any ``(start, end)`` range in ``exclude`` are skipped.
    """
    ranges = []
    for pattern in patterns:
        compiled = re.compile(pattern) if isinstance(pattern, str) else pattern
        for match in compiled.finditer(text):
            if match.end() <= match.start():
                continue
            if any(match.start() < stop and start < match.end() for start, stop in exclude):
                continue
            ranges.append((match.start(), match.end(), kind))
    return ranges
