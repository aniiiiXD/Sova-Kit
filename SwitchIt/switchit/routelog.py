"""Glide log: an append-only record of every routing choice.

One JSON line per model call says which category the call was sorted into,
how sure that was, which model the client asked for, which model was chosen
and why. People read it to decide whether to trust routing, so it is complete
and cheap to write, and it never holds message content: `entry` accepts only
the named values below, so there is no way to pass anything else through.
Lines go to `<out_dir>/<YYYY-MM-DD>.jsonl`, named by the UTC day of the entry.
"""
from __future__ import annotations

import json
import math
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .contracts import ContractError, require

ROUTELOG_VERSION = 1
MODES = ("watch", "live")
MAX_TEXT = 200
_DAY_FORMAT = "%Y-%m-%d"


def default_dir(state_dir) -> Path:
    """Where the log lives under a state folder."""
    return Path(state_dir) / "routelog"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _cut(value, name: str, optional: bool = False):
    """A string cut to `MAX_TEXT`; `None` passes only where the field allows it."""
    if value is None and optional:
        return None
    require(isinstance(value, str), f"{name} must be a string")
    return value[:MAX_TEXT]


def _confidence(value):
    require(value is None or (isinstance(value, (int, float)) and not isinstance(value, bool)
                              and math.isfinite(value)), "confidence must be a finite number or null")
    return value


def _parse_time(value: str) -> datetime:
    """A timezone-aware datetime; a time with no offset counts as UTC (Python 3.10 has no 'Z')."""
    try:
        moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise ContractError(f"time is not an ISO time: {value!r}") from None
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def _utc_day(time: str) -> str:
    return _parse_time(time).astimezone(timezone.utc).strftime(_DAY_FORMAT)


def _check_day(day: str) -> str:
    """A day name safe to use as a file name."""
    try:
        return datetime.strptime(day, _DAY_FORMAT).strftime(_DAY_FORMAT)
    except (TypeError, ValueError):
        raise ContractError(f"day must look like YYYY-MM-DD: {day!r}") from None


def entry(*, mode: str, category, confidence, original_model: str, chosen_model: str, reason: str,
          detail: str = None, provider: str = None, trace_id: str = None, time: str = None) -> dict:
    """Build one log line from named values only; optional fields are left out when None."""
    require(mode in MODES, f"mode must be one of {MODES}: {mode!r}")
    time = _cut(_now() if time is None else time, "time")
    _parse_time(time)
    line = {"v": ROUTELOG_VERSION, "time": time, "mode": mode,
            "category": _cut(category, "category", optional=True), "confidence": _confidence(confidence),
            "original_model": _cut(original_model, "original_model"),
            "chosen_model": _cut(chosen_model, "chosen_model"), "reason": _cut(reason, "reason")}
    for key, value in (("detail", detail), ("provider", provider), ("trace_id", trace_id)):
        if value is not None:
            line[key] = _cut(value, key)
    return line


class RouteLog:
    """Writes entries to daily files; safe to share between threads."""

    def __init__(self, out_dir):
        self.out_dir = Path(out_dir)
        self.lock = threading.Lock()
        self.written = 0

    def path(self, day: str = None) -> Path:
        """The file for a UTC day (today by default)."""
        day = _check_day(day) if day else datetime.now(timezone.utc).strftime(_DAY_FORMAT)
        return self.out_dir / f"{day}.jsonl"

    def write(self, **fields) -> dict:
        """Append `entry(**fields)` as one whole line to the file of its UTC day, and return it."""
        line = entry(**fields)
        data = json.dumps(line, ensure_ascii=False) + "\n"
        with self.lock:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            with open(self.path(_utc_day(line["time"])), "a", encoding="utf-8") as stream:
                stream.write(data)
            self.written += 1
        return line


def _days(day: str = None, days: int = 1) -> list:
    """The UTC days to read, oldest first: one named day, or the last `days` ending today."""
    if day:
        return [_check_day(day)]
    require(isinstance(days, int) and not isinstance(days, bool) and days >= 1, "days must be a whole number of 1 or more")
    today = datetime.now(timezone.utc).date()
    return [(today - timedelta(days=back)).strftime(_DAY_FORMAT) for back in range(days - 1, -1, -1)]


def read(out_dir, day: str = None, days: int = 1):
    """Yield entries oldest file first, in file order; skip missing files, blank lines and non-objects."""
    for name in _days(day, days):
        path = Path(out_dir) / f"{name}.jsonl"
        if not path.is_file():
            continue
        with open(path, encoding="utf-8", errors="replace") as stream:
            for raw in stream:
                try:
                    record = json.loads(raw)
                except ValueError:
                    continue
                if isinstance(record, dict):
                    yield record


def _text(value):
    return value if isinstance(value, str) else None


def _number(value):
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    return value if ok else None


def _count(counts: dict, key) -> None:
    if key is not None:
        counts[key] = counts.get(key, 0) + 1


def summarize(out_dir, day: str = None, days: int = 1) -> dict:
    """What the log holds for those days: how often calls were rerouted, and why, per category.

    Lines edited by hand are read with `.get`, so a missing or oddly typed value
    is left uncounted instead of breaking the summary.
    """
    names = _days(day, days)
    summary = {"dir": str(out_dir), "days": names, "calls": 0, "by_mode": {}, "routed": 0, "kept": 0,
               "unknown_category": 0, "by_reason": {}, "by_category": {}, "last": None}
    sums = {}
    last = None
    for record in read(out_dir, day, days):
        last = record
        summary["calls"] += 1
        _count(summary["by_mode"], _text(record.get("mode")))
        _count(summary["by_reason"], _text(record.get("reason")))
        routed = record.get("chosen_model") != record.get("original_model")
        summary["routed" if routed else "kept"] += 1
        category = _text(record.get("category"))
        if category is None:
            summary["unknown_category"] += 1
            continue
        group = summary["by_category"].setdefault(
            category, {"calls": 0, "routed": 0, "mean_confidence": None, "chosen": {}})
        group["calls"] += 1
        group["routed"] += routed
        _count(group["chosen"], _text(record.get("chosen_model")))
        confidence = _number(record.get("confidence"))
        if confidence is not None:
            total, seen = sums.get(category, (0.0, 0))
            sums[category] = (total + confidence, seen + 1)
    for category, (total, seen) in sums.items():
        summary["by_category"][category]["mean_confidence"] = round(total / seen, 4)
    if last is not None:
        summary["last"] = {key: last.get(key) for key in
                           ("time", "mode", "category", "original_model", "chosen_model", "reason")}
    return summary
