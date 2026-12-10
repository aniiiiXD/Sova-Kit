"""Expand a session folder the caller names into that agent's session files.

SwitchIt never looks for agent logs on its own. The caller (a person, or an
agent following the Pellet skill) finds where sessions live and passes the
path; this module only knows which files inside that path are sessions.
"""

from __future__ import annotations

from pathlib import Path


def _newest_first(paths):
    return sorted(paths, key=lambda p: p.stat().st_mtime, reverse=True)


def _claude_code(base: Path):
    # The Claude desktop app keeps an audit.jsonl beside each session that
    # repeats the transcript; only files under .claude/projects are sessions.
    desktop = base.name == "local-agent-mode-sessions"
    return [p for p in base.glob("**/*.jsonl")
            if not p.name.startswith("skill-")
            and (not desktop or "/.claude/projects/" in p.as_posix())]


def _cline(base: Path):
    files = sorted(base.glob("**/sessions/*/*.messages.json"))
    files += [d for d in sorted(base.glob("**/tasks/*"))
              if (d / "api_conversation_history.json").exists()]
    return files


def _grok_build(base: Path):
    return _newest_first(d for d in base.glob("*/*") if d.is_dir() and (
        (d / "events.jsonl").exists() or (d / "chat_history.jsonl").exists()))


def _openclaw(base: Path):
    # <agent>/sessions/<id>.jsonl, plus <id>.jsonl.reset.<time> for reset sessions
    return _newest_first(p for p in base.glob("**/sessions/*.jsonl*")
                         if p.name.endswith(".jsonl") or ".jsonl.reset." in p.name)


# For each agent: how to list session files inside a folder. Agents whose
# store is a single database file take the file itself.
FOLDER_LAYOUTS = {
    "codex": lambda b: _newest_first(p for p in b.glob("**/*.jsonl*") if p.suffix in (".jsonl", ".zst")),
    "claude-code": _claude_code,
    "cursor": lambda b: _newest_first(b.glob("**/store.db")),
    "cursor-editor": lambda b: _newest_first(b.glob("**/state.vscdb")),
    "opencode": lambda b: _newest_first(b.glob("**/opencode.db")),
    "openclaw": _openclaw,
    "cline": _cline,
    "gemini-cli": lambda b: _newest_first(b.glob("**/chats/session-*.jsonl")),
    "copilot-cli": lambda b: _newest_first(b.glob("**/events.jsonl")),
    "muse": lambda b: _newest_first(b.glob("**/session.jsonl")),
    "grok-build": _grok_build,
    "aider": lambda b: _newest_first(b.glob("**/.aider.chat.history.md")),
}

# Agents whose importer takes a whole folder rather than a file inside it.
_FOLDER_IS_SESSION = {"cline": ("api_conversation_history.json",),
                      "grok-build": ("events.jsonl", "chat_history.jsonl")}


def session_files(agent: str, path, limit: int | None = None) -> list:
    """List {"agent", "path"} entries for the sessions at ``path``.

    A file is taken as one session. A folder is expanded with the agent's
    layout. A missing path raises, so a wrong path is never silent.
    """
    if agent not in FOLDER_LAYOUTS:
        raise ValueError(f"unknown agent {agent!r}; known: {', '.join(sorted(FOLDER_LAYOUTS))}")
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{agent} sessions not found at {path}")
    markers = _FOLDER_IS_SESSION.get(agent, ())
    if path.is_file() or any((path / m).exists() for m in markers):
        files = [path]
    else:
        files = FOLDER_LAYOUTS[agent](path)
    if limit is not None:
        files = files[: max(0, limit)]
    return [{"agent": agent, "path": str(p)} for p in files]


def parse_source(spec: str) -> tuple:
    """Split an ``AGENT=PATH`` value (as `api.import_sessions(agents=[...])` takes it)."""
    agent, sep, path = spec.partition("=")
    if not sep or not agent or not path:
        raise ValueError(f"expected AGENT=PATH, got {spec!r}")
    return agent.strip(), path.strip()
