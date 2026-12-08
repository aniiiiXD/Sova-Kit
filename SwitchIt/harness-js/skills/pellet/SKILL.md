---
name: pellet
description: Find every coding-agent session saved on this machine and make sure SwitchIt reads all of it, fixing or adding importers when a format is new or has changed. Use when the user wants to collect, import or count their agent sessions or traces, asks where an agent keeps its history, or when a SwitchIt import looks too small or misses an agent.
---

# Pellet

Owls cough up pellets: the bones and fur of everything they ate. People pick pellets apart to learn what the owl has been eating. Coding agents leave the same kind of record on disk: every session, every model reply, every tool call. Pellet is the method for finding all of it and getting it into SwitchIt.

The parsing is code (`switchit/importers/`), because token totals must come out the same every time. Your job is the part code cannot do alone: find where the sessions are, notice when a format moved or changed, and update the code when it did.

You are done when **for every agent with sessions on this machine, the number of model replies SwitchIt imports matches a count you made directly from the source files, or you can explain each difference.** Report that as a table. Do not report success on anything less: "the import ran" is not the test.

## Rules

These are not optional.

- **Never open login or key files.** Skip any file or folder named like `auth*`, `credential*`, `token*`, `secret*`, `*.key`, `*.pem`, `.env*`, keychains, and cookie stores. In databases, skip tables named like `account`, `auth`, `credential`, `token`, `secret`, `key`, `oauth`. If you are not sure, do not open it.
- **Read-only, on copies.** Never write to an agent's own files. Before reading a SQLite database, copy it **together with its `-wal` and `-shm` files** into a scratch folder and read the copy; a live database may be mid-write, and without the `-wal` file you will miss the newest rows.
- **Look at shapes, not content.** To learn a format, print keys, types, table schemas, row counts and value distributions. Do not print people's prompts, code or answers into the conversation. Read a single field's text only when you cannot identify it any other way, and keep it short.
- **Everything stays local.** Session content, copies and imports go to a scratch folder or to `Sova-Kit-data/`. Nothing is uploaded, committed or pasted into the conversation.
- **Tests use made-up data.** A test fixture copies the *shape* of a real file (same keys, tables and nesting) with invented values. Never put real session content in the repo.

## The method

Work through the five steps. Each has a check; do not move on until it passes.

### 1. Survey: what is on this machine

Start from the known locations, then look for unknown ones.

| Agent | Where it keeps sessions (macOS and Linux) | Format |
|---|---|---|
| Codex CLI and desktop | `~/.codex/sessions/YYYY/MM/DD/rollout-*.jsonl` (sometimes `.jsonl.zst`) | JSONL, one event per line |
| Claude Code | `~/.claude/projects/<folder-slug>/<session-id>.jsonl` | JSONL, one message per line |
| OpenCode | `~/.local/share/opencode/opencode.db` (older versions: `.../opencode/storage/` folders of JSON) | SQLite |
| Cursor CLI | `~/.cursor/chats/<hash>/<chat>/store.db` | SQLite |
| Cursor editor | `~/Library/Application Support/Cursor/User/` (`globalStorage/state.vscdb`, `workspaceStorage/*/state.vscdb`) | SQLite key–value |
| Cline | VS Code `globalStorage/saoudrizwan.claude-dev/`, or `~/.cline/data` | JSON per task |
| Gemini CLI | `~/.gemini/tmp/<hash>/chats/session-*.jsonl` | JSONL |
| Copilot CLI | `~/.copilot/session-state/<id>/events.jsonl` | JSONL |
| Aider | `.aider.chat.history.md` inside each project | Markdown |

SwitchIt's own list of default folders is `AGENT_DEFAULTS` in `switchit/source_discovery.py`. That list is the code's belief; the table above and the machine itself are how you check it.

Then look for agents the table does not know:

- List the folders directly under `~`, `~/.config`, `~/.local/share`, `~/.cache` and (on macOS) `~/Library/Application Support`. Agent folders usually carry the agent's name.
- Inside a candidate, find large or many files with session-like names: `*.jsonl`, `*.db`, `*.sqlite`, `*.vscdb`, folders named `sessions`, `chats`, `history`, `conversations`, `tasks`.
- An agent's docs or `--help` often name its data folder. Check them before guessing.

For each location, record the size, file count, and date range of the files (newest and oldest modification time).

**Check:** you have a list of every agent with data here, with path, size, file count and date range, and you have opened no file the rules forbid.

### 2. Count from the source, independently

For each agent, count **model replies** (assistant turns) straight from the files, by a different route from the importer. Also count sessions.

- JSONL: count lines whose role or type marks an assistant message. Find that marker by printing the distribution of the `type` / `role` keys first, not from memory.
- SQLite: list every table (`SELECT name FROM sqlite_master WHERE type='table'`) and its row count, then read the schemas of the tables that look like sessions and messages. Count assistant rows. **Look at every table that looks like messages, not only the first one you recognise.** Apps migrate to new tables and leave the old ones in place, so a database can hold two generations of the same history.
- Note what you see that the importer will need: where the model name lives, where token counts live (input, output, cache read and cache write), how tool calls are stored, and how a reply links to its session.

If a store holds the same session in two places (an old table and a new one, or a copied file), say how you matched them and count each session once.

**Check:** a per-agent table of sessions, replies and date range, from the source, with the duplicates explained.

### 3. Import with SwitchIt and compare

Import into a scratch state folder, so the real workspace is not touched:

```bash
python3 -m switchit import --agents --agent-limit 100000 --state-dir <scratch>/state
```

`--agent-limit` is per agent and defaults to 200 files, so set it high enough to cover everything you found in step 1. Codex alone can be gigabytes; give the import time.

The result is `<scratch>/state/store.json`. Its `calls` list holds one entry per model reply (and some user-turn entries, with `model` set to `user-turn`; leave those out of the count). Each call has `trace_id` (prefixed by agent, such as `opencode:` or `codex:`), `session_id`, `provider`, `model` and `usage`. Count model replies and sessions per agent and put them next to your source counts.

Also check quality, not only the count:

- repeated `call_id`s (should be 0);
- calls with no `model`;
- calls with no recorded `usage` when the source does have token counts;
- totals that look impossible (a reply with more input tokens than the model's context window, or totals that add up running counters twice).

**Check:** a side-by-side table: agent, source replies, SwitchIt replies, gap, quality notes.

### 4. Close the gaps

For every gap that is not explained, find the cause. The usual ones:

| What you see | Usual cause | Where to fix |
|---|---|---|
| An agent is missing entirely | Its folder is not in `AGENT_DEFAULTS`, or discovery globs the wrong file names | `switchit/source_discovery.py` |
| Some sessions missing | Discovery limit, or a newer file name or layout | `source_discovery.py` |
| Most sessions missing from a database | The app moved to new tables; the importer reads only the old ones | that agent's file in `switchit/importers/` |
| Replies present but tokens missing | Token fields moved or were renamed | the importer, plus `_usage_recorded` in `importers/common.py` if the shape is general |
| Replies counted twice | The same session is stored twice, or IDs repeat within a session | the importer: de-duplicate by a stable key |
| No importer at all | A new agent | add `switchit/importers/<agent>.py`, register it in `importers/registry.py`, add its folder to `AGENT_DEFAULTS` |

When you change an importer:

1. Keep it standard-library only, like the rest of SwitchIt.
2. Keep reading the old format too; other people still have it. Read the new format alongside it and de-duplicate sessions found in both.
3. Fill the same fields the other importers fill: `trace_id` (`<agent>:<session id>`), `call_id` (unique and stable), `session_id`, `call_index`, `provider`, `model`, `request`, `response` (`text`, `tool_calls`, `finish_reason`), and `usage` via `_usage_recorded` so token counts are recorded the same way everywhere.
4. Add a test in `tests/` that builds a small fixture **with the real shape and made-up values** (for SQLite, create the real table layout in a temporary database) and checks the reply count, token totals, tool calls and de-duplication. Look at `tests/test_real_session_shapes.py` for the pattern.
5. Run the whole suite from the `SwitchIt` folder: `python3 -m unittest discover -s tests -q`. It must pass.

Then go back to step 3 and import again.

**Check:** every gap is closed or explained, and the tests pass.

### 5. Report

Give the user:

- the coverage table: agent, location, sessions and replies from the source, sessions and replies in SwitchIt, token totals (input, output, cache), date range;
- what you changed in the code and the tests you added;
- anything you could not read, or chose not to open, and why;
- where the scratch import is, so they can delete it.

## Trouble

| Symptom | Fix |
|---|---|
| `database is locked` | You are reading the live file. Copy it with its `-wal` and `-shm` files and read the copy. |
| The copy is missing recent sessions | You copied the `.db` without its `-wal` file. |
| The import is slow or huge | Codex sessions can be gigabytes. Run it in the background and wait; do not lower `--agent-limit` to make it faster, or the counts will not match. |
| A file will not parse | Print the first bytes. `.zst` files are zstd-compressed; some files are partly written while an agent is running. Report the file; do not delete it. |
| Counts are close but not equal | Check user-turn entries, empty replies, aborted replies and system or compaction messages. Decide which count as replies, then count the same way on both sides. |
