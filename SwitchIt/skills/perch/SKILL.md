---
name: perch
description: Record every model call an agent or app makes, by routing it through Perch, SwitchIt's local capture proxy. Use when the user wants to capture, log or collect an agent's model calls or traces, gather training data from real use, "put Sova in front of" an agent, or check why calls are not being recorded.
---

# Perch

Perch is a small local server that sits between an agent and its model provider. The agent sends its requests to Perch, Perch forwards them unchanged, sends the answer back unchanged, and writes each model call to a trace file. Those traces are the raw material for SwitchIt and SwitchUp: finding repeated jobs, pinning cases, and training.

You are done when **one real call from the target agent is in today's trace file with the right provider and model, and the agent still works normally.** Everything below serves that test. Do not report success on anything less.

## The method

Work through these five steps. Each step has a check; do not move on until it passes.

### 1. Find how the target talks to models

You need four facts: which API shape it uses, **where it sends calls today**, how its base URL can be changed, and whether it uses an API key.

- **API shape.** Perch captures three: OpenAI chat completions (`/v1/chat/completions`), the OpenAI Responses API (`/v1/responses`), and Anthropic messages (`/v1/messages`). Anything else passes through but is not recorded.
- **Where it sends calls today.** Find the base URL the target uses now: its config, its environment, or the default in its code. That is the upstream Perch must forward to. If it is the vendor's own host (`https://api.openai.com`, `https://api.anthropic.com`), Perch's defaults already fit. If it is anything else, such as a company gateway, a self-hosted server or another OpenAI-compatible provider, Perch needs that URL (step 2). Skipping this sends the agent's key to the wrong provider, which shows up as a misleading `401`.
- **Base URL switch.** In order of preference:
  1. An environment variable the client already reads. The official SDKs read `OPENAI_BASE_URL` (OpenAI, Python and Node) and `ANTHROPIC_BASE_URL` (Anthropic, Python and Node). Claude Code reads `ANTHROPIC_BASE_URL`. Apps often have their own variable instead, with any name: look for `environ`, `getenv` or `process.env` near the URL. Setting an SDK variable on an app that does not use that SDK silently does nothing.
  2. A command-line flag or a per-project config setting of the agent. Read the agent's `--help` and docs to find it. Do not guess from memory.
  3. In code you were asked to work on: the `base_url=` argument where the client is built. Search for `OpenAI(`, `AsyncOpenAI(`, `Anthropic(`, `base_url`, `api_base`, `baseURL`, and for raw HTTP calls, `/chat/completions`, `/responses` and `/v1/messages`.
  If none of these exists, stop and tell the user. Do not patch an SDK's installed files or the agent's binaries.
- **Auth.** Perch forwards whatever key or login header the client sends, and records none of it. An agent signed in through a subscription may call a different host from the public API. If so, Perch needs `openai=` or `anthropic=` set to that host; find the host in the agent's docs, or report that you could not.

**Check:** you can state the shape, the exact variable or flag, and the value it will take.

### 2. Start Perch

Perch is `switchit.api.start_relay`. It serves in a background thread of the Python process that started it, so it runs as long as that process does. For capture while an agent runs, start it in its own background process that waits, with its lines going to a log file:

```sh
python3 -c '
from switchit import api
relay = api.start_relay(log=lambda line: print(line, flush=True))   # 127.0.0.1:8788
print(relay.info(), flush=True)
relay.wait()
' > perch.log 2>&1 &
```

Then, from any Python:

```python
from switchit import api
api.relay_status()          # {"running": True, "server": {...}, "today": {...}}; contacts only 127.0.0.1
```

Pick the upstream from what you found in step 1:

| The target calls today | Start Perch with | Recorded `provider` |
|---|---|---|
| `https://api.openai.com/...` or `https://api.anthropic.com/...` | nothing extra | `openai` or `anthropic` |
| Another host speaking the Anthropic API | `anthropic="URL"` | `anthropic` |
| Another OpenAI-compatible host: a gateway, vLLM, Ollama, OpenRouter, a custom provider | `routes={"NAME": "URL"}`, with NAME saying what it is (`vllm`, `gateway`) | NAME |

Upstream URLs are the host root **without `/v1`**, e.g. `routes={"vllm": "http://localhost:8000"}`; Perch adds the path the client asked for. Use `openai="URL"` only to replace OpenAI itself for every OpenAI-style client.

Other options: `port=N` if 8788 is taken (`port=0` picks a free one; read it from `relay.port`); `out_dir=` for the trace folder, which defaults to `Sova-Kit-data/traces/proxy/`. Perch listens only on this machine unless given `allow_remote_hosts=True`; do not pass that on your own.

With `log=` as above, Perch writes one line per request and one `recorded provider/model -> upstream` line per captured call. Without `log=` the lines go to the `switchit.relay` logger, which is silent unless logging is configured.

**Check:** `api.relay_status(port=<port>)` returns `"running": True`, and `server.routes` shows the upstream URL you meant. Always pass the port you started Perch on; the status finds the trace folder from the running Perch.

### 3. Wire the target

The base URL value depends on the shape, and getting it wrong is the most common failure. `<port>` is the port Perch is on, 8788 by default:

| Client | Value |
|---|---|
| OpenAI-style, calling OpenAI | `http://127.0.0.1:<port>/v1` (with `/v1`) |
| Anthropic-style | `http://127.0.0.1:<port>` (no `/v1`; the client adds `/v1/messages`) |
| Named route | `http://127.0.0.1:<port>/u/NAME/v1` (`relay.info()["extra_routes"]` lists them) |

If the target's current base URL ends in `/v1`, the new one should too; if not, not. Set it for one process first, e.g. `ANTHROPIC_BASE_URL=http://127.0.0.1:8788 claude`. Do not edit shell profiles, global agent config or a team's shared settings unless the user asks for capture to be permanent. If you must change a file, keep a copy and tell the user the exact line to undo.

If you control the client code, add the header `x-sova-trace-id: <run id>` to each request of one task run. Perch strips it before forwarding and uses it as the trace ID, which gives cleaner traces than its own grouping (same system prompt and first user message means the same trace).

**Check:** the target starts without errors.

### 4. Make one real call

Use the target the way the user normally would, with one small request. This spends a little of the user's model budget, so make one call, not a loop. Watch Perch's output for the `recorded` line.

**Check:** the agent answered normally.

### 5. Prove it was captured

```python
api.relay_status(port=<port>)
```

Read `today`: `calls` went up, `by_provider_model` shows the provider from the step 2 table and the expected model, and `last_call.status` is 200 with no `error`. The file is named by the UTC date; near midnight, `today` may be a different file from the one you expect.

Then confirm no key was written. Count matches in the trace file without printing them: `grep -c` for `sk-`, `Bearer`, `x-api-key` and `api_key`, and for the key's first characters if you can see the key. Every count should be 0. Finally, the file must import:

```python
api.import_sessions(jsonl=["<today's file>"], state_dir="<a scratch folder>")
```

**Check:** all of the above holds. That is the done test.

## Agents already verified

These were run end to end through Perch on 7 December 2026. Re-check if a version is much newer.

- **Claude Code 2.1** (subscription or key): `ANTHROPIC_BASE_URL=http://127.0.0.1:<port> claude`. No Perch options needed. Its startup `HEAD /api/hello` passes through.
- **Codex CLI 0.172 with a ChatGPT login** (`codex login status` says which): this login calls `https://chatgpt.com/backend-api/codex`, not the public API, and ignores `OPENAI_BASE_URL`.
  - Start Perch with `routes={"codex": "https://chatgpt.com/backend-api/codex"}`.
  - Run Codex with `-c 'openai_base_url="http://127.0.0.1:<port>/u/codex"'` (no `/v1`). This lasts for that run only.
  - Codex first tries a websocket several times (Perch logs `GET .../responses 405`), then falls back to plain HTTP. That is expected.
  - It compresses its requests and streams without a Content-Type; Perch handles both. Its tool list comes back in the answer, not the request, and Perch records it from there.
  - The model in the user's config may not be offered to a ChatGPT login from the CLI. That error appears without Perch too; pass `-m` with a model from `~/.codex/models_cache.json`.
  - With an API key in place of a ChatGPT login, the upstream is the public API: `OPENAI_BASE_URL=http://127.0.0.1:<port>/v1` should do. Not yet verified.
  - Codex Desktop reads the same `~/.codex/config.toml`. Routing it permanently means adding `openai_base_url` there, which needs the user's yes.

## When the check fails

| What you see | Likely cause | What to do |
|---|---|---|
| `calls` did not move, nothing in Perch's log | The target ignores the variable, or was started before it was set | Confirm the variable or flag in the agent's docs; restart the target with it set |
| Log shows `404` from upstream | Wrong base URL: missing or doubled `/v1` | Fix the value using the table in step 3 |
| `{"error": "no route for /u/..."}` | That route name was not given to Perch | Restart Perch with `routes={"NAME": "URL"}` |
| `401` or `403` | Perch forwarded to the wrong upstream (most often), or the key did not reach the provider | Check `server.routes` in `api.relay_status()` against where the target called before (step 1); then check the client still sends its key |
| `502 upstream unreachable` | No network, or a wrong `openai`, `anthropic` or `routes` URL | Test the upstream URL directly |
| Calls recorded but `missing_usage` grows | OpenAI chat streaming sends tokens only when the client asks with `stream_options: {"include_usage": true}` | Expected. Mention it; change the client only if the user wants token counts |
| Recorded, but `response.text` is empty or tokens are missing | The answer is in a shape Perch does not know yet | Restart Perch with `dump_raw="DIR"`, make one call, and compare the saved request and answer with what Perch reads. Dumps are scrubbed but still private: keep them out of git and delete them after |
| Perch logs `not recording ...: could not read the request body` | A compressed request in an encoding Perch cannot read | Report the encoding it names |
| Agent errors only when routed through Perch | An endpoint or feature Perch does not handle | Report the exact error and path. Do not keep retrying |

After two failed attempts at the same step, stop and report what you tried and what you saw.

## The trace file

One JSON object per line, in `<trace dir>/<UTC date>.jsonl`:

`trace_id`, `session_id`, `call_id` (the provider's response ID when it gives one), `call_index` (order within the trace), `timestamp`, `provider`, `model`, `request.messages` (system, user, assistant with `tool_calls`, and `tool` results), `request.tools`, `response.text`, `response.tool_calls`, `response.finish_reason`, `usage` (input tokens include cached ones, which are also listed separately), `latency_ms`, `error`, and `context.proxy` (path, API, HTTP status, whether it streamed, and request settings such as temperature).

Secrets, emails and phone-like numbers are scrubbed. The rest is kept whole, whitespace included, because training needs the full text.

## Rules

- Trace files hold the user's real conversations. They stay in `Sova-Kit-data/` or the folder the user chose: never commit them, paste them into chat, or send them anywhere.
- Never print, log or commit an API key. Perch forwards keys; you never need to read one.
- Keep Perch local. Opening it to other machines is the user's decision.
- Prefer one-process wiring that disappears when the process ends. Permanent wiring needs the user's yes and a stated way to undo it.
- If you started Perch only to test, read `api.relay_status()` first, then stop it: `relay.stop()` in the process that started it (it returns how many calls it recorded), or a plain `kill` of that background process. Leave it running if the user wants ongoing capture, and say so.

## Report back

Keep it short: what was wired and how (the exact variable or flag); how to undo it; calls captured and the trace file path; anything missing, such as token counts or an API shape Perch did not record.
