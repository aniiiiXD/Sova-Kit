# Sova Prefix Stabilizer

Prefix caches only reuse the longest identical start of a prompt. That holds for vLLM's automatic prefix cache, for Anthropic and OpenAI prompt caching, and for [Cache Handoff](../sova-cache-handoff/README.md). Agent prompts often break that start early: a timestamp on line two, a git status block, a session ID, a tool list in a different order each call, or the same tool schema with its keys in a different order.

The prefix stabilizer rewrites a chat request so the stable parts come first and are byte-identical across calls. Volatile lines move, word for word, to the end of the request. Nothing is deleted, and every change is listed in a report.

It is plain Python 3.10+ with no dependencies, no GPU and no network.

## What it changes

| Transform | Default | What it does |
| --- | --- | --- |
| `sort_tools` | on | Sorts the tool list by name. |
| `canonical_tool_json` | on | Sorts keys inside each tool schema, so equal schemas serialize to the same bytes. |
| `hoist` | on | Puts `tools` and `system` ahead of `messages` in the request. |
| `move_volatile_system` | on | Moves volatile system-prompt lines into one `<context_update>` block at the end of the latest user turn. |
| `normalize_whitespace` | on | Unifies line endings and drops trailing spaces in the system prompt and tool descriptions. |
| `message_patterns` | none | Moves blocks you mark with a regex out of user turns, into the same block. |

The default rules move only whole lines that look volatile:

- labelled lines with a time-like value, such as `Current date: 2026-12-12` or `Session ID: 3f2a...`
- date sentences, such as `Today's date is December 12, 2026.`
- `<env>`, `<git_status>` and similar tags that sit on their own lines
- git status blocks that start with `gitStatus:`, `Current branch:` or `Recent commits:`

It never reorders turns. It edits user or assistant text only for patterns you configure. It never touches tool results.

## Use it

```sh
python -m pip install ./optimization/sova-prefix-stabilizer
```

```python
from sova_prefix_stabilizer import Rules, analyze, stabilize

new_request, report = stabilize(request, provider="anthropic")   # or "openai"
print(report.to_dict()["moved"])     # each move: kind, from, to, text

summary = analyze(recorded_requests, provider="openai")
print(summary["before"]["chars"]["pooled"]["fraction"], summary["after"]["chars"]["pooled"]["fraction"])
print(summary["divergence_causes"]["before"])   # e.g. {"timestamp": 30, "tool_order": 12}
```

Stabilize the outgoing request on every call. Keep your own history unstabilized, so the block is rebuilt at the end each time.

### `stabilize(request, *, provider="openai", rules=None) -> (new_request, report)`

- `provider="openai"`: system and developer messages at the start of `messages`, and `tools` (or `functions`).
- `provider="anthropic"`: top-level `system` (a string or text blocks), `tools` and `messages`.
- `rules`: a `Rules(...)` or a dict of its fields. All keyword arguments.
- The input is never modified. Running it twice gives the same result as running it once.
- `report.moved`, `tool_order`, `canonical_tools`, `whitespace`, `hoisted`, `removed_empty` and `notes` say exactly what changed. `from` paths point into the input and `to` paths into the output.
- With Anthropic requests, a `cache_control` marker on the last tool moves to the new last tool after sorting.
- If there is no user turn to hold the block, volatile lines stay where they are and a note says so.

`placement="latest_user"` (the default) appends the block to the latest user turn. `placement="tail"` appends it to the last message instead, and after an OpenAI-style tool result it adds a new user turn to hold it.

### `analyze(requests, *, provider="openai", rules=None, tokenizer=None, pairs=None, compare=True)`

For a list of requests in time order, it reports:

- where each pair first differs: the character position, the token position if you pass a tokenizer, the part of the request (`tools[3]`, `system`, `messages[5]`), and the likely cause: `timestamp`, `date`, `uuid`, `hex_id`, `temp_path`, `duration`, `counter`, `git_status`, `env_block`, `labelled_line`, `tool_order`, `json_key_order`, `whitespace`, `context_update`, `append` or `content`
- the reusable prefix fraction before and after stabilizing, **pairwise** (each request against its pair, by default the request before it) and **pooled** (each request against every earlier request, as a shared cache with no eviction would see it)
- the volatile spans found in the system prompt and tools, and in each request's newest message

`tokenizer` can be any callable that returns token IDs, a tiktoken encoding, or a Hugging Face tokenizer. `load_tokenizer()` finds one that is installed and already cached, and returns `None` otherwise. It does not download anything unless you pass `allow_download=True`.

Other helpers: `render`, `find_volatile_spans`, `find_movable_fragments`, `missing_text` (lines of the original that cannot be found in the output), `common_prefix_len` and `pooled_prefix_lengths`.

## Simulation

```python
from sova_prefix_stabilizer.simulate import run_simulation
run_simulation(out_dir="optimization/sova-prefix-stabilizer/reports/sim-2026-12-12")
```

**This is a simulation on synthetic sessions, not a measurement on real traffic.** With seed 20261212 it builds 6 orchestrator sessions (24 to 48 requests each) and 12 helper sessions, 355 requests in all. Each system prompt has a timestamp with seconds, an `<env>` block and a git status block. Tool lists are shuffled, some schemas change key order, and some lines get trailing spaces. The control is the same conversations with no volatile content. No tokenizer was installed, so these are character counts.

| Pooled reusable prefix | before | after (default) | after (`tail`) | control |
| --- | --- | --- | --- | --- |
| OpenAI-style | 0.7% | 64.5% | 91.6% | 95.6% |
| Anthropic | 15.6% | 91.7% | 91.7% | 95.7% |

The full tables, divergence causes and checks are in [reports/sim-2026-12-12/RESULTS.md](reports/sim-2026-12-12/RESULTS.md). The gap to the control is the moved block itself, which still changes every call.

## How it fits with Cache Handoff

Cache Handoff reuses KV state for an exact shared token prefix, and vLLM's own prefix cache does the same inside one server. Both need the leading tokens to match. The stabilizer makes the tools and system prompt identical across calls and across workers that share them, such as an orchestrator and its helpers. Stabilize first, render with the chat template, tokenize, then pass the stable leading tokens to `handoff.prime` and the rest to `handoff.run`. For the vLLM connector, round the prefix down to the engine block size.

## Limits

- It helps only if the stable part really is stable. If your instructions change every call, there is no prefix to save.
- Moving the date, environment and git status to the end of the prompt can change model behaviour slightly. Models may weigh late context differently from the system prompt. Check answer quality on your own tasks before turning it on in production.
- If the volatile values do not change between calls, moving them can cost reuse. A new user turn moves the block, so calls part where the earlier call held it. `tail` placement reduces this. A test in `tests/test_analyze.py` shows the case.
- For OpenAI-style tool loops the latest user turn is often far back, so the default placement loses everything after it. `tail` keeps more but adds a user turn between a tool result and the next assistant turn.
- The default rules match common formats. Volatile text in tool descriptions or in free-form sentences is reported by `analyze` but not moved. Add `system_patterns` for those.
- Sorting schema keys also sorts the order in which parameters are listed to the model.
- `render` follows the documented order for Anthropic. For OpenAI-style requests the real order depends on the chat template.

## Tests

```sh
cd optimization/sova-prefix-stabilizer
python -m unittest discover -s tests -q
```
