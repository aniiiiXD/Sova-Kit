# Prefix stabilizer: simulation results

**Simulation on synthetic agent sessions. Not a measurement on real traffic.** Every session, prompt and tool result below was generated from seed 20261212. The numbers say how the stabilizer behaves on these sessions. They do not say how much a real agent would save.

## Setup

- 6 orchestrator sessions with 222 requests (24 to 48 each), and 12 helper sessions with 133 requests. 355 requests in all, 337 consecutive pairs within sessions.
- Each request carries the full conversation so far: tool calls, tool results and follow-up user turns.
- Volatile content: a `Current date:` line with seconds, an `<env>` block with a temp path and session UUID, and a git status block that changes as files are edited and committed. These sit in the system prompt. Tool lists are shuffled per session and, in 30% of requests, again. In 20% of requests one tool schema has a different key order. In 25% one guideline line has trailing spaces.
- The control is the same conversations with no volatile content at all. It is the ceiling.
- Tokenizer: none installed, so only characters are measured.

## How to read the numbers

- **Pairwise**: the share of each request that matches the start of the previous request in the same session, weighted by length.
- **Pooled**: the share of each request that matches the start of any earlier request, as a shared prefix cache with unlimited room and no expiry would see it. The first request is cold.
- **after (latest user)** is the default: moved lines go to the end of the latest user turn. **after (tail)** appends them to the last message, or adds a user turn after tool results.
- Prefix positions come from a flat rendering (tools, system, messages for Anthropic; system, tools, messages for OpenAI-style). A real chat template adds its own markup, but the order is the point.

## openai

| Variant | Pairwise (chars) | Pooled (chars) | Top divergence causes |
| --- | --- | --- | --- |
| before | 0.7% | 0.7% | timestamp 337 |
| after (latest user) | 64.2% | 64.5% | context_update 337 |
| after (tail) | 92.0% | 91.6% | context_update 337 |
| control, no volatile content | 95.9% | 95.6% | append 337 |

Volatile spans in the system prompt and tools, counted over all requests: before 3132 (git_status 2067, temp_path 355, timestamp 355, uuid 355); after 0.
Checks over 355 requests: stabilizing twice equals once for 355; requests with any line of text lost: 0; system prompts still holding a timestamp, UUID, temp path or git line: 0.

## anthropic

| Variant | Pairwise (chars) | Pooled (chars) | Top divergence causes |
| --- | --- | --- | --- |
| before | 9.9% | 15.6% | tool_order 163, timestamp 112, json_key_order 62 |
| after (latest user) | 91.9% | 91.7% | context_update 337 |
| after (tail) | 91.9% | 91.7% | context_update 337 |
| control, no volatile content | 95.8% | 95.7% | append 337 |

Volatile spans in the system prompt and tools, counted over all requests: before 3132 (git_status 2067, temp_path 355, timestamp 355, uuid 355); after 0.
Checks over 355 requests: stabilizing twice equals once for 355; requests with any line of text lost: 0; system prompts still holding a timestamp, UUID, temp path or git line: 0.

## Caveats

- Synthetic sessions. Real prompts may hide volatile text in places the default rules do not match, such as tool descriptions or free-form sentences. Run `analyze` on your own requests first.
- Token prefixes can end slightly before character prefixes, because a token can straddle the point where two prompts part.
- Pooled reuse assumes the cache keeps everything. Real caches evict entries and expire them (Anthropic after minutes, vLLM when blocks are needed).
- Moving the date and environment to the end of the prompt can change model behaviour slightly. This simulation measures cache reuse, not answer quality.
