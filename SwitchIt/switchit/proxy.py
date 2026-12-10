"""Perch, the drop-in capture proxy: point an agent's base URL here and every model call
becomes a trace, while requests and answers pass through unchanged.

    switchit perch                        # listens on 127.0.0.1:8788
    OPENAI_BASE_URL=http://127.0.0.1:8788/v1
    ANTHROPIC_BASE_URL=http://127.0.0.1:8788
    any OpenAI-style server:  --route vllm=http://localhost:8000
                              base URL http://127.0.0.1:8788/u/vllm/v1
    switchit perch --status               # JSON: is it up, what was captured today
    switchit perch --watch                # also log the model Glide would choose (the Glide log)
    switchit perch --live                 # and send it, for categories with an accepted route

The client's own key is forwarded and never written down. Recorded calls are
one JSON line each, in the shape `switchit import --jsonl` reads, with secrets
and contact details scrubbed but whitespace and length kept, because the full
text is what later training needs.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import ssl
import signal
import sys
import threading
import time
import urllib.error
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from switchit.importers.common import _content_text, _openai_usage, _usage_recorded
from switchit.redaction import redact_literal

DEFAULT_PORT = 8788  # 8787 is the SwitchIt web app
DEFAULT_UPSTREAMS = {"openai": "https://api.openai.com", "anthropic": "https://api.anthropic.com"}
CAPTURED_PATHS = {"/chat/completions": "chat", "/messages": "messages", "/responses": "responses"}


def captured_kind(path):
    """Which API a path speaks, by how it ends: gateways and the ChatGPT backend
    use prefixes other than /v1 (e.g. /backend-api/codex/responses)."""
    path = path.split("?")[0].rstrip("/")
    return next((kind for suffix, kind in CAPTURED_PATHS.items() if path.endswith(suffix)), None)
STATUS_PATH = "/_perch/status"
TRACE_HEADERS = ("x-sova-trace-id", "x-switchit-trace-id")
SESSION_HEADERS = ("x-sova-session-id", "x-switchit-session-id")
_HOP_HEADERS = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer",
                "trailers", "transfer-encoding", "upgrade", "host", "content-length", "accept-encoding"}
_BODY_FIELDS = {"messages", "tools", "system", "input", "instructions", "model", "stream"}
_NO_LIMIT = 1 << 62
GLIDE_FIELDS = ("mode", "category", "confidence", "original_model", "chosen_model", "reason")


# ---------------------------------------------------------------------------
# Scrubbing: secrets and contact details out, everything else kept as is
# ---------------------------------------------------------------------------

def scrub(value):
    if isinstance(value, str):
        return redact_literal(value, limit=_NO_LIMIT)
    if isinstance(value, list):
        return [scrub(item) for item in value]
    if isinstance(value, dict):
        return {key: scrub(item) for key, item in value.items()}
    return value


def _json_args(text):
    if isinstance(text, dict):
        return text
    try:
        parsed = json.loads(text) if text else {}
    except ValueError:
        return {"_raw": text}
    return parsed if isinstance(parsed, dict) else {"_raw": text}


# ---------------------------------------------------------------------------
# Requests in each provider's shape -> canonical {messages, tools}
# ---------------------------------------------------------------------------

def _tool(tool):
    if not isinstance(tool, dict):
        return None
    if isinstance(tool.get("function"), dict):
        tool = tool["function"]
    if not tool.get("name"):
        return None
    entry = {"name": tool["name"], "description": tool.get("description") or "",
             "parameters": tool.get("parameters") or tool.get("input_schema") or {}}
    if tool.get("type") == "custom":  # freeform tools take text in a declared format, not JSON
        entry["type"] = "custom"
        entry["format"] = tool.get("format") or {}
    return entry


def tool_list(tools):
    """Canonical tools. Codex groups some tools in namespaces; each inner tool
    is listed on its own, keeping the namespace it came from."""
    out = []
    for tool in tools or []:
        if isinstance(tool, dict) and tool.get("type") == "namespace":
            for inner in tool.get("tools") or []:
                entry = _tool(inner)
                if entry:
                    out.append({**entry, "namespace": tool.get("name")})
        else:
            entry = _tool(tool)
            if entry:
                out.append(entry)
    return out


def chat_request(body):
    messages = []
    for message in body.get("messages") or []:
        if not isinstance(message, dict):
            continue
        entry = {"role": message.get("role") or "user", "content": _content_text(message.get("content"))}
        for key in ("name", "tool_call_id"):
            if message.get(key):
                entry[key] = message[key]
        if message.get("tool_calls"):
            entry["tool_calls"] = [{"id": call.get("id"), "name": (call.get("function") or {}).get("name"),
                                    "arguments": _json_args((call.get("function") or {}).get("arguments"))}
                                   for call in message["tool_calls"] if isinstance(call, dict)]
        messages.append(entry)
    return messages


def messages_request(body):
    messages = []
    system = body.get("system")
    if system:
        messages.append({"role": "system", "content": _content_text(system)})
    for message in body.get("messages") or []:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if not isinstance(content, list):
            messages.append({"role": message.get("role") or "user", "content": _content_text(content)})
            continue
        texts, calls = [], []
        for block in content:
            if not isinstance(block, dict):
                continue
            kind = block.get("type")
            if kind == "tool_use":
                calls.append({"id": block.get("id"), "name": block.get("name"), "arguments": block.get("input") or {}})
            elif kind == "tool_result":
                messages.append({"role": "tool", "tool_call_id": block.get("tool_use_id"),
                                 "content": _content_text(block.get("content"))})
            elif kind == "text":
                texts.append(block.get("text") or "")
        if texts or calls:
            entry = {"role": message.get("role") or "user", "content": "\n".join(texts)}
            if calls:
                entry["tool_calls"] = calls
            messages.append(entry)
    return messages


def responses_request(body):
    messages = []
    if body.get("instructions"):
        messages.append({"role": "system", "content": _content_text(body["instructions"])})
    items = body.get("input")
    if isinstance(items, str):
        return messages + [{"role": "user", "content": items}]
    for item in items or []:
        if not isinstance(item, dict):
            continue
        kind = item.get("type", "message")
        if kind == "message":
            messages.append({"role": item.get("role") or "user", "content": _content_text(item.get("content"))})
        elif kind == "function_call":
            messages.append({"role": "assistant", "content": "", "tool_calls": [
                {"id": item.get("call_id"), "name": item.get("name"), "arguments": _json_args(item.get("arguments"))}]})
        elif kind == "function_call_output":
            messages.append({"role": "tool", "tool_call_id": item.get("call_id"),
                             "content": _content_text(item.get("output"))})
    return messages


REQUESTS = {"chat": chat_request, "messages": messages_request, "responses": responses_request}


# ---------------------------------------------------------------------------
# Answers in each provider's shape -> canonical response + usage
# ---------------------------------------------------------------------------

def chat_usage(usage):
    if not isinstance(usage, dict):
        return None
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    return _openai_usage({"input_tokens": usage.get("prompt_tokens"), "output_tokens": usage.get("completion_tokens"),
                          "cached_input_tokens": cached})


def responses_usage(usage):
    if not isinstance(usage, dict):
        return None
    cached = (usage.get("input_tokens_details") or {}).get("cached_tokens")
    return _openai_usage({"input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens"),
                          "cached_input_tokens": cached})


def chat_answer(data):
    choice = (data.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    calls = [{"id": call.get("id"), "name": (call.get("function") or {}).get("name"),
              "arguments": _json_args((call.get("function") or {}).get("arguments"))}
             for call in message.get("tool_calls") or [] if isinstance(call, dict)]
    return ({"text": _content_text(message.get("content")), "tool_calls": calls,
             "finish_reason": choice.get("finish_reason")}, chat_usage(data.get("usage")))


def messages_answer(data):
    texts, calls = [], []
    for block in data.get("content") or []:
        if block.get("type") == "text":
            texts.append(block.get("text") or "")
        elif block.get("type") == "tool_use":
            calls.append({"id": block.get("id"), "name": block.get("name"), "arguments": block.get("input") or {}})
    return ({"text": "\n".join(texts), "tool_calls": calls, "finish_reason": data.get("stop_reason")},
            _usage_recorded(data.get("usage")))


def responses_answer(data):
    texts, calls = [], []
    for item in data.get("output") or []:
        if item.get("type") == "message":
            texts.append(_content_text(item.get("content")))
        elif item.get("type") == "function_call":
            calls.append({"id": item.get("call_id"), "name": item.get("name"),
                          "arguments": _json_args(item.get("arguments"))})
        elif item.get("type") == "custom_tool_call":
            calls.append({"id": item.get("call_id"), "name": item.get("name"), "type": "custom",
                          "input": item.get("input")})
    return ({"text": "\n".join(t for t in texts if t), "tool_calls": calls, "finish_reason": data.get("status")},
            responses_usage(data.get("usage")))


ANSWERS = {"chat": chat_answer, "messages": messages_answer, "responses": responses_answer}


class StreamAssembler:
    """Rebuild one final answer from server-sent events, as they pass through."""

    def __init__(self, kind):
        self.kind = kind
        self.event = None
        self.data = {}
        self.text, self.blocks, self.calls = [], {}, {}
        self.finish = None
        self.usage = {}
        self.final = None
        self.error = None
        self.partial = b""

    def feed_line(self, piece: bytes):
        """Take bytes as they arrive. A long event line can come split across
        network reads, so only complete lines are parsed."""
        self.partial += piece
        if not self.partial.endswith(b"\n"):
            return
        lines, self.partial = self.partial, b""
        for line in lines.splitlines():
            self._line(line)

    def _line(self, line: bytes):
        line = line.decode("utf-8", "replace").rstrip("\r\n")
        if line.startswith("event:"):
            self.event = line[6:].strip()
        elif line.startswith("data:"):
            payload = line[5:].strip()
            if payload and payload != "[DONE]":
                try:
                    self._event(json.loads(payload))
                except ValueError:
                    pass

    def _event(self, data):
        if not isinstance(data, dict):
            return
        kind = data.get("type") or self.event
        if data.get("error") and kind in (None, "error"):
            self.error = data["error"]
        if self.kind == "chat":
            self.data.setdefault("id", data.get("id"))
            self.data.setdefault("model", data.get("model"))
            if data.get("usage"):
                self.usage = data["usage"]
            for choice in data.get("choices") or []:
                delta = choice.get("delta") or {}
                if isinstance(delta.get("content"), str):
                    self.text.append(delta["content"])
                for call in delta.get("tool_calls") or []:
                    slot = self.calls.setdefault(call.get("index", 0), {"id": None, "name": "", "arguments": ""})
                    slot["id"] = slot["id"] or call.get("id")
                    function = call.get("function") or {}
                    arguments = function.get("arguments") or ""
                    if not isinstance(arguments, str):  # some hosted servers send the object, not its JSON text
                        arguments = json.dumps(arguments, ensure_ascii=False)
                    slot["name"] += function.get("name") or ""
                    slot["arguments"] += arguments
                self.finish = choice.get("finish_reason") or self.finish
        elif self.kind == "messages":
            if kind == "message_start":
                message = data.get("message") or {}
                self.data = {"id": message.get("id"), "model": message.get("model")}
                self.usage = dict(message.get("usage") or {})
            elif kind == "content_block_start":
                block = dict(data.get("content_block") or {})
                block["_json"] = ""
                self.blocks[data.get("index", len(self.blocks))] = block
            elif kind == "content_block_delta":
                block = self.blocks.setdefault(data.get("index", 0), {"type": "text", "text": "", "_json": ""})
                delta = data.get("delta") or {}
                if delta.get("type") == "text_delta":
                    block["text"] = (block.get("text") or "") + (delta.get("text") or "")
                elif delta.get("type") == "input_json_delta":
                    block["_json"] += delta.get("partial_json") or ""
            elif kind == "message_delta":
                self.finish = (data.get("delta") or {}).get("stop_reason") or self.finish
                self.usage.update({k: v for k, v in (data.get("usage") or {}).items() if v is not None})
        elif self.kind == "responses":
            if kind in ("response.completed", "response.incomplete", "response.failed") and data.get("response"):
                self.final = data["response"]

    def result(self):
        """Return (meta, response, usage) for the stream so far."""
        if self.kind == "chat":
            calls = [{"id": c["id"], "name": c["name"], "arguments": _json_args(c["arguments"])}
                     for _, c in sorted(self.calls.items())]
            return (self.data, {"text": "".join(self.text), "tool_calls": calls, "finish_reason": self.finish},
                    chat_usage(self.usage))
        if self.kind == "messages":
            content = []
            for _, block in sorted(self.blocks.items()):
                raw_input = block.get("_json")
                block = {k: v for k, v in block.items() if k != "_json"}
                if block.get("type") == "tool_use" and raw_input:
                    block["input"] = _json_args(raw_input)
                content.append(block)
            response, usage = messages_answer({"content": content, "stop_reason": self.finish,
                                               "usage": self.usage or None})
            return self.data, response, usage
        if self.final:
            response, usage = responses_answer(self.final)
            return ({"id": self.final.get("id"), "model": self.final.get("model"), "tools": self.final.get("tools")},
                    response, usage)
        return {}, {"text": "", "tool_calls": [], "finish_reason": None}, None


# ---------------------------------------------------------------------------
# Traces and the file they go to
# ---------------------------------------------------------------------------

def default_out_dir():
    from switchit.data_paths import kit_data_dir
    root = kit_data_dir()
    return root / "traces" / "proxy" if root is not None else Path(".switchit") / "proxy"


def conversation_id(messages):
    """Same system prompt and first user message -> same conversation, so a
    multi-turn agent groups into one trace without any client changes."""
    system = next((m["content"] for m in messages if m.get("role") == "system"), "")
    first = next((m["content"] for m in messages if m.get("role") == "user"), "")
    return "proxy:" + hashlib.sha256(f"{system}\x1f{first}".encode("utf-8")).hexdigest()[:20]


def trace_id_of(headers, messages):
    """The trace a call belongs to: the client's trace header when sent, else its conversation."""
    return next((headers[h] for h in TRACE_HEADERS if headers.get(h)), None) or conversation_id(messages)


class TraceWriter:
    def __init__(self, out_dir):
        self.out_dir = Path(out_dir)
        self.lock = threading.Lock()
        self.counters = {}
        self.written = 0

    def next_index(self, trace_id):
        with self.lock:
            self.counters[trace_id] = self.counters.get(trace_id, -1) + 1
            return self.counters[trace_id]

    def path(self):
        return self.out_dir / f"{datetime.now(timezone.utc):%Y-%m-%d}.jsonl"

    def write(self, record):
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self.lock:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            with open(self.path(), "a", encoding="utf-8") as stream:
                stream.write(line)
            self.written += 1


def build_record(writer, *, provider, kind, path, body, headers, status, stream,
                 meta, response, usage, latency_ms, error, started, glide=None):
    messages = REQUESTS[kind](body)
    # Codex on a ChatGPT login sends no tools; the final response lists them.
    tools = tool_list(body.get("tools") or meta.get("tools"))
    trace_id = trace_id_of(headers, messages)
    session_id = next((headers[h] for h in SESSION_HEADERS if headers.get(h)), None) or trace_id
    params = {k: v for k, v in body.items() if k not in _BODY_FIELDS}
    response = dict(response)
    response["error"] = error
    proxy = {"path": path, "api": kind, "status": status, "stream": stream, "params": scrub(params)}
    if glide is not None:
        proxy["glide"] = {key: glide.get(key) for key in GLIDE_FIELDS}
    # Only what people and models wrote is scrubbed. IDs, times and counts are
    # kept exact: the phone-number pattern would otherwise eat timestamps.
    return {
        "trace_id": scrub(trace_id),
        "session_id": scrub(session_id),
        "call_id": meta.get("id") or f"proxy:{uuid.uuid4().hex}",
        "call_index": writer.next_index(trace_id),
        "timestamp": started,
        "provider": provider,
        "model": meta.get("model") or body.get("model"),
        "request": scrub({"messages": messages, "tools": tools}),
        "response": scrub(response),
        "usage": usage,
        "latency_ms": latency_ms,
        "error": scrub(error),
        "context": {"proxy": proxy},
    }


# ---------------------------------------------------------------------------
# The server
# ---------------------------------------------------------------------------

def decode_body(raw, encoding):
    """Undo request compression. Codex sends zstd bodies to the ChatGPT backend.
    The original bytes are still what gets forwarded."""
    encoding = (encoding or "identity").strip().lower()
    if encoding in ("identity", ""):
        return raw
    if encoding == "gzip":
        import gzip
        return gzip.decompress(raw)
    if encoding == "deflate":
        import zlib
        return zlib.decompress(raw)
    if encoding == "zstd":
        try:
            from compression import zstd  # Python 3.14+
        except ImportError as missing:
            raise LookupError("zstd needs Python 3.14 or later") from missing
        return zstd.decompress(raw)
    if encoding == "br":
        raise LookupError("brotli is not supported")
    raise LookupError(f"unknown encoding {encoding}")


def resolve_route(path, routes):
    """Return (provider name, upstream base, upstream path) or None."""
    if path.startswith("/u/"):
        name, _, rest = path[3:].partition("/")
        if name in routes:
            return name, routes[name], "/" + rest
        return None
    if path.split("?")[0].startswith("/v1/messages"):
        return "anthropic", routes["anthropic"], path
    return "openai", routes["openai"], path


def glide_status(router):
    """What /_perch/status says about Glide: its mode and how many calls it decided, or None when off."""
    return None if router is None else {"mode": router.mode, "decisions": router.decisions}


def hosted_chat_reply(answer, body):
    """The hosted model's chat answer in the shape the client asked for: JSON, or a one-shot event stream."""
    answer = dict(answer)
    answer.setdefault("id", f"chatcmpl-{uuid.uuid4().hex[:24]}")
    answer.setdefault("object", "chat.completion")
    answer.setdefault("created", int(time.time()))
    answer.setdefault("model", body.get("model"))
    if not body.get("stream"):
        return "application/json", json.dumps(answer, ensure_ascii=False).encode("utf-8")
    choice = (answer.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    delta = {"role": "assistant", "content": message.get("content") or ""}
    if message.get("tool_calls"):
        delta["tool_calls"] = [{"index": index, **call} for index, call in enumerate(message["tool_calls"])]
    base = {"id": answer["id"], "object": "chat.completion.chunk", "created": answer["created"], "model": answer["model"]}
    chunks = [{**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
              {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": choice.get("finish_reason") or "stop"}]}]
    if (body.get("stream_options") or {}).get("include_usage") and answer.get("usage"):
        chunks.append({**base, "choices": [], "usage": answer["usage"]})
    text = "".join(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
    return "text/event-stream", text.encode("utf-8")


class EndpointChanged(Exception):
    """The registered endpoint no longer matches the route's fingerprint (re-registered or replaced)."""


def default_hosted(timeout=None, state_dir=None):
    """How Perch reaches a model you host: built per call from the endpoint registry (`switchit.endpoints`).

    `endpoint:NAME` builds that endpoint's adapter: OpenAI-compatible, its key read from its env var at call
    time, or SageMaker for `--kind sagemaker`. A bare name is a route written before the registry: a SageMaker
    endpoint, with its registered region when one is registered, credentials from the environment.

    Built only for `--strike`. `remote=True` is the user's own explicit act here: they promoted a route to
    this endpoint and started Perch in strike mode. A missing key or endpoint fails the call, and the call then
    goes to the model the client asked for. The client's own key is never given to the builder."""
    def build(target):
        from switchit import endpoints
        name = endpoints.split_spec(target)
        if name is not None:
            return endpoints.build(name, remote=True, state_dir=state_dir, timeout=timeout)
        bare = target[len("sagemaker:"):] if target.startswith("sagemaker:") else target
        record = endpoints.find_sagemaker(bare, state_dir)
        if record is not None:
            return endpoints.build(record["name"], remote=True, state_dir=state_dir, timeout=timeout)
        from switchit.sagemaker_adapter import SageMakerAdapter
        return SageMakerAdapter(model=bare, timeout=timeout or 60, remote=True)
    return build


def make_handler(routes, writer, *, timeout=600, quiet=False, dump_dir=None, router=None, hosted=None):
    class ProxyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "switchit-proxy"

        def log_message(self, fmt, *args):
            if not quiet:
                sys.stderr.write("switchit perch: " + (fmt % args) + "\n")

        def do_GET(self):
            if self.path.split("?")[0] == STATUS_PATH:
                return self._reply(200, {"ok": True, "recorded_since_start": writer.written,
                                         "trace_dir": str(writer.out_dir), "routes": dict(sorted(routes.items())),
                                         "glide": glide_status(router)})
            self._forward()

        def do_POST(self):
            self._forward()

        def do_DELETE(self):
            self._forward()

        def do_HEAD(self):  # Claude Code checks its base URL with HEAD at startup
            self._forward()

        def _forward(self):
            self.glide = None
            self.hosted_target = self.hosted_spec = None
            route = resolve_route(self.path, routes)
            if route is None:
                return self._reply(404, {"error": {"message": f"no route for {self.path}"}})
            provider, base, path = route
            length = int(self.headers.get("Content-Length") or 0)
            raw_body = self.rfile.read(length) if length else b""
            upstream = urlsplit(base)
            target = (upstream.path.rstrip("/") + path) or "/"
            out_headers = {k: v for k, v in self.headers.items()
                           if k.lower() not in _HOP_HEADERS and not k.lower().startswith(("x-sova-", "x-switchit-"))}
            out_headers["Host"] = upstream.netloc
            out_headers["Accept-Encoding"] = "identity"
            if raw_body:
                out_headers["Content-Length"] = str(len(raw_body))
            kind = captured_kind(path) if self.command == "POST" else None
            body = None
            if kind:
                encoding = self.headers.get("Content-Encoding")
                try:
                    body = json.loads(decode_body(raw_body, encoding) or b"{}")
                except (ValueError, OSError, LookupError) as failure:
                    sys.stderr.write(f"switchit perch: not recording {path}: could not read the request body"
                                     f" (Content-Encoding: {encoding or 'none'}): {type(failure).__name__}\n")
                    kind = None
            if router is not None and kind and isinstance(body, dict) and isinstance(body.get("model"), str):
                body, raw_body = self._glide(provider, kind, body, raw_body, out_headers)
            started_at = datetime.now(timezone.utc).isoformat()
            started = time.monotonic()
            if self.hosted_target and self._hosted(provider, kind, path, body, started, started_at):
                return
            connection_class =http.client.HTTPSConnection if upstream.scheme == "https" else http.client.HTTPConnection
            extra = {"context": ssl.create_default_context()} if upstream.scheme == "https" else {}
            connection = connection_class(upstream.hostname, upstream.port, timeout=timeout, **extra)
            try:
                connection.request(self.command, target, body=raw_body or None, headers=out_headers)
                answer = connection.getresponse()
            except OSError as error:
                connection.close()
                self._reply(502, {"error": {"message": f"upstream {upstream.netloc} unreachable: {error}"}})
                if kind and isinstance(body, dict):
                    self._record(provider, kind, path, body, 502, bool(body.get("stream")), {}, {"text": "", "tool_calls": [],
                                 "finish_reason": None}, None, started, started_at, f"upstream unreachable: {error}")
                return
            try:
                content_type = answer.getheader("Content-Type") or ""
                # Some backends (the ChatGPT one Codex uses) stream without saying so:
                # a streaming request with no Content-Length is relayed as a stream too.
                streaming = "text/event-stream" in content_type or (
                    isinstance(body, dict) and bool(body.get("stream")) and answer.status < 400
                    and answer.getheader("Content-Length") is None)
                if not quiet and kind:
                    sys.stderr.write(f"switchit perch: answer {answer.status} content-type={content_type or 'none'}"
                                     f" encoding={answer.getheader('Content-Encoding') or 'none'}"
                                     f" streaming={streaming}\n")
                self.send_response(answer.status, answer.reason)
                for key, value in answer.getheaders():
                    if key.lower() not in _HOP_HEADERS:
                        self.send_header(key, value)  # a compressed answer stays compressed for the client
                answer_encoding = answer.getheader("Content-Encoding")
                if streaming and answer_encoding and answer_encoding.lower() != "identity" and kind:
                    sys.stderr.write(f"switchit perch: not recording {path}: compressed stream ({answer_encoding})\n")
                    kind = None
                if streaming:
                    self._relay_stream(answer, provider, kind, path, body, started, started_at)
                else:
                    data = answer.read()
                    if kind and isinstance(body, dict):  # on disk before the agent sees the answer
                        try:
                            readable = decode_body(data, answer_encoding)
                        except (OSError, LookupError, ValueError):
                            readable = b""
                        self._record_buffered(provider, kind, path, body, answer.status, readable, started, started_at)
                    if self.command == "HEAD":
                        length = answer.getheader("Content-Length")
                        if length:
                            self.send_header("Content-Length", length)
                        self.end_headers()
                    else:
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
            finally:
                connection.close()

        def _glide(self, provider, kind, body, raw_body, out_headers):
            """Ask Glide which model this call should use, and return the body and bytes to send.

            In watch mode, or when Glide keeps the model, the client's own bytes go out untouched.
            In live mode a changed model means the body is sent again as plain JSON with only
            `model` changed. Any failure here keeps the call as the client sent it."""
            try:
                messages = REQUESTS[kind](body)
                headers = {k.lower(): v for k, v in self.headers.items()}
                self.glide = router.decide(messages, body["model"], provider=provider,
                                           trace_id=scrub(trace_id_of(headers, messages)))
                send = self.glide.get("send_model")
                if self.glide.get("hosted") and self.glide.get("mode") == "live" and hosted is not None and send:
                    self.hosted_target = send  # answered in _hosted; the client's bytes stay as sent, for a fallback
                    self.hosted_spec = self.glide.get("hosted_target") or send
                    return body, raw_body
                if self.glide.get("mode") != "live" or not isinstance(send, str) or not send or send == body["model"]:
                    return body, raw_body
                sent = {**body, "model": send}
                data = json.dumps(sent, ensure_ascii=False).encode("utf-8")
            except Exception as failure:  # routing must never break the agent's call
                self.glide = None
                sys.stderr.write(f"switchit perch: Glide could not decide: {type(failure).__name__}: {failure}\n")
                return body, raw_body
            for key in [key for key in out_headers if key.lower() == "content-encoding"]:
                del out_headers[key]
            out_headers["Content-Length"] = str(len(data))
            return sent, data

        def _hosted(self, provider, kind, path, body, started, started_at):
            """Answer a chat call from the model you host; True when answered, False to send it on as before.

            Any failure (no credentials, the endpoint down, a bad answer, a call that is not OpenAI chat)
            is logged in the Glide log without message text and the call goes to the original provider."""
            reason = None
            try:
                if kind != "chat":
                    raise LookupError(f"a {kind} call cannot be answered by a hosted chat endpoint")
                payload = {key: value for key, value in body.items() if key not in ("model", "stream", "stream_options")}
                adapter = hosted(self.hosted_spec)
                if self.glide.get("hosted") == "endpoint":
                    expected = self.glide.get("hosted_fingerprint")
                    if not expected or getattr(adapter, "endpoint_fingerprint", None) != expected:
                        raise EndpointChanged("the endpoint record is not the one this route was promoted to")
                reply = adapter.invoke_chat(payload)  # its own key, never the client's
                content_type, data = hosted_chat_reply(reply, {**body, "model": reply.get("model") or self.hosted_target})
            except Exception as failure:  # an endpoint that fails must never fail the agent's call
                reason = type(failure).__name__
                if isinstance(failure, urllib.error.HTTPError):
                    reason += f" {failure.code}"
                elif isinstance(failure, LookupError):
                    reason += f" ({kind})"
                sys.stderr.write(f"switchit perch: hosted model {self.hosted_target} failed ({reason}); "
                                 "sending the call to the original provider\n")
            if reason is not None:
                try:
                    trace = scrub(trace_id_of({k.lower(): v for k, v in self.headers.items()}, REQUESTS[kind](body)))
                    router.note_fallback(self.glide, provider, trace,
                                         f"hosted endpoint failed: {reason}; sent to the original provider")
                except Exception:
                    pass
                self.glide = {**self.glide, "chosen_model": self.glide.get("original_model"), "reason": "error"}
                self.hosted_target = None
                return False
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self._record_buffered(provider, kind, path, body, 200, data, started, started_at)
            self.wfile.write(data)
            return True

        def _relay_stream(self, answer, provider, kind, path, body, started, started_at):
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            assembler = StreamAssembler(kind) if kind and isinstance(body, dict) else None
            raw_stream = [] if dump_dir and assembler else None
            error, finished = None, False
            try:
                while True:
                    line = answer.readline()
                    if not line:
                        break
                    if assembler:
                        assembler.feed_line(line)
                    if raw_stream is not None and len(raw_stream) < 4000:
                        raw_stream.append(line.decode("utf-8", "replace"))
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(line), line))
                    self.wfile.flush()
                finished = True
            except (BrokenPipeError, ConnectionResetError):
                error = "client disconnected before the stream ended"
                self.close_connection = True
            except OSError as failure:
                error = f"upstream stream failed: {failure}"
                self.close_connection = True
            if raw_stream is not None:
                self._dump(path, body, "".join(raw_stream))
            if assembler:  # on disk before the agent sees the end of the stream
                meta, response, usage = assembler.result()
                if assembler.error and not error:
                    error = json.dumps(assembler.error) if not isinstance(assembler.error, str) else assembler.error
                self._record(provider, kind, path, body, answer.status, True, meta, response, usage,
                             started, started_at, error)
            if finished:
                try:
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                except OSError:
                    self.close_connection = True

        def _dump(self, path, body, answer_text):
            """--dump-raw: the decoded request and the raw answer, scrubbed, for
            working out a new agent's API shapes. Off by default."""
            try:
                folder = Path(dump_dir)
                folder.mkdir(parents=True, exist_ok=True)
                name = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S%f}"
                (folder / f"{name}.request.json").write_text(json.dumps(scrub(body), indent=1, ensure_ascii=False))
                (folder / f"{name}.answer.txt").write_text(scrub(answer_text))
            except OSError as failure:
                sys.stderr.write(f"switchit perch: could not write raw dump: {failure}\n")

        def _record_buffered(self, provider, kind, path, body, status, data, started, started_at):
            if dump_dir:
                self._dump(path, body, data.decode("utf-8", "replace"))
            if data.lstrip()[:6] in (b"event:", b"data: ") or data.lstrip()[:5] == b"data:":
                assembler = StreamAssembler(kind)
                assembler.feed_line(data if data.endswith(b"\n") else data + b"\n")
                meta, response, usage = assembler.result()
                self._record(provider, kind, path, body, status, True, meta, response, usage, started, started_at,
                             None if status < 400 else f"HTTP {status}")
                return
            try:
                parsed = json.loads(data or b"{}")
            except ValueError:
                parsed = {}
            if status >= 400 or not isinstance(parsed, dict) or parsed.get("error"):
                detail = parsed.get("error") if isinstance(parsed, dict) else None
                message = (detail.get("message") if isinstance(detail, dict) else detail) or f"HTTP {status}"
                self._record(provider, kind, path, body, status, False, {}, {"text": "", "tool_calls": [],
                             "finish_reason": None}, None, started, started_at, str(message))
                return
            response, usage = ANSWERS[kind](parsed)
            self._record(provider, kind, path, body, status, False,
                         {"id": parsed.get("id"), "model": parsed.get("model"), "tools": parsed.get("tools")},
                         response, usage, started, started_at, None)

        def _record(self, provider, kind, path, body, status, stream, meta, response, usage, started, started_at, error):
            try:
                record = build_record(writer, provider=provider, kind=kind, path=path, body=body,
                                      headers={k.lower(): v for k, v in self.headers.items()}, status=status,
                                      stream=stream, meta=meta, response=response, usage=usage,
                                      latency_ms=round((time.monotonic() - started) * 1000), error=error,
                                      started=started_at, glide=self.glide)
                writer.write(record)
                if not quiet:
                    usage_note = "no token counts" if not usage else f"{usage.get('input_tokens')} in / {usage.get('output_tokens')} out"
                    sys.stderr.write(f"switchit perch: recorded {provider}/{record['model']} -> {routes.get(provider)}"
                                     f" status {status}, {usage_note}{', error' if error else ''}\n")
            except Exception as failure:  # capture must never break the agent's call
                sys.stderr.write(f"switchit perch: could not record a call: {type(failure).__name__}: {failure}\n")

        def _reply(self, status, payload):
            data = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return ProxyHandler


def serve(host="127.0.0.1", port=DEFAULT_PORT, routes=None, out_dir=None, quiet=False, dump_dir=None,
          router=None, hosted=None):
    """Build the server without starting it; call serve_forever() on the result.

    With a Glide `router` (a `switchit.router.Router`) every captured model call is sorted and
    the choice logged; in its live mode the chosen model is sent. Without one, calls pass as sent.

    `hosted` is a function from a hosted target (`endpoint:NAME`, or a bare SageMaker name for an older
    route) to an adapter with `invoke_chat(body)`; in live mode it defaults to `default_hosted()`, which
    reads the endpoint registry beside the router's routes.json."""
    all_routes = {**DEFAULT_UPSTREAMS, **(routes or {})}
    writer = TraceWriter(out_dir or default_out_dir())
    if hosted is None and router is not None and getattr(router, "mode", None) == "live":
        routes_path = getattr(router, "routes_path", None)
        hosted = default_hosted(state_dir=Path(routes_path).parent if routes_path else None)
    handler = make_handler(all_routes, writer, quiet=quiet, dump_dir=dump_dir, router=router, hosted=hosted)
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    server.writer = writer
    server.routes = all_routes
    server.router = router
    return server


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_routes(values):
    routes = {}
    for value in values or []:
        name, sep, url = value.partition("=")
        if not sep or not name or not url.startswith(("http://", "https://")):
            raise SystemExit(f"--route needs NAME=URL, got {value!r}")
        routes[name] = url.rstrip("/")
    return routes


def summarize(out_dir, day=None):
    """What one day's trace file holds, for an agent to check its own wiring."""
    day = day or f"{datetime.now(timezone.utc):%Y-%m-%d}"
    path = Path(out_dir) / f"{day}.jsonl"
    summary = {"file": str(path), "calls": 0, "traces": 0, "by_provider_model": {}, "errors": 0,
               "missing_usage": 0, "last_call": None}
    if not path.is_file():
        return summary
    traces = set()
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            try:
                record = json.loads(line)
            except ValueError:
                continue
            summary["calls"] += 1
            traces.add(record.get("trace_id"))
            key = f"{record.get('provider')}/{record.get('model')}"
            summary["by_provider_model"][key] = summary["by_provider_model"].get(key, 0) + 1
            summary["errors"] += bool(record.get("error"))
            usage = record.get("usage") or {}
            summary["missing_usage"] += usage.get("input_tokens") is None
            proxy = (record.get("context") or {}).get("proxy") or {}
            summary["last_call"] = {"timestamp": record.get("timestamp"), "provider": record.get("provider"),
                                    "model": record.get("model"), "status": proxy.get("status"),
                                    "error": record.get("error"), "input_tokens": usage.get("input_tokens"),
                                    "output_tokens": usage.get("output_tokens")}
    summary["traces"] = len(traces)
    return summary


def server_status(host, port, timeout=1.0):
    try:
        connection = http.client.HTTPConnection(host, port, timeout=timeout)
        connection.request("GET", STATUS_PATH)
        answer = connection.getresponse()
        data = json.loads(answer.read() or b"{}") if answer.status == 200 else None
        connection.close()
        return data if isinstance(data, dict) and data.get("ok") else None
    except (OSError, ValueError):
        return None


def glide_router(state_dir, mode):
    """The Glide router Perch uses: Roost's classifier from taxonomy.json, routes.json, and the Glide log.

    Imported here, not at the top, so plain Perch loads nothing it does not use."""
    from switchit import roost, routelog, router as glide
    state_dir = Path(state_dir)
    path = state_dir / "taxonomy.json"
    classifier = roost.Classifier(roost.load(path) or {})
    if not classifier.ready:
        raise SystemExit(f"No Roost classifier in {path}, so Perch cannot sort calls for Glide. "
                         "Run 'switchit trajectories' first.")
    return glide.Router(classifier, state_dir / "routes.json",
                        log=routelog.RouteLog(routelog.default_dir(state_dir)), mode=mode)


def _router_from_args(args):
    if not (args.watch or args.live):
        return None
    from switchit.data_paths import workspace_dir
    state_dir = Path(args.state_dir) if args.state_dir else workspace_dir()
    return glide_router(state_dir, "live" if args.live else "watch")


def _print_glide(router):
    if router.mode == "live":
        print(f"  Glide: live, calls in a routed category go to the accepted model (routes: {router.routes_path})")
        print("         a route to endpoint:NAME is answered by that endpoint (its key from its env var, never the "
              "client's); if it fails the call goes to the model the client asked for")
    else:
        print("  Glide: watch only, every call still goes to the model the client asked for")
    print(f"  Glide log: {router.log.out_dir}/<date>.jsonl  (summary: sova katana log)")


def cmd_proxy(args) -> int:
    if args.status:
        running = server_status(args.host, args.port)
        out_dir = args.out or (running or {}).get("trace_dir") or default_out_dir()
        print(json.dumps({"running": running is not None, "url": f"http://{args.host}:{args.port}",
                          "server": running, "today": summarize(out_dir)}, indent=2))
        return 0 if running else 1
    routes = _parse_routes(args.route)
    if args.openai:
        routes["openai"] = args.openai.rstrip("/")
    if args.anthropic:
        routes["anthropic"] = args.anthropic.rstrip("/")
    if args.host not in ("127.0.0.1", "localhost", "::1") and not args.allow_remote:
        raise SystemExit("Refusing to listen beyond this machine. Pass --allow-remote to accept other hosts.")
    router = _router_from_args(args)
    server = serve(args.host, args.port, routes, args.out, quiet=args.quiet, dump_dir=args.dump_raw, router=router)
    base = f"http://{args.host}:{server.server_address[1]}"
    print(f"Perch on {base}")
    print(f"  OpenAI-style:    OPENAI_BASE_URL={base}/v1")
    print(f"  Anthropic-style: ANTHROPIC_BASE_URL={base}")
    for name, url in server.routes.items():
        if name not in DEFAULT_UPSTREAMS:
            print(f"  {name}: {base}/u/{name}/v1  ->  {url}")
    print(f"  traces: {server.writer.out_dir}/<date>.jsonl  (import with: switchit import --jsonl <file>)")
    print(f"  check:  switchit perch --status --port {server.server_address[1]}")
    if router is not None:
        _print_glide(router)
    sys.stdout.flush()
    def stop(signum, frame):
        raise KeyboardInterrupt  # a plain kill also prints the summary below
    signal.signal(signal.SIGTERM, stop)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        print(f"\nPerch stopped; {server.writer.written} calls recorded")
    return 0


def register(subparsers):
    sub = subparsers.add_parser("perch", aliases=["proxy"],
                                help="Perch, the drop-in capture proxy: point an agent's base URL here to record every model call")
    sub.add_argument("--status", action="store_true",
                     help="Print JSON on whether Perch is running and what today's trace file holds, then exit")
    sub.add_argument("--host", default="127.0.0.1", help="Address to listen on (default: %(default)s)")
    sub.add_argument("--port", type=int, default=DEFAULT_PORT, help="Port (default: %(default)s)")
    sub.add_argument("--openai", default=None, help=f"OpenAI-style upstream (default: {DEFAULT_UPSTREAMS['openai']})")
    sub.add_argument("--anthropic", default=None, help=f"Anthropic upstream (default: {DEFAULT_UPSTREAMS['anthropic']})")
    sub.add_argument("--route", action="append", metavar="NAME=URL",
                     help="Extra OpenAI-style upstream, reached at /u/NAME/... (repeatable)")
    sub.add_argument("--out", default=None, help="Folder for trace files (default: Sova-Kit-data/traces/proxy)")
    sub.add_argument("--allow-remote", action="store_true", help="Allow listening on a non-local address")
    sub.add_argument("--quiet", action="store_true", help="Do not log each request")
    sub.add_argument("--dump-raw", default=None, metavar="DIR",
                     help="Also save each captured call's decoded request and raw answer (scrubbed) to DIR, "
                          "to work out an unfamiliar agent's API shapes")
    sub.add_argument("--shadow", "--watch", dest="watch", action="store_true",
                     help="Shadow (watch-only): sort each call with Roost and log the model Glide would choose "
                          "in the Glide log; the call still goes to the model the client asked for")
    sub.add_argument("--strike", "--live", dest="live", action="store_true",
                     help="Strike (live): like --shadow, and calls in a category with an accepted route are sent "
                          "to that route's model. Off by default")
    sub.add_argument("--state-dir", default=None,
                     help="Where taxonomy.json, routes.json and the Glide log are (default: the workspace)")
    sub.set_defaults(func=cmd_proxy)
