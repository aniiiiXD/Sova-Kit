"""Endpoints: name a model you serve anywhere, so the kit can talk to it with only an address and a key name.

A model you trained (see docs/training-spec.md) can run on any GPU or provider. The kit needs only how to
reach it: an OpenAI-chat-compatible base URL (vLLM, SGLang, TGI, llama.cpp, Ollama, a hosted provider...),
the model name that server serves, and the NAME of the environment variable that holds its access key.

    from switchit import api
    api.register_endpoint("mine", base_url="https://gpu.example.com/v1", model="my-disciple", key_env="MY_KEY")
    api.register_endpoint("local", base_url="http://127.0.0.1:8000/v1", model="disciple")     # no key needed
    api.register_endpoint("hosted", kind="sagemaker", sagemaker_endpoint="qwen-hideout", region="us-east-1")
    api.list_endpoints()
    api.check_endpoint("mine")                # offline: the record, and whether MY_KEY is set
    api.check_endpoint("mine", remote=True)   # one tiny made-up chat request: status and latency only
    api.remove_endpoint("mine")

`endpoint:NAME` then works anywhere an adapter spec does (compare_models, run_whole_tasks, recheck, best_of_n,
a distill teacher, a judge, replay_cases(target=...)), `api.promote_route` can route a kind of work to it, and
the relay started with `live=True` answers that kind's calls from it. Live calls still need `remote=True` (or
`live=True` for the relay).

Rules:

- `<state_dir>/endpoints.json` holds no secret: only the env var's NAME. The key is read from the environment
  at call time, sent only to that endpoint, and never written to a file, a log, an error or `repr`.
- Refused when added: a `key_env` value that looks like a key rather than a name, a URL with credentials in
  it (user:password@, or a key-like query parameter), a header that carries credentials, and plain http to a
  host other than this machine unless `allow_http=True`.
- Amazon SageMaker is one kind of endpoint (`kind="sagemaker"`): it builds the existing SigV4 adapter, with AWS
  credentials from the standard environment variables.
"""

from __future__ import annotations

import hashlib
import http.client
import ipaddress
import json
import logging
import os
import re
import time
import urllib.error
import urllib.parse
from pathlib import Path

from switchit import providers
from switchit._run_utils import utc_now_iso
from switchit.contracts import ContractError, require
from switchit.storage import atomic_write_json

ENDPOINTS_VERSION = 1
REGISTRY_FILE = "endpoints.json"
KINDS = ("openai-chat", "sagemaker")
FORMATS = ("openai-chat",)
PREFIX = "endpoint:"
MAX_TIMEOUT = 3600

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,62}$")
_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")
_HEADER_NAME = re.compile(r"^[A-Za-z0-9!#$%&'*+.^_`|~-]{1,64}$")
_KEY_PREFIXES = ("sk-", "sk_", "pk_", "rk_", "hf_", "ghp_", "gho_", "ghs_", "ghu_", "github_pat_", "glpat-",
                 "xoxa-", "xoxb-", "xoxp-", "AIza", "AKIA", "ASIA", "eyJ", "fw_", "gsk_", "nvapi-", "r8_")
_CREDENTIAL_HEADERS = ("authorization", "proxy-authorization", "x-api-key", "api-key", "cookie", "x-auth-token")
# A header or query parameter whose name has any of these in it may carry a credential: refused, whatever the
# value looks like. Plain substrings, so X-Goog-Api-Key, Private-Token, apikey and the like are all caught.
_CREDENTIAL_NAME = re.compile(r"(?i)(key|token|secret|auth|session|passw|signature|sig$|^sig|cookie|code|credential)")
# Plain-http "this machine": the literal name localhost and loopback IP literals only (no other name is
# resolved, so nothing can point a "local" name elsewhere).
_LOCAL_NAMES = ("localhost",)
# Other providers' and AWS's key variables: their keys are for those providers, not for an address you name.
PROVIDER_KEY_ENVS = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY", "AZURE_OPENAI_API_KEY",
                     "COHERE_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GITHUB_TOKEN", "AWS_ACCESS_KEY_ID",
                     "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_BEARER_TOKEN_BEDROCK")

_default_state_dir = None


# ---------------------------------------------------------------------------
# Where the registry is
# ---------------------------------------------------------------------------


def use_state_dir(state_dir) -> None:
    """The state folder `endpoint:NAME` is resolved in when a caller names none (switchit.api sets it to the
    call's `state_dir` while the call runs)."""
    global _default_state_dir
    _default_state_dir = None if state_dir is None else Path(state_dir)


def registry_path(state_dir=None) -> Path:
    if state_dir is None:
        state_dir = _default_state_dir
    if state_dir is None:
        from switchit.data_paths import workspace_dir
        state_dir = workspace_dir()
    return Path(state_dir) / REGISTRY_FILE


def _empty() -> dict:
    return {"endpoints_version": ENDPOINTS_VERSION, "endpoints": {}}


def load(state_dir=None) -> dict:
    """The registry; a missing file is an empty one, an unreadable one is a ContractError."""
    path = registry_path(state_dir)
    if not path.is_file():
        return _empty()
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ContractError(f"cannot read the endpoints at {path}: {error}") from None
    require(isinstance(document, dict) and document.get("endpoints_version") == ENDPOINTS_VERSION,
            f"{path} is not an endpoints file of version {ENDPOINTS_VERSION}")
    require(isinstance(document.get("endpoints"), dict), f"{path}: endpoints must be an object")
    return document


def save(document: dict, state_dir=None) -> Path:
    path = registry_path(state_dir)
    for name, record in document["endpoints"].items():
        validate(record)  # never write a record that would be refused when read
        require(record["name"] == name, f"endpoint {name!r} is stored under another name")
    atomic_write_json(path, document)
    return path


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def looks_like_key(value: str) -> bool:
    """True for a string that looks like a secret rather than the name of an environment variable."""
    if not isinstance(value, str):
        return False
    text = value.strip()
    if any(text.startswith(prefix) for prefix in _KEY_PREFIXES):
        return True
    if len(text) > 64:
        return True
    lower, upper, digit = (any(c.islower() for c in text), any(c.isupper() for c in text),
                           any(c.isdigit() for c in text))
    if len(text) >= 16 and lower and upper and digit:
        return True
    return len(text) >= 24 and "_" not in text and digit


def check_name(name) -> str:
    require(isinstance(name, str) and _NAME.match(name),
            f"{name!r} is not a usable endpoint name: letters, digits, '.', '_' and '-', starting with a letter "
            "or digit, at most 63 characters")
    return name


def _is_local(host: str) -> bool:
    host = (host or "").strip("[]").lower()
    if host in _LOCAL_NAMES:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def check_url(url, allow_http: bool = False) -> str:
    """An http(s) base URL with no credentials in it; plain http only to this machine unless allowed."""
    require(isinstance(url, str) and url.strip() and not any(c.isspace() for c in url.strip()),
            "base_url is the server's OpenAI-compatible base URL, e.g. http://127.0.0.1:8000/v1")
    url = url.strip().rstrip("/")
    parts = urllib.parse.urlsplit(url)
    require(parts.scheme in ("http", "https") and parts.hostname,
            f"base_url {url!r} must start with http:// or https:// and name a host")
    require(parts.username is None and parts.password is None,
            "base_url has credentials in it (user:password@). They would be written down in plain text: "
            "put the key in an environment variable and pass its name as key_env")
    for key, value in urllib.parse.parse_qsl(parts.query, keep_blank_values=True):
        require(not _CREDENTIAL_NAME.search(key) and not looks_like_key(value) and not _has_control(key + value),
                f"base_url carries what looks like a credential in its query ({key}=...). Put the key in an "
                "environment variable and pass its name as key_env")
    require(not parts.fragment, "base_url must not have a #fragment")
    if parts.scheme == "http" and not _is_local(parts.hostname):
        require(allow_http, f"base_url {url!r} is plain http to {parts.hostname}, another machine: the key and "
                            "your conversations would cross the network unencrypted. Use https, or pass "
                            "allow_http=True if this network is yours")
    return url


def _has_control(text: str) -> bool:
    return any(ord(c) < 0x20 or ord(c) == 0x7f for c in text)


def provider_key_envs() -> set:
    return set(PROVIDER_KEY_ENVS) | {name for preset in providers.PROVIDER_PRESETS.values()
                                     for name in preset.get("key_envs") or ()}


def check_key_env(name, allow_provider_key: bool = False):
    if name is None:
        return None
    require(isinstance(name, str) and name.strip(), "key_env is the NAME of an environment variable")
    name = name.strip()
    require(not looks_like_key(name),
            "key_env looks like a key, not the name of an environment variable. Nothing was written. Keys are "
            "never stored: export it (e.g. export MY_ENDPOINT_KEY=...) and pass key_env='MY_ENDPOINT_KEY'")
    require(_ENV_NAME.match(name), f"key_env {name!r} is not an environment variable name "
                                   "(letters, digits and underscores, not starting with a digit)")
    require(allow_provider_key or name.upper() not in provider_key_envs(),
            f"key_env {name} holds another provider's key: it would be sent as a Bearer token to this address. "
            "Use a variable of its own for this endpoint, or pass allow_provider_key=True if this address really is "
            "that provider")
    return name


def parse_headers(pairs) -> dict:
    """`K=V` pairs into a dict of extra request headers; none may carry a credential."""
    headers = {}
    for pair in pairs or []:
        name, separator, value = str(pair).partition("=")
        require(not _has_control(name + value), "headers: control characters (such as line breaks) are refused")
        name, value = name.strip(), value.strip()
        require(separator and _HEADER_NAME.match(name), f"headers wants NAME=VALUE, not {pair!r}")
        require(name.lower() not in ("host", "content-length", "transfer-encoding", "connection"),
                f"headers {name}: set by the kit, not by you")
        require(name.lower() not in _CREDENTIAL_HEADERS and not _CREDENTIAL_NAME.search(name)
                and not looks_like_key(value),
                f"headers {name}: credentials are never stored. Put the key in an environment variable and pass "
                "its name with key_env; it is sent as 'Authorization: Bearer ...'")
        headers[name] = value
    return headers


def _check_timeout(timeout):
    if timeout is None:
        return None
    require(isinstance(timeout, (int, float)) and not isinstance(timeout, bool) and 0 < timeout <= MAX_TIMEOUT,
            f"timeout must be seconds, above 0 and at most {MAX_TIMEOUT}")
    return int(timeout) if float(timeout).is_integer() else float(timeout)


def validate(record: dict, allow_http: bool = None) -> dict:
    """Check a stored or new record; returns it. `allow_http` defaults to what the record says."""
    require(isinstance(record, dict), "an endpoint record must be an object")
    check_name(record.get("name"))
    kind = record.get("kind", "openai-chat")
    require(kind in KINDS, f"kind must be one of {', '.join(KINDS)}")
    allowed = record.get("allow_http", False) if allow_http is None else allow_http
    if kind == "sagemaker":
        from switchit import sagemaker_adapter as sm
        block = record.get("sagemaker") or {}
        target = block.get("endpoint")
        endpoint, _, component = (target or "").partition("/")
        require(isinstance(target, str) and sm._ENDPOINT.match(endpoint) and (not component or sm._ENDPOINT.match(component)),
                "sagemaker_endpoint is ENDPOINT or ENDPOINT/COMPONENT: letters, digits and hyphens")
        region = block.get("region")
        require(region is None or (isinstance(region, str) and sm._REGION.match(region)),
                f"region {region!r} does not look like an AWS region name")
        require(record.get("key_env") is None, "a sagemaker endpoint reads AWS credentials from the environment; "
                                               "key_env is not used")
        if record.get("base_url") is not None:
            check_url(record["base_url"], allowed)
    else:
        check_url(record.get("base_url"), allowed)
        require(isinstance(record.get("model"), str) and record["model"].strip()
                and not any(c.isspace() for c in record["model"]),
                "model is the model name the server serves (what it expects in the request's \"model\")")
        check_key_env(record.get("key_env"), record.get("allow_provider_key", False))
    if kind == "sagemaker" and record.get("model") is not None:
        require(isinstance(record["model"], str) and record["model"].strip(), "model must be a model name")
    require(record.get("format", "openai-chat") in FORMATS, f"format must be one of {', '.join(FORMATS)}")
    headers = record.get("headers") or {}
    require(isinstance(headers, dict), "headers must be an object")
    parse_headers([f"{k}={v}" for k, v in headers.items()])
    _check_timeout(record.get("timeout"))
    return record


def make_record(name, base_url=None, model=None, key_env=None, headers=None, timeout=None, fmt="openai-chat",
                kind="openai-chat", sagemaker_endpoint=None, region=None, allow_http=False, now=None,
                allow_provider_key=False) -> dict:
    """A validated record from the add command's values; nothing secret goes in."""
    require(kind in KINDS, f"kind must be one of {', '.join(KINDS)}")
    record = {"name": check_name(name), "kind": kind, "format": fmt, "added_at": now or utc_now_iso()}
    if kind == "sagemaker":
        require(sagemaker_endpoint, "kind='sagemaker' needs sagemaker_endpoint=NAME (or NAME/COMPONENT)")
        require(key_env is None, "a sagemaker endpoint reads AWS credentials from the environment; "
                                 "key_env is not used")
        record["sagemaker"] = {"endpoint": sagemaker_endpoint, "region": region}
        if base_url:
            record["base_url"] = check_url(base_url, allow_http)
        if model:
            record["model"] = model
    else:
        require(sagemaker_endpoint is None and region is None,
                "sagemaker_endpoint and region are for kind='sagemaker'")
        require(base_url, "base_url is required: the server's OpenAI-compatible base URL")
        require(model, "model is required: the model name the server serves")
        record.update(base_url=check_url(base_url, allow_http), model=model,
                      key_env=check_key_env(key_env, allow_provider_key))
        if allow_provider_key:
            record["allow_provider_key"] = True
    if headers:
        record["headers"] = parse_headers([f"{k}={v}" for k, v in headers.items()]) if isinstance(headers, dict) \
            else parse_headers(headers)
    if timeout is not None:
        record["timeout"] = _check_timeout(timeout)
    if allow_http:
        record["allow_http"] = True
    return validate(record, allow_http)


# ---------------------------------------------------------------------------
# Registry actions
# ---------------------------------------------------------------------------


FINGERPRINT_FIELDS = ("kind", "base_url", "model", "sagemaker_endpoint", "region", "key_env")


def fingerprint(record: dict) -> str:
    """What a duel measured and a route was promoted to: where calls go (kind, address, model, SageMaker name and
    region) and which key goes with them. A route keeps it, and Perch will not send a call to the name once the
    record says something else."""
    block = record.get("sagemaker") or {}
    values = {"kind": record.get("kind", "openai-chat"), "base_url": record.get("base_url"),
              "model": record.get("model"), "sagemaker_endpoint": block.get("endpoint"),
              "region": block.get("region"), "key_env": record.get("key_env")}
    text = json.dumps([values[field] for field in FINGERPRINT_FIELDS], separators=(",", ":"))
    return "ep1-" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def routes_using(name: str, state_dir=None, record: dict = None) -> list:
    """The clans whose route (in the routes.json next to the registry) goes to this endpoint: by name, or for a
    sagemaker record, a route written before the registry that names its SageMaker endpoint."""
    from switchit import router
    path = registry_path(state_dir).parent / "routes.json"
    try:
        routes = router.load_routes(path)["routes"]
    except ContractError:
        return []
    target = ((record or {}).get("sagemaker") or {}).get("endpoint")
    return sorted(clan for clan, entry in routes.items() if isinstance(entry, dict) and (
        (entry.get("provider") == "endpoint" and entry.get("model") == name)
        or (target and entry.get("provider") == "sagemaker" and entry.get("model") == target)))


def _refuse_while_routed(name, state_dir, record, action, force):
    used = routes_using(name, state_dir, record)
    if not used:
        return []
    message = (f"endpoint:{name} is the route for {', '.join(repr(c) for c in used)}; {action} it would change "
               "where those calls go without a new duel. Perch stops sending them to it (they fall back to the "
               "client's model) until you duel and promote again")
    require(force, message + ". Pass force=True to do it anyway, or api.demote_route(CATEGORY) first")
    logging.getLogger("switchit.endpoints").warning(message)
    return used


def add(record: dict, state_dir=None, replace: bool = False, force: bool = False) -> Path:
    document = load(state_dir)
    name = record["name"]
    require(replace or name not in document["endpoints"],
            f"an endpoint named {name!r} exists; remove it first or pass replace=True")
    old = document["endpoints"].get(name)
    if old is not None and fingerprint(old) != fingerprint(record):
        _refuse_while_routed(name, state_dir, old, "replacing", force)
    document["endpoints"][name] = record
    return save(document, state_dir)


def remove(name: str, state_dir=None, force: bool = False) -> dict:
    document = load(state_dir)
    require(name in document["endpoints"], f"no endpoint named {name!r} (see api.list_endpoints())")
    _refuse_while_routed(name, state_dir, document["endpoints"][name], "removing", force)
    gone = document["endpoints"].pop(name)
    save(document, state_dir)
    return gone


def get(name: str, state_dir=None) -> dict:
    check_name(name)
    document = load(state_dir)
    record = document["endpoints"].get(name)
    require(record is not None, f"no endpoint named {name!r} in {registry_path(state_dir)}; "
                                f"add it with api.register_endpoint({name!r}, base_url=URL, model=MODEL, "
                                "key_env=ENV_NAME)")
    return validate(record)


def exists(name: str, state_dir=None) -> bool:
    try:
        return name in load(state_dir)["endpoints"]
    except ContractError:
        return False


def split_spec(spec: str):
    """`endpoint:NAME` to NAME; None for anything else."""
    if isinstance(spec, str) and spec.startswith(PREFIX):
        return check_name(spec[len(PREFIX):])
    return None


def key_status(record: dict) -> str:
    """'set', 'not set' or 'not needed'; never the value."""
    if record.get("kind") == "sagemaker":
        have = os.environ.get("AWS_ACCESS_KEY_ID") and os.environ.get("AWS_SECRET_ACCESS_KEY")
        return "set" if have else "not set"
    name = record.get("key_env")
    if not name:
        return "not needed"
    return "set" if os.environ.get(name) else "not set"


def describe(record: dict) -> dict:
    """What a record says, safe to print or store: no secret is ever in it."""
    shown = {"endpoint": record["name"], "kind": record.get("kind", "openai-chat"),
             "format": record.get("format", "openai-chat")}
    if record.get("kind") == "sagemaker":
        shown["sagemaker_endpoint"] = record["sagemaker"]["endpoint"]
        if record["sagemaker"].get("region"):
            shown["region"] = record["sagemaker"]["region"]
    for key in ("base_url", "model", "key_env", "timeout"):
        if record.get(key) is not None:
            shown[key] = record[key]
    shown["fingerprint"] = fingerprint(record)
    return shown


# ---------------------------------------------------------------------------
# The adapter
# ---------------------------------------------------------------------------

CAPABILITIES = {"tool_calling": None, "structured_output": None, "streaming": False, "caching": None,
                "max_context_tokens": None,
                "notes": "A model you serve yourself: what it supports depends on the server and the model. "
                         "Tool calling is unknown until a duel shows it."}


class EndpointAdapter(providers.OpenAICompatibleAdapter):
    """OpenAI chat completions at a registered endpoint; the key is read from its env var at each call."""

    name = "endpoint"
    kind = "live"
    remote = True

    def __init__(self, record: dict, remote: bool = False, timeout=None):
        validate(record)
        super().__init__(model=record["model"], api_key=None, base_url=record["base_url"],
                         timeout=timeout or record.get("timeout") or providers.DEFAULT_TIMEOUT_SECONDS,
                         remote=remote, label=f"{PREFIX}{record['name']}", api_key_required=False)
        self.endpoint = record["name"]
        self.key_env = record.get("key_env")
        self.extra_headers = dict(record.get("headers") or {})

    def __repr__(self) -> str:
        return f"EndpointAdapter(endpoint={self.endpoint!r}, model={self.model!r}, remote={self.remote})"

    def capabilities(self) -> dict:
        return dict(CAPABILITIES)

    def _require_remote(self):
        if not self.remote:
            raise providers.RemoteDisabledError(
                f"'{self.label}' is a live endpoint. It is disabled by default; pass remote=True to send "
                "data to it.")
        if self.key_env and not os.environ.get(self.key_env):
            raise providers.ProviderError(
                f"Missing key for '{self.label}': set {self.key_env} in the environment "
                "(keys are never accepted on the command line or stored).")

    def _headers(self) -> dict:
        headers = {**self.extra_headers, "Content-Type": "application/json", "User-Agent": providers.USER_AGENT}
        if self.key_env:
            key = os.environ.get(self.key_env)
            if key:
                headers["Authorization"] = f"Bearer {key}"
        return headers

    def _post(self, payload: dict) -> dict:
        self._require_remote()
        return providers.post_json(f"{self.base_url}/chat/completions", payload, headers=self._headers(),
                                   timeout=self.timeout)

    def replay(self, request: dict, case: dict | None = None) -> dict:
        """As the OpenAI adapter, and `temperature` and `seed` are sent when the request carries them."""
        self._require_remote()
        request = request or {}
        payload = {"model": self.model, "messages": providers.to_openai_messages(request.get("messages") or [])}
        limit = providers._output_limit(request)
        if limit:
            payload["max_tokens"] = limit
        for key in ("temperature", "seed"):
            value = request.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                payload[key] = value
        tools = request.get("tools") or []
        if tools:
            payload["tools"] = providers.to_openai_tools(tools)
            payload["tool_choice"] = "auto"
        started = time.monotonic()
        try:
            body = self._post(payload)
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, http.client.HTTPException,
                providers.ProviderError) as error:
            if isinstance(error, providers.RemoteDisabledError):
                raise
            return self._error_result(error, started)
        return self.parse_response(body, int((time.monotonic() - started) * 1000))

    def invoke_chat(self, body: dict) -> dict:
        """Send an OpenAI chat body (its model replaced by the endpoint's) and return the answer; failures raise."""
        payload = {key: value for key, value in (body or {}).items() if key not in ("model", "stream", "stream_options")}
        answer = self._post({**payload, "model": self.model})
        if not isinstance(answer, dict) or not answer.get("choices"):
            raise providers.ProviderError("the endpoint's answer held no choices")
        return answer


def build(name: str, remote: bool = False, state_dir=None, timeout=None):
    """The adapter for a registered endpoint: OpenAI-compatible, or the SageMaker one for `kind="sagemaker"`."""
    record = get(name, state_dir)
    if record.get("kind") == "sagemaker":
        from switchit.sagemaker_adapter import SageMakerAdapter
        block = record["sagemaker"]
        adapter = SageMakerAdapter(model=block["endpoint"], region=block.get("region"), base_url=record.get("base_url"),
                                   timeout=timeout or record.get("timeout") or providers.DEFAULT_TIMEOUT_SECONDS,
                                   remote=remote, payload_model=record.get("model"))
        adapter.endpoint = name
    else:
        adapter = EndpointAdapter(record, remote=remote, timeout=timeout)
    adapter.endpoint_fingerprint = fingerprint(record)
    return adapter


def find_sagemaker(target: str, state_dir=None):
    """A registered sagemaker endpoint whose SageMaker name is `target`, for routes written before the registry."""
    try:
        records = load(state_dir)["endpoints"].values()
    except ContractError:
        return None
    return next((r for r in records if r.get("kind") == "sagemaker"
                 and (r.get("sagemaker") or {}).get("endpoint") == target), None)


# ---------------------------------------------------------------------------
# check
# ---------------------------------------------------------------------------

PROBE = {"messages": [{"role": "user", "content": "Reply with the single word: ok"}], "max_tokens": 5, "temperature": 0}


def check(name: str, state_dir=None, remote: bool = False, timeout=None) -> dict:
    """Offline: the record is valid and its key is set. With `remote`: one tiny made-up request, status and
    latency only (the reply is never printed or kept)."""
    record = get(name, state_dir)
    report = {**describe(record), "valid": True, "key": key_status(record), "remote": bool(remote)}
    report["ok"] = report["key"] != "not set"
    if not remote:
        return report
    adapter = build(name, remote=True, state_dir=state_dir, timeout=timeout or 30)
    started = time.monotonic()
    try:
        adapter.invoke_chat(dict(PROBE))
        report.update(status="ok", http_status=200)
    except urllib.error.HTTPError as error:
        report.update(status="failed", http_status=error.code, error=f"HTTPError {error.code}")
    except Exception as error:  # what failed, never what was sent or any secret
        report.update(status="failed", error=type(error).__name__)
    report["latency_ms"] = int((time.monotonic() - started) * 1000)
    report["ok"] = report["status"] == "ok"
    return report
