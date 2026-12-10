"""Hosted models on your own SageMaker: the ``sagemaker`` provider, signed with SigV4 in the standard library.

``sagemaker:ENDPOINT`` calls ``InvokeEndpoint`` on an endpoint you deployed (see ``switchit.hideout``) with
an OpenAI chat-completions JSON body, which is what an LMI or vLLM container serves. To reach one LoRA
adapter served as an inference component, write ``sagemaker:ENDPOINT/COMPONENT``.

Rules, the same as every live adapter here:

- Nothing is contacted unless the adapter was built with ``remote=True``.
- Credentials come only from ``AWS_ACCESS_KEY_ID``, ``AWS_SECRET_ACCESS_KEY`` and (optionally)
  ``AWS_SESSION_TOKEN``, or from values passed explicitly when the adapter is built. They are never
  written to a file, a log, an error message, ``repr`` or ``providers.adapter_spec``.
- The region comes from the constructor or ``AWS_REGION`` / ``AWS_DEFAULT_REGION``; there is no default,
  so a call never goes to a region nobody chose.

The wire format against a real endpoint (the body a container accepts, the component header) has not been
checked against live AWS. The signing is checked against AWS's published SigV4 examples in the tests.
"""

from __future__ import annotations

import datetime
import hashlib
import hmac
import json
import os
import re
import urllib.parse
import urllib.request

from switchit import providers
from switchit.providers import OpenAICompatibleAdapter, ProviderError

SERVICE = "sagemaker"
ALGORITHM = "AWS4-HMAC-SHA256"
COMPONENT_HEADER = "X-Amzn-SageMaker-Inference-Component"
_REGION = re.compile(r"^[a-z]{2}(-[a-z0-9]+)+-\d$")
_ENDPOINT = re.compile(r"^[A-Za-z0-9](-*[A-Za-z0-9]){0,62}$")


# ---------------------------------------------------------------------------
# SigV4
# ---------------------------------------------------------------------------


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _hmac(key: bytes, message: str) -> bytes:
    return hmac.new(key, message.encode("utf-8"), hashlib.sha256).digest()


def signing_key(secret_access_key: str, date: str, region: str, service: str) -> bytes:
    """The derived key for one day, region and service (``date`` is YYYYMMDD)."""
    key = _hmac(("AWS4" + secret_access_key).encode("utf-8"), date)
    for part in (region, service, "aws4_request"):
        key = _hmac(key, part)
    return key


def _quote(value: str) -> str:
    return urllib.parse.quote(value, safe="-_.~")


def canonical_query(query: str) -> str:
    """Query parameters encoded and sorted by name, then value."""
    pairs = urllib.parse.parse_qsl(query, keep_blank_values=True)
    return "&".join(f"{_quote(name)}={_quote(value)}" for name, value in sorted(pairs))


def canonical_request(method: str, path: str, query: str, headers: dict, payload: bytes):
    """The canonical request and its signed-header list.

    ``path`` is the path as sent. SageMaker is not S3, so each segment is encoded once more."""
    lowered = {name.lower(): " ".join(str(value).split()) for name, value in headers.items()}
    names = sorted(lowered)
    block = "".join(f"{name}:{lowered[name]}\n" for name in names)
    signed = ";".join(names)
    canonical_path = urllib.parse.quote(path or "/", safe="/-_.~")
    text = "\n".join([method.upper(), canonical_path, canonical_query(query), block, signed, _sha256_hex(payload)])
    return text, signed


def sign_request(method: str, url: str, headers: dict, payload: bytes, *, access_key_id: str,
                 secret_access_key: str, session_token: str = None, region: str, service: str,
                 amz_date: str) -> dict:
    """Headers to send: the given ones, Host, X-Amz-Date, the session token if any, and Authorization.

    ``amz_date`` is ``YYYYMMDDTHHMMSSZ``. The caller's header names are kept as written."""
    parts = urllib.parse.urlsplit(url)
    signed_headers = dict(headers)
    signed_headers["Host"] = parts.netloc
    signed_headers["X-Amz-Date"] = amz_date
    if session_token:
        signed_headers["X-Amz-Security-Token"] = session_token
    text, signed = canonical_request(method, parts.path, parts.query, signed_headers, payload)
    day = amz_date[:8]
    scope = f"{day}/{region}/{service}/aws4_request"
    to_sign = "\n".join([ALGORITHM, amz_date, scope, _sha256_hex(text.encode("utf-8"))])
    signature = hmac.new(signing_key(secret_access_key, day, region, service),
                         to_sign.encode("utf-8"), hashlib.sha256).hexdigest()
    signed_headers["Authorization"] = (
        f"{ALGORITHM} Credential={access_key_id}/{scope}, SignedHeaders={signed}, Signature={signature}")
    return signed_headers


def _amz_date(now: datetime.datetime = None) -> str:
    return (now or datetime.datetime.now(datetime.timezone.utc)).strftime("%Y%m%dT%H%M%SZ")


# ---------------------------------------------------------------------------
# The adapter
# ---------------------------------------------------------------------------


def split_target(model: str) -> tuple:
    """``ENDPOINT`` or ``ENDPOINT/COMPONENT`` into (endpoint, component or None)."""
    endpoint, _, component = (model or "").partition("/")
    return endpoint, component or None


def region_from_env() -> str:
    return os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or ""


class SageMakerAdapter(OpenAICompatibleAdapter):
    """Chat completions against a SageMaker endpoint you host, through ``InvokeEndpoint``.

    ``model`` is the endpoint name, or ``ENDPOINT/COMPONENT`` for one inference component.
    ``base_url`` replaces ``https://runtime.sagemaker.REGION.amazonaws.com`` (tests point it at localhost).
    ``payload_model`` is sent as the body's ``model`` when set; by default the body names no model, because
    the endpoint serves one.
    """

    name = "sagemaker"
    kind = "live"
    remote = True

    def __init__(self, model: str, region: str = None, base_url: str = None,
                 timeout: int = providers.DEFAULT_TIMEOUT_SECONDS, remote: bool = False,
                 access_key_id: str = None, secret_access_key: str = None, session_token: str = None,
                 payload_model: str = None, clock=None):
        super().__init__(model=model, api_key=None, base_url=base_url or "http://unset.invalid", timeout=timeout,
                         remote=remote, label="sagemaker", api_key_required=False)
        self._base_url_override = (base_url or "").rstrip("/") or None
        self.region = region or None
        self.payload_model = payload_model
        self._access_key_id = access_key_id
        self._secret_access_key = secret_access_key
        self._session_token = session_token
        self._clock = clock

    def __repr__(self) -> str:
        return f"SageMakerAdapter(model={self.model!r}, region={self.region!r}, remote={self.remote})"

    def capabilities(self) -> dict:
        return {
            "tool_calling": None,
            "structured_output": None,
            "streaming": False,
            "caching": None,
            "max_context_tokens": None,
            "notes": (
                "A model you host yourself: what it supports depends on the container and the model you "
                "deployed. Tool calling and structured output are unknown until a duel shows them."
            ),
        }

    # -- configuration -----------------------------------------------------

    def _credentials(self) -> tuple:
        env = os.environ
        key = self._access_key_id or env.get("AWS_ACCESS_KEY_ID")
        secret = self._secret_access_key or env.get("AWS_SECRET_ACCESS_KEY")
        token = self._session_token or env.get("AWS_SESSION_TOKEN") or None
        return key, secret, token

    def _resolved_region(self) -> str:
        region = self.region or region_from_env()
        if not region:
            raise ProviderError("The sagemaker adapter needs a region: set AWS_REGION (or AWS_DEFAULT_REGION).")
        if not _REGION.match(region):
            raise ProviderError(f"The region {region!r} does not look like an AWS region name.")
        return region

    def _require_remote(self):
        if not self.remote:
            raise providers.RemoteDisabledError(
                "The 'sagemaker' adapter is a live provider. It is disabled by default; "
                "re-run with --remote to enable data transfer to your SageMaker endpoint.")
        key, secret, _ = self._credentials()
        if not key or not secret:
            raise ProviderError(
                "Missing AWS credentials for 'sagemaker'. Set AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY "
                "(and AWS_SESSION_TOKEN for temporary credentials) in the environment; "
                "they are never accepted on the command line.")

    def url(self) -> str:
        endpoint, _ = split_target(self.model)
        if not _ENDPOINT.match(endpoint):
            raise ProviderError(f"{endpoint!r} is not a SageMaker endpoint name (letters, digits and hyphens).")
        base = self._base_url_override or f"https://runtime.sagemaker.{self._resolved_region()}.amazonaws.com"
        return f"{base}/endpoints/{endpoint}/invocations"

    # -- the call ------------------------------------------------------------

    def _payload(self, payload: dict) -> dict:
        body = dict(payload)
        body.pop("model", None)
        if self.payload_model:
            body["model"] = self.payload_model
        return body

    def _post(self, payload: dict) -> dict:
        self._require_remote()
        key, secret, token = self._credentials()
        data = json.dumps(self._payload(payload)).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "application/json", "User-Agent": providers.USER_AGENT}
        _, component = split_target(self.model)
        if component:
            headers[COMPONENT_HEADER] = component
        url = self.url()
        # A base_url override is for a local fake; with no region named it is signed for us-east-1.
        region = self._resolved_region() if not self._base_url_override else (
            self.region or region_from_env() or "us-east-1")
        signed = sign_request("POST", url, headers, data, access_key_id=key, secret_access_key=secret,
                              session_token=token, region=region, service=SERVICE,
                              amz_date=_amz_date(self._clock() if self._clock else None))
        signed.pop("Host", None)  # urllib sets it from the URL; the signed value is the same
        request = urllib.request.Request(url, data=data, headers=signed, method="POST")
        with providers.open_no_redirect(request, self.timeout) as response:  # signed: never follow a redirect
            raw = response.read().decode("utf-8", "replace")
        try:
            return json.loads(raw)
        except ValueError as error:
            raise ProviderError(f"sagemaker returned a non-JSON answer: {raw[:200]}") from error

    def invoke_chat(self, body: dict) -> dict:
        """Send an OpenAI chat body and return the endpoint's chat answer; any failure raises.

        Perch uses this to answer a client's call from the hosted model."""
        answer = self._post(body)
        if not isinstance(answer, dict) or not answer.get("choices"):
            raise ProviderError("the endpoint's answer held no choices")
        return answer
