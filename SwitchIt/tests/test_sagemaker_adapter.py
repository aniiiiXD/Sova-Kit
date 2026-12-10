"""The sagemaker provider: SigV4 signing checked against AWS's published examples, and the adapter
against a fake endpoint on localhost. No AWS call is made and no real credential is used.

Values marked "AWS published" below are the ones AWS prints in its Signature Version 4 documentation and
test suite for the example credentials AKIDEXAMPLE / wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY, which are
public and belong to no account. Everything else is computed here, in this file, by code that does not
share anything with the module under test."""

import datetime
import hashlib
import hmac
import json
import os
import re
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

from switchit import providers, sagemaker_adapter as sm, trial

ACCESS = "AKIDEXAMPLE"
SECRET = "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY"
TOKEN = "FwoGZXIvYXdzEXAMPLETOKENsession"
MOMENT = datetime.datetime(2015, 8, 30, 12, 36, 0, tzinfo=datetime.timezone.utc)
CHAT = {"id": "cmpl-1", "model": "hosted-model",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "hello from the hideout"}}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 4}}


def _hm(key, text):
    return hmac.new(key, text.encode(), hashlib.sha256).digest()


def independent_signature(secret, method, path, headers, body, region, service, amz_date):
    """SigV4 written out step by step from AWS's description, for checking the module. Header names lower-case."""
    names = sorted(headers)
    canonical = "\n".join([method, path, "", "".join(f"{n}:{headers[n].strip()}\n" for n in names),
                           ";".join(names), hashlib.sha256(body).hexdigest()])
    scope = f"{amz_date[:8]}/{region}/{service}/aws4_request"
    to_sign = "\n".join(["AWS4-HMAC-SHA256", amz_date, scope, hashlib.sha256(canonical.encode()).hexdigest()])
    key = _hm(("AWS4" + secret).encode(), amz_date[:8])
    for part in (region, service, "aws4_request"):
        key = _hm(key, part)
    return hmac.new(key, to_sign.encode(), hashlib.sha256).hexdigest()


class SigningTests(unittest.TestCase):
    def test_the_derived_key_matches_the_one_aws_publishes(self):
        # AWS published: kSigning for 20150830 / us-east-1 / iam, in "Derive a signing key".
        self.assertEqual(sm.signing_key(SECRET, "20150830", "us-east-1", "iam").hex(),
                         "c4afb1cc5771d871763a393e44b703571b55cc28424d1a5e86da6ed3c154a4b9")

    def test_get_vanilla_from_the_aws_test_suite(self):
        # AWS published (aws-sig-v4-test-suite, get-vanilla): canonical-request hash and final signature.
        text, signed = sm.canonical_request("GET", "/", "", {"Host": "example.amazonaws.com", "X-Amz-Date": "20150830T123600Z"}, b"")
        self.assertEqual(signed, "host;x-amz-date")
        self.assertEqual(hashlib.sha256(text.encode()).hexdigest(),
                         "bb579772317eb040ac9ed261061d46c1f17a8133879d6129b6e1c25292927e63")
        headers = sm.sign_request("GET", "https://example.amazonaws.com/", {}, b"", access_key_id=ACCESS,
                                  secret_access_key=SECRET, region="us-east-1", service="service",
                                  amz_date="20150830T123600Z")
        self.assertEqual(headers["Authorization"],
                         "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, "
                         "SignedHeaders=host;x-amz-date, "
                         "Signature=5fa00fa31553b73ebf1942676e86291e8372ff2a2260956d9b8aae1d763fbf31")

    def test_the_iam_list_users_example_from_the_aws_docs(self):
        # AWS published: the "Examples of how to derive a signing key" request and its signature.
        headers = sm.sign_request("GET", "https://iam.amazonaws.com/?Action=ListUsers&Version=2010-05-08",
                                  {"Content-Type": "application/x-www-form-urlencoded; charset=utf-8"}, b"",
                                  access_key_id=ACCESS, secret_access_key=SECRET, region="us-east-1",
                                  service="iam", amz_date="20150830T123600Z")
        self.assertTrue(headers["Authorization"].endswith(
            "Signature=5d672d79c15b13162d9279b0855cfba6789a8edb4c82c400e06b5924a6f2b5d7"))
        self.assertIn("SignedHeaders=content-type;host;x-amz-date,", headers["Authorization"])

    def test_a_sagemaker_post_matches_an_independent_computation(self):
        body = b'{"messages": [{"role": "user", "content": "hi"}]}'
        sent = sm.sign_request("POST", "https://runtime.sagemaker.us-west-2.amazonaws.com/endpoints/my-endpoint/invocations",
                               {"Content-Type": "application/json", "X-Amzn-SageMaker-Inference-Component": "adapter-1"},
                               body, access_key_id=ACCESS, secret_access_key=SECRET, session_token=TOKEN,
                               region="us-west-2", service="sagemaker", amz_date="20150830T123600Z")
        expected = independent_signature(
            SECRET, "POST", "/endpoints/my-endpoint/invocations",
            {"content-type": "application/json", "host": "runtime.sagemaker.us-west-2.amazonaws.com",
             "x-amz-date": "20150830T123600Z", "x-amz-security-token": TOKEN,
             "x-amzn-sagemaker-inference-component": "adapter-1"},
            body, "us-west-2", "sagemaker", "20150830T123600Z")
        self.assertIn(f"Signature={expected}", sent["Authorization"])
        self.assertEqual(sent["X-Amz-Security-Token"], TOKEN)
        self.assertIn("SignedHeaders=content-type;host;x-amz-date;x-amz-security-token;x-amzn-sagemaker-inference-component,",
                      sent["Authorization"])

    def test_a_changed_body_or_key_changes_the_signature(self):
        def sign(body, secret=SECRET):
            return sm.sign_request("POST", "https://runtime.sagemaker.us-east-1.amazonaws.com/endpoints/e/invocations", {},
                                   body, access_key_id=ACCESS, secret_access_key=secret, region="us-east-1",
                                   service="sagemaker", amz_date="20150830T123600Z")["Authorization"]
        self.assertEqual(sign(b"{}"), sign(b"{}"))
        self.assertNotEqual(sign(b"{}"), sign(b'{"a": 1}'))
        self.assertNotEqual(sign(b"{}"), sign(b"{}", secret="another-secret"))


class FakeEndpoint(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    seen = []
    answer = (200, CHAT)

    def log_message(self, *args):
        pass

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        FakeEndpoint.seen.append({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()},
                                  "raw": raw, "body": json.loads(raw)})
        status, payload = FakeEndpoint.answer
        data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class AdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeEndpoint)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        FakeEndpoint.seen = []
        FakeEndpoint.answer = (200, CHAT)
        env = mock.patch.dict(os.environ, {}, clear=False)
        env.start()
        self.addCleanup(env.stop)
        for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_REGION", "AWS_DEFAULT_REGION"):
            os.environ.pop(name, None)

    def adapter(self, model="my-endpoint", **kw):
        kw.setdefault("access_key_id", ACCESS)
        kw.setdefault("secret_access_key", SECRET)
        kw.setdefault("region", "us-east-1")
        return sm.SageMakerAdapter(model=model, base_url=self.url, remote=True, clock=lambda: MOMENT, **kw)

    REQUEST = {"messages": [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}],
               "tools": [{"name": "lookup", "description": "find", "parameters": {"type": "object", "properties": {}}}]}

    def test_a_call_is_signed_and_the_server_can_check_the_signature(self):
        result = self.adapter(session_token=TOKEN).replay(self.REQUEST)
        self.assertIsNone(result["error"])
        self.assertEqual((result["text"], result["adapter"], result["finish_reason"]), ("hello from the hideout", "sagemaker", "stop"))
        self.assertEqual(result["usage"]["input_tokens"], 11)
        [seen] = FakeEndpoint.seen
        self.assertEqual(seen["path"], "/endpoints/my-endpoint/invocations")
        headers = seen["headers"]
        self.assertEqual(headers["x-amz-date"], "20150830T123600Z")
        self.assertEqual(headers["x-amz-security-token"], TOKEN)
        auth = headers["authorization"]
        signed = re.search(r"SignedHeaders=([^,]+),", auth).group(1).split(";")
        self.assertEqual(signed, sorted(signed))
        for name in ("host", "x-amz-date", "x-amz-security-token", "content-type"):
            self.assertIn(name, signed)
        expected = independent_signature(SECRET, "POST", seen["path"], {name: headers[name] for name in signed},
                                         seen["raw"], "us-east-1", "sagemaker", "20150830T123600Z")
        self.assertTrue(auth.endswith(f"Signature={expected}"), auth)
        self.assertIn(f"Credential={ACCESS}/20150830/us-east-1/sagemaker/aws4_request", auth)

    def test_the_body_is_openai_chat_json_and_names_no_model_unless_asked(self):
        self.adapter().replay(self.REQUEST)
        body = FakeEndpoint.seen[-1]["body"]
        self.assertNotIn("model", body)
        self.assertEqual(body["messages"][1], {"role": "user", "content": "hi"})
        self.assertEqual(body["tools"][0]["function"]["name"], "lookup")
        self.adapter(payload_model="Qwen/Qwen2.5-1.5B-Instruct").replay(self.REQUEST)
        self.assertEqual(FakeEndpoint.seen[-1]["body"]["model"], "Qwen/Qwen2.5-1.5B-Instruct")

    def test_an_inference_component_is_named_in_a_signed_header(self):
        self.adapter(model="my-endpoint/my-adapter").replay(self.REQUEST)
        seen = FakeEndpoint.seen[-1]
        self.assertEqual(seen["path"], "/endpoints/my-endpoint/invocations")
        self.assertEqual(seen["headers"]["x-amzn-sagemaker-inference-component"], "my-adapter")
        self.assertIn("x-amzn-sagemaker-inference-component", seen["headers"]["authorization"])

    def test_tool_calls_come_back_as_proposals(self):
        FakeEndpoint.answer = (200, {"choices": [{"finish_reason": "tool_calls", "message": {"content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": "{\"order\": 7}"}}]}}]})
        result = self.adapter().replay(self.REQUEST)
        self.assertEqual(result["tool_calls"], [{"name": "lookup", "arguments": {"order": 7}}])

    def test_credentials_come_from_the_environment_when_not_given(self):
        os.environ.update({"AWS_ACCESS_KEY_ID": ACCESS, "AWS_SECRET_ACCESS_KEY": SECRET,
                           "AWS_SESSION_TOKEN": TOKEN, "AWS_REGION": "eu-west-1"})
        adapter = sm.SageMakerAdapter(model="my-endpoint", base_url=self.url, remote=True, clock=lambda: MOMENT)
        self.assertIsNone(adapter.replay(self.REQUEST)["error"])
        auth = FakeEndpoint.seen[-1]["headers"]["authorization"]
        self.assertIn("20150830/eu-west-1/sagemaker/aws4_request", auth)
        self.assertEqual(FakeEndpoint.seen[-1]["headers"]["x-amz-security-token"], TOKEN)

    def test_it_will_not_run_without_remote(self):
        adapter = sm.SageMakerAdapter(model="my-endpoint", base_url=self.url, access_key_id=ACCESS,
                                      secret_access_key=SECRET, region="us-east-1")
        with self.assertRaises(providers.RemoteDisabledError):
            adapter.replay(self.REQUEST)
        self.assertEqual(FakeEndpoint.seen, [])

    def test_missing_credentials_name_the_variables_and_contact_nothing(self):
        adapter = sm.SageMakerAdapter(model="my-endpoint", base_url=self.url, remote=True, region="us-east-1")
        with self.assertRaises(providers.ProviderError) as caught:
            adapter.replay(self.REQUEST)
        self.assertIn("AWS_ACCESS_KEY_ID", str(caught.exception))
        self.assertEqual(FakeEndpoint.seen, [])

    def test_a_real_url_needs_a_region_and_never_defaults_one(self):
        adapter = sm.SageMakerAdapter(model="my-endpoint", remote=True, access_key_id=ACCESS, secret_access_key=SECRET)
        with self.assertRaises(providers.ProviderError) as caught:
            adapter.replay(self.REQUEST)
        self.assertIn("region", str(caught.exception))
        adapter = sm.SageMakerAdapter(model="my-endpoint", remote=True, region="ap-south-1")
        os.environ.update({"AWS_ACCESS_KEY_ID": ACCESS, "AWS_SECRET_ACCESS_KEY": SECRET})
        self.assertEqual(adapter.url(), "https://runtime.sagemaker.ap-south-1.amazonaws.com/endpoints/my-endpoint/invocations")

    def test_a_bad_endpoint_name_is_refused_before_any_call(self):
        with self.assertRaises(providers.ProviderError):
            self.adapter(model="../other/x y").replay(self.REQUEST)
        self.assertEqual(FakeEndpoint.seen, [])

    def test_an_endpoint_failure_is_an_error_result_without_secrets(self):
        FakeEndpoint.answer = (500, {"message": "ModelError: the container crashed"})
        result = self.adapter(session_token=TOKEN).replay(self.REQUEST)
        self.assertIn("HTTP 500", result["error"])
        self.assertEqual(result["text"], "")
        self.assertNotIn(SECRET, json.dumps(result))
        self.assertNotIn(TOKEN, json.dumps(result))
        FakeEndpoint.answer = (200, b"not json")
        with self.assertRaises(providers.ProviderError):
            self.adapter().replay(self.REQUEST)

    def test_credentials_are_never_in_the_spec_the_repr_or_the_candidate(self):
        adapter = self.adapter(session_token=TOKEN)
        shown = repr(adapter) + json.dumps(providers.adapter_spec("sagemaker", {
            "model": "my-endpoint", "region": "us-east-1", "access_key_id": ACCESS, "secret_access_key": SECRET,
            "session_token": TOKEN}))
        for secret in (SECRET, TOKEN, ACCESS):
            self.assertNotIn(secret, shown)
        self.assertEqual(providers.adapter_spec("sagemaker", {"model": "my-endpoint", "secret_access_key": SECRET}),
                         {"kind": "sagemaker", "model": "my-endpoint"})

    def test_build_adapter_registers_the_provider(self):
        self.assertIn("sagemaker", providers.LIVE_ADAPTERS)
        built = providers.build_adapter("sagemaker", {"model": "my-endpoint", "region": "us-east-1"}, remote=True)
        self.assertIsInstance(built, sm.SageMakerAdapter)
        self.assertTrue(built.remote)
        self.assertFalse(providers.build_adapter("sagemaker", {"model": "e"}, remote=False).remote)
        with self.assertRaises(providers.ProviderError) as caught:
            providers.build_adapter("nope", {})
        self.assertIn("sagemaker", str(caught.exception))

    def test_sagemaker_endpoint_is_a_duel_student(self):
        parsed = trial.parse_candidate("sagemaker:my-endpoint")
        self.assertEqual((parsed["provider"], parsed["model"]), ("sagemaker", "my-endpoint"))
        with self.assertRaises(providers.ProviderError):  # live, so refused without remote
            trial.build_candidate("sagemaker:my-endpoint")
        os.environ.update({"AWS_ACCESS_KEY_ID": ACCESS, "AWS_SECRET_ACCESS_KEY": SECRET, "AWS_REGION": "us-east-1"})
        candidate = trial.build_candidate("sagemaker:my-endpoint", remote=True, base_url=self.url)
        self.assertEqual(candidate["spec"], {"kind": "sagemaker", "model": "my-endpoint", "base_url": self.url})
        self.assertNotIn(SECRET, json.dumps(candidate["spec"]))
        result = candidate["adapter"].replay(self.REQUEST)
        self.assertEqual(result["text"], "hello from the hideout")
        self.assertEqual(FakeEndpoint.seen[-1]["path"], "/endpoints/my-endpoint/invocations")


if __name__ == "__main__":
    unittest.main()
