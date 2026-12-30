import json
from dataclasses import replace

import httpx
import pytest

from docsentry.llm import LLMError, OpenAICompatibleLLM, _extract_json
from docsentry.verify.external import ExternalVerifier


# ---------------------------------------------------------------- external verification
def verifier(settings, handler):
    return ExternalVerifier(settings, client=httpx.Client(transport=httpx.MockTransport(handler)), live=True)


def test_format_checks_offline(settings):
    v = ExternalVerifier(settings, live=False)
    assert v.check_pincode("411001").passed is True
    assert v.check_pincode("011001").passed is False
    assert v.check_ifsc("HDFC0000001").passed is True
    assert v.check_ifsc("HDFC1000240").passed is False
    assert v.check_ifsc(None).passed is None


def test_live_pincode_lookup(settings):
    def handler(req):
        if req.url.path.endswith("411001"):
            return httpx.Response(200, json=[{"Status": "Success", "PostOffice": [{"District": "Pune", "State": "Maharashtra"}]}])
        return httpx.Response(200, json=[{"Status": "Error", "PostOffice": None}])

    v = verifier(settings, handler)
    assert v.check_pincode("411001").passed is True
    assert v.check_pincode("411999").passed is False


def test_live_ifsc_404_and_outage(settings):
    v = verifier(settings, lambda req: httpx.Response(404))
    assert v.check_ifsc("ABCD0123456").passed is False

    def down(req):
        raise httpx.ConnectTimeout("timeout")

    v = verifier(settings, down)
    assert v.check_ifsc("ABCD0123456").passed is None  # outage -> "could not verify", never auto-fail


# ---------------------------------------------------------------- LLM client
def test_extract_json_variants():
    assert _extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert _extract_json('Sure! {"a": {"b": 2}} hope this helps') == {"a": {"b": 2}}


def llm(settings, handler, tmp_path, **kw):
    s = replace(settings, llm_api_key="k", llm_max_retries=2, cache_dir=tmp_path, **kw)
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return OpenAICompatibleLLM(s, client=client)


def ok(content, usage=(10, 5)):
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}],
                                     "usage": {"prompt_tokens": usage[0], "completion_tokens": usage[1]}})


def test_retries_on_429_then_succeeds(settings, tmp_path, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    calls = []

    def handler(req):
        calls.append(1)
        return httpx.Response(429, headers={"retry-after": "0"}) if len(calls) == 1 else ok('{"x": 1}')

    assert llm(settings, handler, tmp_path, llm_cache=False).complete_json("s", "u") == {"x": 1}
    assert len(calls) == 2


def test_drops_response_format_when_unsupported(settings, tmp_path):
    seen = []

    def handler(req):
        body = json.loads(req.content)
        seen.append("response_format" in body)
        if "response_format" in body:
            return httpx.Response(400, text="response_format is not supported for this model")
        return ok('{"x": 2}')

    assert llm(settings, handler, tmp_path, llm_cache=False).complete_json("s", "u") == {"x": 2}
    assert seen == [True, False]


def test_malformed_json_gets_one_repair_attempt(settings, tmp_path):
    replies = iter(["not json at all", '{"fixed": true}'])
    assert llm(settings, lambda r: ok(next(replies)), tmp_path, llm_cache=False).complete_json("s", "u") == {"fixed": True}


def test_cache_avoids_second_call(settings, tmp_path):
    calls = []

    def handler(req):
        calls.append(1)
        return ok('{"x": 3}')

    client = llm(settings, handler, tmp_path, llm_cache=True)
    client.complete_json("s", "same")
    client.complete_json("s", "same")
    assert len(calls) == 1


def test_http_error_raises(settings, tmp_path):
    with pytest.raises(LLMError):
        llm(settings, lambda r: httpx.Response(401, text="bad key"), tmp_path, llm_cache=False).complete_json("s", "u")
