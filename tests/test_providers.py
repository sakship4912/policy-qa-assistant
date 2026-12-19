"""Provider adapters, tested without network: errors map to the right type."""

import json
from types import SimpleNamespace

import httpx
import pytest
from google.genai import errors

from policy_qa.llm import GeminiProvider, LLMError, OpenAICompatProvider, RetryableLLMError
from policy_qa.tools import GET_PREMIUM_SCHEMA


def compat(handler):
    client = httpx.Client(base_url="https://x.test/v1", transport=httpx.MockTransport(handler))
    return OpenAICompatProvider("k", "https://x.test/v1", "m", client=client)


def test_compat_text_and_usage():
    def handler(req):
        body = json.loads(req.content)
        assert body["response_format"] == {"type": "json_object"}
        return httpx.Response(200, json={
            "choices": [{"message": {"content": '{"answer": "x"}'}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 3}})
    r = compat(handler).generate("sys", "q", json_mode=True)
    assert r.text == '{"answer": "x"}' and (r.input_tokens, r.output_tokens) == (12, 3)


def test_compat_tool_call():
    def handler(req):
        assert json.loads(req.content)["tools"][0]["function"]["name"] == "get_premium"
        return httpx.Response(200, json={"choices": [{"message": {"tool_calls": [{"function": {
            "name": "get_premium", "arguments": '{"policy_type": "health", "age": 30}'}}]}}]})
    r = compat(handler).generate("sys", "q", tools=[GET_PREMIUM_SCHEMA])
    assert r.tool_call.name == "get_premium" and r.tool_call.args["age"] == 30


@pytest.mark.parametrize("status, exc", [(429, RetryableLLMError), (503, RetryableLLMError),
                                         (401, LLMError)])
def test_compat_status_mapping(status, exc):
    p = compat(lambda req: httpx.Response(status, text="err"))
    with pytest.raises(exc) as info:
        p.generate("sys", "q")
    assert (exc is LLMError) == (not isinstance(info.value, RetryableLLMError))


def test_compat_timeout_is_retryable():
    def handler(req):
        raise httpx.ReadTimeout("slow")
    with pytest.raises(RetryableLLMError):
        compat(handler).generate("sys", "q")


def gemini_with(fn):
    p = GeminiProvider("fake-key", "gemini-test")
    p._client = SimpleNamespace(models=SimpleNamespace(generate_content=fn))
    return p


@pytest.mark.parametrize("code, exc", [(429, RetryableLLMError), (500, RetryableLLMError),
                                       (400, LLMError)])
def test_gemini_error_mapping(code, exc):
    def boom(**kw):
        raise errors.APIError(code, {"error": {"message": "nope", "status": "X"}})
    with pytest.raises(exc) as info:
        gemini_with(boom).generate("sys", "q")
    assert (exc is LLMError) == (not isinstance(info.value, RetryableLLMError))


def test_gemini_reads_tool_call_and_usage():
    def ok(**kw):
        assert kw["config"].tools and kw["config"].response_mime_type is None
        return SimpleNamespace(
            function_calls=[SimpleNamespace(name="get_premium", args={"age": 30})],
            usage_metadata=SimpleNamespace(prompt_token_count=50, candidates_token_count=5),
            text=None)
    r = gemini_with(ok).generate("sys", "q", tools=[GET_PREMIUM_SCHEMA])
    assert r.tool_call.args == {"age": 30} and r.input_tokens == 50


def test_gemini_429_carries_retry_after():
    def boom(**kw):
        raise errors.APIError(429, {"error": {"message": "Quota exceeded. Please retry in 17.6s.",
                                              "status": "RESOURCE_EXHAUSTED"}})
    with pytest.raises(RetryableLLMError) as info:
        gemini_with(boom).generate("sys", "q")
    assert info.value.retry_after == 17.6


def test_throttle_spaces_calls():
    from policy_qa.llm import Throttle

    now = [100.0]
    slept = []

    def sleep(s):
        slept.append(round(s, 2))
        now[0] += s

    t = Throttle(4.5, clock=lambda: now[0], sleep=sleep)
    t.wait()
    now[0] += 1.0
    t.wait()
    t.wait()
    assert slept == [3.5, 4.5]
