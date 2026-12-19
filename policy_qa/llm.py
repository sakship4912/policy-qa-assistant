"""LLM providers behind one small interface, plus a scripted fake for tests.

Every provider returns an LLMResult with either text or a tool call, and the
token counts reported by the API. Errors are mapped to two types:
  RetryableLLMError: timeouts, 429 rate limits, 5xx. Worth a retry.
  LLMError:          anything else (bad key, bad request). Skip to the backup.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import httpx


class LLMError(Exception):
    pass


class RetryableLLMError(LLMError):
    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after  # seconds the provider asked us to wait, if it said


_RETRY_IN = re.compile(r"retry in ([0-9.]+)s", re.IGNORECASE)


def parse_retry_after(text: str | None) -> float | None:
    m = _RETRY_IN.search(text or "")
    return float(m.group(1)) if m else None


@dataclass
class ToolCall:
    name: str
    args: dict


@dataclass
class LLMResult:
    text: str | None
    tool_call: ToolCall | None
    input_tokens: int
    output_tokens: int
    provider: str
    model: str


class Provider(Protocol):
    name: str
    model: str

    def generate(
        self, system: str, prompt: str, tools: list[dict] | None = None, json_mode: bool = False
    ) -> LLMResult: ...


class GeminiProvider:
    name = "gemini"

    def __init__(self, api_key: str, model: str, timeout_s: float = 20) -> None:
        from google import genai
        from google.genai import types

        self.model = model
        self._types = types
        self._client = genai.Client(
            api_key=api_key, http_options=types.HttpOptions(timeout=int(timeout_s * 1000))
        )

    def generate(self, system, prompt, tools=None, json_mode=False) -> LLMResult:
        from google.genai import errors

        t = self._types
        config = t.GenerateContentConfig(system_instruction=system, temperature=0)
        if tools:
            config.tools = [t.Tool(function_declarations=[
                t.FunctionDeclaration(
                    name=d["name"], description=d["description"],
                    parameters_json_schema=d["parameters"],
                )
                for d in tools
            ])]
        elif json_mode:
            config.response_mime_type = "application/json"
        try:
            resp = self._client.models.generate_content(
                model=self.model, contents=prompt, config=config
            )
        except httpx.TimeoutException as e:
            raise RetryableLLMError(f"gemini timeout: {e}") from e
        except errors.APIError as e:
            if e.code in (408, 429) or (e.code or 0) >= 500:
                raise RetryableLLMError(
                    f"gemini {e.code}: {e.message}", retry_after=parse_retry_after(e.message)
                ) from e
            raise LLMError(f"gemini {e.code}: {e.message}") from e
        except httpx.HTTPError as e:
            raise RetryableLLMError(f"gemini network error: {e}") from e

        usage = resp.usage_metadata
        tool_call = None
        if resp.function_calls:
            fc = resp.function_calls[0]
            tool_call = ToolCall(name=fc.name, args=dict(fc.args or {}))
        text = None
        if tool_call is None:
            text = resp.text
        return LLMResult(
            text=text, tool_call=tool_call,
            input_tokens=(usage.prompt_token_count or 0) if usage else 0,
            output_tokens=(usage.candidates_token_count or 0) if usage else 0,
            provider=self.name, model=self.model,
        )


class OpenAICompatProvider:
    """Any OpenAI-style /chat/completions API (Groq, OpenRouter, Together...)."""

    def __init__(
        self, api_key: str, base_url: str, model: str, timeout_s: float = 20, name: str = "backup",
        client: httpx.Client | None = None,
    ) -> None:
        self.name = name
        self.model = model
        self._client = client or httpx.Client(
            base_url=base_url.rstrip("/"), timeout=timeout_s,
            headers={"Authorization": f"Bearer {api_key}"},
        )

    def generate(self, system, prompt, tools=None, json_mode=False) -> LLMResult:
        body: dict = {
            "model": self.model,
            "temperature": 0,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": prompt}],
        }
        if tools:
            body["tools"] = [{"type": "function", "function": d} for d in tools]
        elif json_mode:
            body["response_format"] = {"type": "json_object"}
        try:
            r = self._client.post("/chat/completions", json=body)
        except httpx.TimeoutException as e:
            raise RetryableLLMError(f"{self.name} timeout: {e}") from e
        except httpx.HTTPError as e:
            raise RetryableLLMError(f"{self.name} network error: {e}") from e
        if r.status_code in (408, 429) or r.status_code >= 500:
            ra = r.headers.get("retry-after")
            raise RetryableLLMError(
                f"{self.name} {r.status_code}: {r.text[:200]}",
                retry_after=float(ra) if ra and ra.replace(".", "", 1).isdigit() else None,
            )
        if r.status_code >= 400:
            raise LLMError(f"{self.name} {r.status_code}: {r.text[:200]}")
        data = r.json()
        msg = data["choices"][0]["message"]
        usage = data.get("usage") or {}
        tool_call = None
        if msg.get("tool_calls"):
            fn = msg["tool_calls"][0]["function"]
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError as e:
                raise RetryableLLMError(f"{self.name} returned bad tool arguments") from e
            tool_call = ToolCall(name=fn["name"], args=args)
        return LLMResult(
            text=None if tool_call else msg.get("content"), tool_call=tool_call,
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
            provider=self.name, model=self.model,
        )


class Throttle:
    """Keeps calls at least `min_interval_s` apart, e.g. 4.5 s for a 15 requests/min free tier.

    Share one Throttle between every provider that uses the same quota (the
    answer model and the judge, when they are the same model).
    """

    def __init__(self, min_interval_s: float, clock=time.monotonic, sleep=time.sleep) -> None:
        self.min_interval_s = min_interval_s
        self._clock, self._sleep = clock, sleep
        self._next = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            now = self._clock()
            if now < self._next:
                self._sleep(self._next - now)
                now = self._next
            self._next = now + self.min_interval_s


class ThrottledProvider:
    def __init__(self, inner: Provider, throttle: Throttle) -> None:
        self.inner, self.throttle = inner, throttle
        self.name, self.model = inner.name, inner.model

    def generate(self, system, prompt, tools=None, json_mode=False) -> LLMResult:
        self.throttle.wait()
        return self.inner.generate(system, prompt, tools=tools, json_mode=json_mode)


@dataclass
class FakeProvider:
    """Scripted provider for tests and keyless CI.

    `script` is a list; each item is an LLMResult-like dict, an Exception to
    raise, or a callable(system, prompt, tools) returning either.
    """

    name: str = "fake"
    model: str = "fake-model"
    script: list = field(default_factory=list)
    calls: list = field(default_factory=list)

    def generate(self, system, prompt, tools=None, json_mode=False) -> LLMResult:
        self.calls.append({"system": system, "prompt": prompt, "tools": tools})
        if not self.script:
            raise LLMError("fake provider script exhausted")
        item = self.script.pop(0)
        if isinstance(item, Callable) and not isinstance(item, Exception):
            item = item(system, prompt, tools)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, str):
            item = {"text": item}
        tc = item.get("tool_call")
        return LLMResult(
            text=item.get("text"),
            tool_call=ToolCall(**tc) if isinstance(tc, dict) else tc,
            input_tokens=item.get("input_tokens", 100),
            output_tokens=item.get("output_tokens", 20),
            provider=self.name, model=self.model,
        )
