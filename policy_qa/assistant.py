"""The question-answering pipeline.

mask personal data -> retrieve -> model (may call get_premium) -> validate JSON
-> check citations, links, leaks and tool numbers -> log

Every model call goes through `_call_with_fallback`: on a timeout, rate limit,
5xx or invalid JSON it retries once with backoff, then moves to the backup
provider. If every provider fails, it raises AllProvidersFailed and the API
returns a safe error message.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import Callable
from typing import TypeVar

from .config import REFUSAL_TEXT, Settings, estimate_cost_usd
from .llm import LLMError, LLMResult, Provider, RetryableLLMError
from .prompting import InvalidOutputError, format_context, load_prompt, parse_answer
from .request_log import RequestLogger, RequestRecord
from .retrieve import RetrievedChunk, Retriever
from .schemas import AskResponse, Citation, LLMAnswer, ToolCallInfo
from .security import (
    has_unknown_link,
    leaks_prompt,
    matches_tool_result,
    redact,
    strip_tags,
    tool_answer,
)
from .tools import GET_PREMIUM_SCHEMA, ToolError

log = logging.getLogger(__name__)
T = TypeVar("T")


class AllProvidersFailed(Exception):
    pass


def is_refusal(answer: str) -> bool:
    norm = answer.lower().replace("\u2019", "'").strip().rstrip(".")
    return norm.startswith(REFUSAL_TEXT.lower())


class Assistant:
    def __init__(
        self,
        retriever: Retriever,
        providers: list[Provider],
        tools: dict[str, Callable[..., dict]],
        logger: RequestLogger | None = None,
        top_k: int = 4,
        prompt_version: str = "answer_v2",
        max_attempts: int = 2,
        backoff_s: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
        max_retry_after_s: float = 60.0,
        allowed_link_hosts: tuple[str, ...] = (),
    ) -> None:
        if not providers:
            raise ValueError("at least one provider is required")
        self.retriever = retriever
        self.providers = providers
        self.tools = tools
        self.logger = logger or RequestLogger(None)
        self.top_k = top_k
        self.prompt_version = prompt_version
        self.max_attempts = max_attempts
        self.backoff_s = backoff_s
        self.sleep = sleep
        self.max_retry_after_s = max_retry_after_s
        self.allowed_link_hosts = allowed_link_hosts

    # ---- plumbing -------------------------------------------------------
    @staticmethod
    def _account(rec: RequestRecord, r: LLMResult) -> None:
        rec.llm_calls += 1
        rec.input_tokens += r.input_tokens
        rec.output_tokens += r.output_tokens
        cost = estimate_cost_usd(r.model, r.input_tokens, r.output_tokens)
        if cost is not None:
            rec.est_cost_usd = round((rec.est_cost_usd or 0.0) + cost, 8)
        rec.provider, rec.model = r.provider, r.model

    def _call_with_fallback(self, rec: RequestRecord, step: Callable[[Provider], T]) -> T:
        last: Exception | None = None
        for i, provider in enumerate(self.providers):
            if i > 0:
                rec.fallback_used = True
                log.warning("request %s: falling back to %s", rec.request_id, provider.name)
            for attempt in range(self.max_attempts):
                try:
                    return step(provider)
                except (RetryableLLMError, InvalidOutputError) as e:
                    last = e
                    rec.errors.append(f"{provider.name}#{attempt + 1}: {e}"[:300])
                    if attempt + 1 < self.max_attempts:
                        rec.retries += 1
                        wait = self.backoff_s * (2**attempt)
                        retry_after = getattr(e, "retry_after", None)
                        if retry_after:  # the provider told us how long to wait
                            wait = max(wait, min(retry_after + 1, self.max_retry_after_s))
                        self.sleep(wait)
                except LLMError as e:  # not worth retrying on the same provider
                    last = e
                    rec.errors.append(f"{provider.name}: {e}"[:300])
                    break
        raise AllProvidersFailed(str(last))

    # ---- pipeline -------------------------------------------------------
    def ask(self, question: str, request_id: str | None = None) -> AskResponse:
        rid = request_id or uuid.uuid4().hex[:12]
        rec = RequestRecord(
            request_id=rid, question_chars=len(question), top_k=self.top_k,
            prompt_version=self.prompt_version,
        )
        t0 = time.perf_counter()
        try:
            question = strip_tags(redact(question))
            chunks = self.retriever.retrieve(question, k=self.top_k)
            system = load_prompt(f"{self.prompt_version}.system")
            user = load_prompt(f"{self.prompt_version}.user").format(
                context=strip_tags(format_context(chunks)), question=question
            )

            def first_step(p: Provider) -> LLMResult:
                r = p.generate(system, user, tools=[GET_PREMIUM_SCHEMA])
                self._account(rec, r)
                if r.tool_call:
                    if r.tool_call.name not in self.tools:
                        raise InvalidOutputError(f"unknown tool {r.tool_call.name!r}")
                else:
                    parse_answer(r.text)  # raises InvalidOutputError -> retry
                return r

            r1 = self._call_with_fallback(rec, first_step)
            tool_info = None
            if r1.tool_call:
                ans, tool_info = self._run_tool(rec, question, system, r1)
                path = "tool"
                citations: list[Citation] = []
            else:
                ans = parse_answer(r1.text)
                ans, citations, path = self._check_citations(rec, ans, chunks)
                if path == "rag" and self._unsafe(ans.answer, system):
                    rec.errors.append("answer blocked: unknown link or quoted instructions")
                    ans, citations, path = self._refuse(), [], "refusal"

            rec.path, rec.tool = path, (tool_info.name if tool_info else None)
            return AskResponse(
                request_id=rid, answer=ans.answer, citations=citations,
                confidence=ans.confidence, path=path, tool_call=tool_info,
                provider=rec.provider or "", model=rec.model or "",
                fallback_used=rec.fallback_used,
                latency_ms=int((time.perf_counter() - t0) * 1000),
                sources=[c.as_source() for c in chunks] if path != "tool" else [],
            )
        except AllProvidersFailed:
            rec.status, rec.path = "error", "error"
            raise
        except Exception as e:
            rec.status, rec.path = "error", "error"
            rec.errors.append(f"internal: {type(e).__name__}: {e}"[:300])
            raise
        finally:
            rec.latency_ms = int((time.perf_counter() - t0) * 1000)
            self.logger.write(rec)

    def _run_tool(
        self, rec: RequestRecord, question: str, system: str, r1: LLMResult
    ) -> tuple[LLMAnswer, ToolCallInfo]:
        call = r1.tool_call
        assert call is not None
        try:
            result = self.tools[call.name](**call.args)
        except (ToolError, TypeError, ValueError) as e:
            result = {"error": str(e)}
            rec.errors.append(f"tool {call.name}: {e}"[:300])
        prompt = load_prompt("tool_v1.user").format(
            question=question, tool_name=call.name,
            tool_args=json.dumps(call.args), tool_result=json.dumps(result),
        )

        def second_step(p: Provider) -> LLMAnswer:
            r = p.generate(system, prompt, json_mode=True)
            self._account(rec, r)
            return parse_answer(r.text)

        ans = self._call_with_fallback(rec, second_step)
        if self._unsafe(ans.answer, system) or not matches_tool_result(ans.answer, call.args, result):
            rec.errors.append("tool answer did not match the tool result; rewritten in code")
            ans = ans.model_copy(update={"answer": tool_answer(result)})
        return ans, ToolCallInfo(name=call.name, args=call.args, result=result)

    def _unsafe(self, answer: str, system: str) -> bool:
        return has_unknown_link(answer, self.allowed_link_hosts) or leaks_prompt(answer, system)

    @staticmethod
    def _refuse() -> LLMAnswer:
        return LLMAnswer(answer=REFUSAL_TEXT, citations=[], confidence=0.0)

    @staticmethod
    def _check_citations(
        rec: RequestRecord, ans: LLMAnswer, chunks: list[RetrievedChunk]
    ) -> tuple[LLMAnswer, list[Citation], str]:
        """Keep only citations that point at a retrieved chunk.

        An answer left with no valid citation is not grounded, so it is
        replaced with the refusal rather than shown to the user.
        """
        if is_refusal(ans.answer):
            return ans.model_copy(update={"answer": REFUSAL_TEXT}), [], "refusal"
        allowed = {(c.file, c.page) for c in chunks}
        kept: list[Citation] = []
        for c in ans.citations:
            if (c.file, c.page) in allowed and c not in kept:
                kept.append(c)
        rec.citations_dropped = len(ans.citations) - len(kept)
        if not kept:
            rec.errors.append("answer had no valid citation; replaced with refusal")
            return Assistant._refuse(), [], "refusal"
        return ans, kept, "rag"


def build_providers(s: Settings) -> list[Provider]:
    from .llm import GeminiProvider, OpenAICompatProvider

    providers: list[Provider] = []
    if s.gemini_api_key:
        providers.append(GeminiProvider(s.gemini_api_key, s.gemini_model, s.llm_timeout_s))
    if s.backup_api_key:
        providers.append(OpenAICompatProvider(
            s.backup_api_key, s.backup_base_url, s.backup_model, s.llm_timeout_s
        ))
    if not providers:
        raise RuntimeError("Set GEMINI_API_KEY (and optionally BACKUP_API_KEY) in .env")
    return providers


def build_assistant(s: Settings | None = None) -> Assistant:
    from .tools import PremiumTable, make_registry

    s = s or Settings()
    return Assistant(
        retriever=Retriever.from_settings(s),
        providers=build_providers(s),
        tools=make_registry(PremiumTable(s.premiums_csv)),
        logger=RequestLogger(s.log_path),
        top_k=s.top_k,
        prompt_version=s.prompt_version,
        allowed_link_hosts=s.allowed_link_hosts,
    )
