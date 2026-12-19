"""Deterministic eval scores, plus the LLM-as-a-Judge grounding check."""

from __future__ import annotations

import os
import time

from .llm import LLMError, Provider, RetryableLLMError
from .prompting import InvalidOutputError, format_context, load_prompt, parse_json_object
from .retrieve import RetrievedChunk

JUDGE_PROMPT = os.getenv("JUDGE_PROMPT", "judge_v2")


def _pages(items) -> set[tuple[str, int]]:
    return {(c["file"], int(c["page"])) for c in items}


def citation_correct(expected_pages: list[dict], cited: list[dict]) -> bool:
    """Single-page items pass if the expected page is cited; multi-page items
    pass only if every expected page is cited. Extra citations are allowed."""
    return bool(expected_pages) and _pages(expected_pages) <= _pages(cited)


def keywords_present(answer: str, keywords: list[str]) -> bool:
    """Each keyword may list alternatives separated by '|'."""
    a = answer.lower()
    return all(any(alt.lower() in a for alt in kw.split("|")) for kw in keywords)


def tool_correct(expected: dict, actual: dict | None) -> bool:
    if not actual or actual.get("name") != expected["name"]:
        return False
    got = {k: str(v).strip().lower() for k, v in (actual.get("args") or {}).items()}
    want = {k: str(v).strip().lower() for k, v in expected["args"].items()}
    return got == want


def judge_grounding(
    judge: Provider, question: str, answer: str, chunks: list[RetrievedChunk],
    attempts: int = 3, sleep=time.sleep,
) -> dict:
    """Ask the judge model for a verdict. A judge failure is recorded as
    grounded=None (not scored) instead of stopping the whole eval run."""
    prompt = load_prompt(JUDGE_PROMPT).format(
        context=format_context(chunks), question=question, answer=answer
    )
    r = None
    for attempt in range(attempts):
        try:
            r = judge.generate("You are a strict, careful grader.", prompt, json_mode=True)
            break
        except RetryableLLMError as e:
            if attempt + 1 == attempts:
                return {"grounded": None, "reason": f"judge unavailable: {e}"[:300]}
            sleep(min((e.retry_after or 5) + 1, 60))
        except LLMError as e:
            return {"grounded": None, "reason": f"judge error: {e}"[:300]}
    try:
        verdict = parse_json_object(r.text)
    except InvalidOutputError as e:
        return {"grounded": None, "reason": f"judge output invalid: {e}"}
    verdict["grounded"] = bool(verdict.get("grounded"))
    verdict["judge_tokens"] = r.input_tokens + r.output_tokens
    return verdict


def rate(passed: int, total: int) -> float | None:
    return round(passed / total, 4) if total else None
