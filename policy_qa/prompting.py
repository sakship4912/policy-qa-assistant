"""Load versioned prompt files and parse the model's JSON replies."""

from __future__ import annotations

import json
import re
from functools import cache
from pathlib import Path

from pydantic import ValidationError

from .retrieve import RetrievedChunk
from .schemas import LLMAnswer

PROMPT_DIR = Path(__file__).parent / "prompts"


@cache
def load_prompt(name: str) -> str:
    return (PROMPT_DIR / f"{name}.txt").read_text()


def format_context(chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return "(no passages found)"
    return "\n\n".join(
        f"[{i}] file: {c.file} | page: {c.page}\n{c.text}" for i, c in enumerate(chunks, start=1)
    )


class InvalidOutputError(ValueError):
    """The model's reply did not parse into the expected JSON shape."""


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def parse_json_object(text: str | None) -> dict:
    if not text:
        raise InvalidOutputError("empty reply")
    s = _FENCE.sub("", text.strip()).strip()
    try:
        obj = json.loads(s)
    except json.JSONDecodeError:
        # tolerate prose around the object: take the outermost {...}
        start, end = s.find("{"), s.rfind("}")
        if start == -1 or end <= start:
            raise InvalidOutputError(f"not JSON: {s[:120]!r}") from None
        try:
            obj = json.loads(s[start : end + 1])
        except json.JSONDecodeError as e:
            raise InvalidOutputError(f"not JSON: {e}") from e
    if not isinstance(obj, dict):
        raise InvalidOutputError("JSON is not an object")
    return obj


def parse_answer(text: str | None) -> LLMAnswer:
    try:
        return LLMAnswer.model_validate(parse_json_object(text))
    except ValidationError as e:
        raise InvalidOutputError(f"schema mismatch: {e.errors()[:2]}") from e
