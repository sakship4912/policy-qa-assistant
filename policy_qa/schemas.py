"""Pydantic models for the model's JSON output and the REST API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class Citation(BaseModel):
    file: str
    page: int = Field(ge=1)


class LLMAnswer(BaseModel):
    """The exact JSON shape the model must return."""

    answer: str = Field(min_length=1)
    citations: list[Citation] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)

    @field_validator("question")
    @classmethod
    def strip_and_check(cls, v: str) -> str:
        v = v.strip()
        if len(v) < 3:
            raise ValueError("question is too short")
        return v


class ToolCallInfo(BaseModel):
    name: str
    args: dict
    result: dict | None = None


Path_ = Literal["rag", "tool", "refusal"]


class AskResponse(BaseModel):
    request_id: str
    answer: str
    citations: list[Citation]
    confidence: float
    path: Path_
    tool_call: ToolCallInfo | None = None
    provider: str
    model: str
    fallback_used: bool = False
    latency_ms: int
    sources: list[dict] = Field(
        default_factory=list, description="Retrieved chunks shown to the model (file, page, score)"
    )


class ErrorResponse(BaseModel):
    request_id: str
    error: str
