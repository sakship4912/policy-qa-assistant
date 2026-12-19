"""One JSON line per request: latency, tokens, estimated cost, path, errors."""

from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path


@dataclass
class RequestRecord:
    request_id: str
    question_chars: int
    ts: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="milliseconds"))
    latency_ms: int = 0
    path: str | None = None  # rag | tool | refusal | error
    tool: str | None = None
    provider: str | None = None
    model: str | None = None
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    est_cost_usd: float | None = None  # ESTIMATE at paid list prices, not billing data
    retries: int = 0
    fallback_used: bool = False
    citations_dropped: int = 0
    top_k: int | None = None
    prompt_version: str | None = None
    errors: list[str] = field(default_factory=list)
    status: str = "ok"


class RequestLogger:
    def __init__(self, path: Path | None) -> None:
        self.path = path
        self._lock = threading.Lock()
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, rec: RequestRecord) -> None:
        if not self.path:
            return
        line = json.dumps(asdict(rec), ensure_ascii=False)
        with self._lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
