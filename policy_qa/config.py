"""Settings, read once from environment variables (and .env if present)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

REFUSAL_TEXT = "I don't know from these documents"

# Estimated USD per 1M tokens (input, output), paid Standard tier.
# Free-tier calls cost nothing; these numbers only make the logged cost an
# *estimate* of what the same traffic would cost on a paid plan.
# Check the providers' pricing pages and update before quoting numbers.
PRICES_PER_M: dict[str, tuple[float, float]] = {
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.6-flash": (0.75, 3.75),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "llama-3.3-70b-versatile": (0.59, 0.79),
}


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    gemini_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
    )
    judge_model: str = field(
        default_factory=lambda: os.getenv("JUDGE_MODEL", os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite"))
    )
    backup_api_key: str = field(default_factory=lambda: os.getenv("BACKUP_API_KEY", ""))
    backup_base_url: str = field(
        default_factory=lambda: os.getenv("BACKUP_BASE_URL", "https://api.groq.com/openai/v1")
    )
    backup_model: str = field(
        default_factory=lambda: os.getenv("BACKUP_MODEL", "llama-3.3-70b-versatile")
    )
    embeddings: str = field(default_factory=lambda: os.getenv("EMBEDDINGS", "local"))
    top_k: int = field(default_factory=lambda: int(os.getenv("TOP_K", "6")))
    llm_timeout_s: float = field(default_factory=lambda: float(os.getenv("LLM_TIMEOUT_S", "20")))
    chroma_dir: Path = field(
        default_factory=lambda: Path(os.getenv("CHROMA_DIR", str(ROOT / "chroma_db")))
    )
    collection: str = field(default_factory=lambda: os.getenv("COLLECTION", "policies"))
    policies_dir: Path = field(
        default_factory=lambda: Path(os.getenv("POLICIES_DIR", str(ROOT / "data" / "policies")))
    )
    premiums_csv: Path = field(
        default_factory=lambda: Path(os.getenv("PREMIUMS_CSV", str(ROOT / "data" / "premiums.csv")))
    )
    log_path: Path = field(
        default_factory=lambda: Path(os.getenv("LOG_PATH", str(ROOT / "logs" / "requests.jsonl")))
    )
    prompt_version: str = field(default_factory=lambda: os.getenv("PROMPT_VERSION", "answer_v2"))
    allowed_link_hosts: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            h.strip().lower()
            for h in os.getenv("ALLOWED_LINK_HOSTS", "iffcotokio.co.in").split(",") if h.strip()
        )
    )
    max_questions_per_minute: int = field(
        default_factory=lambda: int(os.getenv("MAX_QUESTIONS_PER_MINUTE", "30"))
    )


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """Estimated cost at paid rates; None when the model has no price entry."""
    price = PRICES_PER_M.get(model)
    if price is None:
        return None
    return round((input_tokens * price[0] + output_tokens * price[1]) / 1_000_000, 8)
