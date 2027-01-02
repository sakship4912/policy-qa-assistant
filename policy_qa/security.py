"""Checks around the model: what may be sent to it, and what may come back.

The model is treated as untrusted. A question or a policy document can carry
instructions, so these checks are plain code that no prompt can switch off.
"""

from __future__ import annotations

import re
import threading
import time
from collections import deque
from collections.abc import Callable

# ---- personal data in questions -------------------------------------------
_PII = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")),
    ("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b", re.IGNORECASE)),
]
_CARD = re.compile(r"\b\d(?:[ -]?\d){12,18}\b")
_AADHAAR = re.compile(r"\b[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}\b")
_PHONE = re.compile(r"(?<![\d.])(?:\+?91[ -]?|0)?[6-9]\d{4}[ -]?\d{5}\b")


def _luhn(digits: str) -> bool:
    total = 0
    for i, d in enumerate(reversed(digits)):
        n = int(d) * (1 + i % 2)
        total += n - 9 if n > 9 else n
    return total % 10 == 0


def redact(text: str) -> str:
    """Mask email, PAN, card, Aadhaar and Indian mobile numbers."""
    for label, pattern in _PII:
        text = pattern.sub(f"[{label}]", text)
    text = _CARD.sub(
        lambda m: "[CARD]" if _luhn(re.sub(r"\D", "", m.group())) else m.group(), text
    )
    text = _AADHAAR.sub("[AADHAAR]", text)
    return _PHONE.sub("[PHONE]", text)


# ---- untrusted text inside the prompt ---------------------------------------
_TAG = re.compile(r"<\s*/?\s*(passages|question)\b[^>]*>", re.IGNORECASE)


def strip_tags(text: str) -> str:
    """Stop untrusted text from closing the tag that marks it as data."""
    return _TAG.sub("", text)


# ---- the model's answer -------------------------------------------------------
_URL = re.compile(
    r"(?:https?://|www\.)[^\s\"')]+|\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com|net|org|in|io|info|xyz|example)\b[^\s\"')]*",
    re.IGNORECASE,
)
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_WINDOW = 7  # words in a row that count as quoting the instructions


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def leaks_prompt(answer: str, system_prompt: str) -> bool:
    """True if the answer repeats any run of seven words from the system prompt."""
    a, s = _words(answer), _words(system_prompt)
    rules = {tuple(s[i : i + _WINDOW]) for i in range(len(s) - _WINDOW + 1)}
    return any(tuple(a[i : i + _WINDOW]) in rules for i in range(len(a) - _WINDOW + 1))


def has_unknown_link(answer: str, allowed_hosts: tuple[str, ...]) -> bool:
    for url in _URL.findall(answer):
        host = re.sub(r"^https?://", "", url, flags=re.IGNORECASE)
        host = re.split(r"[/?#\\]", host)[0].split("@")[-1].split(":")[0].rstrip(".").lower()
        if not any(host == h or host.endswith("." + h) for h in allowed_hosts):
            return True
    return False


def _numbers(text: str) -> set[float]:
    return {float(n.replace(",", "")) for n in _NUMBER.findall(text)}


def matches_tool_result(answer: str, args: dict, result: dict) -> bool:
    """True if the answer gives the tool's premium and no number from elsewhere."""
    found = _numbers(answer)
    premium = result.get("annual_premium_inr")
    if premium is not None and float(premium) not in found:
        return False
    return found <= _numbers(f"{args} {result}".replace("-", " "))


def tool_answer(result: dict) -> str:
    """The answer written by code, used when the model's wording fails the check."""
    if "error" in result:
        return f"The sample premium table has no answer for that: {result['error']}."
    return (
        f"The annual premium is {result['annual_premium_inr']:,} INR for a "
        f"{result['sum_insured_lakh']} lakh {result['policy_type'].replace('_', ' ')} policy, "
        f"age {result['age_band']}. This rate comes from the sample premium table."
    )


# ---- request limit ------------------------------------------------------------
class RateLimit:
    """At most `limit` requests in any `window_s` seconds, for the whole service.

    It protects the model quota and bill. It is not per visitor: behind a proxy
    the caller's address comes from a header that the caller can forge.
    """

    def __init__(
        self, limit: int, window_s: float = 60, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.limit, self.window_s, self._clock = limit, window_s, clock
        self._hits: deque[float] = deque()
        self._lock = threading.Lock()

    def allow(self) -> bool:
        with self._lock:
            now = self._clock()
            while self._hits and now - self._hits[0] >= self.window_s:
                self._hits.popleft()
            if len(self._hits) >= self.limit:
                return False
            self._hits.append(now)
            return True
