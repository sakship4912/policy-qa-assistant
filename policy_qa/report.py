"""Summarise logs/requests.jsonl.

Usage:  python -m policy_qa.report [path]
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path

from .config import Settings


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = max(0, math.ceil(pct / 100 * len(s)) - 1)  # nearest-rank
    return float(s[k])


def summarise(records: list[dict]) -> dict:
    n = len(records)
    if n == 0:
        return {"requests": 0}
    lat = [r["latency_ms"] for r in records]
    ok = [r for r in records if r.get("status") == "ok"]
    costs = [r["est_cost_usd"] for r in records if r.get("est_cost_usd") is not None]
    tokens = [r["input_tokens"] + r["output_tokens"] for r in records]
    return {
        "requests": n,
        "avg_latency_ms": round(sum(lat) / n, 1),
        "p95_latency_ms": percentile(lat, 95),
        "avg_tokens_per_request": round(sum(tokens) / n, 1),
        "avg_input_tokens": round(sum(r["input_tokens"] for r in records) / n, 1),
        "avg_output_tokens": round(sum(r["output_tokens"] for r in records) / n, 1),
        "est_cost_per_100_questions_usd": (
            round(sum(costs) / len(costs) * 100, 4) if costs else None
        ),
        "error_rate": round(1 - len(ok) / n, 4),
        "fallback_rate": round(sum(1 for r in records if r.get("fallback_used")) / n, 4),
        "retry_rate": round(sum(1 for r in records if r.get("retries")) / n, 4),
        "paths": dict(Counter(r.get("path") for r in records)),
    }


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Settings().log_path
    s = summarise(load(path))
    print(f"Requests logged in {path}: {s['requests']}")
    for k, v in s.items():
        if k != "requests":
            print(f"  {k:32} {v}")
    print("  (cost is an ESTIMATE at paid list prices, not billing data)")


if __name__ == "__main__":
    main()
