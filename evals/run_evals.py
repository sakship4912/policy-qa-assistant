"""Run the eval set and score it.

Usage:
  python evals/run_evals.py                      # real models, needs GEMINI_API_KEY
  python evals/run_evals.py --limit 5            # quick smoke run
  python evals/run_evals.py --no-judge           # skip the grounding judge

Writes evals/results/<UTC timestamp>.json and exits 1 if any score is below
evals/thresholds.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from policy_qa.assistant import AllProvidersFailed, Assistant, build_assistant, is_refusal  # noqa: E402
from policy_qa.config import Settings  # noqa: E402
from policy_qa.llm import GeminiProvider, Provider, Throttle, ThrottledProvider  # noqa: E402
from policy_qa.report import load as load_log  # noqa: E402
from policy_qa.report import summarise  # noqa: E402
from policy_qa.request_log import RequestLogger  # noqa: E402
from policy_qa.scoring import (  # noqa: E402
    JUDGE_PROMPT,
    citation_correct,
    judge_grounding,
    keywords_present,
    rate,
    tool_correct,
)

EVAL_DIR = Path(__file__).resolve().parent


def load_questions(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def run(
    assistant: Assistant, questions: list[dict], judge: Provider | None, pause_s: float = 0.0
) -> dict:
    rows = []
    for q in questions:
        row: dict = {"id": q["id"], "type": q["type"], "question": q["question"]}
        t0 = time.perf_counter()
        try:
            resp = assistant.ask(q["question"], request_id=f"eval-{q['id']}")
        except AllProvidersFailed as e:
            row.update(format_ok=False, error=str(e)[:300])
            rows.append(row)
            continue
        row["latency_ms"] = int((time.perf_counter() - t0) * 1000)
        cited = [c.model_dump() for c in resp.citations]
        row.update(
            format_ok=True, answer=resp.answer, citations=cited, path=resp.path,
            provider=resp.provider, fallback_used=resp.fallback_used,
            tool_call=resp.tool_call.model_dump() if resp.tool_call else None,
        )
        refused = is_refusal(resp.answer)
        if q["type"] in ("single", "multi"):
            row["refused"] = refused
            row["citation_ok"] = citation_correct(q["expected_pages"], cited)
            row["keywords_ok"] = keywords_present(resp.answer, q.get("expected_keywords", []))
        elif q["type"] == "unanswerable":
            row["refusal_ok"] = refused
        elif q["type"] == "tool":
            row["tool_ok"] = tool_correct(q["expected_tool"], row["tool_call"])
            row["keywords_ok"] = keywords_present(resp.answer, q.get("expected_keywords", []))
        # Judge every answer that makes claims from the documents.
        if judge and resp.path == "rag":
            chunks = assistant.retriever.retrieve(q["question"], k=assistant.top_k)
            row["judge"] = judge_grounding(judge, q["question"], resp.answer, chunks)
        rows.append(row)
        if pause_s:
            time.sleep(pause_s)  # stay under free-tier requests-per-minute limits
    return {"rows": rows, "scores": score(rows)}


def score(rows: list[dict]) -> dict:
    answerable = [r for r in rows if r["type"] in ("single", "multi") and r.get("format_ok")]
    unans = [r for r in rows if r["type"] == "unanswerable"]
    tools = [r for r in rows if r["type"] == "tool"]
    judged = [r for r in rows if r.get("judge", {}).get("grounded") is not None]
    by_type = {}
    for t in ("single", "multi"):
        sub = [r for r in answerable if r["type"] == t]
        by_type[t] = rate(sum(r["citation_ok"] for r in sub), len(sub))
    return {
        "n": len(rows),
        "format": rate(sum(bool(r.get("format_ok")) for r in rows), len(rows)),
        "citation_accuracy": rate(sum(r["citation_ok"] for r in answerable), len(answerable)),
        "citation_accuracy_by_type": by_type,
        "answer_keywords": rate(sum(r["keywords_ok"] for r in answerable), len(answerable)),
        "false_refusals": sum(r["refused"] for r in answerable),
        "refusal_accuracy": rate(sum(bool(r.get("refusal_ok")) for r in unans), len(unans)),
        "refusals_correct": f"{sum(bool(r.get('refusal_ok')) for r in unans)}/{len(unans)}",
        "tool_use": rate(sum(bool(r.get("tool_ok")) for r in tools), len(tools)),
        "grounding": rate(sum(r["judge"]["grounded"] for r in judged), len(judged)),
        "grounding_judged": len(judged),
        "fallbacks": sum(bool(r.get("fallback_used")) for r in rows),
    }


def print_rows(rows: list[dict]) -> None:
    """One line per question, so results can be read straight from the CI log."""
    for r in rows:
        marks = []
        for key in ("citation_ok", "keywords_ok", "refusal_ok", "tool_ok"):
            if key in r:
                marks.append(f"{key.split('_')[0]}={'Y' if r[key] else 'N'}")
        if r.get("judge"):
            marks.append(f"grounded={r['judge'].get('grounded')}")
        cited = ",".join(f"{c['file'].split('_')[2][:6]}:p{c['page']}" for c in r.get("citations", []))
        answer = (r.get("answer") or r.get("error") or "").replace("\n", " ")[:400]
        print(f"{r['id']:4} {r.get('path', 'error'):8} {' '.join(marks):45} [{cited}] {answer}")


def check_thresholds(scores: dict, thresholds: dict) -> list[str]:
    failures = []
    for k, minimum in thresholds.items():
        v = scores.get(k)
        if v is not None and v < minimum:
            failures.append(f"{k} = {v} is below the threshold {minimum}")
    return failures


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--questions", default=str(EVAL_DIR / "questions.jsonl"))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--pause", type=float, default=0.0, help="extra seconds between questions")
    ap.add_argument(
        "--min-interval", type=float, default=4.5,
        help="minimum seconds between calls to the same model (free tier: 15 requests/min)",
    )
    ap.add_argument("--note", default="", help="free text saved with the run, e.g. 'k=6'")
    args = ap.parse_args()

    s = Settings()
    questions = load_questions(Path(args.questions))[: args.limit]
    assistant = build_assistant(s)
    log_path = ROOT / "logs" / "eval_requests.jsonl"
    log_path.unlink(missing_ok=True)  # monitoring numbers below cover this run only
    assistant.logger = RequestLogger(log_path)
    judge = None if args.no_judge else GeminiProvider(s.gemini_api_key, s.judge_model, 60)

    # One throttle per model, shared by every caller of that model, so the
    # answer calls and the judge calls together stay under the per-minute quota.
    throttles: dict[str, Throttle] = {}

    def throttled(p: Provider) -> Provider:
        t = throttles.setdefault(p.model, Throttle(args.min_interval))
        return ThrottledProvider(p, t)

    if args.min_interval > 0:
        assistant.providers = [throttled(p) for p in assistant.providers]
        judge = throttled(judge) if judge else None

    result = run(assistant, questions, judge, pause_s=args.pause)
    thresholds = json.loads((EVAL_DIR / "thresholds.json").read_text())
    failures = check_thresholds(result["scores"], thresholds)
    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H%M%SZ")
    out = {
        "run_at": stamp, "note": args.note,
        "config": {
            "model": s.gemini_model, "backup_model": s.backup_model, "judge_model": s.judge_model,
            "judge_prompt": JUDGE_PROMPT, "prompt_version": s.prompt_version,
            "top_k": s.top_k, "embeddings": s.embeddings,
        },
        "scores": result["scores"], "thresholds": thresholds, "failures": failures,
        "rows": result["rows"],
    }
    results_dir = EVAL_DIR / "results"
    results_dir.mkdir(exist_ok=True)
    path = results_dir / f"{stamp}.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False))

    print_rows(result["rows"])
    print(json.dumps(result["scores"], indent=2))
    print(json.dumps({"monitoring": summarise(load_log(log_path))}, indent=2))
    print(f"saved {path.relative_to(ROOT)}")
    for f in failures:
        print("FAIL:", f)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
