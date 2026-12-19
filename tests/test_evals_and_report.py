import json
import sys
from pathlib import Path

from policy_qa.llm import FakeProvider
from policy_qa.report import percentile, summarise
from policy_qa.scoring import citation_correct, judge_grounding, keywords_present, tool_correct

from .conftest import HEALTH, ROOT, answer_json

sys.path.insert(0, str(ROOT / "evals"))
import run_evals  # noqa: E402


def test_eval_file_has_planned_mix():
    qs = run_evals.load_questions(ROOT / "evals" / "questions.jsonl")
    counts = {t: sum(q["type"] == t for q in qs) for t in ("single", "multi", "unanswerable", "tool")}
    assert counts == {"single": 12, "multi": 5, "unanswerable": 5, "tool": 3}
    assert len({q["id"] for q in qs}) == 25


def test_citation_scoring():
    exp = [{"file": "a.pdf", "page": 2}, {"file": "a.pdf", "page": 5}]
    assert citation_correct(exp, exp + [{"file": "b.pdf", "page": 1}])
    assert not citation_correct(exp, exp[:1])
    assert not citation_correct([], [])


def test_keyword_and_tool_scoring():
    assert keywords_present("Rs 9,800 per year", ["9,800|9800"])
    assert not keywords_present("24 months", ["36 months"])
    exp = {"name": "get_premium", "args": {"policy_type": "health", "age": 30, "sum_insured_lakh": 10}}
    assert tool_correct(exp, {"name": "get_premium",
                              "args": {"policy_type": "Health", "age": "30", "sum_insured_lakh": 10}})
    assert not tool_correct(exp, {"name": "get_premium", "args": {"policy_type": "health"}})
    assert not tool_correct(exp, None)


def test_judge_parses_verdict(retriever):
    judge = FakeProvider(script=['{"claims": [], "grounded": true, "reason": "ok"}', "garbage"])
    chunks = retriever.retrieve("cataract", k=2)
    assert judge_grounding(judge, "q", "a", chunks)["grounded"] is True
    assert judge_grounding(judge, "q", "a", chunks)["grounded"] is None


def test_run_scores_end_to_end_with_fake_models(make_assistant):
    qs = [
        {"id": "s", "type": "single", "question": "cataract waiting period?",
         "expected_pages": [{"file": HEALTH, "page": 3}], "expected_keywords": ["24 months"]},
        {"id": "u", "type": "unanswerable", "question": "Who is the CEO?",
         "expected_pages": [], "expected_keywords": []},
    ]
    p = FakeProvider(script=[answer_json("24 months.", [(HEALTH, 3)]),
                             answer_json("I don't know from these documents", [], 0.0)])
    judge = FakeProvider(script=['{"grounded": true}'])
    out = run_evals.run(make_assistant(p), qs, judge)
    s = out["scores"]
    assert s["format"] == 1.0 and s["citation_accuracy"] == 1.0
    assert s["refusal_accuracy"] == 1.0 and s["grounding"] == 1.0 and s["grounding_judged"] == 1
    assert run_evals.check_thresholds(s, {"grounding": 0.8, "tool_use": 0.5}) == []
    assert run_evals.check_thresholds({"grounding": 0.5}, {"grounding": 0.8})


def test_report_summary(tmp_path: Path):
    recs = [
        {"latency_ms": ms, "status": "ok" if ms < 900 else "error", "input_tokens": 1000,
         "output_tokens": 100, "est_cost_usd": 0.0004, "fallback_used": ms == 800,
         "retries": 0, "path": "rag"}
        for ms in (100, 200, 300, 800, 1000)
    ]
    s = summarise(recs)
    assert s["requests"] == 5 and s["p95_latency_ms"] == 1000
    assert s["error_rate"] == 0.2 and s["fallback_rate"] == 0.2
    assert s["est_cost_per_100_questions_usd"] == 0.04
    assert percentile([1, 2, 3, 4], 50) == 2
    json.dumps(s)


def test_judge_rate_limit_is_retried_then_recorded_not_raised(retriever):
    from policy_qa.llm import RetryableLLMError

    chunks = retriever.retrieve("cataract", k=1)
    ok = FakeProvider(script=[RetryableLLMError("429", retry_after=2), '{"grounded": true}'])
    slept = []
    assert judge_grounding(ok, "q", "a", chunks, sleep=slept.append)["grounded"] is True
    assert slept == [3]
    down = FakeProvider(script=[RetryableLLMError("429")] * 3)
    v = judge_grounding(down, "q", "a", chunks, sleep=lambda s: None)
    assert v["grounded"] is None and "unavailable" in v["reason"]
