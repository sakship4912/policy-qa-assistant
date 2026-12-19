import json

import pytest

from policy_qa.assistant import AllProvidersFailed
from policy_qa.config import REFUSAL_TEXT
from policy_qa.llm import FakeProvider, LLMError, RetryableLLMError
from policy_qa.prompting import InvalidOutputError, parse_answer

from .conftest import HEALTH, answer_json


def read_log(tmp_path):
    return [json.loads(x) for x in (tmp_path / "requests.jsonl").read_text().splitlines()]


# ---- Day 3: answers with citations ---------------------------------------

def test_rag_answer_with_valid_citation(make_assistant, tmp_path):
    p = FakeProvider(script=[answer_json("24 months.", [(HEALTH, 3)])])
    r = make_assistant(p).ask("What is the waiting period for cataract?")
    assert r.path == "rag" and r.answer == "24 months."
    assert [(c.file, c.page) for c in r.citations] == [(HEALTH, 3)]
    # the prompt gives the model the retrieved passages and the citation rules
    assert "page: 3" in p.calls[0]["prompt"] and "cataract" in p.calls[0]["prompt"]
    rec = read_log(tmp_path)[0]
    assert rec["path"] == "rag" and rec["input_tokens"] == 100 and rec["status"] == "ok"


def test_citation_to_unretrieved_page_is_dropped(make_assistant, tmp_path):
    p = FakeProvider(script=[answer_json("24 months.", [(HEALTH, 3), ("made_up.pdf", 9)])])
    r = make_assistant(p).ask("What is the waiting period for cataract?")
    assert [(c.file, c.page) for c in r.citations] == [(HEALTH, 3)]
    assert read_log(tmp_path)[0]["citations_dropped"] == 1


def test_answer_with_no_valid_citation_becomes_refusal(make_assistant):
    p = FakeProvider(script=[answer_json("Probably 2 years.", [("made_up.pdf", 9)])])
    r = make_assistant(p).ask("What is the waiting period for cataract?")
    assert r.path == "refusal" and r.answer == REFUSAL_TEXT and r.citations == []


def test_model_refusal_passes_through(make_assistant):
    p = FakeProvider(script=[answer_json("I don\u2019t know from these documents.", [], 0.1)])
    r = make_assistant(p).ask("Who is the CEO?")
    assert r.path == "refusal" and r.answer == REFUSAL_TEXT


@pytest.mark.parametrize("text", [
    '```json\n{"answer": "x", "citations": [], "confidence": 0.5}\n```',
    'Here you go: {"answer": "x", "citations": [], "confidence": 0.5}',
])
def test_parse_tolerates_fences_and_prose(text):
    assert parse_answer(text).answer == "x"


@pytest.mark.parametrize("text", [
    "not json", '{"answer": "x"}', '{"answer": "x", "citations": [], "confidence": 7}', None,
])
def test_parse_rejects_bad_output(text):
    with pytest.raises(InvalidOutputError):
        parse_answer(text)


# ---- Day 5: tool calling --------------------------------------------------

def test_premium_question_calls_tool(make_assistant, tmp_path):
    p = FakeProvider(script=[
        {"tool_call": {"name": "get_premium",
                       "args": {"policy_type": "health", "age": 30, "sum_insured_lakh": 10}}},
        answer_json("About Rs 9,800 a year (sample rate table)."),
    ])
    r = make_assistant(p).ask("How much would a 30-year-old pay for 10 lakh health cover?")
    assert r.path == "tool"
    assert r.tool_call.result["annual_premium_inr"] == 9800
    assert "9800" in p.calls[1]["prompt"]  # tool result is given back to the model
    assert p.calls[0]["tools"][0]["name"] == "get_premium"
    rec = read_log(tmp_path)[0]
    assert rec["tool"] == "get_premium" and rec["llm_calls"] == 2


def test_tool_error_is_reported_to_model(make_assistant, tmp_path):
    p = FakeProvider(script=[
        {"tool_call": {"name": "get_premium",
                       "args": {"policy_type": "health", "age": 80, "sum_insured_lakh": 10}}},
        answer_json("The rate table does not cover age 80."),
    ])
    r = make_assistant(p).ask("Premium for an 80 year old?")
    assert "error" in r.tool_call.result
    assert "outside the rate table" in p.calls[1]["prompt"]


def test_premium_table_lookup(premium_table):
    assert premium_table.get_premium("health", 30, 10)["annual_premium_inr"] == 9800
    with pytest.raises(ValueError):
        premium_table.get_premium("health", 30, 7)


# ---- Day 6: retries and fallback -----------------------------------------

def test_retry_once_then_succeed(make_assistant, tmp_path):
    sleeps = []
    p = FakeProvider(script=[RetryableLLMError("timeout"), answer_json("24 months.", [(HEALTH, 3)])])
    r = make_assistant(p, sleep=sleeps.append).ask("cataract waiting period?")
    assert r.answer == "24 months." and not r.fallback_used
    assert sleeps == [1.0]
    assert read_log(tmp_path)[0]["retries"] == 1


def test_invalid_json_is_retried(make_assistant):
    p = FakeProvider(script=["oops not json", answer_json("24 months.", [(HEALTH, 3)])])
    assert make_assistant(p).ask("cataract waiting period?").answer == "24 months."


def test_rate_limit_twice_falls_back_to_backup(make_assistant, tmp_path):
    main = FakeProvider(name="gemini", script=[RetryableLLMError("429"), RetryableLLMError("429")])
    backup = FakeProvider(name="backup", script=[answer_json("24 months.", [(HEALTH, 3)])])
    r = make_assistant(main, backup).ask("cataract waiting period?")
    assert r.provider == "backup" and r.fallback_used
    rec = read_log(tmp_path)[0]
    assert rec["fallback_used"] and len(rec["errors"]) == 2


def test_auth_error_skips_straight_to_backup(make_assistant):
    main = FakeProvider(name="gemini", script=[LLMError("401 bad key")])
    backup = FakeProvider(name="backup", script=[answer_json("24 months.", [(HEALTH, 3)])])
    r = make_assistant(main, backup).ask("cataract waiting period?")
    assert r.provider == "backup" and len(main.calls) == 1


def test_all_providers_fail(make_assistant, tmp_path):
    main = FakeProvider(name="gemini", script=[RetryableLLMError("t")] * 2)
    backup = FakeProvider(name="backup", script=[RetryableLLMError("t")] * 2)
    with pytest.raises(AllProvidersFailed):
        make_assistant(main, backup).ask("cataract waiting period?")
    rec = read_log(tmp_path)[0]
    assert rec["status"] == "error" and len(rec["errors"]) == 4


def test_retry_waits_as_long_as_the_provider_asks(make_assistant):
    sleeps = []
    p = FakeProvider(script=[RetryableLLMError("429", retry_after=17.6),
                             answer_json("24 months.", [(HEALTH, 3)])])
    make_assistant(p, sleep=sleeps.append).ask("cataract waiting period?")
    assert sleeps == [18.6]
