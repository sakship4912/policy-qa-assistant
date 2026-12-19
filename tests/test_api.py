import pytest
from fastapi.testclient import TestClient

from policy_qa.api import SAFE_ERROR, create_app
from policy_qa.llm import FakeProvider, RetryableLLMError

from .conftest import HEALTH, answer_json


@pytest.fixture
def client_for(make_assistant):
    def _client(*providers):
        return TestClient(create_app(make_assistant(*providers)))
    return _client


def test_health(client_for):
    with client_for() as c:
        r = c.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["indexed_chunks"] > 0
    assert body["providers"] == ["fake:fake-model"]


def test_ask_returns_answer_and_request_id(client_for):
    p = FakeProvider(script=[answer_json("24 months.", [(HEALTH, 3)])])
    with client_for(p) as c:
        r = c.post("/ask", json={"question": "cataract waiting period?"},
                   headers={"X-Request-ID": "abc-123"})
    assert r.status_code == 200
    assert r.headers["X-Request-ID"] == "abc-123"
    body = r.json()
    assert body["request_id"] == "abc-123"
    assert body["citations"] == [{"file": HEALTH, "page": 3}]
    assert body["sources"] and body["latency_ms"] >= 0


def test_unsafe_request_id_is_replaced(client_for):
    p = FakeProvider(script=[answer_json("24 months.", [(HEALTH, 3)])])
    with client_for(p) as c:
        r = c.post("/ask", json={"question": "cataract?"}, headers={"X-Request-ID": "<script>"})
    assert r.headers["X-Request-ID"] != "<script>"


@pytest.mark.parametrize("payload", [{}, {"question": ""}, {"question": "  a "},
                                     {"question": "x" * 501}])
def test_input_validation(client_for, payload):
    with client_for() as c:
        assert c.post("/ask", json=payload).status_code == 422


def test_all_providers_down_returns_safe_503(client_for):
    p = FakeProvider(script=[RetryableLLMError("t")] * 2)
    with client_for(p) as c:
        r = c.post("/ask", json={"question": "cataract waiting period?"})
    assert r.status_code == 503
    assert r.json()["error"] == SAFE_ERROR
