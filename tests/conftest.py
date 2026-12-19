import json
from pathlib import Path

import pytest

from policy_qa.assistant import Assistant
from policy_qa.embeddings import HashEmbedder
from policy_qa.ingest import ingest
from policy_qa.llm import FakeProvider
from policy_qa.request_log import RequestLogger
from policy_qa.retrieve import Retriever
from policy_qa.store import get_collection
from policy_qa.tools import PremiumTable, make_registry

ROOT = Path(__file__).resolve().parent.parent
POLICIES = ROOT / "tests" / "fixtures"
HEALTH = "demo_health_policy.pdf"


@pytest.fixture(scope="session")
def index_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("chroma")
    ingest(POLICIES, d, "test", HashEmbedder(), reset=True)
    return d


@pytest.fixture
def retriever(index_dir):
    emb = HashEmbedder()
    return Retriever(get_collection(index_dir, "test", emb), emb)


@pytest.fixture
def premium_table():
    return PremiumTable(ROOT / "data" / "premiums.csv")


def answer_json(answer, citations=(), confidence=0.9):
    return json.dumps({
        "answer": answer,
        "citations": [{"file": f, "page": p} for f, p in citations],
        "confidence": confidence,
    })


@pytest.fixture
def make_assistant(retriever, premium_table, tmp_path):
    def _make(*providers, **kw):
        kw.setdefault("sleep", lambda s: None)
        return Assistant(
            retriever=retriever,
            providers=list(providers) or [FakeProvider()],
            tools=make_registry(premium_table),
            logger=RequestLogger(tmp_path / "requests.jsonl"),
            **kw,
        )
    return _make
