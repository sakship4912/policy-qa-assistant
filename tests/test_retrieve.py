import pytest

from .conftest import HEALTH


@pytest.mark.parametrize("question, file, page", [
    ("waiting period for cataract", HEALTH, 3),
    ("room rent limit ICU charges", HEALTH, 2),
    ("compulsory deductible own damage claim cc", "demo_motor_policy.pdf", 2),
])
def test_right_page_in_top_k(retriever, question, file, page):
    hits = retriever.retrieve(question, k=4)
    assert (file, page) in {(h.file, h.page) for h in hits}


def test_scores_sorted_and_k_respected(retriever):
    hits = retriever.retrieve("free look period", k=3)
    assert len(hits) == 3
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
