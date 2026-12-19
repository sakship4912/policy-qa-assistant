from policy_qa.chunking import CHUNK_OVERLAP, CHUNK_SIZE, chunk_pages, normalise, split_text
from policy_qa.ingest import chunk_pdf

from .conftest import POLICIES


def test_split_respects_size_and_overlaps():
    text = " ".join(f"word{i}" for i in range(600))
    pieces = split_text(text)
    assert len(pieces) > 1
    assert all(len(p) <= CHUNK_SIZE for p in pieces)
    for a, b in zip(pieces, pieces[1:], strict=False):
        # the start of each piece is repeated from the end of the previous one
        assert b[:40] in a
        assert len(a) > CHUNK_OVERLAP


def test_split_never_breaks_words():
    text = " ".join(["insurance"] * 300)
    for p in split_text(text):
        assert set(p.split()) == {"insurance"}


def test_short_and_empty_text():
    assert split_text("") == []
    assert split_text("short text") == ["short text"]


def test_normalise_joins_hyphenated_words_and_spaces():
    assert normalise("hospital-\nisation  covers\n\nthis") == "hospitalisation covers this"


def test_chunks_keep_page_numbers():
    chunks = chunk_pages(["page one text", "", "page three text"], file="x.pdf")
    assert [(c.page, c.text) for c in chunks] == [(1, "page one text"), (3, "page three text")]
    assert chunks[0].id == "x.pdf::p1::c0"


def test_pdf_chunks_have_correct_pages():
    chunks = chunk_pdf(POLICIES / "demo_health_policy.pdf")
    assert {c.page for c in chunks} == {1, 2, 3, 4, 5}
    assert all(len(c.text) <= CHUNK_SIZE for c in chunks)
    cataract = [c for c in chunks if "cataract" in c.text]
    assert cataract and all(c.page == 3 for c in cataract)


def test_ingest_stores_metadata(retriever):
    got = retriever.collection.get(include=["metadatas"])
    files = {m["file"] for m in got["metadatas"]}
    assert files == {"demo_health_policy.pdf", "demo_motor_policy.pdf"}
    assert all(m["page"] >= 1 for m in got["metadatas"])
