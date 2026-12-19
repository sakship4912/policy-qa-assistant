"""Index policy PDFs: read pages with pypdf, chunk, embed, store in Chroma.

Usage:  python -m policy_qa.ingest [--reset]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from pypdf import PdfReader

from .chunking import Chunk, chunk_pages
from .config import Settings
from .embeddings import Embedder, make_embedder
from .store import get_collection

log = logging.getLogger(__name__)


def read_pdf_pages(path: Path) -> list[str]:
    reader = PdfReader(str(path))
    return [(page.extract_text() or "") for page in reader.pages]


def chunk_pdf(path: Path) -> list[Chunk]:
    return chunk_pages(read_pdf_pages(path), file=path.name)


def ingest(
    policies_dir: Path, chroma_dir: Path, collection: str, embedder: Embedder, reset: bool = False
) -> int:
    pdfs = sorted(policies_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"no PDFs in {policies_dir}")
    col = get_collection(chroma_dir, collection, embedder, reset=reset)
    total = 0
    for pdf in pdfs:
        chunks = chunk_pdf(pdf)
        empty_pages = sum(1 for p in read_pdf_pages(pdf) if not p.strip())
        if empty_pages:
            log.warning("%s: %d pages had no extractable text (scanned?)", pdf.name, empty_pages)
        if not chunks:
            continue
        col.upsert(
            ids=[c.id for c in chunks],
            documents=[c.text for c in chunks],
            embeddings=embedder.embed_documents([c.text for c in chunks]),
            metadatas=[{"file": c.file, "page": c.page, "chunk": c.index} for c in chunks],
        )
        log.info("%s: %d chunks", pdf.name, len(chunks))
        total += len(chunks)
    return total


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reset", action="store_true", help="drop and rebuild the index")
    args = p.parse_args()
    s = Settings()
    n = ingest(
        s.policies_dir, s.chroma_dir, s.collection,
        make_embedder(s.embeddings, s.gemini_api_key), reset=args.reset,
    )
    print(f"Indexed {n} chunks from {s.policies_dir}")


if __name__ == "__main__":
    main()
