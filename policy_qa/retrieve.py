"""Top-k retrieval over the policy index.

Usage:  python -m policy_qa.retrieve "what is the waiting period for cataract?"
"""

from __future__ import annotations

import sys
from dataclasses import asdict, dataclass

from .config import Settings
from .embeddings import Embedder, make_embedder
from .store import get_collection


@dataclass(frozen=True)
class RetrievedChunk:
    text: str
    file: str
    page: int
    score: float  # cosine similarity, higher is better

    def as_source(self) -> dict:
        d = asdict(self)
        d.pop("text")
        return d


class Retriever:
    def __init__(self, collection, embedder: Embedder) -> None:
        self.collection = collection
        self.embedder = embedder

    @classmethod
    def from_settings(cls, s: Settings) -> Retriever:
        emb = make_embedder(s.embeddings, s.gemini_api_key)
        return cls(get_collection(s.chroma_dir, s.collection, emb), emb)

    def count(self) -> int:
        return self.collection.count()

    def retrieve(self, question: str, k: int = 4) -> list[RetrievedChunk]:
        n = self.count()
        if n == 0:
            return []
        res = self.collection.query(
            query_embeddings=[self.embedder.embed_query(question)],
            n_results=min(k, n),
            include=["documents", "metadatas", "distances"],
        )
        return [
            RetrievedChunk(text=doc, file=meta["file"], page=int(meta["page"]),
                           score=round(1.0 - float(dist), 4))
            for doc, meta, dist in zip(
                res["documents"][0], res["metadatas"][0], res["distances"][0], strict=True
            )
        ]


def main() -> None:
    s = Settings()
    q = " ".join(sys.argv[1:]) or "What is the waiting period for pre-existing diseases?"
    for c in Retriever.from_settings(s).retrieve(q, k=s.top_k):
        print(f"[{c.file}, p{c.page}] score={c.score:.3f}  {c.text[:140]}...")


if __name__ == "__main__":
    main()
