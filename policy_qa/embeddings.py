"""Embedding back ends. All return one list[float] per input text."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class LocalEmbedder:
    """all-MiniLM-L6-v2 via Chroma's bundled ONNX runtime: free, no PyTorch.

    The ~80 MB model is downloaded once on first use and cached.
    """

    name = "local-minilm"

    def __init__(self) -> None:
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

        self._fn = DefaultEmbeddingFunction()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [list(map(float, v)) for v in self._fn(texts)]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class GeminiEmbedder:
    name = "gemini-embedding"

    def __init__(self, api_key: str, model: str = "gemini-embedding-001") -> None:
        from google import genai

        self._client = genai.Client(api_key=api_key)
        self._model = model

    def _embed(self, texts: list[str], task: str) -> list[list[float]]:
        from google.genai import types

        out: list[list[float]] = []
        for i in range(0, len(texts), 100):  # API batch limit
            resp = self._client.models.embed_content(
                model=self._model,
                contents=texts[i : i + 100],
                config=types.EmbedContentConfig(task_type=task),
            )
            out.extend(e.values for e in resp.embeddings)
        return out

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "RETRIEVAL_QUERY")[0]


class HashEmbedder:
    """Deterministic bag-of-words hashing embedder.

    Used in unit tests and CI so no model download or API key is needed. It is
    a lexical matcher, not a semantic one: never use it for real eval numbers.
    """

    name = "hash-bow"
    _STOP = {"the", "a", "an", "of", "to", "is", "in", "and", "or", "for", "what", "how", "does",
             "do", "my", "i", "be", "are", "on", "under", "this", "policy", "with", "by", "if"}

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            if tok in self._STOP:
                continue
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


def make_embedder(kind: str, gemini_api_key: str = "") -> Embedder:
    if kind == "local":
        return LocalEmbedder()
    if kind == "gemini":
        if not gemini_api_key:
            raise RuntimeError("EMBEDDINGS=gemini needs GEMINI_API_KEY")
        return GeminiEmbedder(gemini_api_key)
    if kind == "hash":
        return HashEmbedder()
    raise ValueError(f"unknown EMBEDDINGS value: {kind!r}")
