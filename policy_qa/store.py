"""Thin wrapper over a persistent Chroma collection."""

from __future__ import annotations

from pathlib import Path

import chromadb

from .embeddings import Embedder


def get_collection(chroma_dir: Path, name: str, embedder: Embedder, reset: bool = False):
    client = chromadb.PersistentClient(path=str(chroma_dir))
    # The embedder name is part of the collection name so switching embedders
    # never mixes vectors of different sizes in one index.
    full_name = f"{name}-{embedder.name}"
    if reset:
        try:
            client.delete_collection(full_name)
        except Exception:  # noqa: BLE001 - not found is fine
            pass
    return client.get_or_create_collection(
        full_name, metadata={"hnsw:space": "cosine"}, embedding_function=None
    )
