"""Split page text into overlapping chunks that never cross a page boundary.

Keeping each chunk inside one page means every chunk has exactly one page
number, so citations can point to a real page. The cost is that a sentence
running over a page break is split; see the README's known limitations.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100


@dataclass(frozen=True)
class Chunk:
    text: str
    file: str
    page: int  # 1-based
    index: int  # position of the chunk within its page

    @property
    def id(self) -> str:
        return f"{self.file}::p{self.page}::c{self.index}"


def normalise(text: str) -> str:
    """Collapse the ragged whitespace pypdf produces."""
    text = text.replace("\u00ad", "")  # soft hyphens
    text = re.sub(r"-\n(\w)", r"\1", text)  # words hyphenated across lines
    return re.sub(r"\s+", " ", text).strip()


def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split into pieces of at most `size` chars, overlapping by about `overlap`.

    Cuts at the last space before the limit so words are not broken, unless a
    single "word" is longer than the window.
    """
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    text = text.strip()
    if not text:
        return []
    pieces: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind(" ", start + overlap + 1, end)
            if cut != -1:
                end = cut
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= len(text):
            break
        next_start = end - overlap
        # start the overlap on a word boundary
        space = text.find(" ", next_start, end)
        start = space + 1 if space != -1 else next_start
    return pieces


def chunk_pages(
    pages: list[str], file: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page_no, raw in enumerate(pages, start=1):
        for i, piece in enumerate(split_text(normalise(raw), size, overlap)):
            chunks.append(Chunk(text=piece, file=file, page=page_no, index=i))
    return chunks
