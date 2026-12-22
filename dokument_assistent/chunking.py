"""Split each page into chunks small enough to search precisely.

Chunks never cross a page boundary, so every search hit has one page number
to cite. The splitter prefers natural breaks: blank lines, then line ends,
then sentence ends, then spaces.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

from .loaders import LoadedDocument

CHUNK_SIZE = 500      # characters; German letters are dense, short chunks keep hits precise
CHUNK_OVERLAP = 80
SEPARATORS = ["\n\n", "\n", ". ", " "]


@dataclass
class Chunk:
    id: str
    doc_id: str
    doc_name: str
    page: int
    text: str


def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    text = text.strip()
    if len(text) <= size:
        return [text] if text else []
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            window = text[start:end]
            for sep in SEPARATORS:
                cut = window.rfind(sep)
                if cut > size * 0.5:
                    end = start + cut + len(sep)
                    break
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def chunk_document(doc_id: str, doc: LoadedDocument) -> list[Chunk]:
    out = []
    for page in doc.pages:
        for i, piece in enumerate(split_text(page.text)):
            digest = hashlib.sha1(f"{doc_id}|{page.number}|{i}|{piece}".encode()).hexdigest()[:16]
            out.append(Chunk(digest, doc_id, doc.name, page.number, piece))
    return out
