"""One user's session: the documents they opened, their fact sheets, and the search index.

    ws = Workspace(llm=make_llm())
    entry = ws.add_pdf("samples/re_001.pdf")      # read (+OCR), classify, extract, index
    entry.extraction.values                       # the validated fact sheet

Nothing is written to disk: when the session ends, the documents are gone.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .embeddings import Embedder
from .extract import Classification, ExtractionResult, classify, extract_fields
from .index import DocumentIndex
from .llm import LLM
from .loaders import LoadedDocument, load_pdf


@dataclass
class DocEntry:
    doc_id: str
    doc: LoadedDocument
    classification: Classification
    extraction: ExtractionResult | None
    pdf_bytes: bytes = b""   # kept in memory so the app can show the page a value came from


def _slug(name: str) -> str:
    stem = Path(name).stem.lower()
    return re.sub(r"[^a-z0-9]+", "_", stem).strip("_") or "dokument"


class Workspace:
    def __init__(self, llm: LLM | None = None, embedder: Embedder | None | str = "auto"):
        self.llm = llm
        self.docs: dict[str, DocEntry] = {}
        self.index = DocumentIndex(embedder)

    def add_pdf(self, source: str | Path | bytes, name: str | None = None, extract: bool = True) -> DocEntry:
        if isinstance(source, (str, Path)):
            name = name or Path(source).name
            source = Path(source).read_bytes()
        doc = load_pdf(source, name=name)
        doc_id = base = _slug(doc.name)
        n = 2
        while doc_id in self.docs:
            doc_id, n = f"{base}_{n}", n + 1
        cls = classify(doc, self.llm)
        extraction = None
        if extract and self.llm is not None:
            extraction = extract_fields(doc, self.llm, doc_type=cls.doc_type)
            extraction.classification = cls
        entry = DocEntry(doc_id, doc, cls, extraction, source)
        self.docs[doc_id] = entry
        self.index.add(doc_id, doc)
        return entry

    def remove(self, doc_id: str) -> None:
        self.docs.pop(doc_id, None)
        self.index.remove(doc_id)
