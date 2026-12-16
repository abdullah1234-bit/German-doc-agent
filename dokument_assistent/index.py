"""Step 7: search over the documents of one session.

Everything lives in memory and disappears when the session ends: no
database of personal documents on disk (data minimisation, DSGVO Art. 5).
For a few documents of a few pages, a NumPy matrix of vectors is all the
"vector database" we need. (The first project used Chroma because it kept a
whole folder of documents between runs.)

Modes:
  bm25           keywords only
  vector         multilingual embeddings only
  hybrid         both, merged with Reciprocal Rank Fusion (default)
  hybrid_rerank  hybrid, then a cross-encoder re-scores the candidates
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from . import rerank
from .bm25 import BM25
from .chunking import Chunk, chunk_document
from .embeddings import Embedder, default_embedder
from .loaders import LoadedDocument

MODES = ("bm25", "vector", "hybrid", "hybrid_rerank")
DEFAULT_MODE = "hybrid_rerank" if os.getenv("DOKU_RERANK") == "1" else "hybrid"
RRF_K = 60
CANDIDATES = 20


@dataclass
class Hit:
    chunk: Chunk
    score: float

    @property
    def page(self) -> int:
        return self.chunk.page


def rrf_fuse(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion over lists of chunk positions: score = sum of 1 / (k + rank)."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


class DocumentIndex:
    def __init__(self, embedder: Embedder | None | str = "auto", mode: str = DEFAULT_MODE):
        self.embedder = default_embedder() if embedder == "auto" else embedder
        self.mode = mode
        self.chunks: list[Chunk] = []
        self.vectors = np.zeros((0, 1), dtype=np.float32)
        self._bm25: BM25 | None = None

    def add(self, doc_id: str, doc: LoadedDocument) -> int:
        new = chunk_document(doc_id, doc)
        if not new:
            return 0
        if self.embedder is not None:
            vecs = self.embedder.embed([c.text for c in new])
            self.vectors = vecs if not self.chunks else np.vstack([self.vectors, vecs])
        self.chunks.extend(new)
        self._bm25 = None
        return len(new)

    def remove(self, doc_id: str) -> None:
        keep = [i for i, c in enumerate(self.chunks) if c.doc_id != doc_id]
        self.chunks = [self.chunks[i] for i in keep]
        if self.embedder is not None and len(self.vectors):
            self.vectors = self.vectors[keep]
        self._bm25 = None

    # ---------------------------------------------------------------- search
    def _allowed(self, doc_ids: set[str] | None) -> list[int]:
        return [i for i, c in enumerate(self.chunks) if doc_ids is None or c.doc_id in doc_ids]

    def _bm25_rank(self, query: str, allowed: list[int]) -> list[int]:
        if self._bm25 is None:
            self._bm25 = BM25([c.text for c in self.chunks])
        scores = self._bm25.scores(query)
        return [i for i in sorted(allowed, key=lambda i: scores[i], reverse=True) if scores[i] > 0][:CANDIDATES]

    def _vector_rank(self, query: str, allowed: list[int]) -> list[int]:
        if self.embedder is None or not allowed:
            return []
        q = self.embedder.embed([query])[0]
        sims = self.vectors[allowed] @ q
        order = np.argsort(-sims)[:CANDIDATES]
        return [allowed[j] for j in order]

    def search(self, query: str, k: int = 5, doc_ids: set[str] | None = None, mode: str | None = None) -> list[Hit]:
        mode = mode or self.mode
        if mode not in MODES:
            raise ValueError(f"Unknown mode {mode!r}; use one of {MODES}")
        allowed = self._allowed(doc_ids)
        if not allowed:
            return []
        if self.embedder is None and mode != "bm25":
            mode = "bm25"   # no embedding model available: keywords only
        if mode == "bm25":
            return [Hit(self.chunks[i], 1.0 / r) for r, i in enumerate(self._bm25_rank(query, allowed)[:k], 1)]
        if mode == "vector":
            return [Hit(self.chunks[i], 1.0 / r) for r, i in enumerate(self._vector_rank(query, allowed)[:k], 1)]
        fused = rrf_fuse([self._vector_rank(query, allowed), self._bm25_rank(query, allowed)])
        if mode == "hybrid_rerank":
            cands = [i for i, _ in fused[:CANDIDATES]]
            scores = rerank.rerank_scores(query, [self.chunks[i].text for i in cands])
            if scores is not None:
                ranked = sorted(zip(cands, scores), key=lambda x: x[1], reverse=True)
                return [Hit(self.chunks[i], s) for i, s in ranked[:k]]
        return [Hit(self.chunks[i], s) for i, s in fused[:k]]
