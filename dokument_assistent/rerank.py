"""Optional re-ranking with a multilingual cross-encoder.

A cross-encoder reads the question and one chunk together and scores how
well they match: more accurate than comparing two separate vectors, but
slower. In this app most questions are about one document of a few pages,
so hybrid search alone usually finds the passage; re-ranking is off by
default (it is a 1.1 GB model) and can be switched on with DOKU_RERANK=1.
The retrieval eval in CI measures whether it helps.
"""
from __future__ import annotations

import os
import sys
from functools import lru_cache

from .embeddings import CACHE_DIR

RERANK_MODEL = os.getenv("DOKU_RERANK_MODEL", "jinaai/jina-reranker-v2-base-multilingual")


@lru_cache(maxsize=1)
def _model():
    try:
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        return TextCrossEncoder(RERANK_MODEL, cache_dir=CACHE_DIR)
    except Exception as e:
        print(f"[rerank] could not load {RERANK_MODEL} ({type(e).__name__}: {str(e)[:120]}); skipping re-ranking.",
              file=sys.stderr)
        return None


def rerank_scores(query: str, texts: list[str]) -> list[float] | None:
    model = _model()
    if model is None or not texts:
        return None
    return [float(s) for s in model.rerank(query, texts)]
