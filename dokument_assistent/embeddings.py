"""Turn text into vectors with a multilingual model.

paraphrase-multilingual-MiniLM-L12-v2 maps German and English (and ~50 more
languages) into the same vector space. So the English question "When do I
have to pay?" lands near the German sentence "Zahlbar bis: 26.03.2026".
The English-only model from the first project could not do that.

It runs on the CPU through fastembed (ONNX, no PyTorch), about 220 MB,
downloaded on first use. If it cannot be loaded (offline, blocked network),
search falls back to keyword search only and says so once.
"""
from __future__ import annotations

import hashlib
import os
import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

EMBEDDING_MODEL = os.getenv("DOKU_EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
CACHE_DIR = os.getenv("FASTEMBED_CACHE_PATH") or str(Path.home() / ".cache" / "fastembed")


class Embedder:
    name = "base"

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return one unit-length vector per text (rows), so a dot product is the cosine similarity."""
        raise NotImplementedError


class FastEmbedder(Embedder):
    def __init__(self, model: str = EMBEDDING_MODEL):
        from fastembed import TextEmbedding

        self.name = model
        self.model = TextEmbedding(model, cache_dir=CACHE_DIR)

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = np.array(list(self.model.embed(texts)), dtype=np.float32)
        return vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9)


class HashEmbedder(Embedder):
    """A toy embedder for tests: hashes words into a fixed-size vector. No download, not multilingual."""

    name = "hash"

    def __init__(self, dim: int = 256):
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                out[row, int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


@lru_cache(maxsize=1)
def default_embedder() -> Embedder | None:
    try:
        return FastEmbedder()
    except Exception as e:  # missing package, no network, ...
        print(f"[embeddings] could not load {EMBEDDING_MODEL} ({type(e).__name__}: {str(e)[:120]}); "
              "using keyword search only.", file=sys.stderr)
        return None
