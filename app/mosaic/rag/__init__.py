"""Evidence retrieval (RAG) over clinical guidelines and literature."""
from __future__ import annotations

from ..contracts import Retriever
from .bm25 import BM25Retriever
from .corpus import load_corpus


def build_retriever(kind: str = "bm25", model_name: str | None = None) -> Retriever:
    """``bm25`` (default, no dependencies), ``dense`` or ``hybrid`` (need sentence-transformers)."""
    corpus = load_corpus()
    if kind == "bm25":
        return BM25Retriever(corpus)
    from .dense import GENERAL_MODEL, DenseRetriever, HybridRetriever
    dense = DenseRetriever(corpus, model_name=model_name or GENERAL_MODEL)
    if kind == "dense":
        return dense
    if kind == "hybrid":
        return HybridRetriever([BM25Retriever(corpus), dense])
    raise ValueError(f"unknown retriever kind: {kind}")


__all__ = ["BM25Retriever", "build_retriever", "load_corpus"]
