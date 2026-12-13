"""In-memory cosine retriever over product blurbs and policy sections.

The corpus is a few hundred short chunks, so a numpy matrix is enough.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from shopping_agent.backend import ShoppingService
from shopping_agent.rag.chunks import DocumentChunk, load_corpus
from shopping_agent.rag.embeddings import EmbeddingClient, cosine_similarity


@dataclass
class RetrievalHit:
    chunk: DocumentChunk
    score: float


class InMemoryRetriever:
    """Numpy cosine retriever over the product + policy corpus."""

    def __init__(self, embedder: EmbeddingClient, service: ShoppingService | None = None) -> None:
        self.embedder = embedder
        self.service = service
        self.chunks: list[DocumentChunk] = []
        self._matrix: np.ndarray | None = None

    def build(self) -> InMemoryRetriever:
        """Load the corpus, embed every chunk, and store the matrix."""
        self.chunks = load_corpus(self.service)
        if not self.chunks:
            self._matrix = np.zeros((0, 1), dtype=np.float32)
            return self
        self._matrix = self.embedder.encode([chunk.text for chunk in self.chunks])
        return self

    def retrieve(self, query: str, *, top_k: int = 5, source: str | None = None) -> list[RetrievalHit]:
        """Embed the query, score it against the index, and return the top hits."""
        if self._matrix is None:
            self.build()
        assert self._matrix is not None
        if not self.chunks or top_k <= 0:
            return []
        query_vec = self.embedder.encode([query])[0]
        scores = cosine_similarity(query_vec, self._matrix)
        order = scores.argsort()[::-1]
        hits: list[RetrievalHit] = []
        for index in order:
            chunk = self.chunks[int(index)]
            if source and chunk.source != source:
                continue
            hits.append(RetrievalHit(chunk=chunk, score=float(scores[int(index)])))
            if len(hits) >= top_k:
                break
        return hits
