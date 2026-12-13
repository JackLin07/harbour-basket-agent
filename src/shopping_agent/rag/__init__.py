"""RAG helpers: chunk loading, embeddings, and an in-memory retriever."""

from shopping_agent.rag.chunks import DocumentChunk, load_corpus
from shopping_agent.rag.embeddings import cosine_similarity, l2_normalize

__all__ = ["DocumentChunk", "load_corpus", "cosine_similarity", "l2_normalize"]
