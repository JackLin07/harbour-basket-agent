"""Embedding helpers and notes on which backend to pick.

Already implemented:
  - l2_normalize and cosine_similarity (numpy)
  - EmbeddingClient protocol
  - HashingEmbedder: a *toy* offline baseline so the retriever can be wired
    without downloading a model or paying for an API. Do not present this as
    the RAG solution in the README — swap it for a real embedder.

Choose one real backend (notes below) and implement encode().

1) sentence-transformers (local, free, no key)
   Official quickstart: https://sbert.net/docs/quickstart.html
   Good default for a laptop demo: "sentence-transformers/all-MiniLM-L6-v2"
   (384-d, fast). Better quality: "sentence-transformers/all-mpnet-base-v2".
   pip install 'harbour-basket-agent[rag]'  or  pip install sentence-transformers
   Then: SentenceTransformer(model).encode(texts, normalize_embeddings=True)

2) OpenAI embeddings API
   Official guide: https://developers.openai.com/api/docs/guides/embeddings
   Model: text-embedding-3-small (cheap, strong).
   client.embeddings.create(model=..., input=texts)

3) Azure OpenAI embeddings (relevant to the Coles listing: AI Foundry)
   Same API shape, but you point the client at AZURE_OPENAI_ENDPOINT and an
   embedding deployment name. Nice to mention in the README even if you demo
   with (1) or (2) in the local demo.

Cosine search over ~200 short chunks does not need a vector database. A numpy
matrix is enough at this scale. In production, use Azure AI Search
or Cosmos DB vector index — leave that for the "what I would do in production"
README section.
"""

from __future__ import annotations

import hashlib
from typing import Any, Protocol, runtime_checkable

import numpy as np

Vector = np.ndarray


def l2_normalize(matrix: Vector) -> Vector:
    """Normalize vectors along the last axis. Zero rows stay zero."""
    array = np.asarray(matrix, dtype=np.float32)
    if array.ndim == 1:
        denom = np.linalg.norm(array)
        return array if denom == 0 else array / denom
    denom = np.linalg.norm(array, axis=1, keepdims=True)
    denom = np.where(denom == 0, 1.0, denom)
    return array / denom


def cosine_similarity(query: Vector, documents: Vector) -> Vector:
    """Return a 1-D array of cosine similarities between query and each document row.

    Inputs are L2-normalized if they are not already.
    """
    query_vec = l2_normalize(np.asarray(query, dtype=np.float32).reshape(-1))
    docs = np.asarray(documents, dtype=np.float32)
    if docs.ndim == 1:
        docs = docs.reshape(1, -1)
    docs = l2_normalize(docs)
    return docs @ query_vec


@runtime_checkable
class EmbeddingClient(Protocol):
    def encode(self, texts: list[str]) -> Vector:
        """Return an (n, d) float32 array, ideally already L2-normalized."""
        ...


class HashingEmbedder:
    """Toy hashed bag-of-words embedder. Deterministic, no network, weak quality.

    Use this only to prove your retriever wiring, then replace it.
    """

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def encode(self, texts: list[str]) -> Vector:
        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in text.lower().split():
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                index = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if digest[4] % 2 == 0 else -1.0
                matrix[row, index] += sign
        return l2_normalize(matrix)


class SentenceTransformerEmbedder:
    """Local embedder. Requires the optional ``rag`` extra (sentence-transformers)."""

    def __init__(self, model_name: str) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is not installed. "
                "pip install 'harbour-basket-agent[rag]' or set EMBEDDING_PROVIDER=hashing."
            ) from exc
        self._model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> Vector:
        encoded = self._model.encode(texts, normalize_embeddings=True)
        return np.asarray(encoded, dtype=np.float32)


class OpenAIEmbedder:
    """OpenAI or Azure embeddings. xAI chat keys are not used here."""

    def __init__(self, settings: Any | None = None) -> None:
        from shopping_agent.config import Settings, get_settings

        self.settings: Settings = settings or get_settings()
        provider = self.settings.embedding_provider.strip().lower()
        try:
            if provider == "azure":
                from openai import AzureOpenAI

                if not self.settings.azure_openai_api_key or not self.settings.azure_openai_endpoint:
                    raise ValueError("Azure embeddings need AZURE_OPENAI_API_KEY and AZURE_OPENAI_ENDPOINT.")
                self._client = AzureOpenAI(
                    api_key=self.settings.azure_openai_api_key,
                    azure_endpoint=self.settings.azure_openai_endpoint,
                    api_version=self.settings.azure_openai_api_version,
                )
                deployment = self.settings.azure_openai_embedding_deployment
                if not deployment:
                    raise ValueError("Azure embeddings need AZURE_OPENAI_EMBEDDING_DEPLOYMENT.")
                self._model = deployment
            else:
                from openai import OpenAI

                if not self.settings.openai_api_key:
                    raise ValueError("OpenAI embeddings need OPENAI_API_KEY.")
                self._client = OpenAI(api_key=self.settings.openai_api_key)
                self._model = self.settings.openai_embedding_model
        except ImportError as exc:
            raise ImportError("pip install 'harbour-basket-agent[llm]' to use API embeddings.") from exc

    def encode(self, texts: list[str]) -> Vector:
        response = self._client.embeddings.create(model=self._model, input=texts)
        rows = [item.embedding for item in response.data]
        return l2_normalize(np.asarray(rows, dtype=np.float32))


def build_embedder(settings: Any | None = None) -> EmbeddingClient:
    """Pick an embedder from settings.

    sentence-transformers is the default, but it is an optional extra. When
    that package is missing, this falls back to the hashing embedder so the
    retriever still runs offline. That fallback is a wiring baseline, not the
    quality you would ship.
    """
    import warnings

    from shopping_agent.config import get_settings

    settings = settings or get_settings()
    provider = settings.embedding_provider.strip().lower()
    if provider == "hashing":
        return HashingEmbedder()
    if provider in {"openai", "azure"}:
        return OpenAIEmbedder(settings)
    if provider in {"sentence-transformers", "sentence_transformers", "local"}:
        try:
            return SentenceTransformerEmbedder(settings.sentence_transformers_model)
        except ImportError:
            warnings.warn(
                "sentence-transformers is not installed; using the hashing embedder. "
                "Install the rag extra for real semantic search.",
                stacklevel=2,
            )
            return HashingEmbedder()
    warnings.warn(f"Unknown EMBEDDING_PROVIDER {provider!r}; using the hashing embedder.", stacklevel=2)
    return HashingEmbedder()
