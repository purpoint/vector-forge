"""Embedding providers: text in, vectors out.

The pipeline depends only on the small `Embedder` contract below, so we can
swap providers (offline now, a real model later) without touching anything
else. That one design choice is what makes the engine scalable.

HashEmbedder is our offline starter: deterministic, no API key, no network.
Each word is hashed into a fixed bucket; texts that share words land near
each other. Enough to run the whole pipeline -- but lexical, not semantic.

VoyageEmbedder is the real, semantic embedder (Voyage AI; explicit hosted-provider opt-in). It
understands meaning, so a question worded differently from the source text
still matches. It plugs in through the same Embedder contract.
"""

from __future__ import annotations

import hashlib
import os
from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Embedder(Protocol):
    """The contract every embedder must follow."""

    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashEmbedder:
    """Offline, deterministic embedder. No API key needed.

    Each word maps to a bucket; we count bucket hits to build the vector.
    Texts with overlapping words get similar vectors. Stable and fast,
    but understands words, not meaning.
    """

    def __init__(self, dim: int = 256):
        if dim < 1:
            raise ValueError("embedding dimension must be positive")
        self.dim = dim

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for word in text.lower().split():
            bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim
            vec[bucket] += 1.0
        return vec

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._embed_one(t) for t in texts])


class VoyageEmbedder:
    """Opt-in hosted embeddings using the small HTTPX extra, not the broad SDK.

    Implements https://docs.voyageai.com/reference/embeddings-api. Keep input_type
    unset for compatibility with existing stored Voyage vectors. No automatic
    retries or redirects: neither should duplicate paid calls or forward a key.
    """

    def __init__(
        self,
        model: str = "voyage-4-lite",
        dim: int = 1024,
        *,
        api_key: str | None = None,
        timeout: float = 30.0,
        transport=None,
    ):
        import httpx

        key = api_key if api_key is not None else os.getenv("VOYAGE_API_KEY")
        if not key or not key.strip():
            raise ValueError("VOYAGE_API_KEY is required for Voyage embeddings")
        if dim < 1 or not model.strip() or not np.isfinite(timeout) or timeout <= 0:
            raise ValueError("invalid Voyage configuration")
        self.model, self.dim = model, dim
        self._client = httpx.Client(
            headers={"Authorization": "Bearer " + key},
            timeout=timeout,
            follow_redirects=False,
            transport=transport,
        )

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        if len(texts) > 1000:
            raise ValueError("Voyage batches must contain at most 1000 texts")
        payload = dict(
            input=texts,
            model=self.model,
            input_type=None,
            truncation=True,
            output_dtype="float",
        )
        if self.dim != 1024:
            payload["output_dimension"] = self.dim
        response = self._client.post(
            "https://api.voyageai.com/v1/embeddings", json=payload
        )
        response.raise_for_status()
        try:
            body = response.json()
            rows = body["data"]
            if body.get("model", self.model) != self.model or not isinstance(
                rows, list
            ):
                raise ValueError("wrong response model/data")
            if any(type(row["index"]) is not int for row in rows):
                raise ValueError("invalid indices")
            rows = sorted(rows, key=lambda row: row["index"])
            if [row["index"] for row in rows] != list(range(len(texts))):
                raise ValueError("missing or duplicate response indices")
            vectors = np.asarray([row["embedding"] for row in rows], dtype=np.float32)
            if (
                vectors.shape != (len(texts), self.dim)
                or not np.isfinite(vectors).all()
            ):
                raise ValueError("invalid embedding output")
            return vectors
        except (ValueError, KeyError, TypeError, AttributeError):
            raise ValueError("invalid Voyage embedding response") from None

    def close(self):
        self._client.close()


MINILM_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


class LocalSemanticEmbedder:
    """Optional CPU sentence-transformers provider; model downloads are explicit."""

    def __init__(
        self, model="sentence-transformers/all-MiniLM-L6-v2", local_files_only=True
    ):
        from sentence_transformers import SentenceTransformer

        self.model = model
        self.revision = (
            MINILM_REVISION
            if model == "sentence-transformers/all-MiniLM-L6-v2"
            else None
        )
        self._encoder = SentenceTransformer(
            model,
            device="cpu",
            local_files_only=local_files_only,
            revision=self.revision,
        )
        self.dim = self._encoder.get_sentence_embedding_dimension()

    def embed(self, texts):
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        return self._encoder.encode(
            texts, normalize_embeddings=True, convert_to_numpy=True
        )


def embedding_identity(embedder):
    model = getattr(embedder, "model", "md5-whitespace-v1")
    revision = getattr(embedder, "revision", None)
    return f"{type(embedder).__name__}:{model}{'@' + revision if revision else ''}:{embedder.dim}"
