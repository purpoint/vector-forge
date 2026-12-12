"""Hand-written vector similarity — the heart of VectorForge.

No vector database does the work here. We compute cosine similarity ourselves
with numpy and pick the top-k matches by brute force. For a corpus that fits
in memory this is exact and fast. The scaling path (pgvector / an ANN index)
lives behind the VectorStore interface, so this code never has to change.

Cosine similarity measures the ANGLE between two vectors, ignoring length:
    cos(a, b) = (a . b) / (||a|| * ||b||)
Same direction -> 1.0, perpendicular -> 0.0, opposite -> -1.0.
Direction carries meaning; length is just how much text. So we compare direction.
"""

from __future__ import annotations

import numpy as np


def l2_normalize(matrix: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Scale each row to length 1.

    Once vectors are unit-length, cosine similarity becomes a plain dot
    product (the denominator is 1), so we normalize once and skip dividing
    by norms on every comparison. Zero rows stay zero. Float64 norms support finite float32 extremes;
    eps is retained as a compatibility argument.
    """
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix[np.newaxis, :]
    if matrix.ndim != 2 or matrix.shape[1] == 0 or not np.isfinite(matrix).all():
        raise ValueError("expected finite vectors with positive dimension")
    # Float64 norms avoid overflow for finite float32 inputs.
    norms = np.linalg.norm(matrix.astype(np.float64), axis=1, keepdims=True)
    return (matrix / np.where(norms > 0, norms, 1.0)).astype(np.float32)


def single_query(query: np.ndarray) -> np.ndarray:
    """Validate a single vector without flattening accidental batches/matrices."""
    query = np.asarray(query, dtype=np.float32)
    if query.ndim == 1:
        return query[np.newaxis, :]
    if query.ndim == 2 and query.shape[0] == 1:
        return query
    raise ValueError("expected one query vector; use search_batch for batches")


def cosine_similarity(query: np.ndarray, corpus: np.ndarray) -> np.ndarray:
    """Cosine similarity between one query vector and every corpus row.

    Returns a 1-D array of scores in [-1, 1], one per corpus row.
    """
    query = l2_normalize(single_query(query))  # shape (1, d)
    corpus = l2_normalize(corpus)  # shape (n, d)
    # (1, d) . (d, n) -> (1, n) -> (n,)
    return np.clip((query @ corpus.T).ravel(), -1.0, 1.0)


def top_k(scores: np.ndarray, k: int) -> list[tuple[int, float]]:
    """Return the (index, score) of the k highest scores, best first.

    Uses argpartition for an O(n) partial selection, then sorts only the k
    survivors. A full sort would be O(n log n) and we never need the tail
    ordered.
    """
    scores = np.asarray(scores)
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("expected finite one-dimensional scores")
    if k < 0:
        raise ValueError("k must be nonnegative")
    n = len(scores)
    k = min(k, n)
    if k == 0:
        return []
    threshold = np.partition(scores, n - k)[n - k]
    above = np.flatnonzero(scores > threshold)
    tied = np.flatnonzero(scores == threshold)[: k - len(above)]
    selected = np.concatenate((above, tied))
    ordered = selected[np.lexsort((selected, -scores[selected]))]
    return [(int(i), float(scores[i])) for i in ordered]
