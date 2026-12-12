"""Vector storage behind a single interface.

This is where our day-one scaling decision becomes real. The VectorStore
abstract class is a contract: every backend must support add() and search().
InMemoryVectorStore implements it with the hand-written cosine code from
similarity.py. A future PgVectorStore would implement the SAME contract with
Postgres + pgvector — and the rest of the engine would never notice the swap.
"""

from __future__ import annotations

import json
from zipfile import BadZipFile
from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

from .similarity import l2_normalize, top_k, single_query
from threading import RLock


@dataclass
class Record:
    """A stored chunk: its text plus where it came from."""

    id: str
    text: str
    doc_id: str
    chunk_index: int
    metadata: dict


@dataclass
class SearchHit:
    """A search result: the matching record and its similarity score."""

    record: Record
    score: float


class VectorStore(ABC):
    """The contract every storage backend must follow."""

    @abstractmethod
    def add(self, vectors: np.ndarray, records: list[Record]) -> None: ...

    @abstractmethod
    def search(self, query_vector: np.ndarray, k: int) -> list[SearchHit]: ...

    @abstractmethod
    def __len__(self) -> int: ...


class InMemoryVectorStore(VectorStore):
    """Exact cosine search over an in-memory numpy matrix.

    Holds all vectors in one (n, dim) array and all records in a parallel
    list. Search is a single normalize + matrix multiply, so a few tens of
    thousands of chunks return in milliseconds.
    """

    def __init__(self):
        self._vectors = None
        self._records = []
        self._lock = RLock()

    def add(self, vectors: np.ndarray, records: list[Record]) -> None:
        vectors = l2_normalize(vectors)
        if vectors.shape[0] != len(records):
            raise ValueError("vectors and records length mismatch")
        with self._lock:
            ids = [r.id for r in self._records] + [r.id for r in records]
            if len(set(ids)) != len(ids):
                raise ValueError("duplicate record ID; replace the document instead")
            if self._vectors is not None and vectors.shape[1] != self._vectors.shape[1]:
                raise ValueError("embedding dimension mismatch")
            self._vectors = (
                vectors.copy()
                if self._vectors is None
                else np.vstack((self._vectors, vectors))
            )
            self._records.extend(records)

    def search(self, query_vector: np.ndarray, k: int) -> list[SearchHit]:
        return self.search_batch(single_query(query_vector), k)[0]

    def search_batch(self, queries: np.ndarray, k: int) -> list[list[SearchHit]]:
        queries = l2_normalize(queries)
        if k < 0:
            raise ValueError("k must be nonnegative")
        with self._lock:
            if self._vectors is None:
                return [[] for _ in queries]
            if queries.shape[1] != self._vectors.shape[1]:
                raise ValueError("embedding dimension mismatch")
            # Bound the score matrix to at most 32 queries per block.
            result = []
            for offset in range(0, len(queries), 32):
                scores = queries[offset : offset + 32] @ self._vectors.T
                np.clip(scores, -1.0, 1.0, out=scores)
                result.extend(
                    [
                        [SearchHit(self._records[i], s) for i, s in top_k(row, k)]
                        for row in scores
                    ]
                )
            return result

    def delete(self, doc_id: str) -> int:
        with self._lock:
            keep = [i for i, r in enumerate(self._records) if r.doc_id != doc_id]
            removed = len(self._records) - len(keep)
            if self._vectors is not None:
                self._vectors = self._vectors[keep]
            self._records = [self._records[i] for i in keep]
            return removed

    def __len__(self) -> int:
        with self._lock:
            return len(self._records)

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        with self._lock:
            vectors = (
                self._vectors
                if self._vectors is not None
                else np.empty((0, 1), dtype=np.float32)
            )
            # One atomic archive prevents mismatched records and vectors.
            with open(directory / "index.tmp", "wb") as f:
                np.savez(
                    f,
                    vectors=vectors,
                    records=json.dumps([asdict(r) for r in self._records]),
                    initialized=self._vectors is not None,
                )
            (directory / "index.tmp").replace(directory / "index.npz")

    @classmethod
    def load(cls, directory: str | Path) -> "InMemoryVectorStore":
        store = cls()
        try:
            directory = Path(directory)
            if (directory / "index.npz").exists():
                with np.load(directory / "index.npz", allow_pickle=False) as data:
                    records = [Record(**r) for r in json.loads(str(data["records"]))]
                    vectors = data["vectors"]
                    initialized = (
                        bool(data["initialized"])
                        if "initialized" in data.files
                        else not (not records and vectors.shape == (0, 1))
                    )
                    if initialized:
                        store.add(vectors, records)
                    elif records or vectors.shape != (0, 1):
                        raise ValueError("invalid empty index")
            else:
                # Read the original export format, validating before publishing.
                records = [
                    Record(**json.loads(line))
                    for line in (directory / "records.jsonl").read_text().splitlines()
                ]
                if records or (directory / "vectors.npy").exists():
                    store.add(
                        np.load(directory / "vectors.npy", allow_pickle=False), records
                    )
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            BadZipFile,
            EOFError,
            UnicodeError,
        ) as exc:
            raise ValueError("corrupt or incompatible index archive") from exc
        return store


class PgVectorStore(VectorStore):
    """Scaling path: Postgres + pgvector. (Documented stub.)

    The whole point of the VectorStore interface is that this class can
    replace InMemoryVectorStore with zero changes upstream. When the corpus
    outgrows memory, you implement these three methods against Postgres:

        CREATE EXTENSION IF NOT EXISTS vector;
        CREATE TABLE chunks (
            id TEXT PRIMARY KEY, doc_id TEXT, chunk_index INT,
            text TEXT, metadata JSONB, embedding VECTOR(256)
        );
        CREATE INDEX ON chunks USING hnsw (embedding vector_cosine_ops);

    Search becomes one SQL query (<=> is cosine distance, so score = 1 - dist):

        SELECT *, 1 - (embedding <=> %(q)s) AS score
        FROM chunks ORDER BY embedding <=> %(q)s LIMIT %(k)s;

    Left unimplemented so the project runs with no database.
    """

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "PgVectorStore is the documented scaling path. "
            "Use InMemoryVectorStore for the from-scratch implementation."
        )

    def add(self, vectors, records): ...
    def search(self, query_vector, k): ...
    def __len__(self):
        return 0
