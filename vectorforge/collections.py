"""SQLite is authoritative; immutable retrieval snapshots are revision cached.

Use a single API worker on the lightweight deployment. SQLite transactions also
protect mutations across workers, but each worker keeps its own bounded cache.
"""

import json
import sqlite3
from contextlib import contextmanager
import uuid
from threading import RLock
import time
import numpy as np
from .chunking import chunk_text
from .embeddings import HashEmbedder, embedding_identity
from .vectorstore import InMemoryVectorStore, Record
from .retrieval import BM25, HNSWIndex, rrf


class CollectionError(ValueError):
    """An expected client-visible state/validation error; never include input text."""


class BackendUnavailable(Exception):
    """A provider failed; details must not leak credentials or document contents."""


class CollectionManager:
    MAX_COLLECTIONS = 200
    MAX_COLLECTION_CHUNKS = 5000
    MAX_TOTAL_CHUNKS = 20000

    def __init__(self, path, embedder=None, reranker=None):
        self.embedder = embedder if embedder is not None else HashEmbedder()
        self.identity = embedding_identity(self.embedder)
        self.reranker = reranker
        self.lock = RLock()
        self.db = sqlite3.connect(str(path), check_same_thread=False, timeout=10)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS collections (
          owner TEXT, name TEXT, model TEXT, dim INTEGER, revision INTEGER DEFAULT 0,
          config TEXT NOT NULL, PRIMARY KEY(owner,name));
        CREATE TABLE IF NOT EXISTS chunks (
          owner TEXT, collection TEXT, id TEXT, doc TEXT, text TEXT, ordinal INTEGER,
          vector BLOB, PRIMARY KEY(owner,collection,id),
          FOREIGN KEY(owner,collection) REFERENCES collections(owner,name) ON DELETE CASCADE);
        """)
        # Serialize migrations across connections as well as threads.
        with self._write():
            columns = {row[1] for row in self.db.execute("PRAGMA table_info(chunks)")}
            if "metadata" not in columns:
                self.db.execute(
                    "ALTER TABLE chunks ADD COLUMN metadata TEXT NOT NULL DEFAULT '{}'"
                )
            columns = {
                row[1] for row in self.db.execute("PRAGMA table_info(collections)")
            }
            if "generation" not in columns:
                self.db.execute(
                    "ALTER TABLE collections ADD COLUMN generation TEXT NOT NULL DEFAULT ''"
                )
            self.db.execute(
                "UPDATE collections SET generation=lower(hex(randomblob(16))) WHERE generation=''"
            )
        self.cache = {}

    @contextmanager
    def _write(self):
        with self.lock:
            # Take the SQLite write lock BEFORE quota reads, not at the first DML.
            with self.db:
                self.db.execute("BEGIN IMMEDIATE")
                yield

    def _embed(self, texts):
        try:
            vectors = np.asarray(self.embedder.embed(texts), dtype=np.float32)
            if (
                vectors.shape != (len(texts), self.embedder.dim)
                or not np.isfinite(vectors).all()
            ):
                raise CollectionError("invalid provider output")
            return vectors
        except Exception:
            # Provider exceptions can contain credentials/input; don't return or log them.
            raise BackendUnavailable(
                "embedding provider unavailable or returned invalid vectors"
            ) from None

    @staticmethod
    def _config(raw):
        try:
            config = json.loads(raw)
            if (
                not isinstance(config, dict)
                or set(config) != {"m", "ef_construction"}
                or any(type(value) is not int for value in config.values())
                or not 2 <= config["m"] <= 64
                or not 64 <= config["ef_construction"] <= 500
            ):
                raise ValueError("invalid configuration")
            return config
        except (ValueError, TypeError):
            raise CollectionError(
                "invalid index configuration; restore a backup"
            ) from None

    def list(self, owner, offset=0, limit=50):
        with self.lock:
            return [
                dict(
                    name=r[0],
                    model=r[1],
                    dimension=r[2],
                    revision=r[3],
                    config=self._config(r[4]),
                )
                for r in self.db.execute(
                    "SELECT name,model,dim,revision,config FROM collections WHERE owner=? ORDER BY name LIMIT ? OFFSET ?",
                    (owner, limit, offset),
                )
            ]

    def create(self, owner, name, m=16, ef_construction=200):
        config = self._config(json.dumps(dict(m=m, ef_construction=ef_construction)))
        with self._write():
            if (
                self.db.execute("SELECT COUNT(*) FROM collections").fetchone()[0]
                >= self.MAX_COLLECTIONS
            ):
                raise CollectionError("server collection capacity reached")
            try:
                self.db.execute(
                    "INSERT INTO collections(owner,name,model,dim,config,generation) VALUES(?,?,?,?,?,?)",
                    (
                        owner,
                        name,
                        self.identity,
                        self.embedder.dim,
                        json.dumps(config),
                        uuid.uuid4().hex,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise CollectionError("collection already exists") from exc

    def _meta(self, owner, name, compatible=True):
        row = self.db.execute(
            "SELECT model,dim,revision,config,generation FROM collections WHERE owner=? AND name=?",
            (owner, name),
        ).fetchone()
        if row is None:
            raise KeyError("collection not found")
        if compatible and (row[0] != self.identity or row[1] != self.embedder.dim):
            raise CollectionError(
                "incompatible embedding space; use the original model or a new collection"
            )
        return row

    def _check_capacity(self, owner, name, doc, added):
        count = self.db.execute(
            "SELECT COUNT(*) FROM chunks WHERE owner=? AND collection=? AND doc!=?",
            (owner, name, doc),
        ).fetchone()[0]
        total = self.db.execute(
            "SELECT COUNT(*) FROM chunks WHERE NOT (owner=? AND collection=? AND doc=?)",
            (owner, name, doc),
        ).fetchone()[0]
        if (
            count + added > self.MAX_COLLECTION_CHUNKS
            or total + added > self.MAX_TOTAL_CHUNKS
        ):
            raise CollectionError("index capacity reached")

    def ingest(self, owner, name, doc, text, metadata=None):
        with self.lock:
            meta = self._meta(
                owner, name
            )  # Authorize before processing text or inference.
            if not text.strip():
                raise CollectionError("document must contain non-whitespace text")
            if len(text) > 200_000:
                raise CollectionError("document exceeds 200000 characters")
            encoded_metadata = json.dumps(metadata or {}, allow_nan=False)
            if len(encoded_metadata.encode()) > 16000:
                raise CollectionError("metadata exceeds 16KB")
            chunks = chunk_text(text, doc, chunk_size=800, overlap=150)
            if len(chunks) > 256:
                raise CollectionError("document exceeds 256 chunks")
            self._check_capacity(owner, name, doc, len(chunks))
            vectors = self._embed([c.text for c in chunks])
            # Inference does not hold a database write lock. Recheck after acquiring it:
            # other processes can consume capacity or recreate the collection meanwhile.
            with self._write():
                current = self._meta(owner, name)
                if current[4] != meta[4]:
                    raise CollectionError("collection changed during ingestion; retry")
                self._check_capacity(owner, name, doc, len(chunks))
                self.db.execute(
                    "DELETE FROM chunks WHERE owner=? AND collection=? AND doc=?",
                    (owner, name, doc),
                )
                self.db.executemany(
                    "INSERT INTO chunks(owner,collection,id,doc,text,ordinal,vector,metadata) VALUES(?,?,?,?,?,?,?,?)",
                    [
                        (
                            owner,
                            name,
                            f"{doc}:{c.chunk_index}",
                            doc,
                            c.text,
                            c.chunk_index,
                            v.tobytes(),
                            encoded_metadata,
                        )
                        for c, v in zip(chunks, vectors)
                    ],
                )
                self.db.execute(
                    "UPDATE collections SET revision=revision+1 WHERE owner=? AND name=?",
                    (owner, name),
                )
                self.cache.pop((owner, name), None)
            return len(chunks)

    def delete(self, owner, name, doc=None):
        with self._write():
            self._meta(owner, name, compatible=False)
            if doc is None:
                self.db.execute(
                    "DELETE FROM collections WHERE owner=? AND name=?", (owner, name)
                )
            else:
                self.db.execute(
                    "DELETE FROM chunks WHERE owner=? AND collection=? AND doc=?",
                    (owner, name, doc),
                )
                self.db.execute(
                    "UPDATE collections SET revision=revision+1 WHERE owner=? AND name=?",
                    (owner, name),
                )
            self.cache.pop((owner, name), None)

    def documents(self, owner, name, offset=0, limit=50):
        with self.lock, self.db:
            self.db.execute("BEGIN")
            self._meta(owner, name, compatible=False)
            return [
                dict(doc_id=r[0], chunks=r[1])
                for r in self.db.execute(
                    "SELECT doc,COUNT(*) FROM chunks WHERE owner=? AND collection=? GROUP BY doc ORDER BY doc LIMIT ? OFFSET ?",
                    (owner, name, limit, offset),
                )
            ]

    def snapshot(self, owner, name):
        with self.lock:
            return self._snapshot(owner, name)

    def _snapshot(self, owner, name):
        # Read revision/generation and rows from the same SQLite snapshot.
        with self.db:
            self.db.execute("BEGIN")
            meta = self._meta(owner, name)
            key = (owner, name)
            token = (meta[4], meta[2])
            if key in self.cache and self.cache[key][0] == token:
                return self.cache[key][1]
            rows = self.db.execute(
                "SELECT id,doc,text,ordinal,vector,metadata FROM chunks WHERE owner=? AND collection=? ORDER BY id",
                key,
            ).fetchall()
        try:
            records = [Record(r[0], r[2], r[1], r[3], json.loads(r[5])) for r in rows]
            if any(not isinstance(r.metadata, dict) for r in records):
                raise ValueError("invalid metadata")
            vectors = (
                np.vstack([np.frombuffer(r[4], dtype=np.float32) for r in rows])
                if rows
                else np.empty((0, meta[1]), dtype=np.float32)
            )
            if vectors.shape != (len(records), meta[1]):
                raise ValueError("invalid vector dimensions")
            exact = InMemoryVectorStore()
            exact.add(vectors, records)
            snap = dict(
                exact=exact, bm25=BM25(records), ann=None, config=self._config(meta[3])
            )
        except CollectionError:
            raise
        except (ValueError, TypeError):
            raise CollectionError(
                "collection data is corrupt or incompatible; restore a backup"
            ) from None
        if len(self.cache) >= 8:
            self.cache.pop(next(iter(self.cache)))
        self.cache[key] = (token, snap)
        return snap

    def search(self, owner, name, query, methods, k=10, ef=64):
        with self.lock:
            self._meta(owner, name)
            if not query.strip() or len(query) > 2000:
                raise CollectionError(
                    "query must contain 1 to 2000 non-blank characters"
                )
            if not methods or any(
                method not in {"exact", "bm25", "hybrid", "hnsw", "rerank"}
                for method in methods
            ):
                raise CollectionError("unknown search method")
            if not 1 <= k <= 100 or not 1 <= ef <= 1000:
                raise CollectionError("invalid search parameters")
            if "rerank" in methods and self.reranker is None:
                raise CollectionError(
                    "reranking is disabled; configure a local cross-encoder"
                )
            methods = list(dict.fromkeys(methods))
            snapshot = self.snapshot(owner, name)
            empty = len(snapshot["exact"]) == 0
            q = (
                self._embed([query])[0]
                if not empty and any(method != "bm25" for method in methods)
                else None
            )
            results = {}
            for method in methods:
                start = time.perf_counter()
                if empty:
                    hits = []
                elif method == "exact":
                    hits = snapshot["exact"].search(q, k)
                elif method == "bm25":
                    hits = snapshot["bm25"].search(query, k)
                elif method == "hybrid":
                    hits = rrf(
                        [
                            snapshot["exact"].search(q, 100),
                            snapshot["bm25"].search(query, 100),
                        ],
                        k,
                    )
                elif method == "rerank":
                    if self.reranker is None:
                        raise CollectionError(
                            "reranking is disabled; configure a local cross-encoder"
                        )
                    candidates = rrf(
                        [
                            snapshot["exact"].search(q, 100),
                            snapshot["bm25"].search(query, 100),
                        ],
                        30,
                    )
                    try:
                        hits = self.reranker.rerank(query, candidates, k)
                        if any(not np.isfinite(hit.score) for hit in hits):
                            raise ValueError("invalid reranker scores")
                    except Exception:
                        raise BackendUnavailable(
                            "reranking provider unavailable or returned invalid scores"
                        ) from None
                elif method == "hnsw":
                    if snapshot["ann"] is None:
                        e = snapshot["exact"]
                        snapshot["ann"] = HNSWIndex(
                            e._vectors, e._records, **snapshot["config"]
                        )
                    hits = snapshot["ann"].search(q, k, ef)
                else:
                    raise CollectionError("unknown search method")
                results[method] = dict(
                    latency_ms=(time.perf_counter() - start) * 1000,
                    hits=[
                        dict(
                            id=h.record.id,
                            doc_id=h.record.doc_id,
                            text=h.record.text,
                            score=h.score,
                            metadata=h.record.metadata,
                        )
                        for h in hits
                    ],
                )
            return results

    def rebuild(self, owner, name):
        with self.lock:
            self._meta(owner, name)
            self.cache.pop((owner, name), None)
            snap = self.snapshot(owner, name)
            e = snap["exact"]
            snap["ann"] = HNSWIndex(e._vectors, e._records, **snap["config"])
            return len(e)
