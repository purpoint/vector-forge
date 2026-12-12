"""SQLite is authoritative; immutable retrieval snapshots are revision cached.

Use a single API worker on the lightweight deployment. SQLite transactions also
protect mutations across workers, but each worker keeps its own bounded cache.
"""

import json
import sqlite3
from threading import RLock
import time
import numpy as np
from .chunking import chunk_text
from .embeddings import HashEmbedder, embedding_identity
from .vectorstore import InMemoryVectorStore, Record
from .retrieval import BM25, HNSWIndex, rrf


class CollectionManager:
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
        columns = {row[1] for row in self.db.execute("PRAGMA table_info(chunks)")}
        if "metadata" not in columns:
            self.db.execute(
                "ALTER TABLE chunks ADD COLUMN metadata TEXT NOT NULL DEFAULT '{}'"
            )
            self.db.commit()
        self.cache = {}

    def list(self, owner, offset=0, limit=50):
        with self.lock:
            return [
                dict(
                    name=r[0],
                    model=r[1],
                    dimension=r[2],
                    revision=r[3],
                    config=json.loads(r[4]),
                )
                for r in self.db.execute(
                    "SELECT name,model,dim,revision,config FROM collections WHERE owner=? ORDER BY name LIMIT ? OFFSET ?",
                    (owner, limit, offset),
                )
            ]

    def create(self, owner, name, m=16, ef_construction=200):
        with self.lock, self.db:
            if self.db.execute("SELECT COUNT(*) FROM collections").fetchone()[0] >= 200:
                raise ValueError("server collection capacity reached")
            try:
                self.db.execute(
                    "INSERT INTO collections(owner,name,model,dim,config) VALUES(?,?,?,?,?)",
                    (
                        owner,
                        name,
                        self.identity,
                        self.embedder.dim,
                        json.dumps(dict(m=m, ef_construction=ef_construction)),
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError("collection already exists") from exc

    def _meta(self, owner, name):
        row = self.db.execute(
            "SELECT model,dim,revision,config FROM collections WHERE owner=? AND name=?",
            (owner, name),
        ).fetchone()
        if row is None:
            raise KeyError("collection not found")
        if row[0] != self.identity or row[1] != self.embedder.dim:
            raise ValueError(
                "incompatible embedding space; use the original model or a new collection"
            )
        return row

    def ingest(self, owner, name, doc, text, metadata=None):
        encoded_metadata = json.dumps(metadata or {}, allow_nan=False)
        if len(encoded_metadata.encode()) > 16000:
            raise ValueError("metadata exceeds 16KB")
        chunks = chunk_text(text, doc, chunk_size=800, overlap=150)
        if len(chunks) > 256:
            raise ValueError("document exceeds 256 chunks")
        vectors = np.asarray(
            self.embedder.embed([c.text for c in chunks]), dtype=np.float32
        )
        if (
            vectors.shape != (len(chunks), self.embedder.dim)
            or not np.isfinite(vectors).all()
        ):
            raise ValueError("invalid embedding output")
        with self.lock, self.db:
            self._meta(owner, name)
            count = self.db.execute(
                "SELECT COUNT(*) FROM chunks WHERE owner=? AND collection=? AND doc!=?",
                (owner, name, doc),
            ).fetchone()[0]
            total = self.db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            if count + len(chunks) > 5000 or total + len(chunks) > 20000:
                raise ValueError("index capacity reached")
            self.db.execute(
                "DELETE FROM chunks WHERE owner=? AND collection=? AND doc=?",
                (owner, name, doc),
            )
            self.db.executemany(
                "INSERT INTO chunks VALUES(?,?,?,?,?,?,?,?)",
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
        with self.lock, self.db:
            self._meta(owner, name)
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
        with self.lock:
            self._meta(owner, name)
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
        meta = self._meta(owner, name)
        key = (owner, name)
        if key in self.cache and self.cache[key][0] == meta[2]:
            return self.cache[key][1]
        rows = self.db.execute(
            "SELECT id,doc,text,ordinal,vector,metadata FROM chunks WHERE owner=? AND collection=? ORDER BY id",
            key,
        ).fetchall()
        records = [Record(r[0], r[2], r[1], r[3], json.loads(r[5])) for r in rows]
        vectors = (
            np.vstack([np.frombuffer(r[4], dtype=np.float32) for r in rows])
            if rows
            else np.empty((0, meta[1]), dtype=np.float32)
        )
        exact = InMemoryVectorStore()
        exact.add(vectors, records)
        snap = dict(
            exact=exact, bm25=BM25(records), ann=None, config=json.loads(meta[3])
        )
        if len(self.cache) >= 8:
            self.cache.pop(next(iter(self.cache)))
        self.cache[key] = (meta[2], snap)
        return snap

    def search(self, owner, name, query, methods, k=10, ef=64):
        with self.lock:
            snapshot = self.snapshot(owner, name)
            q = self.embedder.embed([query])[0]
            results = {}
            for method in methods:
                start = time.perf_counter()
                if method == "exact":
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
                        raise ValueError(
                            "reranking is disabled; configure a local cross-encoder"
                        )
                    candidates = rrf(
                        [
                            snapshot["exact"].search(q, 100),
                            snapshot["bm25"].search(query, 100),
                        ],
                        30,
                    )
                    hits = self.reranker.rerank(query, candidates, k)
                elif method == "hnsw":
                    if snapshot["ann"] is None:
                        e = snapshot["exact"]
                        snapshot["ann"] = HNSWIndex(
                            e._vectors, e._records, **snapshot["config"]
                        )
                    hits = snapshot["ann"].search(q, k, ef)
                else:
                    raise ValueError("unknown search method")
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
