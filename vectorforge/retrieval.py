"""Hand-written BM25 and reciprocal rank fusion; hnswlib ANN integration."""

from collections import Counter
import hashlib
import json
import math
import re
from pathlib import Path
from threading import RLock
import numpy as np
from .similarity import l2_normalize, top_k, single_query
from .vectorstore import SearchHit


def tokenize(text: str) -> list[str]:
    """Unicode word tokens, casefolded; no stemming or stop-word removal."""
    return re.findall(r"\w+", text.casefold())


class BM25:
    def __init__(self, records, k1=1.2, b=0.75):
        if not np.isfinite(k1) or k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("invalid BM25 parameters")
        self.records = records
        self.k1, self.b = k1, b
        self.terms = [Counter(tokenize(r.text)) for r in records]
        self.lengths = np.array([sum(t.values()) for t in self.terms])
        self.avg = float(self.lengths.mean()) if records else 1.0
        self.df = Counter(t for terms in self.terms for t in terms)

    def search(self, query, k):
        scores = np.zeros(len(self.records))
        for term in sorted(set(tokenize(query))):
            df = self.df[term]
            idf = math.log1p((len(self.records) - df + 0.5) / (df + 0.5))
            tf = np.array([t[term] for t in self.terms])
            scores += (
                idf
                * tf
                * (self.k1 + 1)
                / (
                    tf
                    + self.k1 * (1 - self.b + self.b * self.lengths / (self.avg or 1.0))
                )
            )
        return [SearchHit(self.records[i], s) for i, s in top_k(scores, k) if s > 0]


def rrf(rankings, k, constant=60):
    scores, records = {}, {}
    for hits in rankings:
        for rank, hit in enumerate(hits, 1):
            rid = hit.record.id
            scores[rid] = scores.get(rid, 0) + 1 / (constant + rank)
            records[rid] = hit.record
    return [
        SearchHit(records[rid], scores[rid])
        for rid in sorted(scores, key=lambda rid: (-scores[rid], rid))[:k]
    ]


class HNSWIndex:
    """hnswlib cosine graph, not a from-scratch HNSW implementation.

    Immutable after construction; a lock protects per-query ef configuration.
    """

    def __init__(self, vectors, records, m=16, ef_construction=200, seed=42):
        import hnswlib

        vectors = l2_normalize(vectors)
        if len(vectors) != len(records) or m < 2 or ef_construction < m:
            raise ValueError("invalid HNSW construction configuration")
        if len({record.id for record in records}) != len(records):
            raise ValueError("duplicate record ID")
        self.records, self.dim = records, vectors.shape[1]
        self.lock = RLock()
        self.config = dict(m=m, ef_construction=ef_construction, seed=seed)
        self.index = hnswlib.Index(space="cosine", dim=self.dim)
        self.index.init_index(
            max_elements=max(1, len(records)),
            M=m,
            ef_construction=ef_construction,
            random_seed=seed,
        )
        if records:
            self.index.add_items(vectors, np.arange(len(records)), num_threads=1)

    def search(self, query, k, ef=64):
        return self.search_batch(single_query(query), k, ef)[0]

    def search_batch(self, queries, k, ef=64):
        queries = l2_normalize(queries)
        if queries.shape[1] != self.dim or k < 0 or ef < 1:
            raise ValueError("invalid HNSW query")
        k = min(k, len(self.records))
        if k == 0 or len(queries) == 0:
            return [[] for _ in queries]
        with self.lock:
            self.index.set_ef(max(ef, k))
            labels, distances = self.index.knn_query(queries, k=k, num_threads=1)
        scores = np.clip(1 - distances, -1.0, 1.0)
        return [
            [SearchHit(self.records[int(i)], float(score)) for i, score in zip(row, ss)]
            for row, ss in zip(labels, scores)
        ]

    def save(self, path):
        path = Path(path)
        with self.lock:
            self.index.save_index(str(path))
            manifest = dict(
                version=1,
                space="cosine",
                dim=self.dim,
                ids=[r.id for r in self.records],
                config=self.config,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
            path.with_suffix(path.suffix + ".json").write_text(json.dumps(manifest))

    @classmethod
    def load(cls, path: str | Path, records, dim):
        import hnswlib

        path = Path(path)
        try:
            manifest = json.loads(path.with_suffix(path.suffix + ".json").read_text())
            config = manifest["config"]
            if (
                not isinstance(config, dict)
                or set(config) != {"m", "ef_construction", "seed"}
                or any(type(value) is not int for value in config.values())
                or config["m"] < 2
                or config["ef_construction"] < config["m"]
            ):
                raise ValueError("invalid HNSW configuration")
            if (
                manifest["version"] != 1
                or manifest["space"] != "cosine"
                or manifest["dim"] != dim
                or manifest["ids"] != [r.id for r in records]
                or manifest["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()
            ):
                raise ValueError("HNSW archive checksum or metadata mismatch")
        except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
            raise ValueError("invalid HNSW manifest") from exc
        obj = cls.__new__(cls)
        obj.config = config
        obj.records, obj.dim = records, dim
        obj.lock = RLock()
        obj.index = hnswlib.Index(space="cosine", dim=dim)
        obj.index.load_index(str(path))
        if obj.index.get_current_count() != len(records):
            raise ValueError("HNSW metadata count mismatch")
        return obj


RERANK_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"


class CrossEncoderReranker:
    """Optional local reranker; candidate text only, no external inference."""

    def __init__(self, model="cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder

        self.model = model
        self.encoder = CrossEncoder(
            model,
            device="cpu",
            local_files_only=True,
            revision=RERANK_REVISION
            if model == "cross-encoder/ms-marco-MiniLM-L-6-v2"
            else None,
        )

    def rerank(self, query, hits, k):
        if not hits:
            return []
        scores = self.encoder.predict([(query, h.record.text) for h in hits])
        return [
            SearchHit(h.record, float(score))
            for score, h in sorted(zip(scores, hits), key=lambda pair: -pair[0])[:k]
        ]
