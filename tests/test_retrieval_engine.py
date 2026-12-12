from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pytest
from fastapi.testclient import TestClient
from vectorforge.collections import CollectionManager
from vectorforge.embeddings import HashEmbedder
from vectorforge.retrieval import BM25, HNSWIndex, rrf, tokenize
from vectorforge.similarity import cosine_similarity, l2_normalize, top_k
from vectorforge.vectorstore import InMemoryVectorStore, Record
from eval.quality import metrics


def records(n):
    return [Record(str(i), str(i), str(i), 0, {}) for i in range(n)]


def test_exact_matches_original_and_batch():
    rng = np.random.default_rng(7)
    vectors = rng.normal(size=(701, 37))
    queries = rng.normal(size=(11, 37))
    store = InMemoryVectorStore()
    store.add(vectors, records(701))
    for q, hits in zip(queries, store.search_batch(queries, 17)):
        expected = top_k(cosine_similarity(q, vectors), 17)
        assert [h.record.id for h in hits] == [str(i) for i, _ in expected]
        np.testing.assert_allclose(
            [h.score for h in hits], [s for _, s in expected], atol=1e-6
        )


@pytest.mark.parametrize(
    "vectors",
    [
        np.array([[np.nan, 1]]),
        np.array([[np.inf, 0]]),
        np.zeros((3, 0)),
        np.zeros((2, 3, 4)),
    ],
)
def test_bad_vectors(vectors):
    with pytest.raises(ValueError):
        l2_normalize(vectors)


def test_extreme_norms_and_ties():
    normalized = l2_normalize(np.array([[3e38, 3e38], [0, 0]], dtype=np.float32))
    assert np.isfinite(normalized).all()
    assert np.linalg.norm(normalized[0]) == pytest.approx(1)
    assert top_k(np.zeros(100), 3) == [(0, 0), (1, 0), (2, 0)]
    assert top_k(np.ones(4), 0) == []
    with pytest.raises(ValueError):
        top_k(np.ones(4), -1)


def test_duplicate_and_dimension_validation_atomic():
    s = InMemoryVectorStore()
    s.add(np.ones((2, 4)), records(2))
    with pytest.raises(ValueError):
        s.add(np.ones((2, 4)), records(2))
    with pytest.raises(ValueError):
        s.add(np.ones((1, 5)), [Record("new", "", "new", 0, {})])
    with pytest.raises(ValueError):
        s.search(np.ones(3), 2)
    assert len(s) == 2


def test_delete_save_empty_and_corruption(tmp_path):
    s = InMemoryVectorStore()
    s.add(np.ones((2, 4)), records(2))
    s.delete("0")
    s.delete("1")
    s.save(tmp_path)
    assert len(InMemoryVectorStore.load(tmp_path)) == 0
    (tmp_path / "index.npz").write_bytes(b"broken")
    with pytest.raises(ValueError, match="corrupt"):
        InMemoryVectorStore.load(tmp_path)


def test_hnsw_recall_and_restore(tmp_path):
    pytest.importorskip("hnswlib")
    rng = np.random.default_rng(12)
    v = rng.normal(size=(1000, 32))
    q = rng.normal(size=(30, 32))
    s = InMemoryVectorStore()
    s.add(v, records(1000))
    ann = HNSWIndex(v, records(1000))
    exact = s.search_batch(q, 10)
    approx = ann.search_batch(q, 10, 200)
    recall = np.mean(
        [
            len({h.record.id for h in a} & {h.record.id for h in b}) / 10
            for a, b in zip(exact, approx)
        ]
    )
    assert recall >= 0.95
    ann.save(tmp_path / "ann.bin")
    loaded = HNSWIndex.load(tmp_path / "ann.bin", records(1000), 32)
    assert [h.record.id for h in loaded.search(q[0], 10, 200)] == [
        h.record.id for h in approx[0]
    ]
    with pytest.raises(ValueError):
        loaded.search(np.ones(7), 3)


def test_bm25_and_fusion():
    rec = [
        Record("a", "Café rare_xenon rare_xenon", "a", 0, {}),
        Record("b", "common words", "b", 0, {}),
    ]
    bm = BM25(rec)
    assert tokenize("CAFÉ, rare_xenon!") == ["café", "rare_xenon"]
    assert bm.search("rare_xenon", 2)[0].record.id == "a"
    assert bm.search("absent", 2) == []
    hits = bm.search("rare_xenon", 2)
    assert rrf([hits, hits], 1)[0].score == pytest.approx(2 / 61)
    assert BM25([]).search("x", 2) == []


def test_metric_denominators_and_deduplication():
    m = metrics(["a", "a", "wrong", "b"], {"a": 2, "b": 1}, 3)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == 1
    assert m["mrr"] == 1
    assert m["ndcg"] < 1
    assert metrics([], {"a": 1}, 10) == dict(
        hit=0, recall=0, precision=0, mrr=0, ndcg=0
    )


def test_restart_replace_delete_and_model_identity(tmp_path):
    path = tmp_path / "collections.db"
    m = CollectionManager(path)
    m.create("alice", "notes")
    m.ingest("alice", "notes", "d", "cats purr")
    restarted = CollectionManager(path)
    assert (
        restarted.search("alice", "notes", "cats", ["exact"])["exact"]["hits"][0][
            "text"
        ]
        == "cats purr"
    )
    restarted.ingest("alice", "notes", "d", "dogs bark")
    assert restarted.documents("alice", "notes") == [dict(doc_id="d", chunks=1)]
    assert (
        restarted.search("alice", "notes", "dogs", ["exact"])["exact"]["hits"][0][
            "text"
        ]
        == "dogs bark"
    )
    other = CollectionManager(path, HashEmbedder(64))
    with pytest.raises(ValueError, match="incompatible"):
        other.search("alice", "notes", "dogs", ["exact"])
    with pytest.raises(KeyError):
        m.search("bob", "notes", "cats", ["exact"])
    assert m.list("bob") == []
    restarted.delete("alice", "notes", "d")
    assert (
        restarted.search("alice", "notes", "cats", ["exact", "bm25", "hybrid"])[
            "exact"
        ]["hits"]
        == []
    )
    restarted.delete("alice", "notes")
    assert restarted.list("alice") == []


def test_concurrent_mutations_and_reads(tmp_path):
    m = CollectionManager(tmp_path / "db")
    m.create("owner", "test")

    def operation(i):
        m.ingest("owner", "test", f"d{i}", "alpha beta")
        hits = m.search("owner", "test", "alpha", ["exact", "bm25", "hybrid"])
        assert all(h["text"] == "alpha beta" for h in hits["exact"]["hits"])
        if i % 2 == 0:
            m.delete("owner", "test", f"d{i}")

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(operation, range(30)))
    assert len(m.documents("owner", "test")) == 15
    assert m.db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


def test_failed_replacement_rolls_back(tmp_path):
    m = CollectionManager(tmp_path / "db")
    m.create("a", "b")
    m.ingest("a", "b", "d", "original")
    m.db.execute(
        "CREATE TRIGGER fail BEFORE INSERT ON chunks BEGIN SELECT RAISE(ABORT, 'test failure'); END;"
    )
    import sqlite3

    with pytest.raises(sqlite3.IntegrityError):
        m.ingest("a", "b", "d", "replacement")
    assert (
        m.search("a", "b", "original", ["exact"])["exact"]["hits"][0]["text"]
        == "original"
    )


def test_api_isolation_and_lifecycle(tmp_path, monkeypatch):
    from vectorforge import api

    monkeypatch.setattr(api, "manager", CollectionManager(tmp_path / "db"))
    with TestClient(api.app) as alice, TestClient(api.app) as bob:
        assert alice.post("/collections", json={"name": "private"}).status_code == 201
        assert (
            alice.post(
                "/collections/private/documents",
                json={"text": "private alpha", "doc_id": "d"},
            ).status_code
            == 200
        )
        assert bob.get("/collections").json() == []
        assert (
            bob.post(
                "/collections/private/search", json={"question": "alpha"}
            ).status_code
            == 404
        )
        assert bob.delete("/collections/private").status_code == 404
        for method in ["exact", "bm25", "hybrid"]:
            r = alice.post(
                "/collections/private/search",
                json={"question": "alpha", "methods": [method]},
            )
            assert r.status_code == 200 and r.json()[method]["hits"]
        assert (
            alice.post(
                "/collections/private/documents", json={"text": "a" * 200001}
            ).status_code
            == 422
        )
        assert alice.post("/collections", json={"name": "../bad"}).status_code == 422
        assert (
            alice.post(
                "/collections/private/search", json={"question": "a", "k": 0}
            ).status_code
            == 422
        )
        assert (
            alice.post(
                "/collections/private/search",
                json={"question": "a", "methods": ["bad"]},
            ).status_code
            == 422
        )
        assert alice.post("/ingest", content=b"x" * 300001).status_code == 413
        assert alice.get("/ready").status_code == 200
        assert alice.delete("/collections/private/documents/d").status_code == 200
        assert alice.get("/collections/private/documents").json() == []
        assert alice.delete("/collections/private").status_code == 200


def test_corrupt_persistent_vectors_fail_closed(tmp_path):
    m = CollectionManager(tmp_path / "db")
    m.create("a", "b")
    m.ingest("a", "b", "d", "alpha")
    m.db.execute("UPDATE chunks SET vector=?", (b"broken",))
    m.db.commit()
    m.cache.clear()
    with pytest.raises(ValueError):
        m.search("a", "b", "alpha", ["exact"])


def test_rate_limit_and_safe_html(tmp_path, monkeypatch):
    from vectorforge import api

    monkeypatch.setattr(api, "manager", CollectionManager(tmp_path / "db"))
    monkeypatch.setattr(api, "rate_windows", {})
    with TestClient(api.app) as client:
        for _ in range(120):
            assert client.get("/health").status_code == 200
        assert client.get("/health").status_code == 429
    page = (__import__("pathlib").Path(api.STATIC_DIR) / "index.html").read_text()
    assert "innerHTML" not in page


def test_reranking_is_explicit_and_candidates_bounded(tmp_path):
    class FakeReranker:
        def rerank(self, query, hits, k):
            assert len(hits) <= 30
            return list(reversed(hits))[:k]

    m = CollectionManager(tmp_path / "db")
    m.create("a", "b")
    m.ingest("a", "b", "d", "alpha")
    with pytest.raises(ValueError, match="disabled"):
        m.search("a", "b", "alpha", ["rerank"])
    m.reranker = FakeReranker()
    assert m.search("a", "b", "alpha", ["rerank"])["rerank"]["hits"][0]["doc_id"] == "d"


def test_hnsw_corruption_and_record_order(tmp_path):
    pytest.importorskip("hnswlib")
    index = HNSWIndex(np.eye(3), records(3))
    path = tmp_path / "index.bin"
    index.save(path)
    with pytest.raises(ValueError, match="metadata"):
        HNSWIndex.load(path, list(reversed(records(3))), 3)
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        HNSWIndex.load(path, records(3), 3)


def test_document_metadata_persistence(tmp_path):
    path = tmp_path / "db"
    m = CollectionManager(path)
    m.create("a", "b")
    m.ingest("a", "b", "d", "alpha", {"source": "manual", "page": 2})
    restored = CollectionManager(path)
    assert restored.snapshot("a", "b")["exact"]._records[0].metadata == {
        "source": "manual",
        "page": 2,
    }
    with pytest.raises(ValueError, match="metadata"):
        m.ingest("a", "b", "d", "alpha", {"data": "x" * 16001})


def test_legacy_index_import(tmp_path):
    from dataclasses import asdict
    import json

    np.save(tmp_path / "vectors.npy", np.eye(3))
    (tmp_path / "records.jsonl").write_text(
        "\n".join(json.dumps(asdict(r)) for r in records(3))
    )
    loaded = InMemoryVectorStore.load(tmp_path)
    assert loaded.search(np.array([0, 1, 0]), 1)[0].record.id == "1"


def test_tiny_vectors_normalize_idempotently():
    v = np.array([[1e-40, 1e-40]], dtype=np.float32)
    a = l2_normalize(v)
    np.testing.assert_allclose(a, l2_normalize(a), atol=1e-7)
    assert np.linalg.norm(a) == pytest.approx(1)


def test_long_unpunctuated_chunk_limits():
    from vectorforge.chunking import chunk_text

    text = "x" * 2500
    chunks = chunk_text(text, "d", chunk_size=800, overlap=150)
    assert len(chunks) == 4
    assert all(len(c.text) <= 800 for c in chunks)
    for size, overlap in [(0, 0), (10, -1)]:
        with pytest.raises(ValueError):
            chunk_text("x", "d", size, overlap)
