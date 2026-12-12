"""Review regressions: costly inference, isolation, transactions and legacy clients."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from urllib.parse import quote
import numpy as np
import pytest
from fastapi.testclient import TestClient
from vectorforge.collections import CollectionManager, BackendUnavailable
from vectorforge.embeddings import HashEmbedder


class CountingEmbedder(HashEmbedder):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        return super().embed(texts)


def test_authorize_and_check_quota_before_inference(tmp_path):
    e = CountingEmbedder()
    m = CollectionManager(tmp_path / "db", e)
    m.create("owner", "notes")
    with pytest.raises(KeyError):
        m.ingest("stranger", "notes", "d", "private")
    assert e.calls == 0
    m.MAX_TOTAL_CHUNKS = 0
    with pytest.raises(ValueError, match="capacity"):
        m.ingest("owner", "notes", "d", "private")
    assert e.calls == 0
    other = CollectionManager(tmp_path / "db", HashEmbedder(64))
    other._embed = lambda texts: pytest.fail("incompatible collection must not embed")
    with pytest.raises(ValueError, match="incompatible"):
        other.ingest("owner", "notes", "d", "text")


def test_bm25_and_disabled_rerank_never_call_embedding(tmp_path):
    e = CountingEmbedder()
    m = CollectionManager(tmp_path / "db", e)
    m.create("a", "b")
    m.ingest("a", "b", "d", "alpha")
    calls = e.calls
    assert m.search("a", "b", "alpha", ["bm25"])["bm25"]["hits"]
    with pytest.raises(ValueError, match="disabled"):
        m.search("a", "b", "alpha", ["exact", "rerank"])
    assert e.calls == calls


def test_replacement_at_global_capacity(tmp_path):
    m = CollectionManager(tmp_path / "db")
    m.MAX_TOTAL_CHUNKS = 1
    m.create("a", "b")
    m.ingest("a", "b", "d", "alpha")
    m.ingest("a", "b", "d", "replacement")
    assert (
        m.search("a", "b", "replacement", ["exact"])["exact"]["hits"][0]["text"]
        == "replacement"
    )


def test_quota_is_atomic_across_database_connections(tmp_path):
    path = tmp_path / "db"
    a = CollectionManager(path)
    b = CollectionManager(path)
    a.create("a", "b")
    a.MAX_TOTAL_CHUNKS = b.MAX_TOTAL_CHUNKS = 1
    barrier = Barrier(2)
    # Both processes/connection owners pass their preflight before either writes.
    for manager in (a, b):
        original = manager._embed

        def embed(texts, original=original):
            result = original(texts)
            barrier.wait(timeout=5)
            return result

        manager._embed = embed

    def ingest(pair):
        m, doc = pair
        try:
            m.ingest("a", "b", doc, "alpha")
            return "ok"
        except ValueError as exc:
            assert "capacity" in str(exc)
            return "full"

    with ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(ingest, [(a, "one"), (b, "two")])) == ["full", "ok"]
    assert len(a.documents("a", "b")) == 1


def test_cache_generation_changes_on_recreation(tmp_path):
    path = tmp_path / "db"
    a = CollectionManager(path)
    b = CollectionManager(path)
    a.create("a", "b")
    a.ingest("a", "b", "d", "old")
    assert a.search("a", "b", "old", ["exact"])["exact"]["hits"][0]["text"] == "old"
    b.delete("a", "b")
    b.create("a", "b")
    b.ingest("a", "b", "d", "new")
    # Same name, ID and revision, different durable collection generation.
    assert a.search("a", "b", "new", ["exact"])["exact"]["hits"][0]["text"] == "new"


def test_model_change_does_not_prevent_listing_or_deletion(tmp_path):
    path = tmp_path / "db"
    a = CollectionManager(path)
    a.create("a", "b")
    a.ingest("a", "b", "d", "alpha")
    b = CollectionManager(path, HashEmbedder(64))
    assert b.documents("a", "b") == [{"doc_id": "d", "chunks": 1}]
    b.delete("a", "b", "d")
    b.delete("a", "b")
    assert b.list("a") == []


def test_provider_failure_is_sanitized(tmp_path, monkeypatch):
    from vectorforge import api

    e = CountingEmbedder()
    m = CollectionManager(tmp_path / "db", e)
    m.create("a", "b")

    def broken(texts):
        raise ValueError("SECRET provider credential; PRIVATE input")

    e.embed = broken
    with pytest.raises(BackendUnavailable, match="provider unavailable") as exc:
        m.ingest("a", "b", "d", "private")
    assert "SECRET" not in str(exc.value)
    monkeypatch.setattr(api, "manager", m)
    with TestClient(api.app) as client:
        assert client.post("/collections", json={"name": "notes"}).status_code == 201
        response = client.post("/collections/notes/documents", json={"text": "private"})
        assert response.status_code == 503
        assert "SECRET" not in response.text and "PRIVATE" not in response.text
        # Lexical retrieval still works while the embedding provider is down.
        assert (
            client.post(
                "/collections/notes/search",
                json={"question": "alpha", "methods": ["bm25"]},
            ).status_code
            == 200
        )


def test_legacy_nullable_k_and_source_ids(tmp_path, monkeypatch):
    from vectorforge import api

    monkeypatch.setattr(api, "manager", CollectionManager(tmp_path / "db"))
    with TestClient(api.app) as client:
        doc = "https://example.org/manual.pdf#part 1"
        r = client.post("/ingest", json={"doc_id": doc, "text": "alpha document"})
        assert r.status_code == 200 and r.json()["doc_id"] == doc
        r = client.post("/query", json={"question": "alpha", "k": None})
        assert r.status_code == 200 and r.json()["context"][0]["doc_id"] == doc
        assert {"answer", "citations", "context"} <= r.json().keys()
        assert (
            client.delete(
                "/collections/default/documents/" + quote(doc, safe="")
            ).status_code
            == 200
        )
        assert client.get("/collections/default/documents").json() == []
        assert (
            client.post(
                "/collections/default/search", json={"question": "alpha", "k": None}
            ).status_code
            == 422
        )


def test_origin_guards_and_private_cache_headers(tmp_path, monkeypatch):
    from vectorforge import api

    monkeypatch.setattr(api, "manager", CollectionManager(tmp_path / "db"))
    with TestClient(api.app) as client:
        assert (
            client.post(
                "/collections",
                json={"name": "notes"},
                headers={"Origin": "http://testserver"},
            ).status_code
            == 201
        )
        for headers in (
            {"Origin": "https://evil.test"},
            {"Origin": "null"},
            {"Sec-Fetch-Site": "cross-site"},
        ):
            assert (
                client.delete("/collections/notes", headers=headers).status_code == 403
            )
            assert (
                client.post("/collections/notes/rebuild", headers=headers).status_code
                == 403
            )
        r = client.get("/collections")
        assert r.json()[0]["name"] == "notes"
        assert (
            r.headers["cache-control"] == "no-store" and "Cookie" in r.headers["vary"]
        )
        assert (
            client.delete(
                "/collections/notes", headers={"Origin": "http://testserver"}
            ).status_code
            == 200
        )


@pytest.mark.parametrize("backend", ["exact", "hnsw", "reference"])
def test_single_query_rejects_matrix_disguised_as_vector(backend):
    from vectorforge.vectorstore import InMemoryVectorStore, Record
    from vectorforge.retrieval import HNSWIndex
    from vectorforge.similarity import cosine_similarity

    rec = [Record("d", "alpha", "d", 0, {})]
    vectors = np.ones((1, 4))
    if backend == "reference":
        with pytest.raises(ValueError, match="one query"):
            cosine_similarity(np.ones((2, 2)), vectors)
    else:
        if backend == "hnsw":
            pytest.importorskip("hnswlib")
            store = HNSWIndex(vectors, rec)
        else:
            store = InMemoryVectorStore()
            store.add(vectors, rec)
        with pytest.raises(ValueError, match="one query"):
            store.search(np.ones((2, 2)), 1)


def test_bm25_length_normalization_with_empty_documents():
    import math
    from vectorforge.retrieval import BM25
    from vectorforge.vectorstore import Record

    rec = [Record("a", "term", "a", 0, {}), Record("b", "", "b", 0, {})]
    # avgdl=.5, document length=1: do not clamp avgdl to one.
    score = BM25(rec).search("term", 1)[0].score
    expected = math.log(2) * 2.2 / (1 + 1.2 * (0.25 + 0.75 * 2))
    assert score == pytest.approx(expected)


def test_cosine_scores_remain_bounded_and_empty_ann_batch():
    from vectorforge.vectorstore import InMemoryVectorStore, Record
    from vectorforge.retrieval import HNSWIndex
    from vectorforge.similarity import cosine_similarity

    v = np.array([[1, 2, 3, 4]], dtype=np.float32)
    rec = [Record("a", "", "a", 0, {})]
    store = InMemoryVectorStore()
    store.add(v, rec)
    assert -1 <= store.search(v[0], 1)[0].score <= 1
    assert -1 <= cosine_similarity(v[0], v)[0] <= 1
    pytest.importorskip("hnswlib")
    ann = HNSWIndex(v, rec)
    assert ann.search_batch(np.empty((0, 4)), 1) == []
    assert -1 <= ann.search(v[0], 1)[0].score <= 1


def test_blank_replacement_does_not_delete_document(tmp_path):
    e = CountingEmbedder()
    m = CollectionManager(tmp_path / "db", e)
    m.create("a", "b")
    m.ingest("a", "b", "d", "original")
    calls = e.calls
    with pytest.raises(ValueError, match="non-whitespace"):
        m.ingest("a", "b", "d", "   ")
    assert m.documents("a", "b") == [{"doc_id": "d", "chunks": 1}]
    assert e.calls == calls


@pytest.mark.parametrize("legacy", [False, True])
def test_uninitialized_empty_export_can_accept_vectors_after_restore(tmp_path, legacy):
    from vectorforge.vectorstore import InMemoryVectorStore, Record

    if legacy:
        (tmp_path / "records.jsonl").write_text("")
    else:
        InMemoryVectorStore().save(tmp_path)
    restored = InMemoryVectorStore.load(tmp_path)
    restored.add(np.ones((1, 64)), [Record("a", "alpha", "a", 0, {})])
    assert len(restored) == 1


def test_truncated_zip_archive_fails_as_value_error(tmp_path):
    from vectorforge.vectorstore import InMemoryVectorStore

    (tmp_path / "index.npz").write_bytes(b"PK\x03\x04" + b"broken archive")
    with pytest.raises(ValueError, match="corrupt"):
        InMemoryVectorStore.load(tmp_path)


def test_invalid_persisted_configuration_fails_safely(tmp_path):
    m = CollectionManager(tmp_path / "db")
    m.create("a", "b")
    with m.db:
        m.db.execute("UPDATE collections SET config='[]'")
    with pytest.raises(ValueError, match="configuration"):
        m.rebuild("a", "b")
    # Recovery/deletion does not depend on the invalid derived-index configuration.
    m.delete("a", "b")


def test_existing_schema_migrates_without_losing_documents(tmp_path):
    import sqlite3
    from vectorforge.embeddings import embedding_identity

    path = tmp_path / "db"
    db = sqlite3.connect(path)
    db.executescript("""
    CREATE TABLE collections(owner TEXT,name TEXT,model TEXT,dim INTEGER,revision INTEGER DEFAULT 0,config TEXT,PRIMARY KEY(owner,name));
    CREATE TABLE chunks(owner TEXT,collection TEXT,id TEXT,doc TEXT,text TEXT,ordinal INTEGER,vector BLOB,PRIMARY KEY(owner,collection,id));
    """)
    with db:
        db.execute(
            "INSERT INTO collections VALUES(?,?,?,?,?,?)",
            (
                "a",
                "b",
                embedding_identity(HashEmbedder()),
                256,
                1,
                '{"m":16,"ef_construction":200}',
            ),
        )
        db.execute(
            "INSERT INTO chunks VALUES(?,?,?,?,?,?,?)",
            (
                "a",
                "b",
                "d:0",
                "d",
                "alpha",
                0,
                np.ones(256, dtype=np.float32).tobytes(),
            ),
        )
    db.close()
    m = CollectionManager(path)
    assert m.search("a", "b", "alpha", ["exact"])["exact"]["hits"][0]["text"] == "alpha"
    assert m._meta("a", "b")[4]
    assert m.db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


def test_structured_logs_exclude_paths_payloads_and_tokens(tmp_path, monkeypatch):
    import io
    import json
    import logging
    from vectorforge import api

    monkeypatch.setattr(api, "manager", CollectionManager(tmp_path / "db"))
    output = io.StringIO()
    handler = logging.StreamHandler(output)
    api.logger.addHandler(handler)
    try:
        with TestClient(api.app) as client:
            r = client.post(
                "/ingest", json={"doc_id": "PRIVATE-ID", "text": "PRIVATE-PASSAGE"}
            )
            assert r.status_code == 200
            cookie = client.cookies.get("vf_session")
            r = client.delete(
                "/collections/default/documents/PRIVATE-ID",
                headers={"Origin": "https://evil.test"},
            )
            assert r.status_code == 403 and r.headers["cache-control"] == "no-store"
            assert r.headers["x-frame-options"] == "DENY"
        rows = [json.loads(line) for line in output.getvalue().splitlines()]
        assert {row["status"] for row in rows} == {200, 403}
        assert all(
            set(row) == {"event", "method", "status", "latency_ms"} for row in rows
        )
        assert "PRIVATE" not in output.getvalue() and cookie not in output.getvalue()
    finally:
        api.logger.removeHandler(handler)


@pytest.mark.parametrize("doc", [".", ".."])
def test_dot_source_ids_can_be_deleted_without_deleting_collection(
    tmp_path, monkeypatch, doc
):
    from vectorforge import api

    monkeypatch.setattr(api, "manager", CollectionManager(tmp_path / "db"))
    with TestClient(api.app) as client:
        assert (
            client.post("/ingest", json={"doc_id": doc, "text": "alpha"}).status_code
            == 200
        )
        assert (
            client.delete(
                "/collections/default/documents", params={"doc_id": doc}
            ).status_code
            == 200
        )
        assert client.get("/collections/default/documents").json() == []
        assert client.get("/collections").json()[0]["name"] == "default"


def test_hnsw_missing_configuration_is_a_validation_error(tmp_path):
    import json
    from vectorforge.retrieval import HNSWIndex
    from vectorforge.vectorstore import Record

    pytest.importorskip("hnswlib")
    records = [Record("d", "", "d", 0, {})]
    index = HNSWIndex(np.ones((1, 4)), records)
    path = tmp_path / "ann.bin"
    index.save(path)
    manifest = path.with_suffix(".bin.json")
    data = json.loads(manifest.read_text())
    del data["config"]
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="manifest"):
        HNSWIndex.load(path, records, 4)


def test_empty_search_does_not_run_inference(tmp_path):
    e = CountingEmbedder()
    m = CollectionManager(tmp_path / "db", e)
    m.create("a", "b")
    result = m.search("a", "b", "alpha", ["exact", "bm25", "hnsw", "hybrid"])
    assert all(not method["hits"] for method in result.values())
    assert e.calls == 0


def test_legacy_read_only_query_does_not_consume_collection_quota(
    tmp_path, monkeypatch
):
    from vectorforge import api

    e = CountingEmbedder()
    m = CollectionManager(tmp_path / "db", e)
    m.MAX_COLLECTIONS = 0
    monkeypatch.setattr(api, "manager", m)
    with TestClient(api.app) as client:
        response = client.post("/query", json={"question": "alpha", "k": None})
        assert response.status_code == 200 and response.json()["context"] == []
        assert client.post("/ingest", json={"text": "   "}).status_code == 422
        assert client.post("/query", json={"question": "   "}).status_code == 422
        assert client.get("/collections").json() == []
        assert e.calls == 0
