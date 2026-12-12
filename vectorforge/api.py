"""Offline by default FastAPI retrieval playground with capability isolation."""

import hashlib
import json
import logging
import os
from pathlib import Path
import re
import secrets
import time
from threading import Lock
from collections import deque
from typing import Literal
import uuid
from fastapi import FastAPI, Request, Query
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from .collections import CollectionManager
from .retrieval import CrossEncoderReranker
from .embeddings import HashEmbedder, LocalSemanticEmbedder, VoyageEmbedder

app = FastAPI(title="VectorForge", version="0.2.0")
STATIC_DIR = Path(__file__).parent / "static"
provider = os.getenv("VECTORFORGE_EMBEDDER", "hash")
if provider not in {"hash", "local", "voyage"}:
    raise ValueError("unknown embedding provider")
embedder = (
    VoyageEmbedder()
    if provider == "voyage"
    else LocalSemanticEmbedder()
    if provider == "local"
    else HashEmbedder()
)
data_dir = Path(os.getenv("VECTORFORGE_DATA", ".vf_index"))
data_dir.mkdir(parents=True, exist_ok=True)
manager = CollectionManager(
    data_dir / "collections.sqlite3",
    embedder,
    CrossEncoderReranker() if os.getenv("VECTORFORGE_RERANK") == "1" else None,
)
logger = logging.getLogger("vectorforge")
rate_lock = Lock()
rate_windows = {}


@app.middleware("http")
async def session(request: Request, call_next):
    peer = request.client.host if request.client else "unknown"
    now = time.monotonic()
    with rate_lock:
        if peer not in rate_windows and len(rate_windows) >= 10000:
            for key in list(rate_windows):
                if not rate_windows[key] or now - rate_windows[key][-1] > 60:
                    del rate_windows[key]
            if len(rate_windows) >= 10000:
                return JSONResponse(
                    {"detail": "server request capacity reached"}, status_code=429
                )
        window = rate_windows.setdefault(peer, deque())
        while window and now - window[0] > 60:
            window.popleft()
        if len(window) >= 120:
            return JSONResponse(
                {"detail": "120 requests per minute per peer limit"},
                status_code=429,
                headers={"Retry-After": "60"},
            )
        window.append(now)
    token = request.cookies.get("vf_session", "")
    fresh = not re.fullmatch(r"[a-f0-9]{64}", token)
    if fresh:
        token = secrets.token_hex(32)
    request.state.owner = hashlib.sha256(token.encode()).hexdigest()
    # Bound request bodies even for clients that omit or falsify Content-Length.
    size = 0
    body = []
    async for part in request.stream():
        size += len(part)
        if size > 300_000:
            return JSONResponse({"detail": "request exceeds 300KB"}, status_code=413)
        body.append(part)
    request._body = b"".join(body)
    start = time.perf_counter()
    response = await call_next(request)
    if fresh:
        response.set_cookie(
            "vf_session",
            token,
            httponly=True,
            samesite="strict",
            secure=os.getenv("VECTORFORGE_SECURE_COOKIE") == "1",
            max_age=604800,
        )
    logger.info(
        json.dumps(
            dict(
                event="request",
                method=request.method,
                status=response.status_code,
                latency_ms=round((time.perf_counter() - start) * 1000, 2),
            )
        )
    )
    return response


@app.exception_handler(ValueError)
async def invalid(request, exc):
    return JSONResponse({"detail": str(exc)}, status_code=409)


@app.exception_handler(KeyError)
async def missing(request, exc):
    return JSONResponse({"detail": "collection not found"}, status_code=404)


@app.exception_handler(ImportError)
async def optional_missing(request, exc):
    return JSONResponse(
        {"detail": "optional backend unavailable; install the ann extra"},
        status_code=503,
    )


class CollectionRequest(BaseModel):
    name: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    m: int = Field(default=16, ge=2, le=64)
    ef_construction: int = Field(default=200, ge=64, le=500)


class IngestRequest(BaseModel):
    text: str = Field(min_length=1, max_length=200_000)
    metadata: dict = Field(default_factory=dict)
    doc_id: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9_-]{1,128}$")


class IngestResponse(BaseModel):
    doc_id: str
    chunks_added: int
    total_chunks: int


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=4, ge=1, le=100)


class SearchRequest(QueryRequest):
    methods: list[Literal["exact", "bm25", "hybrid", "hnsw", "rerank"]] = Field(
        default=["exact", "bm25", "hybrid"], min_length=1, max_length=5
    )
    ef: int = Field(default=64, ge=1, le=1000)


class HitModel(BaseModel):
    text: str
    doc_id: str
    score: float
    id: str | None = None
    metadata: dict = Field(default_factory=dict)


class MethodResult(BaseModel):
    latency_ms: float
    hits: list[HitModel]


class QueryResponse(BaseModel):
    answer: str
    citations: list[int]
    context: list[HitModel]


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health(request: Request):
    with manager.lock:
        count = manager.db.execute(
            "SELECT COUNT(*) FROM chunks WHERE owner=? AND collection='default'",
            (request.state.owner,),
        ).fetchone()[0]
    return {"status": "ok", "chunks_indexed": count}


@app.get("/ready")
def ready():
    with manager.lock:
        manager.db.execute("SELECT 1").fetchone()
    return {"status": "ready", "embedding_model": manager.identity}


class CollectionModel(BaseModel):
    name: str
    model: str
    dimension: int
    revision: int
    config: dict[str, int]


class DocumentModel(BaseModel):
    doc_id: str
    chunks: int


@app.get("/collections", response_model=list[CollectionModel])
def collections(
    request: Request, offset: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=100)
):
    return manager.list(request.state.owner, offset, limit)


@app.post("/collections", status_code=201)
def create(req: CollectionRequest, request: Request):
    manager.create(request.state.owner, req.name, req.m, req.ef_construction)
    return {"name": req.name}


@app.delete("/collections/{name}")
def delete_collection(name: str, request: Request):
    manager.delete(request.state.owner, name)
    return {"deleted": True}


@app.get("/collections/{name}/documents", response_model=list[DocumentModel])
def documents(
    name: str,
    request: Request,
    offset: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=100),
):
    return manager.documents(request.state.owner, name, offset, limit)


@app.post("/collections/{name}/documents", response_model=IngestResponse)
def ingest_document(name: str, req: IngestRequest, request: Request):
    doc = req.doc_id or uuid.uuid4().hex
    added = manager.ingest(request.state.owner, name, doc, req.text, req.metadata)
    with manager.lock:
        count = len(manager.snapshot(request.state.owner, name)["exact"])
    return IngestResponse(doc_id=doc, chunks_added=added, total_chunks=count)


@app.delete("/collections/{name}/documents/{doc}")
def delete_document(name: str, doc: str, request: Request):
    manager.delete(request.state.owner, name, doc)
    return {"deleted": True}


@app.post("/collections/{name}/search", response_model=dict[str, MethodResult])
def search(name: str, req: SearchRequest, request: Request):
    return manager.search(
        request.state.owner, name, req.question, req.methods, req.k, req.ef
    )


@app.post("/collections/{name}/rebuild")
def rebuild(name: str, request: Request):
    return {"chunks": manager.rebuild(request.state.owner, name)}


def ensure_default(owner):
    with manager.lock:
        try:
            manager._meta(owner, "default")
        except KeyError:
            manager.create(owner, "default")


@app.post("/ingest", response_model=IngestResponse)
def ingest(req: IngestRequest, request: Request):
    ensure_default(request.state.owner)
    return ingest_document("default", req, request)


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest, request: Request):
    ensure_default(request.state.owner)
    hits = manager.search(
        request.state.owner, "default", req.question, ["exact"], req.k
    )["exact"]["hits"]
    return QueryResponse(
        answer="\n".join(f"[{i}] {h['text']}" for i, h in enumerate(hits, 1)),
        citations=list(range(1, len(hits) + 1)),
        context=hits,
    )


@app.get("/artifacts")
def artifacts():
    result = {}
    for name in ("quality", "quality-semantic", "performance"):
        path = Path(__file__).parent.parent / "benchmarks" / f"{name}.json"
        if path.exists():
            result[name] = json.loads(path.read_text())
    return result
