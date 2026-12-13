# VectorForge

A Python retrieval engine and benchmarking lab: inspect exact NumPy search, HNSW approximation, BM25, reciprocal rank fusion and optional local cross-encoder reranking on the same corpus. FastAPI serves a browser playground with private session collections, ranked passages and recorded experiment charts.

[Live demo](https://vector-forge-xvi8.onrender.com/) · [API reference](https://vector-forge-xvi8.onrender.com/docs) · [Health](https://vector-forge-xvi8.onrender.com/health) · [Readiness](https://vector-forge-xvi8.onrender.com/ready)

Verified on **13 December 2026**: main `afd8288` is live on Render, managed by the synced [VectorForge Demo Blueprint](https://dashboard.render.com/blueprint/exs-dcfcm6g473hc73a7pnpg/resources), with private session collections, all four retrieval methods, and Secure cookies. Paid API providers are disabled: the demo uses offline hash embeddings and no reranking. The free instance can take 50 seconds or more to wake; its storage is ephemeral, so use disposable sample documents. See [deployment and verification](#render-demo-and-verification) below.

![Retrieval dashboard](docs/dashboard.jpg)

## Run locally

Python 3.10+; Python 3.12+ recommended. No API keys or model downloads are needed for the default hashing/BM25 configuration.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest -q
uvicorn vectorforge.api:app --reload --no-access-log
```

Open <http://localhost:8000>. Create a collection, ingest passages, and compare retrieval methods. Reusing a document ID atomically replaces its chunks. Each browser receives an opaque HttpOnly session cookie; keep it to recover access after restarting the server. A lost cookie cannot be recovered through the demo. SQLite lives in `.vf_index/collections.sqlite3`; set `VECTORFORGE_DATA` to a persistent directory.

`requirements.txt` installs the project with ANN and test extras. `pyproject.toml` declares portable dependency ranges; `requirements-lock.txt` captures the verified CPython 3.14/macOS arm64 runtime/test environment. `requirements-semantic-lock.txt` adds the optional evaluated model stack. The locks are platform-specific, fully version-pinned snapshots without wheel hashes; use the portable project dependencies on Python 3.10/3.11.

### Optional semantic embeddings and reranking

```sh
pip install '.[semantic]'
# Explicit, one-time public model downloads; no paid inference API:
python -c 'from vectorforge.embeddings import LocalSemanticEmbedder; LocalSemanticEmbedder(local_files_only=False)'
python -c 'from sentence_transformers import CrossEncoder; from vectorforge.retrieval import RERANK_REVISION; CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", revision=RERANK_REVISION, device="cpu")'
VECTORFORGE_EMBEDDER=local VECTORFORGE_RERANK=1 uvicorn vectorforge.api:app --no-access-log
```

The default model is `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions, CPU). Model revisions are pinned in code. Ordinary startup requires cached files and never downloads models. Hashing is deterministic lexical overlap with MD5 buckets (256 dimensions), not semantic understanding. Optional Voyage embeddings use a small HTTPX adapter for the [official REST endpoint](https://docs.voyageai.com/reference/embeddings-api), with a 30-second per-operation timeout, no automatic retries/redirects, indexed-response validation and no broad SDK dependency. They remain available with `pip install '.[voyage]'`, `VECTORFORGE_EMBEDDER=voyage` and an explicitly exported `VOYAGE_API_KEY`; that mode can incur provider charges. Merely having a key or `.env` file no longer activates hosted inference. Ingestion checks ownership and available capacity before inference; BM25-only and empty-index searches do not call an embedding provider. Provider failures return a sanitized 503 response. No hosted inference was used to produce these reports.

The optional `RAGPipeline` and `llm.py` APIs remain available for existing integrations, including explicitly constructed hosted answer generators. The web interface focuses on retrieval. Legacy `/ingest`, `/query`, `/health` and `/` routes remain; `/query` returns extractive passages and citations. The legacy `/query` also accepts `k: null` and uses the default K=4. Legacy routes use each visitor's `default` collection instead of a globally shared index. This privacy change requires clients to retain cookies between requests.

## Architecture

```mermaid
flowchart LR
  UI[Vanilla HTML / JavaScript] --> API[FastAPI schemas + session isolation]
  API --> Collections[Collection manager / revision cache]
  Collections --> DB[(SQLite WAL: documents, vectors, metadata, model, config)]
  Collections --> Exact[Normalized NumPy exact index]
  Collections --> ANN[hnswlib HNSW graph]
  Collections --> Lexical[BM25]
  Exact --> Fusion[RRF]
  Lexical --> Fusion
  Fusion --> Rerank[Optional CPU cross-encoder]
  Eval[Relevance + synthetic benchmark runners] --> Reports[JSON / Markdown artifacts]
  Reports --> UI
```

- **Exact cosine:** the original `cosine_similarity` reference remains. Store vectors normalized once; search uses matrix multiplication and partial top-K selection. Ties sort by insertion index, including the cutoff. Batch queries run in blocks of 32 to bound score-matrix memory. Zero vectors score zero. Reject NaN/Inf, dimensional mismatch and duplicate record IDs. Float64 norms avoid overflow and normalize subnormal nonzero vectors correctly; this intentionally corrects the original epsilon behavior on extremely tiny values. A frozen original float32 cosine implementation is retained in the benchmark for fair before/after timing.
- **HNSW:** integrates the C++ `hnswlib` library; the graph algorithm is not implemented from scratch. Construction exposes M and efConstruction; search exposes efSearch. Seed=42 and one insertion/search thread make experiments repeatable. Export/import validates a SHA-256 manifest, dimensions and ordered record IDs before loading native binary data. Load trusted local artifacts only. Standalone graphs need their external records; SQLite remains the authoritative document/vector store.
- **BM25:** hand-written Okapi BM25 with Unicode `\w+` tokens and case folding, no stemming or stop-word removal; k1=1.2, b=.75. Scores are unbounded and cannot be compared directly with cosine.
- **Hybrid:** hand-written reciprocal rank fusion, `sum(1 / (60 + rank))`, fusing the first 100 exact and BM25 candidates. Optional reranking scores the first 30 fused candidates with `cross-encoder/ms-marco-MiniLM-L-6-v2`. Cross-encoder scores are ranking scores, not calibrated probabilities.
- **Persistence:** SQLite transactions make document replacement/deletion atomic. Model identity, dimension, construction configuration, vectors and custom metadata survive restarts. Incompatible embedding spaces fail closed for search/ingestion; owned documents and collections can still be listed or deleted after a provider change. Use the original provider or create a new collection and reingest. HNSW/BM25 caches rebuild lazily after revision changes; `/rebuild` eagerly rebuilds them. Corrupt SQLite data is not silently replaced. Restore a known-good database backup if authoritative data is damaged. The original standalone `vectors.npy` + `records.jsonl` exports are readable; new exact exports use a single atomic `.npz` archive with pickle disabled.
- **Concurrency:** reentrant locks serialize reads and mutations and protect hnswlib's mutable ef setting. SQLite write transactions acquire the database lock before quota reads; replacements exclude their prior chunks from global limits. Retrieval snapshots read metadata and rows consistently and check both generation and revision, so deletion/recreation cannot reuse stale caches. A single API worker is recommended for the small deployment. This chooses predictable consistency over parallel query throughput.

`PgVectorStore` remains an explicitly **unsupported stub** raising `NotImplementedError`. No Postgres backend is claimed or tested.

## API

Interactive typed schemas are at `/docs`. Collection names are limited to letters, digits, `_` and `-` (64 characters). Document IDs accept printable source identifiers, including URLs and filenames (128 characters). Use the query-based deletion route for arbitrary IDs, including `.` and `..`, which browsers normalize in URL paths.

| Route | Behavior |
|---|---|
| `GET /health`, `GET /ready` | Process liveness; SQLite readiness and active embedding identity |
| `GET/POST /collections` | Paginated session-owned collection listing; create with `name`, `m`, `ef_construction` |
| `DELETE /collections/{name}` | Delete an owned collection and all its chunks |
| `GET/POST /collections/{name}/documents` | Paginated document listing; ingest or replace `text`, optional `doc_id` and `metadata` |
| `DELETE /collections/{name}/documents?doc_id={id}` (or the existing path route for ordinary IDs) | Remove a document and invalidate retrieval caches |
| `POST /collections/{name}/search` | `question`, `k`, `methods`, `ef`; return ranked passages, scores and method latency |
| `POST /collections/{name}/rebuild` | Rebuild retrieval indexes from authoritative vectors |
| `GET /artifacts` | Public committed benchmark reports only |

```sh
curl -c /tmp/vf-cookie -b /tmp/vf-cookie localhost:8000/collections \
  -H 'Content-Type: application/json' -d '{"name":"notes","m":16,"ef_construction":200}'
curl -c /tmp/vf-cookie -b /tmp/vf-cookie localhost:8000/collections/notes/documents \
  -H 'Content-Type: application/json' -d '{"doc_id":"workshop","text":"The Harbor workshop starts at 14:20 in the Maple Room.","metadata":{"source":"schedule"}}'
curl -c /tmp/vf-cookie -b /tmp/vf-cookie localhost:8000/collections/notes/search \
  -H 'Content-Type: application/json' -d '{"question":"When is the Harbor workshop?","methods":["exact","hnsw","bm25","hybrid"],"k":3,"ef":64}'
```

Listings support `offset` and `limit` (default 50, max 100). Validation returns 422, missing/unowned collections 404, incompatible state/capacity failures 409, unavailable optional backends or failed embedding/reranking providers 503, oversized bodies 413 and request throttling 429. Method latency excludes embedding, snapshot loading and HTTP overhead; the first HNSW search includes graph construction. Recorded synthetic latencies exclude these costs too, and are explicitly separate from live measurements.

## Reproduce the evaluation

```sh
python -m eval.harness                      # original 4-document / 7-query check
python -m eval.challenge                    # category regression, original CC0 data
python -m eval.fetch_scifact /tmp/vf-data    # checked public BEIR download
python -m eval.quality /tmp/vf-data/scifact --split dev --output benchmarks/development.json
python -m eval.quality /tmp/vf-data/scifact
# After explicitly downloading the optional models above:
OMP_NUM_THREADS=4 python -m eval.quality /tmp/vf-data/scifact --provider local --split dev --output benchmarks/development-semantic.json
OMP_NUM_THREADS=4 python -m eval.quality /tmp/vf-data/scifact --provider local --rerank --output benchmarks/quality-semantic.json
python -m eval.check_artifacts               # recompute all stored metric values
python -m eval.performance                  # 1K, 10K, 50K, 100K synthetic vectors
```

[Dataset provenance, licensing, splits, metric denominators and measurement protocol](eval/DATASETS.md). SciFact supplies 5,183 abstracts and 300 held-out queries. Fifty training queries are development; parameters use fixed standard defaults, with no held-out tuning. SciFact tests evidence retrieval, including refuting evidence, not answer generation. The separate 20-query category regression covers exact matches, paraphrases, rare terms, ambiguous queries and misleading negatives. Do not pool its metrics with SciFact.

## Actual held-out results

SciFact, K=10; 300 queries, identical 5,183-document corpus. All queries and failures are included.

| Method | Hit@10 | Recall@10 | Precision@10 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| MiniLM exact | 0.7933 | 0.7833 | 0.0883 | 0.6047 | 0.6451 |
| MiniLM HNSW | 0.7933 | 0.7833 | 0.0883 | 0.6047 | 0.6451 |
| bm25 | 0.8100 | 0.7909 | 0.0873 | 0.6276 | 0.6617 |
| hybrid | 0.8267 | 0.8106 | 0.0910 | 0.6471 | 0.6834 |
| rerank | 0.8300 | 0.8161 | 0.0917 | 0.6595 | 0.6901 |

These results show a modest hybrid/reranking benefit, not a universal improvement: reranking lowers Hit@3 from 0.7333 to 0.7167 and nDCG@3 from 0.6458 to 0.6437. BM25 also beats standalone MiniLM on this domain. The hashing baseline reaches Recall@10=0.1814; fusing it with BM25 reduces BM25 recall from 0.7909 to 0.6437.

[Full semantic results and every failure](benchmarks/quality-semantic.md) · [Hashing comparison](benchmarks/quality.md) · [Development results](benchmarks/development-semantic.md) · [Machine-readable per-query results](benchmarks/quality-semantic.json)

## Actual synthetic performance

Mac16,12, 16 GiB RAM, 10 logical CPUs; macOS arm64, Python 3.14.0, NumPy 2.5.0, hnswlib 0.8.0. Seed 42; 128-dimensional independent Gaussian vectors; 100 queries, 10 warmups, three sweeps. These are search service times, not HTTP or embedding latency.

| Vectors | Original cosine p50 ms | Cached exact p50 ms | Exact batch QPS | HNSW ef=200 p50 ms | ANN Recall@10 |
|---:|---:|---:|---:|---:|---:|
| 1,000 | 0.073 | 0.029 | 74322 | 0.088 | 1.000 |
| 10,000 | 0.522 | 0.107 | 13772 | 0.195 | 0.926 |
| 50,000 | 3.085 | 0.729 | 2984 | 0.355 | 0.643 |
| 100,000 | 6.261 | 1.368 | 1525 | 0.471 | 0.447 |

At 1K and 10K vectors, exact search is faster than HNSW at ef=200. At 100K, HNSW is faster but only recovers 44.7% of exact neighbors on these unstructured random vectors. This poor-recall configuration is reported, not hidden. High graph search speed alone does not establish a useful retrieval system.

[All ef settings, p50/p95/p99, throughput, build time, RSS and index sizes](benchmarks/performance.md) · [Raw performance artifact](benchmarks/performance.json). RSS is a cumulative process peak including the exact reference and copies, not isolated ANN memory. Serialized exact exports include metadata; graph exports need external records. One million vectors were not attempted under the conservative local resource budget; this does not claim the hardware is incapable of that scale. No results are extrapolated.

## Tests and deployment

### Render demo and verification

[render.yaml](render.yaml) records the working configuration for the existing `vector-forge` native Python service: branch `main`, Singapore region, free plan, one Uvicorn worker, `/ready` health checks and access logs disabled. It explicitly sets `VECTORFORGE_EMBEDDER=hash`, `VECTORFORGE_RERANK=0` and `VECTORFORGE_SECURE_COOKIE=1`; no provider credentials are included or needed. Readiness reports `HashEmbedder:md5-whitespace-v1:256`. Reranking requests return 409 while disabled.

The build sets `HNSWLIB_NO_NATIVE=1` and force-reinstalls hnswlib 0.8.0 from source with both the pip cache and binary wheels disabled. This avoids reusing a wheel compiled for a different build host's CPU. HNSW comparisons previously returned 502; search, rebuild and replacement now pass after this portable rebuild. The original crash's precise native failure was not established from the available logs.

The existing service (`srv-d918fejeo5us73cjsh00`) is now associated with the [VectorForge Demo Blueprint](https://dashboard.render.com/blueprint/exs-dcfcm6g473hc73a7pnpg/resources) (`exs-dcfcm6g473hc73a7pnpg`). Render reports **Synced** at `afd8288`. Automatic sync is enabled for root `render.yaml` on `main`, so deployment settings are managed from the repository. The association reused the existing service; no duplicate service was created. The $0 Free plan and one instance were confirmed after sync. The auto-deploy setting deploys commits pushed to `main`; future Blueprint edits can change service settings and costs, so review them before pushing. No paid plan, persistent disk or hosted inference provider is configured.

The [verified deployment](https://dashboard.render.com/web/srv-d918fejeo5us73cjsh00/deploys/dep-dcfc8s942hec73867uig) serves main commit [`afd8288412436b5a3cf1203697253c1faed7bbec`](https://github.com/purpoint/vector-forge/commit/afd8288412436b5a3cf1203697253c1faed7bbec). The [Blueprint association sync](https://dashboard.render.com/blueprint/exs-dcfcm6g473hc73a7pnpg/sync/exe-dcfcm6o473hc73a7po50) and subsequent live checks passed on 13 December 2026. Results are recorded in [deployment-verification.json](docs/deployment-verification.json):

| Verification | Result |
|---|---|
| Local regression suites | 100 Python tests and 5 Node dashboard tests passed |
| Lint and benchmark artifact consistency | Passed; 3,600 hash and 4,500 semantic per-query metric records checked |
| CI for `afd8288` | [Passed on Python 3.10 and 3.12](https://github.com/purpoint/vector-forge/actions/runs/49132774336), including regression suites, artifact checks and dependency audits |
| Blueprint management | Synced; automatic sync from `main` / `render.yaml`; existing service and $0 Free plan retained |
| Live API | 26 checks passed: health/readiness, exact/HNSW/BM25/hybrid, HNSW rebuild, document replacement/deletion, empty indexes, session isolation including same-name collections, cross-origin rejection, and private cache headers |
| Cookie and provider settings | Secure, HttpOnly, SameSite=Strict; hash embeddings active and reranking disabled |
| Post-sync live dashboard | 10 checks passed: offline provider indicator, dashboard load, collection creation, ingestion, four-method comparison, benchmark tables, failure inspection, document/collection deletion and no browser errors |

Live checks used synthetic documents and removed their own test collections. No paid inference calls were made. The latest API and dashboard checks ran after the Blueprint association. Earlier dashboard verification also covered replacement consistency, separate-browser isolation and a 390px mobile layout; those earlier results are retained separately in the JSON record. Local regression/lint results above predate the association; CI passed for `afd8288`. These are functional smoke checks, not Render load tests or new relevance/performance measurements. The benchmark tables above are recorded local experiments; the live demo uses hashing, not the optional MiniLM/reranker configuration. One upstream Starlette/AnyIO deprecation warning remains in the Python suite.

Known demo limitations: the free service sleeps when idle, has limited memory/CPU and no persistent disk. Its SQLite data can disappear on redeploy or instance replacement. Session cookies expire after seven days, and losing a cookie loses access to its collections; there is no account recovery. Hash embeddings do not provide semantic understanding. Index builds serialize API work. This is a bounded retrieval demo without production backups, encryption at rest or production-grade abuse controls; use non-sensitive, disposable data. General resource limits and recovery details follow below.

### Regression checks and other deployment options

The complete suite passes **100 Python tests and 5 dashboard script tests**, including original regressions, exact/batch parity, numerical edge cases, ANN recall and checked restoration, BM25/RRF, SQLite transactions and corruption, concurrent mutations/reads, session isolation, rate limiting, restart persistence and legacy index imports. API tests use isolated temporary databases and offline providers even when operator environment settings select a different data directory or model. The original seven-query results remain Hit@1=0.857 and Hit@3=1.000. Run `node --test tests/dashboard.test.cjs` with Node 18+ for the dashboard script regressions (no npm dependencies). CI runs Python 3.10/3.12 tests, the dashboard checks, the original harness, deterministic artifact checks and a vulnerability audit of each interpreter’s resolved project dependency graph. Build/audit tooling and unrelated runner packages are excluded from that graph. Optional semantic evaluation is a separate explicit run; CI does not download models.

Local checks also verified independent process restarts, browser ingestion/search/restart workflows, a narrow responsive layout, absence of browser console errors, Docker build and a disposable container persistence/backend smoke test. Both pinned project dependency sets returned zero known vulnerabilities in pip-audit at verification time. A broader review found four unfixed orjson advisories in the manually installed legacy Voyage SDK → LangChain/LangSmith chain. The SDK is no longer declared or used by this project; the reviewed runtime/semantic/Voyage dependency closure is 58 packages with zero known findings. The old environment packages may still be installed, but they are outside that graph and both locks. Voyage contract tests use HTTPX MockTransport only; no live provider calls were made. Audit results are point-in-time, not a guarantee against future advisories.

```sh
docker build -t vectorforge .
docker run --rm -p 8000:8000 -v vectorforge-data:/data vectorforge
```

Use one worker and a mounted writable volume. The lightweight Docker image excludes PyTorch/models; enable semantic extras only on hardware with sufficient memory. Set `VECTORFORGE_SECURE_COOKIE=1` behind HTTPS. A trusted reverse proxy must configure client-IP forwarding correctly; the application does not trust arbitrary forwarded headers. Use Uvicorn proxy settings only for known proxy addresses.

Resource limits: 300KB HTTP body, 200,000 characters/document, 256 chunks/document, 16KB custom metadata, 5,000 chunks/collection, 20,000 chunks/server, 200 collections/server, K≤100, efSearch≤1000, eight cached collection snapshots and 120 requests/minute/peer. Caps apply server-wide and persist as stored data; there is no automatic collection expiry or browser-session recovery. SQLite deletion can leave free pages/WAL disk space until maintenance; operators must budget storage and back up data. Long-running index builds serialize API work. State-changing requests reject mismatched Origin headers and cross-site Fetch Metadata; non-browser clients without those headers remain supported. Private responses disable caching and framing. `VECTORFORGE_ALLOWED_ORIGINS` can explicitly list a trusted public origin if proxy URL reconstruction differs. Use `--no-access-log` as in the examples and Docker image: standard access logs can contain private source IDs, while the enabled application JSON logger records only method, status and duration. These controls bound a small demo, not a production multi-tenant service.

A session cookie is a bearer capability, not an account system. It prevents other visitors from listing or mutating your collections; anyone holding the cookie has access. There is no cloud synchronization, SSO, cross-device recovery, encryption at rest, distributed index or production-grade abuse defense. Browser cookies expire after seven days while collections remain stored. Free-tier ephemeral filesystems lose data on redeploy/replacement unless persistent storage is available. Existing old shared collections are not imported into visitor-private collections automatically.

For corrupted authoritative SQLite storage, restore a backup rather than discarding data. Rebuild handles derived indexes, not database repair or re-embedding into a different model space. pgvector is unsupported. Hosted providers and GPU performance were not tested.

Built by [Manan N. Ghodasara](https://github.com/purpoint).
