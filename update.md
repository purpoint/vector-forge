# VectorForge update

Updated 14 December 2026. Final verified deployment uses commit `e9fdb882d2ddf092a3b7015bd9b7772352beebf9`.

## Links

- [Live demo](https://vector-forge-xvi8.onrender.com/)
- [GitHub repository](https://github.com/purpoint/vector-forge)
- [API documentation](https://vector-forge-xvi8.onrender.com/docs)
- [Health](https://vector-forge-xvi8.onrender.com/health)
- [Readiness](https://vector-forge-xvi8.onrender.com/ready)
- [Final CI run](https://github.com/purpoint/vector-forge/actions/runs/49222844480)
- [Final Render deployment](https://dashboard.render.com/web/srv-d918fejeo5us73cjsh00/deploys/dep-dcfo8qh5efls73f16fc0)
- [Render Blueprint](https://dashboard.render.com/blueprint/exs-dcfcm6g473hc73a7pnpg/resources)

## Completed work

- Exact NumPy vector search, HNSW approximate search, BM25 lexical search, and hybrid reciprocal rank fusion.
- Private browser-session collections with document ingestion, atomic replacement, deletion, pagination, and index rebuilding.
- SQLite storage with revision-aware retrieval caches.
- Browser dashboard with four-method comparisons, ranked passages, recorded benchmark charts, and evaluation failure inspection.
- Reproducible relevance and performance evaluation artifacts.
- Optional local semantic embeddings and cross-encoder reranking available in the code.
- Secure, HttpOnly, SameSite=Strict session cookies, cross-origin mutation protection, private cache headers, and request limits.
- Portable HNSW source compilation that resolved the observed Render 502 failures.
- Repository-managed Render configuration and GitHub Actions upgrades to Node.js 24 action runtimes.

## Deployment and providers

Render runs the existing native Python service on one $0 Free instance in Singapore. The synced Blueprint manages root `render.yaml` from `main`, with automatic configuration sync enabled. The last configuration sync was `afd8288`; subsequent changes left `render.yaml` unchanged.

The service uses one Uvicorn worker, `/ready` health checks, and disabled access logs. The build uses `HNSWLIB_NO_NATIVE=1` and force-reinstalls hnswlib 0.8.0 from source without cached or binary wheels.

Paid API providers remain disabled. `VECTORFORGE_EMBEDDER=hash` selects offline hashing and `VECTORFORGE_RERANK=0` disables reranking. Readiness identifies `HashEmbedder:md5-whitespace-v1:256`. No paid inference calls were made during verification.

## Verification results

The final deployment of `e9fdb88` succeeded in 1 minute 33 seconds.

| Check | Result |
|---|---|
| CI on Python 3.10 and 3.12 | Passed with zero GitHub Actions warning annotations |
| Regression suites | 100 Python tests and 5 dashboard script tests passed |
| CI evaluation and dependency checks | Original evaluation harness, artifact consistency, and project dependency audits passed |
| Live API | All 26 checks passed |
| Dashboard | Collection creation, ingestion, four-method search, benchmark and failure inspection, and deletion passed |
| Cookies | Secure, HttpOnly, and SameSite=Strict verified |
| Isolation | Independent sessions and same-name collections remained isolated |
| HNSW | Search and rebuild passed |
| Browser errors | No errors observed during the final dashboard check |
| Test fixtures | Synthetic documents and collections cleaned up |

Zero CI warnings refers to GitHub Actions annotations. An earlier local Python test run reported an upstream Starlette/AnyIO deprecation warning. Recorded relevance and performance benchmarks were measured locally. Live verification covered functionality without a Render load test.

## Try the demo

1. Open the live demo and create a collection named `retrieval-tour`.
2. Ingest each sample below using **Document ID**, **Passage**, and **Add / replace document**.

| Document ID | Passage |
|---|---|
| `workshop` | The Harbor workshop begins at 14:20 in the Maple Room. Registration closes on Friday. |
| `shipping` | Standard shipping takes five business days. Express shipping takes two business days and costs twelve dollars. |
| `refunds` | Customers can request a refund within thirty days. Digital downloads are non-refundable after download. |
| `room-booking` | The Maple Room is available for team meetings on Monday mornings. Book it through reception. |

3. Keep **Exact**, **HNSW**, **BM25**, and **Hybrid** checked. Leave **Optional local reranker** unchecked. Use Top K `3` and HNSW ef search `64`.
4. Run the following queries and compare document order and passages.

- `When does the Harbor workshop begin?`
- `How long does express shipping take?`
- `Maple Room`
- `refund digital downloads`

Exact and HNSW often agree on a small collection. BM25 ranks matching words, and Hybrid combines Exact and BM25 rankings. Scores have different scales across methods. Hash embeddings work best when queries share wording with the documents.

## Known limitations

- Free-tier cold starts can take 50 seconds or more.
- SQLite uses ephemeral storage on the free service. Collections can disappear on redeployment or instance replacement.
- Browser cookies provide access to collections and expire after seven days. There is no account recovery or cross-device synchronization.
- Hash embeddings offer limited semantic relevance. Optional semantic models and reranking are disabled in the demo.
- Resource caps bound the demo, and index builds serialize API work.
- Production backups, encryption at rest, distributed indexing, and production-grade abuse protection are not provided.
- Hosted-provider inference, GPU performance, and Render load performance were not tested.
- The precise native cause of the original HNSW crash was not established from the available logs. The portable rebuild and successful live checks verify the observed resolution.

Use disposable, non-sensitive documents. No further documentation commits or deployments are needed for this handoff.
