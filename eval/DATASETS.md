# Retrieval evaluation data

## BEIR SciFact

Download: <https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip>

Source: Wadden et al., *Fact or Fiction: Verifying Scientific Claims*, EMNLP 2020; Thakur et al., *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models*, NeurIPS 2021.
[Original SciFact](https://github.com/allenai/scifact), [BEIR dataset inventory](https://github.com/beir-cellar/beir/wiki/Datasets-available).

There are 5,183 scientific abstracts and 300 test claims with document relevance judgments. A relevant abstract can support **or refute** a claim: this evaluates retrieval of evidence, not scientific truth or answer correctness. Unjudged documents count as nonrelevant; incomplete annotations can penalize plausible evidence. The corpus contains biomedical rare terms, paraphrased claims, related distractors and difficult scientific distinctions.

The original [license](https://github.com/allenai/scifact/blob/master/LICENSE.md) specifies CC BY 4.0 for claims/evidence annotations and ODC-By 1.0 for abstracts from Semantic Scholar S2ORC. Downloaded corpus and query text are excluded from Git; reports retain IDs, judgments, ranks, and metric values. Preserve upstream attribution and applicable licenses when redistributing data.

The fetch script verifies BEIR's published MD5 `5f7d1de60b170fc8027bb7898e2efca1`. Reports also record a SHA-256 digest covering names and bytes of all extracted dataset files. Training and test qrels remain separate: the first 50 lexicographically ordered **training** query IDs form development; all 300 test IDs are held out. No parameters are chosen from test results. Standard fixed defaults are declared before evaluation: BM25 k1=1.2/b=.75, RRF constant=60, candidate depth=100, HNSW M=16/efConstruction=200/ef=200. The semantic model and reranker are standard pretrained models with no VectorForge fine-tuning.

All methods evaluate the identical corpus and queries, at one vector per title + abstract. The local MiniLM embedder truncates at its model context length (256 wordpieces); the reranker has its own model tokenization/truncation. This differs from the live API, which uses overlapping character chunks. Hashing is a lexical baseline, **not** semantic retrieval. Cross-encoder reranking uses the first 30 hybrid candidates and therefore cannot recover evidence absent from that candidate pool.

### Metric definitions

At K ∈ {1,3,10}, deduplicate document IDs before evaluation. For each query:

- Hit@K: 1 if any retrieved document has relevance > 0, otherwise 0.
- Recall@K: number of distinct relevant retrieved documents / total judged relevant documents.
- Precision@K: number of distinct relevant retrieved documents / **K**, including missing positions as nonrelevant.
- MRR@K: reciprocal rank of the first relevant document in the top K, or 0.
- nDCG@K: DCG / ideal DCG, using gain `2^relevance - 1` and discount `log2(rank+1)` with ranks starting at 1.

Reports macro-average over **all** evaluated queries, including failures. The bundled SciFact qrels are binary, but the metric implementation supports graded gains. `per_query` includes every method/query/K, relevance judgments and retrieved IDs. Markdown reports list every partial or complete Recall@10 failure, without cherry-picking. The deterministic CI check recomputes metrics and aggregates from these stored ranks; it does not substitute for rerunning retrieval with downloaded models/data.

### Failure analysis

Use exact versus HNSW differences to identify graph approximation errors. BM25 misses can reflect synonymy or absent matching terms; dense misses can reflect truncation, semantic confusion, or model domain mismatch. Hashing collisions and common words substantially hurt dense ranking. RRF assigns equal rank influence to both inputs, so adding weak hash rankings can reduce BM25 quality. Reranking can improve ordering only among its candidate pool. These are mechanisms to investigate, not automatically inferred causes for individual errors. Inspect each query ID against the original downloaded claim and abstract before assigning a cause.

## Transparent category regression

`challenge.json` is an original CC0-1.0 corpus of 10 short documents and 25 explicit query labels. Five queries are development, 20 are held out; the latter cover exact matching, paraphrases, rare terms, ambiguity with multiple relevant documents, and queries containing misleading negative terms. It is inspectable regression data authored for this project, not independently adjudicated or representative of production traffic. Run `python -m eval.challenge`. Do not combine its metrics with SciFact.

## Synthetic performance

`python -m eval.performance` generates independent Gaussian vectors and queries with seed 42. ANN Recall@10 is overlap with the exact top ten; it is **not** labeled document relevance. Warmups=10, 100 queries, three repeated sweeps; percentiles use all 300 measured observations, without trimming. QPS is reciprocal mean sequential service time, not concurrent HTTP throughput. Batch QPS times a complete 100-query call, internally blocked for exact search. No embeddings/network/HTTP overhead is included.

Each scale runs in a fresh process. RSS is the cumulative OS process high-water mark, including generated vectors, exact reference, temporary normalization copies, Python records and ANN; it does not isolate ANN allocation. Serialized exact size includes document records; HNSW size contains the graph/vectors only and needs external records/configuration. Construction excludes generating input data, includes exact normalization or HNSW graph insertion, and uses one hnswlib thread. NumPy BLAS uses platform defaults; timing will vary with hardware and other workloads. HNSW random seed=42, M=16, efConstruction=200, efSearch ∈ {16,64,200}; one graph build per scale, reused for ef comparisons. Report hardware, package versions, failed configurations and omitted scales. Tail percentiles from 300 observations are descriptive, not confidence bounds. No 1M results are inferred.
