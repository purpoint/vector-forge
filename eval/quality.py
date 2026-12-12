"""BEIR SciFact evaluation. Dataset is downloaded separately, never committed."""

import argparse
from importlib.metadata import version
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import time
import numpy as np
from vectorforge.embeddings import (
    HashEmbedder,
    LocalSemanticEmbedder,
    embedding_identity,
)
from vectorforge.vectorstore import InMemoryVectorStore, Record
from vectorforge.retrieval import BM25, HNSWIndex, rrf, RERANK_REVISION


def metrics(ranked, relevant, k):
    # Document evaluation: deduplicate chunks before computing denominators.
    ranked = list(dict.fromkeys(ranked))[:k]
    gains = [relevant.get(doc, 0) for doc in ranked]
    count = sum(g > 0 for g in gains)
    ideal = sorted(relevant.values(), reverse=True)[:k]
    dcg = lambda gs: sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(gs))
    return dict(
        hit=float(count > 0),
        recall=count / max(1, sum(g > 0 for g in relevant.values())),
        precision=count / k,
        mrr=next((1 / (i + 1) for i, g in enumerate(gains) if g > 0), 0),
        ndcg=dcg(gains) / dcg(ideal) if dcg(ideal) else 0,
    )


def run(dataset, output, provider="hash", split="test", rerank=False):
    corpus = [
        json.loads(line) for line in (dataset / "corpus.jsonl").read_text().splitlines()
    ]
    queries = {
        r["_id"]: r["text"]
        for r in map(json.loads, (dataset / "queries.jsonl").read_text().splitlines())
    }
    qrels = {}
    with (
        dataset / "qrels" / f"{'train' if split == 'dev' else 'test'}.tsv"
    ).open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            qrels.setdefault(row["query-id"], {})[row["corpus-id"]] = int(row["score"])
    if split == "dev":
        qrels = dict(sorted(qrels.items())[:50])
    embedder = (
        HashEmbedder()
        if provider == "hash"
        else LocalSemanticEmbedder(local_files_only=True)
    )
    records = [
        Record(d["_id"], d["title"] + " " + d["text"], d["_id"], 0, {}) for d in corpus
    ]
    start = time.perf_counter()
    vectors = embedder.embed([r.text for r in records])
    exact = InMemoryVectorStore()
    exact.add(vectors, records)
    ann = HNSWIndex(vectors, records)
    bm = BM25(records)
    encoder = None
    if rerank:
        from sentence_transformers import CrossEncoder

        encoder = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2",
            device="cpu",
            local_files_only=True,
            revision=RERANK_REVISION,
        )
    rows = []
    for qid, relevant in sorted(qrels.items()):
        question = queries[qid]
        q = embedder.embed([question])[0]
        rankings = dict(
            exact=exact.search(q, 100),
            hnsw=ann.search(q, 100, 200),
            bm25=bm.search(question, 100),
        )
        rankings["hybrid"] = rrf([rankings["exact"], rankings["bm25"]], 100)
        if encoder:
            candidates = rankings["hybrid"][:30]
            scores = encoder.predict([(question, h.record.text) for h in candidates])
            rankings["rerank"] = [
                h for _, h in sorted(zip(scores, candidates), key=lambda x: -x[0])
            ]
        for method, hits in rankings.items():
            ids = [h.record.doc_id for h in hits]
            for k in (1, 3, 10):
                rows.append(
                    dict(
                        query_id=qid,
                        method=method,
                        k=k,
                        relevant=relevant,
                        retrieved=ids[:k],
                        **metrics(ids, relevant, k),
                    )
                )
    summary = []
    for method in rankings:
        for k in (1, 3, 10):
            subset = [r for r in rows if r["method"] == method and r["k"] == k]
            summary.append(
                dict(
                    method=method,
                    k=k,
                    **{
                        m: float(np.mean([r[m] for r in subset]))
                        for m in ("hit", "recall", "precision", "mrr", "ndcg")
                    },
                )
            )
    digest = hashlib.sha256()
    for file in sorted(dataset.rglob("*")):
        if file.is_file():
            digest.update(file.relative_to(dataset).as_posix().encode())
            digest.update(file.read_bytes())
    report = dict(
        versions={
            name: version(name)
            for name in (
                ["numpy", "hnswlib"]
                + (
                    ["sentence-transformers", "transformers", "torch"]
                    if provider == "local"
                    else []
                )
            )
        },
        dataset="BEIR SciFact",
        split=split,
        queries=len(qrels),
        documents=len(records),
        model=embedding_identity(embedder),
        model_revision=getattr(embedder, "revision", None),
        reranker_revision=RERANK_REVISION if rerank else None,
        dataset_sha256=digest.hexdigest(),
        python=platform.python_version(),
        elapsed_seconds=time.perf_counter() - start,
        parameters=dict(
            m=16,
            ef_construction=200,
            ef=200,
            bm25_k1=1.2,
            bm25_b=0.75,
            rrf_constant=60,
            candidate_depth=100,
        ),
        summary=summary,
        per_query=rows,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    lines = [
        "# SciFact retrieval evaluation",
        "",
        f"{len(qrels)} {split} queries; {len(records)} abstracts; {report['model']}.",
        "",
        "| Method | K | Hit | Recall | Precision | MRR | nDCG |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary:
        lines.append(
            f"| {r['method']} | {r['k']} | "
            + " | ".join(
                f"{r[m]:.4f}" for m in ("hit", "recall", "precision", "mrr", "ndcg")
            )
            + " |"
        )
    lines += ["", "Failures at K=10 (all, including partial recall):", ""]
    for r in rows:
        if r["k"] == 10 and r["recall"] < 1:
            lines.append(
                f"- {r['method']}, query {r['query_id']}: recall={r['recall']:.3f}; relevant={list(r['relevant'])}; retrieved={r['retrieved']}"
            )
    output.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "per_query"}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", type=Path)
    p.add_argument("--output", type=Path, default=Path("benchmarks/quality.json"))
    p.add_argument("--provider", choices=["hash", "local"], default="hash")
    p.add_argument("--split", choices=["dev", "test"], default="test")
    p.add_argument("--rerank", action="store_true")
    a = p.parse_args()
    run(a.dataset, a.output, a.provider, a.split, a.rerank)
