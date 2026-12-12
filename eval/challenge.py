"""Small transparent category regression; not a substitute for SciFact."""

import json
from pathlib import Path
from vectorforge.embeddings import HashEmbedder
from vectorforge.retrieval import BM25, HNSWIndex, rrf
from vectorforge.vectorstore import InMemoryVectorStore, Record
from .quality import metrics


def main():
    data = json.loads(Path("eval/challenge.json").read_text())
    records = [
        Record(d["doc_id"], d["text"], d["doc_id"], 0, {}) for d in data["documents"]
    ]
    embedder = HashEmbedder()
    v = embedder.embed([r.text for r in records])
    exact = InMemoryVectorStore()
    exact.add(v, records)
    bm = BM25(records)
    ann = HNSWIndex(v, records)
    rows = []
    for item in data["questions"]:
        if item["split"] != "test":
            continue
        q = embedder.embed([item["question"]])[0]
        ranks = dict(
            exact=exact.search(q, 10),
            bm25=bm.search(item["question"], 10),
            hnsw=ann.search(q, 10),
        )
        ranks["hybrid"] = rrf([ranks["exact"], ranks["bm25"]], 10)
        for method, hits in ranks.items():
            rows.append(
                dict(
                    question=item["question"],
                    category=item["category"],
                    method=method,
                    **metrics(
                        [h.record.doc_id for h in hits],
                        dict.fromkeys(item["relevant_doc_ids"], 1),
                        3,
                    ),
                )
            )
    report = dict(
        provenance=data["provenance"], split="test", queries=20, k=3, per_query=rows
    )
    Path("benchmarks/challenge.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Wrote 20 held-out category regressions (80 method-query rows)")


if __name__ == "__main__":
    main()
