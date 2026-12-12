"""Deterministically recompute recorded quality aggregates; no network or models."""

import json
from pathlib import Path
from .quality import metrics


def check(path):
    report = json.loads(path.read_text())
    groups = {}
    for row in report["per_query"]:
        actual = metrics(row["retrieved"], row["relevant"], row["k"])
        for name, value in actual.items():
            assert abs(row[name] - value) < 1e-10, (row["query_id"], name)
        groups.setdefault((row["method"], row["k"]), []).append(actual)
    for summary in report["summary"]:
        rows = groups[summary["method"], summary["k"]]
        assert len(rows) == report["queries"]
        for name in ("hit", "recall", "precision", "mrr", "ndcg"):
            assert abs(summary[name] - sum(r[name] for r in rows) / len(rows)) < 1e-10
    print(f"Verified {len(report['per_query'])} per-query metric records")


def main():
    for path in (
        Path("benchmarks/quality.json"),
        Path("benchmarks/quality-semantic.json"),
    ):
        if path.exists():
            check(path)


if __name__ == "__main__":
    main()
