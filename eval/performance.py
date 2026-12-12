"""Synthetic ANN performance, separate from document relevance evaluation."""

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import tempfile
import time
import numpy as np
from vectorforge.vectorstore import InMemoryVectorStore, Record
from vectorforge.retrieval import HNSWIndex
from vectorforge.similarity import l2_normalize, top_k


def timed(fn, queries, repeats):
    for q in queries[:10]:
        fn(q)
    samples = []
    for _ in range(repeats):
        for q in queries:
            t = time.perf_counter()
            fn(q)
            samples.append((time.perf_counter() - t) * 1000)
    return dict(
        p50_ms=float(np.percentile(samples, 50)),
        p95_ms=float(np.percentile(samples, 95)),
        p99_ms=float(np.percentile(samples, 99)),
        qps=1000 / float(np.mean(samples)),
    )


def worker(n, dim, queries_count, repeats):
    rng = np.random.default_rng(42)
    vectors = rng.normal(size=(n, dim)).astype(np.float32)
    queries = rng.normal(size=(queries_count, dim)).astype(np.float32)
    records = [Record(str(i), "", str(i), 0, {}) for i in range(n)]
    start = time.perf_counter()
    exact = InMemoryVectorStore()
    exact.add(vectors, records)
    exact_build = time.perf_counter() - start
    truth = [{h.record.id for h in hits} for hits in exact.search_batch(queries, 10)]
    rows = []
    with tempfile.TemporaryDirectory() as directory:
        exact.save(directory)

        def add(method, fn, batch, build, size, ef=None):
            stats = timed(fn, queries, repeats)
            predictions = [{h.record.id for h in fn(q)} for q in queries]
            recall = float(
                np.mean([len(a & b) / 10 for a, b in zip(truth, predictions)])
            )
            t = time.perf_counter()
            for _ in range(repeats):
                batch(queries)
            batch_ms = (time.perf_counter() - t) * 1000 / repeats
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            if sys.platform != "darwin":
                peak *= 1024
            rows.append(
                dict(
                    n=n,
                    dimension=dim,
                    method=method,
                    ef=ef,
                    build_seconds=build,
                    serialized_bytes=size,
                    recall_at_10=recall,
                    batch_ms=batch_ms,
                    batch_qps=len(queries) * 1000 / batch_ms,
                    process_peak_rss_bytes=peak,
                    **stats,
                )
            )

        add(
            "exact",
            lambda q: exact.search(q, 10),
            lambda qs: exact.search_batch(qs, 10),
            exact_build,
            Path(directory, "index.npz").stat().st_size,
        )

        # Original computation re-normalizes the full corpus on every query.
        def original_cosine(q):
            # Frozen original float32 implementation, before robustness changes.
            q = np.asarray(q, dtype=np.float32).reshape(1, -1)
            q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
            c = vectors / np.maximum(
                np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12
            )
            return top_k((q @ c.T).ravel(), 10)

        baseline = timed(original_cosine, queries, repeats)
        normalized = l2_normalize(vectors)
        start = time.perf_counter()
        ann = HNSWIndex(normalized, records)
        build = time.perf_counter() - start
        file = Path(directory, "hnsw.bin")
        ann.save(file)
        for ef in (16, 64, 200):
            add(
                "hnsw",
                lambda q: ann.search(q, 10, ef),
                lambda qs: ann.search_batch(qs, 10, ef),
                build,
                file.stat().st_size,
                ef,
            )
    return dict(rows=rows, baseline=dict(n=n, method="original_cosine", **baseline))


def hardware_details():
    result = dict(
        platform=platform.platform(),
        machine=platform.machine(),
        processor=platform.processor(),
        cpus=os.cpu_count(),
        python=platform.python_version(),
        numpy=np.__version__,
    )
    if sys.platform == "darwin":
        for key, field in (
            ("hw.model", "model"),
            ("hw.memsize", "physical_memory_bytes"),
        ):
            probe = subprocess.run(
                ["/usr/sbin/sysctl", "-n", key], capture_output=True, text=True
            )
            if probe.returncode == 0:
                value = probe.stdout.strip()
                result[field] = (
                    int(value) if field == "physical_memory_bytes" else value
                )
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sizes", type=int, nargs="+", default=[1000, 10000, 50000, 100000])
    p.add_argument("--dimension", type=int, default=128)
    p.add_argument("--queries", type=int, default=100)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--worker", type=int)
    p.add_argument("--output", type=Path, default=Path("benchmarks/performance.json"))
    a = p.parse_args()
    if a.worker:
        print(json.dumps(worker(a.worker, a.dimension, a.queries, a.repeats)))
        return
    report = dict(
        seed=42,
        queries=a.queries,
        repeats=a.repeats,
        warmups=10,
        dimension=a.dimension,
        hardware=hardware_details(),
        versions={"hnswlib": version("hnswlib")},
        rows=[],
        baseline=[],
        failures=[],
        memory_note="Fresh subprocess per size; cumulative process peak RSS includes raw corpus, exact reference, normalized copies, records, and ANN. Not isolated ANN allocation.",
        parameters=dict(m=16, ef_construction=200, threads=1, k=10),
        omitted="1M not attempted: bounded local resource budget; no extrapolation.",
    )
    for n in a.sizes:
        if n > 1000000 or n < 10 or a.dimension * n * 4 > 1_000_000_000:
            report["failures"].append(dict(n=n, error="memory guard"))
            continue
        command = [
            sys.executable,
            "-m",
            "eval.performance",
            "--worker",
            str(n),
            "--dimension",
            str(a.dimension),
            "--queries",
            str(a.queries),
            "--repeats",
            str(a.repeats),
        ]
        try:
            out = subprocess.run(
                command, capture_output=True, text=True, timeout=600, check=True
            )
            item = json.loads(out.stdout)
            report["rows"] += item["rows"]
            report["baseline"].append(item["baseline"])
            print(f"Completed {n}", flush=True)
        except (subprocess.SubprocessError, ValueError) as exc:
            report["failures"].append(dict(n=n, error=type(exc).__name__))
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(report, indent=2) + "\n")
    lines = [
        "# Synthetic performance benchmark",
        "",
        json.dumps(report["hardware"]),
        "",
        report["memory_note"],
        "",
        "| N | Method | ef | Build s | p50 ms | p95 ms | p99 ms | QPS | Recall@10 | Batch QPS | Peak MiB | Index MiB |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["rows"]:
        lines.append(
            f"| {r['n']} | {r['method']} | {r['ef']} | {r['build_seconds']:.3f} | {r['p50_ms']:.3f} | {r['p95_ms']:.3f} | {r['p99_ms']:.3f} | {r['qps']:.1f} | {r['recall_at_10']:.3f} | {r['batch_qps']:.1f} | {r['process_peak_rss_bytes'] / 2**20:.1f} | {r['serialized_bytes'] / 2**20:.1f} |"
        )
    lines += ["", report["omitted"], "", f"Failed configurations: {report['failures']}"]
    a.output.with_suffix(".md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
