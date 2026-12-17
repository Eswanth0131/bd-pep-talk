import argparse
import json
from pathlib import Path
import platform
from time import perf_counter

import lancedb
import numpy as np

from .fixtures import DIMENSION
from .retrieval import TABLE, VECTOR_SCHEMA, create_index, search, vector_batch


def run(path: Path, rows: int, batch_size: int, partitions: int, probes: int,
        queries: int, k: int, seed: int) -> dict:
    path.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    db = lancedb.connect(str(path))
    table = db.create_table(TABLE, schema=VECTOR_SCHEMA)
    start = perf_counter()
    for offset in range(0, rows, batch_size):
        stop = min(offset + batch_size, rows)
        vectors = rng.standard_normal((stop - offset, DIMENSION), dtype=np.float32)
        table.add(vector_batch(np.arange(offset, stop), vectors))
    ingest_seconds = perf_counter() - start
    start = perf_counter()
    create_index(table, partitions)
    index_seconds = perf_counter() - start

    vectors = rng.standard_normal((queries, DIMENSION), dtype=np.float32)
    search(table, vectors[0], k, probes)  ## Warm the ANN path before timing it.
    ann_ms, exact_ms, recalls = [], [], []
    for vector in vectors:
        start = perf_counter()
        approximate = search(table, vector, k, probes)
        ann_ms.append((perf_counter() - start) * 1000)
        start = perf_counter()
        exact = search(table, vector, k, exact=True)
        exact_ms.append((perf_counter() - start) * 1000)
        recalls.append(len({row["id"] for row in approximate}
                           & {row["id"] for row in exact}) / k)

    return {
        "synthetic": True, "rows": rows, "dimension": DIMENSION, "queries": queries,
        "index": "IVF_FLAT", "metric": "l2", "partitions": partitions, "probes": probes,
        "k": k, "seed": seed, "batch_size": batch_size, "platform": platform.platform(),
        "python": platform.python_version(), "lancedb": lancedb.__version__,
        "ingest_seconds": ingest_seconds, "index_seconds": index_seconds,
        "ann_p50_ms": float(np.median(ann_ms)), "ann_p95_ms": float(np.percentile(ann_ms, 95)),
        "exact_p50_ms": float(np.median(exact_ms)), "mean_recall_at_k": float(np.mean(recalls)),
        "database_file_bytes": sum(f.stat().st_size for f in path.rglob("*") if f.is_file()),
    }


def main():
    parser = argparse.ArgumentParser(description="Measure synthetic LanceDB ANN versus exact search")
    parser.add_argument("--path", type=Path, required=True, help="New directory for the database")
    parser.add_argument("--rows", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=50000)
    parser.add_argument("--partitions", type=int, default=32)
    parser.add_argument("--probes", type=int, default=8)
    parser.add_argument("--queries", type=int, default=20)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not (256 <= args.rows <= 60_000_000 and 1 <= args.k <= args.rows
            and 1 <= args.probes <= args.partitions <= args.rows
            and args.batch_size >= 1 and args.queries >= 1 and args.seed >= 0):
        parser.error("Invalid benchmark sizes, seed, or search parameters")
    if args.path.exists():
        parser.error("--path must name a new directory")
    print(json.dumps(run(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
