## Benchmark index search latency and bytes read from S3.

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pep_talk.library import open_library, open_remote_library  # noqa: E402
from pep_talk.remotes import parse_remote                       # noqa: E402


def net_bytes() -> int:
    ## Bytes received on every interface but loopback.
    total = 0
    for line in Path("/proc/net/dev").read_text().splitlines()[2:]:
        name, _, rest = line.partition(":")
        if name.strip() == "lo":
            continue
        total += int(rest.split()[0])
    return total


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return float("nan")
    index = min(len(ordered) - 1, int(round(fraction * (len(ordered) - 1))))
    return ordered[index]


def sample_vectors(library, n: int, kind: str = "random",
                   seed: int = 0) -> list[np.ndarray]:
    if kind == "rows":
        rows = library.table.search().select(["id", "vector"]).limit(n).to_list()
        return [np.asarray(row["vector"], dtype=np.float32) for row in rows]
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(n, library.dimension)).astype(np.float32)
    raw /= np.linalg.norm(raw, axis=1, keepdims=True)
    return [row for row in raw]


def time_queries(library, vectors, k: int, probes: int) -> dict:
    latencies = []
    before = net_bytes()
    started = time.perf_counter()
    for vector in vectors:
        at = time.perf_counter()
        library.search_vector(vector, k, probes=probes)
        latencies.append((time.perf_counter() - at) * 1000)
    elapsed = time.perf_counter() - started
    read = net_bytes() - before
    return {
        "queries": len(vectors),
        "p50_ms": round(statistics.median(latencies), 1),
        "p95_ms": round(percentile(latencies, 0.95), 1),
        "min_ms": round(min(latencies), 1),
        "max_ms": round(max(latencies), 1),
        "mean_ms": round(statistics.fmean(latencies), 1),
        "wall_seconds": round(elapsed, 2),
        "network_bytes_total": read,
        "network_mb_per_query": round(read / max(1, len(vectors)) / 1e6, 2),
    }


def time_upload(library, vectors, k: int, probes: int, workers: int) -> dict:
    before = net_bytes()
    started = time.perf_counter()
    library.search_many(vectors, k, probes=probes, workers=workers)
    elapsed = time.perf_counter() - started
    return {
        "patches": len(vectors),
        "workers": workers,
        "wall_seconds": round(elapsed, 2),
        "ms_per_patch": round(elapsed * 1000 / max(1, len(vectors)), 1),
        "network_mb": round((net_bytes() - before) / 1e6, 1),
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=(
        'Measure retrieval latency against an S3-hosted library.'
    ),
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--remote", default=None, help="s3://bucket/prefix")
    ap.add_argument("--version", default=None, help="version name on the remote")
    ap.add_argument("--local", type=Path, default=None,
                    help="a library directory holding the same index")
    ap.add_argument("--queries", type=int, default=20)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--probes", type=int, default=8)
    ap.add_argument("--upload-patches", type=int, default=0,
                    help="also time this many patches as one upload")
    ap.add_argument("--workers", type=int, nargs="*", default=[1, 8, 16, 32],
                    help="concurrency levels for the upload timing")
    ap.add_argument("--vectors", choices=("random", "rows"), default="random",
                    help="where query vectors come from; see sample_vectors")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args(argv)

    report: dict = {"k": args.k, "probes": args.probes,
                    "measured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    if args.remote:
        remote = parse_remote(args.remote)
        version = args.version
        if version is None:
            versions = remote.list_versions()
            if not versions:
                raise SystemExit(f"{args.remote} holds no complete version")
            version = versions[-1]
        at = time.perf_counter()
        library = open_remote_library(remote, version)
        report["remote"] = {
            "location": f"{remote.location}/{version}",
            "open_seconds": round(time.perf_counter() - at, 2),
            "rows": library.rows(),
            "index": library.manifest.get("index_type"),
            "partitions": library.manifest.get("index_partitions"),
            "dimension": library.dimension,
        }
        vectors = sample_vectors(library, args.queries, args.vectors)
        ## The first query pays for opening the index; report it separately
        ## rather than letting it sit inside the distribution.
        at = time.perf_counter()
        library.search_vector(vectors[0], args.k, probes=args.probes)
        report["remote"]["first_query_ms"] = round((time.perf_counter() - at) * 1000, 1)
        report["remote"]["warm"] = time_queries(library, vectors, args.k, args.probes)
        if args.upload_patches:
            upload_vectors = sample_vectors(library, args.upload_patches,
                                            args.vectors, seed=1)
            report["remote"]["upload"] = [
                time_upload(library, upload_vectors, args.k, args.probes, w)
                for w in args.workers
            ]

    if args.local:
        library = open_library(args.local)
        vectors = sample_vectors(library, args.queries, args.vectors)
        library.search_vector(vectors[0], args.k, probes=args.probes)
        report["local"] = {
            "path": str(args.local),
            "rows": library.rows(),
            "warm": time_queries(library, vectors, args.k, args.probes),
        }
        if args.upload_patches:
            upload_vectors = sample_vectors(library, args.upload_patches,
                                            args.vectors, seed=1)
            report["local"]["upload"] = [
                time_upload(library, upload_vectors, args.k, args.probes, w)
                for w in (1, max(args.workers))
            ]

    print(json.dumps(report, indent=2))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
