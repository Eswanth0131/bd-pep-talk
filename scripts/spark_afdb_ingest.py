## Extract AFDB surface patches with Spark and write Parquet shards.

from __future__ import annotations

import argparse
import json
import os
import random
import socket
import sys
import time
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

## Add the repository root to the import path.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PATCH_SHARD_PREFIX = "part-"


def _process_partition(index: int,
                       paths: Iterable[str],
                       out_dir: str,
                       cfg_blob: Dict,
                       ) -> Iterator[Dict]:
    ## Runs on an executor. Yields one summary dict per entry.
    import os as _os
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        _os.environ.setdefault(_v, "1")

    from pep_talk.ingestion.afdb import (AfdbConfig, afdb_parse_config,
                                         afdb_source_id, process_afdb_entry)
    from pep_talk.ingestion.fragment import FragmentConfig
    from pep_talk.ingestion.patches import PatchConfig, SurfaceConfig
    from pep_talk.ingestion.writer import PatchParquetWriter, file_metadata

    parse_cfg = afdb_parse_config()
    surf_cfg = SurfaceConfig(**cfg_blob["surface"])
    patch_cfg = PatchConfig(**cfg_blob["patch"])
    frag_cfg = FragmentConfig(**cfg_blob["fragment"])
    afdb_cfg = AfdbConfig(**cfg_blob["afdb"])

    paths = list(paths)
    if not paths:
        return

    shard = _os.path.join(out_dir, f"{PATCH_SHARD_PREFIX}{index:05d}.parquet")
    tmp = shard + ".partial"
    meta = file_metadata(parse_cfg, surf_cfg, patch_cfg, frag_cfg)
    meta = dict(meta)
    meta[b"phase"] = b"3-afdb"
    meta[b"afdb_config"] = json.dumps(cfg_blob["afdb"]).encode()

    writer = PatchParquetWriter(tmp, metadata=meta)
    host = socket.gethostname()
    t_start = time.time()
    n_rows = 0
    try:
        for p in paths:
            t0 = time.time()
            try:
                rows, rejections, stats = process_afdb_entry(
                    p, source_id=afdb_source_id(p), parse_cfg=parse_cfg,
                    surf_cfg=surf_cfg, patch_cfg=patch_cfg,
                    frag_cfg=frag_cfg, afdb_cfg=afdb_cfg)
            except Exception as exc:                      # noqa: BLE001
                ## Log failed entries without aborting the entire partition.
                yield {"path": p, "source_id": afdb_source_id(p) or "?",
                       "partition": index, "host": host, "ok": False,
                       "error": f"{type(exc).__name__}: {exc}"[:300],
                       "n_patches": 0, "n_fragments": 0, "seconds": time.time() - t0}
                continue
            if rows:
                writer.write(rows)
                n_rows += len(rows)
            yield {"path": p, "source_id": stats.get("source_id") or "?",
                   "partition": index, "host": host, "ok": not rejections,
                   "reject_code": rejections[0]["code"] if rejections else None,
                   "n_residues": stats.get("n_residues", 0),
                   "n_confident_residues": stats.get("n_confident_residues", 0),
                   "mean_plddt": stats.get("mean_plddt", 0.0),
                   "n_fragments": stats.get("n_fragments", 0) or 0,
                   "n_patches": len(rows),
                   "seconds": time.time() - t0}
    finally:
        writer.close()

    if n_rows:
        _os.replace(tmp, shard)
    else:
        try:
            _os.remove(tmp)
        except OSError:
            pass

    yield {"path": "", "source_id": "", "partition": index, "host": host,
           "ok": True, "task_summary": True, "n_patches": n_rows,
           "n_fragments": 0, "seconds": time.time() - t_start}


def list_entries(input_path: str) -> List[str]:
    if os.path.isfile(input_path):
        with open(input_path) as fh:
            return [ln.strip() for ln in fh if ln.strip()]
    names = sorted(n for n in os.listdir(input_path)
                   if n.endswith((".pdb.gz", ".cif.gz", ".pdb", ".cif"))
                   and not n.endswith(("-confidence_v4.json", ".json")))
    ## Prefer PDB when both formats exist; its fixed-column parser is faster.
    by_stem: Dict[str, str] = {}
    for n in names:
        stem = n.split("-model_")[0]
        if stem in by_stem and ".pdb" not in n:
            continue
        if stem not in by_stem or ".pdb" in n:
            by_stem[stem] = n
    return [os.path.join(input_path, n) for n in sorted(by_stem.values())]


def already_done(out_dir: str) -> int:
    if not os.path.isdir(out_dir):
        return 0
    return len([n for n in os.listdir(out_dir)
                if n.startswith(PATCH_SHARD_PREFIX) and n.endswith(".parquet")])


def build_config_blob(args) -> Dict:
    return {
        "surface": {},
        "patch": {"center_spacing": args.center_spacing,
                  "max_patches": args.max_patches_per_fragment},
        "fragment": {"lengths": tuple(args.fragment_lengths),
                     "stride": args.fragment_stride},
        "afdb": {"min_plddt": args.min_plddt,
                 "max_fragments_per_entry": args.max_fragments_per_entry},
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=(
        'Extract AlphaFold patches in Spark and write one Parquet shard per partition.'
    ),
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True,
                    help="directory of AFDB files, or a file listing paths")
    ap.add_argument("--out", required=True, help="output directory for Parquet shards")
    ap.add_argument("--workers", type=int, default=4,
                    help="Spark local worker threads (local[N]); the scaling variable")
    ap.add_argument("--partitions", type=int, default=0,
                    help="number of partitions; default 4x workers")
    ap.add_argument("--limit", type=int, default=0, help="first N entries only")
    ap.add_argument("--sample", type=int, default=0,
                    help="random N entries (seeded), instead of the first N")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--master", default=None,
                    help="Spark master; default local[workers]")
    ap.add_argument("--fragment-lengths", type=int, nargs="+", default=[16])
    ap.add_argument("--fragment-stride", type=int, default=8)
    ap.add_argument("--center-spacing", type=float, default=3.0)
    ap.add_argument("--max-patches-per-fragment", type=int, default=2048)
    ap.add_argument("--max-fragments-per-entry", type=int, default=0)
    ap.add_argument("--min-plddt", type=float, default=70.0)
    ap.add_argument("--dedupe", action="store_true",
                    help="add a global distinct-by-patch-id shuffle stage")
    ap.add_argument("--report", default=None, help="write a JSON report here")
    args = ap.parse_args(argv)

    from pyspark.sql import SparkSession

    paths = list_entries(args.input)
    if args.sample:
        rnd = random.Random(args.seed)
        rnd.shuffle(paths)
        paths = paths[:args.sample]
    elif args.limit:
        paths = paths[:args.limit]
    if not paths:
        print("no input entries found", file=sys.stderr)
        return 2

    os.makedirs(args.out, exist_ok=True)
    if already_done(args.out):
        ap.error("output already contains patch shards; choose a new --out directory")
    workers = max(1, args.workers)
    partitions = args.partitions or workers * 4
    master = args.master or f"local[{workers}]"

    ## Use more partitions than workers to balance variable-length structures.
    cfg_blob = build_config_blob(args)

    spark = (SparkSession.builder
             .master(master)
             .appName(f"pep-talk-afdb-{len(paths)}e-{workers}w")
             .config("spark.ui.enabled", "false")
             .config("spark.driver.memory", "2g")
             .config("spark.python.worker.reuse", "true")
             .getOrCreate())
    sc = spark.sparkContext
    sc.setLogLevel("ERROR")

    out_dir = os.path.abspath(args.out)
    t0 = time.time()
    ## Distribute file paths rather than patch arrays.
    rdd = sc.parallelize(paths, partitions)
    ## Each task writes its own shard and returns a small summary.
    summaries = (rdd.mapPartitionsWithIndex(
        lambda i, it: _process_partition(i, it, out_dir, cfg_blob))
        .collect())
    elapsed = time.time() - t0

    tasks = [s for s in summaries if s.get("task_summary")]
    entries = [s for s in summaries if not s.get("task_summary")]
    ok = [s for s in entries if s.get("ok")]
    failed = [s for s in entries if not s.get("ok")]
    n_patches = sum(s["n_patches"] for s in entries)
    cpu_seconds = sum(s["seconds"] for s in entries)
    task_seconds = sorted(s["seconds"] for s in tasks)

    shuffle = None
    ## Optional shuffle benchmark: count unique patch IDs without rewriting shards.
    if args.dedupe:
        t1 = time.time()
        import pyarrow.parquet as pq

        shards = [os.path.join(out_dir, n) for n in sorted(os.listdir(out_dir))
                  if n.startswith(PATCH_SHARD_PREFIX) and n.endswith(".parquet")]

        def _ids(shard_paths: Iterable[str]) -> Iterator[str]:
            for sp in shard_paths:
                tbl = pq.read_table(sp, columns=["patch_id"])
                for v in tbl.column("patch_id").to_pylist():
                    yield v

        ids = sc.parallelize(shards, min(partitions, max(1, len(shards))))
        total = ids.mapPartitions(_ids)
        n_total = total.count()
        n_distinct = total.distinct().count()
        shuffle = {"stage": "distinct-by-patch-id", "seconds": round(time.time() - t1, 2),
                   "rows_in": n_total, "rows_out": n_distinct,
                   "duplicates": n_total - n_distinct}

    report = {
        "phase": "3-afdb-spark",
        "input": args.input,
        "out": out_dir,
        "master": master,
        "workers": workers,
        "partitions": partitions,
        "spark_version": spark.version,
        "entries_requested": len(paths),
        "entries_ok": len(ok),
        "entries_failed": len(failed),
        "reject_codes": _counts(s.get("reject_code") for s in failed),
        "errors": [s.get("error") for s in failed if s.get("error")][:10],
        "n_patches": n_patches,
        "n_residues": sum(s.get("n_residues", 0) for s in entries),
        "n_confident_residues": sum(s.get("n_confident_residues", 0) for s in entries),
        "wall_seconds": round(elapsed, 2),
        "cpu_seconds": round(cpu_seconds, 2),
        "patches_per_wall_second": round(n_patches / elapsed, 1) if elapsed else 0,
        "patches_per_cpu_second": round(n_patches / cpu_seconds, 1) if cpu_seconds else 0,
        "parallel_efficiency": round(cpu_seconds / (elapsed * workers), 3) if elapsed else 0,
        "task_seconds_min": round(task_seconds[0], 2) if task_seconds else 0,
        "task_seconds_median": round(task_seconds[len(task_seconds) // 2], 2) if task_seconds else 0,
        "task_seconds_max": round(task_seconds[-1], 2) if task_seconds else 0,
        "straggler_ratio": (round(task_seconds[-1] / task_seconds[len(task_seconds) // 2], 2)
                            if task_seconds and task_seconds[len(task_seconds) // 2] else 0),
        "config": cfg_blob,
        "shuffle": shuffle,
    }
    spark.stop()

    if args.report:
        with open(args.report, "w") as fh:
            json.dump(report, fh, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "config"}, indent=2))
    return 0


def _counts(items: Iterable[Optional[str]]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for it in items:
        if it:
            out[it] = out.get(it, 0) + 1
    return out


if __name__ == "__main__":
    raise SystemExit(main())
