# Spark ingestion and scaling

## Partitioning

AlphaFold structures are processed independently. The driver parallelizes
file paths with `sc.parallelize(paths, partitions)`; `mapPartitionsWithIndex`
extracts patches and writes one Parquet shard per task. Only task summaries
are collected by the driver. Four partitions per worker help balance
different chain lengths.

`pep_talk/ingestion/afdb.py` filters residue confidence (pLDDT >= 70), creates
fragments and extracts patches. The earlier E. coli reference proteome
(4,370 chains, 456 MB) came from the AlphaFold bulk mirror at
https://ftp.ebi.ac.uk/pub/databases/alphafold/latest/.

Extraction does not need a shuffle. The optional `--dedupe` runs a global
distinct-by-patch-ID operation to measure shuffle overhead.

## Scaling results

Previous local benchmark: Spark 4.3.0, four CPU cores, four partitions per
worker; same 12 AlphaFold entries and 95,570 patches per run.

| Workers | Wall time (s) | Patches/s | Speedup | Parallel efficiency | Straggler ratio |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 396.2 | 241 | 1.00 | 0.994 | 2.63 |
| 2 | 215.2 | 444 | 1.84 | 0.976 | 1.91 |
| 3 | 151.4 | 631 | 2.62 | 0.899 | 2.93 |
| 4 | 120.2 | 795 | 3.30 | 0.914 | 2.72 |
| 6 | 129.0 | 741 | 3.07 | 0.809 | 2.57 |
| 8 | 162.6 | 588 | 2.44 | 0.677 | 2.29 |

Speedup is one-worker wall time divided by measured wall time. Parallel efficiency is summed entry processing time divided by wall time × workers; the straggler ratio is max/median task duration.

Throughput peaked at four workers. More workers competed for the same cores.
The global distinct stage took 1.77 s and found no duplicate patch IDs.

## Reproduce

```sh
python scripts/spark_afdb_ingest.py --input path/to/afdb --out out/afdb --workers 4 --fragment-stride 16
python scripts/spark_scaling_study.py --input path/to/afdb --entries 12 --workers 1 2 3 4 6 8 --out-root out/scaling --report out/scaling.json --fragment-stride 16 --shuffle-run
```

Small fixture test:

```sh
python scripts/spark_scaling_study.py --input tests/data/afdb --entries 2 --workers 1 2 --out-root out/validation --report out/validation.json --fragment-stride 16 --center-spacing 12 --shuffle-run
```

The submission smoke test produced 37 patches per run with zero duplicates
([raw result](../results/spark-smoke-scaling.json)). The workload was too
small to demonstrate speedup: 5.74 s with one worker and 5.97 s with two.

The extraction job supports local/shared filesystem paths; direct S3A ingestion
and multi-machine scaling were not verified.

## Storage

Raw Parquet patches contain 128 points, coordinates, normals, 14 features,
geodesic distances and metadata. The library builder streams batches and
keeps only embeddings and geometry required for ranking. The earlier measured
patch payload fell from 4,252 bytes to about 900 bytes (4.7x smaller),
excluding the embedding. Dense patch centers (3 Å) produced 249
patches/core-second versus 23 at 12 Å in the previous test.
