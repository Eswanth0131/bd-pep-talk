# Pep Talk

NYU Cloud and Big Data — Ibrahim Asad, Eswanth Chengalasetty, Liyan Cheung

Pep Talk searches a library of precomputed protein surface embeddings for
candidate peptide fragments. It screens candidates before more expensive
structural verification.

## Architecture

- Training: Propedia complexes → interface patches → Parquet → PyTorch dual encoder.
- Library: AlphaFold chains → Spark (filter, fragment, patch) → batched embeddings → LanceDB/S3.
- Query: uploaded PDB/mmCIF → local patch extraction → target encoder → vector search → reranking → 3D viewer.

## Big Data

| Concept | Code |
| --- | --- |
| RDD partitioning and parallel extraction | `scripts/spark_afdb_ingest.py` |
| Worker scaling and shuffle cost | `scripts/spark_scaling_study.py` |
| Parquet shards and columnar storage | `pep_talk/ingestion/writer.py` |
| Batched embedding and index construction | `scripts/build_afdb_library.py` |
| IVF_FLAT approximate nearest-neighbor search | `pep_talk/retrieval.py` |
| S3 versioned storage and concurrent queries | `pep_talk/store.py`, `pep_talk/remotes.py`, `pep_talk/library.py` |

On the original 95,570-patch scaling workload, four Spark workers processed
795 patches/s versus 241 patches/s with one worker (3.30x speedup). See
[the scaling study](docs/spark_scaling.md) for the measurements and RDD
implementation.

Spark handles offline AlphaFold ingestion. Propedia preprocessing uses Python
multiprocessing; model training uses a single PyTorch device. Uploaded targets
are processed locally. S3 stores the indexed data, not Spark executors.

## Run locally

Python 3.10–3.12, Java for Spark, and Node.js 22+.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pep_talk.library build data/sample_100.parquet .library
python -m uvicorn pep_talk.api:app --port 8000
```

Windows activation: `.venv\Scripts\Activate.ps1`.

In another terminal:

```sh
cd web
npm ci
npm run dev
```

Open http://localhost:3000. API docs: http://127.0.0.1:8000/docs.

The included sample has 88 binder and 12 target patches. It uses the untrained
32-dimensional baseline and exact search. `evaluation.json` records baseline
quality; `benchmark-100k.json` records a synthetic ANN benchmark.

## Training

Propedia split metadata contains 23,512 complexes: 19,986 train, 2,351 validation
and 1,175 test. Use the included Colab notebooks or prepare the shards locally:

```sh
python scripts/fetch_propedia.py --route rcsb --manifest pep_talk/ingestion/propedia_manifest.tsv --out out/structures
python -m pep_talk.ingestion.run_phase1 --mode propedia --manifest pep_talk/ingestion/propedia_manifest.tsv --structures out/structures --out out/patches --workers 4
python -m pep_talk.model.train --patches out/patches --splits data/splits --out runs/enc1 --epochs 30 --batch 512 --amp
```

Training pairs use patch centers within 12 Å in the same complex. Separate
PointNet towers produce normalized 128-dimensional vectors. InfoNCE uses
in-batch negatives, masking same-complex or identical-peptide pairs.
The training cache stores float16 features and caps pairs based on available
RAM. In the earlier estimate, 1.16M pairs required 11.3 GB instead of 22.4 GB
in float32. Full training results and the trained checkpoint are external.

## Build and serve the library

Extract the AlphaFold shards using the commands in the
[scaling study](docs/spark_scaling.md), then build with the matching checkpoint:

```sh
python scripts/build_afdb_library.py --patches out/afdb --checkpoint runs/enc1/encoder_best.pt --out .afdb-library
```

`--placeholder` is for untrained tests only. The checkpoint and serving index
must use the same vector dimension, normalization and weights.

For an existing S3 index, set `PEP_TALK_STORE=s3://bucket/prefix` and
`PEP_TALK_CHECKPOINT=/path/to/encoder_best.pt` before starting the API. Use
AWS credentials from the environment; never commit keys.
`/health` shows the selected library and row count. Versions are verified
before promotion; incomplete S3 uploads lack the `_COMPLETE` marker.

The earlier S3 test used 4,691,440 128-dimensional vectors with 2,165 IVF
partitions and eight probes. Median search latency was 28.9 ms on local disk
and 1,478–2,035 ms on S3. Searching 150 patches on S3 took 239 s serially and
17 s with 16 workers. All 30 query-patch rankings matched the local copy in
the 1NKP comparison. See `scripts/measure_s3_latency.py` to repeat the test.
These are historical measurements, not the final live row count.

Use Drive for backups, not shared live version promotion. A previous FUSE
simulation over 200,000 vectors measured 6.7 ms median locally versus
193.8 ms with 5 ms metadata and 10 ms read delays.

## Validation

```sh
python -m pytest -q
cd web && npm run build
```

All 241 Python tests passed, as did the frontend build. A local two-worker
Spark test wrote 16 patches to two Parquet shards and built a LanceDB catalog.
Both demo and uploaded targets retrieved against that catalog.

The full production data, checkpoint and S3 index are not included.
Boltz-2 verification has not been implemented.
