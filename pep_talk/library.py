## Build and open LanceDB libraries, including catalog-backed remote indexes.

from __future__ import annotations

import argparse
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from os import environ
from pathlib import Path

import lancedb
import numpy as np

from .embeddings import Embeddings, read_embeddings
from .encoder import GeometricEncoder
from .patchdata import SCHEMA_VERSION, RealPatch, read_patches
from .catalog import CATALOG_VERSION, catalog_column_names
from .catalog import row_from_record as catalog_row_from_record
from .retrieval import TABLE, create_index, search, vector_batch

MANIFEST = "manifest.json"
PARQUET = "patches.parquet"
EMBEDDINGS = "embeddings.parquet"
LANCEDB = "lancedb"

## Binder patches are searchable; target patches are queries.
LIBRARY_SIDE = "binder"
QUERY_SIDE = "target"

## Use exact search below this size; IVF needs enough vectors to train.
MIN_ROWS_FOR_INDEX = 1024


class LibraryError(RuntimeError):
    pass


@dataclass(frozen=True)
class Hit:

    id: int
    distance: float
    patch: RealPatch


class Library:
    ## Vectors live in LanceDB; legacy libraries also keep patches in memory.

    def __init__(self, path: Path, manifest: dict, table, patches: list[RealPatch],
                 embeddings: Embeddings | None = None, catalog: bool = False,
                 location: str | None = None, remote: bool = False):
        self.path = path
        self.manifest = manifest
        self.table = table
        self.patches = patches
        self.embeddings = embeddings
        ## Keep the S3 URI as a string; Path would drop one slash.
        self.location = location or str(path)
        ## Remote queries can run concurrently to overlap network I/O.
        self.remote = bool(remote)
        ## Catalog libraries keep reranking data in LanceDB, not in memory.
        ## Queries come from uploaded structures.
        self.catalog = bool(catalog) or bool(manifest.get("catalog_version"))
        ## Vectors come from a precomputed checkpoint or the untrained geometric descriptor.
        ## The geometric descriptor performed below chance on the sample.
        self.encoder = (None if (embeddings is not None or self.catalog)
                        else GeometricEncoder())
        if self.encoder is not None and \
                manifest["embedding_version"] != self.encoder.version:
            raise LibraryError(
                f"{path} was built with embedding {manifest['embedding_version']!r} but the "
                f"encoder is {self.encoder.version!r}. Rebuild the library."
            )
        if embeddings is not None and \
                manifest["embedding_version"] != embeddings.version:
            raise LibraryError(
                f"{path} was built with embedding {manifest['embedding_version']!r} but "
                f"{EMBEDDINGS} holds {embeddings.version!r}. Rebuild the library."
            )
        self.query_patches = [p for p in patches if p.side == QUERY_SIDE]
        self.library_ids = [i for i, p in enumerate(patches)
                            if p.side == LIBRARY_SIDE
                            and (embeddings is None or embeddings.get(p.patch_id) is not None)]

    @property
    def indexed(self) -> bool:
        return bool(self.manifest["index_type"])

    ## Read embedding version and dimension from the manifest for both routes.
    @property
    def embedding_version(self) -> str:
        return self.manifest["embedding_version"]

    @property
    def dimension(self) -> int:
        return int(self.manifest["dimension"])

    @property
    def embedding_source(self) -> str:
        return self.manifest.get("embedding_source", "encoder")

    @property
    def trained(self) -> bool:
        ## Whether a trained checkpoint produced these vectors.
        if "trained" in self.manifest:
            return bool(self.manifest["trained"])
        return self.embedding_source in ("precomputed", "checkpoint")

    @property
    def checkpoint_sha256(self) -> str | None:
        value = self.manifest.get("checkpoint_sha256")
        return str(value) if value else None

    @property
    def library_source(self) -> str:
        return self.manifest.get("library_source") or "unspecified"

    @property
    def placeholder(self) -> bool:
        return bool(self.manifest.get("placeholder", False))


    @property
    def placeholder_reason(self) -> str | None:
        return self.manifest.get("placeholder_reason")

    def rows(self) -> int:
        return int(self.table.count_rows())

    def targets(self) -> list[dict]:
        ## Query-side structures available to search with, with patch counts.
        order: dict[str, list[RealPatch]] = {}
        for patch in self.query_patches:
            order.setdefault(patch.source_id, []).append(patch)
        return [
            {
                "id": source_id,
                "name": f"{source_id} chain {'/'.join(sorted({p.chain_id for p in group}))}",
                "query_patches": len(group),
            }
            for source_id, group in sorted(order.items())
        ]

    def query_patches_for(self, source_id: str) -> list[RealPatch]:
        return [p for p in self.query_patches if p.source_id == source_id]

    def vector_for(self, patch: RealPatch) -> np.ndarray:
        ## The query vector for `patch`, precomputed if the library has one.
        if self.embeddings is not None:
            vector = self.embeddings.get(patch.patch_id)
            if vector is None:
                raise LibraryError(
                    f"{patch.patch_id} has no embedding in {self.path / EMBEDDINGS}. "
                    "A query patch must be embedded by the same checkpoint as the "
                    "library, so re-export the embeddings rather than falling back "
                    "to a different encoder."
                )
            return vector
        return self.encoder.embed(patch)

    def search(self, patch: RealPatch, k: int, probes: int = 8) -> list[Hit]:
        return self.search_vector(self.vector_for(patch), k, probes=probes)

    def patch_for_id(self, hit_id: int):
        if hit_id < 0:
            raise KeyError(hit_id)
        if not self.catalog:
            try:
                return self.patches[hit_id]
            except IndexError:
                raise KeyError(hit_id) from None
        rows = (self.table.search().where(f"id = {int(hit_id)}")
                .select(catalog_column_names()).limit(1).to_list())
        if not rows:
            raise KeyError(hit_id)
        return catalog_row_from_record(rows[0], self.manifest.get("n_points"))

    def search_vector(self, vector: np.ndarray, k: int, probes: int = 8) -> list[Hit]:
        ## Search an externally encoded query vector, checking its dimension.
        vector = np.asarray(vector, dtype=np.float32).reshape(-1)
        if vector.size != self.dimension:
            raise LibraryError(
                f"query vector is {vector.size}-d but the library holds "
                f"{self.dimension}-d vectors")
        n_points = self.manifest.get("n_points")
        rows = search(self.table, vector, k, probes=probes, exact=not self.indexed,
                      columns=catalog_column_names() if self.catalog else None)
        return [
            Hit(id=int(row["id"]), distance=float(row["_distance"]),
                patch=(catalog_row_from_record(row, n_points) if self.catalog
                       else self.patches[int(row["id"])]))
            for row in rows
        ]

    ## Use one local search at a time; overlap network requests on S3.
    REMOTE_SEARCH_WORKERS = 16

    @property
    def search_workers(self) -> int:
        override = environ.get("PEP_TALK_SEARCH_WORKERS")
        if override:
            try:
                return max(1, int(override))
            except ValueError:
                pass
        return self.REMOTE_SEARCH_WORKERS if self.remote else 1

    def search_many(self, vectors, k: int, probes: int = 8,
                    progress=None, workers: int | None = None) -> list[list[Hit]]:
        ## Search each query vector, preserving input order.
        vectors = list(vectors)
        wanted = self.search_workers if workers is None else max(1, int(workers))
        workers = min(wanted, len(vectors)) if vectors else 1
        if workers <= 1:
            out = []
            for index, vector in enumerate(vectors):
                if progress:
                    progress(index, len(vectors))
                out.append(self.search_vector(vector, k, probes=probes))
            return out
        results: list[list[Hit] | None] = [None] * len(vectors)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(self.search_vector, vector, k, probes): index
                for index, vector in enumerate(vectors)
            }
            for done, future in enumerate(as_completed(futures)):
                results[futures[future]] = future.result()
                if progress:
                    progress(done, len(vectors))
        return [r if r is not None else [] for r in results]


def build(source: Path, destination: Path, overwrite: bool = False,
          embeddings: Path | None = None) -> dict:
    ## Index the `binder` patches of a patch-v1 file into a new library.
    source, destination = Path(source), Path(destination)
    if destination.exists():
        if not overwrite:
            raise FileExistsError(f"{destination} exists; pass --overwrite to replace it")
        shutil.rmtree(destination)
    patches = read_patches(source)
    library_ids = [i for i, p in enumerate(patches) if p.side == LIBRARY_SIDE]
    if not library_ids:
        raise LibraryError(f"{source} has no {LIBRARY_SIDE!r} patches to index")

    emb = read_embeddings(embeddings) if embeddings is not None else None
    started = time.perf_counter()
    if emb is not None:
        ## Only keep patches embedded by this checkpoint.
        missing = [i for i in library_ids if emb.get(patches[i].patch_id) is None]
        library_ids = [i for i in library_ids if emb.get(patches[i].patch_id) is not None]
        if not library_ids:
            raise LibraryError(
                f"{embeddings} has no embeddings for the {LIBRARY_SIDE!r} patches "
                f"of {source}; are they from the same extraction run?")
        if not emb.normalised:
            raise LibraryError(
                f"{embeddings} vectors are not unit length (mean norm "
                f"{emb.mean_norm:.4f}). The index ranks by l2, which only "
                f"matches cosine on unit vectors.")
        vectors = np.stack([emb.get(patches[i].patch_id) for i in library_ids])
        version, dimension = emb.version, emb.dimension
    else:
        missing = []
        encoder = GeometricEncoder()
        vectors = encoder.embed_many([patches[i] for i in library_ids])
        version, dimension = encoder.version, encoder.dimension
    embed_seconds = time.perf_counter() - started

    destination.mkdir(parents=True)
    db = lancedb.connect(str(destination / LANCEDB))
    table = db.create_table(
        TABLE, vector_batch(np.asarray(library_ids, dtype=np.int64), vectors,
                            dimension=dimension), mode="overwrite"
    )
    index_type = None
    partitions = None
    if len(library_ids) >= MIN_ROWS_FOR_INDEX:
        partitions = max(1, int(np.sqrt(len(library_ids))))
        create_index(table, partitions=partitions)
        index_type = "IVF_FLAT"

    shutil.copyfile(source, destination / PARQUET)
    if embeddings is not None:
        shutil.copyfile(embeddings, destination / EMBEDDINGS)
    manifest = {
        "patch_schema_version": SCHEMA_VERSION,
        "embedding_version": version,
        "embedding_source": "precomputed" if emb is not None else "encoder",
        "dimension": dimension,
        "normalised": True,
        "metric": "l2",
        "index_type": index_type,
        "index_partitions": partitions,
        "library_rows": len(library_ids),
        "query_patches": sum(1 for p in patches if p.side == QUERY_SIDE),
        "total_patches": len(patches),
        "source_parquet": source.name,
        "embed_seconds": round(embed_seconds, 3),
        "patches_without_embeddings": len(missing),
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "synthetic": False,
    }
    (destination / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def _check_catalog_version(manifest: dict, where) -> None:
    if manifest["catalog_version"] != CATALOG_VERSION:
        raise LibraryError(
            f"{where} was built with {manifest['catalog_version']!r} but this "
            f"code reads {CATALOG_VERSION!r}; the retained columns differ, "
            f"so re-build the library.")


def open_library(path: Path) -> Library:
    path = Path(path)
    manifest_path = path / MANIFEST
    if not manifest_path.exists():
        raise LibraryError(
            f"No patch library at {path}. Build one with "
            f"`python -m pep_talk.library build data/sample_100.parquet {path}`"
        )
    manifest = json.loads(manifest_path.read_text())
    db = lancedb.connect(str(path / LANCEDB))
    if manifest.get("catalog_version"):
        ## Catalog rows hold the patches and vectors; do not load them all into memory.
        _check_catalog_version(manifest, path)
        return Library(path, manifest, db.open_table(TABLE), [], catalog=True)
    emb_path = path / EMBEDDINGS
    emb = read_embeddings(emb_path) if emb_path.exists() else None
    return Library(path, manifest, db.open_table(TABLE),
                   read_patches(path / PARQUET), embeddings=emb)


## Limit remote sidecar downloads; catalog libraries need only a manifest.
REMOTE_SIDECAR_LIMIT = 256 * 1024 * 1024


def open_remote_library(remote, version: str, cache: Path | None = None) -> Library:
    ## Open a library in place on an object store, without downloading it.
    from .remotes import MANIFEST as REMOTE_MANIFEST  # noqa: PLC0415
    if not hasattr(remote, "storage_options"):
        raise LibraryError(
            f"{getattr(remote, 'location', remote)} cannot be searched in "
            f"place; only s3:// libraries can. Pull it to local disk and "
            f"serve that.")
    if not remote.is_complete(version):
        raise LibraryError(
            f"{remote.location}/{version} has no _COMPLETE marker, so its "
            f"upload did not finish. Refusing to search a partial library.")
    manifest = remote.read_json(version, REMOTE_MANIFEST)
    if manifest is None:
        raise LibraryError(f"{remote.location}/{version} has no {MANIFEST}")

    uri = remote.uri(version)
    db = lancedb.connect(f"{uri}/{LANCEDB}",
                         storage_options=remote.storage_options())
    table = db.open_table(TABLE)
    if manifest.get("catalog_version"):
        _check_catalog_version(manifest, uri)
        return Library(Path(version), manifest, table, [], catalog=True,
                       location=uri, remote=True)

    ## Legacy libraries cache their Parquet sidecars locally.
    if cache is None:
        raise LibraryError(
            f"{uri} is a patch-list library, which needs its Parquet sidecars "
            f"on disk; no cache directory was given.")
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    if remote.fetch(version, PARQUET, cache / PARQUET,
                    max_bytes=REMOTE_SIDECAR_LIMIT) is None:
        raise LibraryError(f"{uri} has no {PARQUET}")
    got = remote.fetch(version, EMBEDDINGS, cache / EMBEDDINGS,
                       max_bytes=REMOTE_SIDECAR_LIMIT)
    emb = read_embeddings(cache / EMBEDDINGS) if got is not None else None
    return Library(cache, manifest, table, read_patches(cache / PARQUET),
                   embeddings=emb, location=uri, remote=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a persistent patch library")
    sub = parser.add_subparsers(dest="command", required=True)
    builder = sub.add_parser("build", help="embed a patch-v1 Parquet into a library")
    builder.add_argument("source", type=Path)
    builder.add_argument("destination", type=Path)
    builder.add_argument("--overwrite", action="store_true")
    builder.add_argument("--embeddings", type=Path, default=None,
                         help="an embed-v1 Parquet from a trained checkpoint; "
                              "without it the untrained GeometricEncoder is used")
    info = sub.add_parser("info", help="print an existing library's manifest")
    info.add_argument("library", type=Path)
    args = parser.parse_args()

    if args.command == "build":
        print(json.dumps(build(args.source, args.destination, args.overwrite,
                               embeddings=args.embeddings), indent=2))
    else:
        library = open_library(args.library)
        print(json.dumps(library.manifest, indent=2))
        print(f"rows in LanceDB: {library.rows()}")
        print(f"query-side targets: {[t['id'] for t in library.targets()]}")


if __name__ == "__main__":
    main()
