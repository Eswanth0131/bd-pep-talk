from pathlib import Path

import lancedb
import numpy as np
import pyarrow as pa

from .encoder import DIMENSION

TABLE = "vectors"


def vector_schema(dimension: int) -> pa.Schema:
    return pa.schema([
        ("id", pa.int64()),
        ("vector", pa.list_(pa.float32(), int(dimension))),
    ])


## Kept so existing callers and tests that import it still work.
VECTOR_SCHEMA = vector_schema(DIMENSION)


def vector_batch(ids: np.ndarray, vectors: np.ndarray,
                 dimension: int | None = None) -> pa.RecordBatch:
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    dim = int(dimension if dimension is not None else vectors.shape[-1])
    if vectors.ndim == 2 and vectors.shape[1] != dim:
        raise ValueError(f"vectors are {vectors.shape[1]}-d, not {dim}-d")
    return pa.RecordBatch.from_arrays([
        pa.array(ids), pa.FixedSizeListArray.from_arrays(
            pa.array(vectors.reshape(-1), type=pa.float32()), dim),
    ], schema=vector_schema(dim))


def create_index(table, partitions: int) -> None:
    table.create_index(metric="l2", vector_column_name="vector",
                       index_type="IVF_FLAT", num_partitions=partitions)


def search(table, vector: np.ndarray, k: int, probes: int = 8, exact: bool = False,
           columns: list[str] | None = None):
    ## k nearest rows, returning `id` and `_distance` plus any `columns`.
    query = table.search(vector, vector_column_name="vector").metric("l2")
    query = query.bypass_vector_index() if exact else query.nprobes(probes)
    wanted = ["id"] + list(columns or [])
    return query.select(wanted).limit(k).to_list()
