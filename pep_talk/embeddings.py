## Read and validate precomputed embed-v1 vectors from Parquet.

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pyarrow.parquet as pq

## Columns the contract guarantees.  `side` splits the library from the queries.
REQUIRED = ("patch_id", "side", "embedding")


class EmbeddingError(RuntimeError):
    pass


@dataclass
class Embeddings:
    version: str
    dimension: int
    vectors: Dict[str, np.ndarray]
    sides: Dict[str, str]
    normalised: bool
    mean_norm: float

    def __len__(self) -> int:
        return len(self.vectors)

    def ids_for(self, side: str) -> List[str]:
        return [pid for pid, s in self.sides.items() if s == side]

    def get(self, patch_id: str) -> Optional[np.ndarray]:
        return self.vectors.get(patch_id)


def read_embeddings(path: Path) -> Embeddings:
    table = pq.read_table(Path(path))
    missing = [c for c in REQUIRED if c not in table.column_names]
    if missing:
        raise EmbeddingError(f"{path} is missing {missing}; expected the "
                             f"embed-v1 columns {list(REQUIRED)}")
    field = table.schema.field("embedding").type
    dim = getattr(field, "list_size", -1)
    if dim <= 0:                      ## a plain list column, width from a row
        first = table.column("embedding")[0].as_py()
        dim = len(first) if first else 0
    if dim <= 0:
        raise EmbeddingError(f"{path} has no usable embedding width")

    ids = table.column("patch_id").to_pylist()
    sides = table.column("side").to_pylist()
    ## Reject duplicate patch IDs before building the vector lookup.
    if len(set(ids)) != len(ids):
        seen, dupes = set(), []
        for pid in ids:
            if pid in seen and pid not in dupes:
                dupes.append(pid)
            seen.add(pid)
        raise EmbeddingError(
            f"{path} has {len(ids) - len(set(ids))} duplicate patch_id(s), "
            f"e.g. {dupes[:3]}; an index keyed by patch_id cannot be built "
            "from it. Re-extract with a build that puts fragment_id in the "
            "patch id.")
    flat = np.asarray(table.column("embedding").combine_chunks()
                      .flatten().to_numpy(zero_copy_only=False),
                      dtype=np.float32)
    mat = flat.reshape(len(ids), dim)
    norms = np.linalg.norm(mat, axis=1)
    versions = set(table.column("embed_contract_version").to_pylist()) \
        if "embed_contract_version" in table.column_names else {"unknown"}
    if len(versions) > 1:
        raise EmbeddingError(f"{path} mixes embedding versions {sorted(versions)}; "
                             "an index must be built from exactly one")
    return Embeddings(
        version=versions.pop(),
        dimension=int(dim),
        vectors={pid: mat[i] for i, pid in enumerate(ids)},
        sides=dict(zip(ids, sides)),
        ## Unit vectors give the same ranking for L2 and cosine distance (within tolerance).
        normalised=bool(np.all(np.abs(norms - 1.0) < 1e-3)),
        mean_norm=float(norms.mean()),
    )
