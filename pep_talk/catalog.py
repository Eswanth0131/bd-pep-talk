## Store the geometry needed for reranking alongside vectors in LanceDB.

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pyarrow as pa

## Increment the catalog version when retained columns change.
CATALOG_VERSION = "catalog-v1"

## Columns read out of a patch-v1 Parquet to build a catalog row.
SOURCE_COLUMNS = (
    "patch_id", "source_id", "chain_id", "side", "fragment_id",
    "frag_sequence", "frag_length", "center_residue_name",
    "center_xyz", "center_normal", "frame",
    "point_xyz", "point_mask", "n_points", "n_points_padded", "is_interface",
)

## Drop encoder inputs that are no longer needed for reranking.
DROPPED_COLUMNS = ("point_normal", "point_feat", "point_geo")


def catalog_fields(n_points: int) -> List[pa.Field]:
    ## Payload fields for a library whose patches hold `n_points` points.
    return [
        pa.field("patch_id", pa.string()),
        pa.field("source_id", pa.string()),
        pa.field("chain_id", pa.string()),
        pa.field("side", pa.string()),
        pa.field("fragment_id", pa.string()),
        pa.field("frag_sequence", pa.string()),
        pa.field("frag_length", pa.int32()),
        pa.field("center_residue_name", pa.string()),
        pa.field("is_interface", pa.bool_()),
        pa.field("n_points", pa.int32()),
        pa.field("center_xyz", pa.list_(pa.float32(), 3)),
        pa.field("center_normal", pa.list_(pa.float32(), 3)),
        pa.field("frame", pa.list_(pa.float32(), 9)),
        ## Half precision reduces the stored coordinate payload.
        pa.field("point_xyz", pa.list_(pa.float16(), int(n_points) * 3)),
        pa.field("point_mask", pa.list_(pa.bool_(), int(n_points))),
    ]


def catalog_column_names() -> List[str]:
    return [f.name for f in catalog_fields(1)]


@dataclass(frozen=True)
class CatalogRow:
    ## Retain geometry for reranking; drop encoder features.

    patch_id: str
    source_id: str
    chain_id: str
    side: str
    fragment_id: Optional[str]
    frag_sequence: Optional[str]
    frag_length: Optional[int]
    center_residue_name: Optional[str]
    is_interface: bool
    center_xyz: np.ndarray      ## (3,)
    center_normal: np.ndarray   ## (3,)
    frame: np.ndarray           ## (3, 3)
    point_xyz: np.ndarray       ## (n, 3) local frame, float32 for arithmetic
    point_mask: np.ndarray      ## (n,) bool

    @property
    def n_points(self) -> int:
        return int(self.point_xyz.shape[0])

    def global_points(self) -> np.ndarray:
        ## The cloud mapped back into its source structure's coordinates.
        return self.center_xyz + self.point_xyz @ self.frame

    def label(self) -> str:
        if self.frag_sequence:
            return f"{self.frag_sequence} ({self.source_id})"
        return f"{self.source_id}:{self.patch_id[:8]}"


def payload_arrays(table: pa.Table, n_points: int) -> Dict[str, pa.Array]:
    n = table.num_rows
    width = int(n_points) * 3

    flat = np.asarray(table.column("point_xyz").combine_chunks()
                      .flatten().to_numpy(zero_copy_only=False), dtype=np.float32)
    if flat.size != n * width:
        raise ValueError(
            f"point_xyz holds {flat.size} values for {n} rows; expected "
            f"{n * width} ({n_points} points x 3). Are all patches padded to "
            f"the same n_points?")
    xyz16 = flat.astype(np.float16)

    mask_flat = np.asarray(table.column("point_mask").combine_chunks()
                           .flatten().to_numpy(zero_copy_only=False), dtype=bool)
    if mask_flat.size != n * int(n_points):
        raise ValueError(f"point_mask holds {mask_flat.size} values for {n} rows")

    def fixed(name: str, size: int, dtype) -> pa.Array:
        vals = np.asarray(table.column(name).combine_chunks()
                          .flatten().to_numpy(zero_copy_only=False), dtype=dtype)
        return pa.FixedSizeListArray.from_arrays(pa.array(vals, type=pa.float32()), size)

    out: Dict[str, pa.Array] = {
        "patch_id": table.column("patch_id").cast(pa.string()).combine_chunks(),
        "source_id": table.column("source_id").cast(pa.string()).combine_chunks(),
        "chain_id": table.column("chain_id").cast(pa.string()).combine_chunks(),
        "side": table.column("side").cast(pa.string()).combine_chunks(),
        "fragment_id": table.column("fragment_id").cast(pa.string()).combine_chunks(),
        "frag_sequence": table.column("frag_sequence").cast(pa.string()).combine_chunks(),
        "frag_length": table.column("frag_length").cast(pa.int32()).combine_chunks(),
        "center_residue_name": table.column("center_residue_name").cast(pa.string()).combine_chunks(),
        "is_interface": table.column("is_interface").cast(pa.bool_()).combine_chunks(),
        "n_points": table.column("n_points").cast(pa.int32()).combine_chunks(),
        "center_xyz": fixed("center_xyz", 3, np.float32),
        "center_normal": fixed("center_normal", 3, np.float32),
        "frame": fixed("frame", 9, np.float32),
        "point_xyz": pa.FixedSizeListArray.from_arrays(
            pa.array(xyz16, type=pa.float16()), width),
        "point_mask": pa.FixedSizeListArray.from_arrays(
            pa.array(mask_flat, type=pa.bool_()), int(n_points)),
    }
    return out


def row_from_record(rec: Dict, n_points: Optional[int] = None) -> CatalogRow:
    xyz = np.asarray(rec["point_xyz"], dtype=np.float32)
    if n_points is None:
        n_points = xyz.size // 3
    return CatalogRow(
        patch_id=rec["patch_id"],
        source_id=rec["source_id"],
        chain_id=rec.get("chain_id") or "",
        side=rec.get("side") or "binder",
        fragment_id=rec.get("fragment_id") or None,
        frag_sequence=rec.get("frag_sequence") or None,
        frag_length=int(rec["frag_length"]) if rec.get("frag_length") is not None else None,
        center_residue_name=rec.get("center_residue_name") or None,
        is_interface=bool(rec.get("is_interface", False)),
        center_xyz=np.asarray(rec["center_xyz"], dtype=np.float32),
        center_normal=np.asarray(rec["center_normal"], dtype=np.float32),
        frame=np.asarray(rec["frame"], dtype=np.float32).reshape(3, 3),
        point_xyz=xyz.reshape(int(n_points), 3),
        point_mask=np.asarray(rec["point_mask"], dtype=bool),
    )


def bytes_per_row(n_points: int) -> int:
    ## Uncompressed payload size, for sizing a library before building it.
    return (int(n_points) * 3 * 2          ## point_xyz, float16
            + int(n_points) // 8           ## point_mask, 1 bit
            + (3 + 3 + 9) * 4              ## centre, normal, frame
            + 120)                         ## ids and strings, measured average
