## Read patch-v1 Parquet rows into RealPatch objects.

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

SCHEMA_VERSION = "patch-v1"
SCHEMA_VERSION_KEY = b"peptalk.patch_schema_version"
FEATURE_NAMES_KEY = b"peptalk.feature_names"

## Named indices into the 14 point features; checked against Parquet metadata.
FEATURES = (
    "mean_curv_2.5", "mean_curv_5.0", "mean_curv_9.0", "shape_index",
    "gauss_curv", "dens_C", "dens_N", "dens_O", "dens_S",
    "dens_hbond_donor", "dens_hbond_acceptor", "hydropathy",
    "electrostatic_proxy", "buriedness",
)


class PatchSchemaError(ValueError):
    pass


@dataclass(frozen=True)
class RealPatch:

    patch_id: str
    source_id: str
    chain_id: str
    side: str
    is_interface: bool
    frag_sequence: str | None
    fragment_id: str | None
    frag_length: int | None
    center_residue_name: str | None
    center_xyz: np.ndarray      ## (3,) global coordinates of the patch centre
    center_normal: np.ndarray   ## (3,) outward surface normal, global
    frame: np.ndarray           ## (3, 3) rows are the local basis in global coords
    point_xyz: np.ndarray       ## (n, 3) cloud in the local frame, centre at origin
    point_normal: np.ndarray    ## (n, 3) normals in the local frame
    point_feat: np.ndarray      ## (n, 14) per-point features
    point_geo: np.ndarray       ## (n,) geodesic distance from the centre, angstrom
    point_mask: np.ndarray      ## (n,) bool, True where the point is real padding-free

    @property
    def n_points(self) -> int:
        return int(self.point_xyz.shape[0])

    def global_points(self) -> np.ndarray:
        ## The patch cloud mapped back into the source structure's coordinates.
        return self.center_xyz + self.point_xyz @ self.frame

    def label(self) -> str:
        if self.frag_sequence:
            return f"{self.source_id}:{self.chain_id} {self.frag_sequence}"
        return f"{self.source_id}:{self.chain_id} {self.center_residue_name or ''}".strip()


def _reshape(flat, width: int, name: str, patch_id: str) -> np.ndarray:
    array = np.asarray(flat, dtype=np.float32)
    if array.size % width:
        raise PatchSchemaError(
            f"{patch_id}: {name} has {array.size} values, not a multiple of {width}"
        )
    return array.reshape(-1, width)


def _row_to_patch(row: dict) -> RealPatch:
    patch_id = row.get("patch_id") or "<unnamed>"
    if row.get("schema_version") != SCHEMA_VERSION:
        raise PatchSchemaError(
            f"{patch_id}: schema_version {row.get('schema_version')!r}, expected {SCHEMA_VERSION!r}"
        )
    xyz = _reshape(row["point_xyz"], 3, "point_xyz", patch_id)
    normal = _reshape(row["point_normal"], 3, "point_normal", patch_id)
    feat = _reshape(row["point_feat"], len(FEATURES), "point_feat", patch_id)
    geo = np.asarray(row["point_geo"], dtype=np.float32)
    mask = np.asarray(row["point_mask"], dtype=bool)
    if not (len(xyz) == len(normal) == len(feat) == len(geo) == len(mask)):
        raise PatchSchemaError(f"{patch_id}: per-point arrays disagree on length")
    frame = np.asarray(row["frame"], dtype=np.float32)
    if frame.size != 9:
        raise PatchSchemaError(f"{patch_id}: frame has {frame.size} values, expected 9")
    return RealPatch(
        patch_id=patch_id,
        source_id=row["source_id"],
        chain_id=row["chain_id"],
        side=row["side"],
        is_interface=bool(row["is_interface"]),
        frag_sequence=row.get("frag_sequence"),
        fragment_id=row.get("fragment_id"),
        frag_length=row.get("frag_length"),
        center_residue_name=row.get("center_residue_name"),
        center_xyz=np.asarray(row["center_xyz"], dtype=np.float32),
        center_normal=np.asarray(row["center_normal"], dtype=np.float32),
        frame=frame.reshape(3, 3),
        point_xyz=xyz,
        point_normal=normal,
        point_feat=feat,
        point_geo=geo,
        point_mask=mask,
    )


def patch_from_row(row: dict) -> RealPatch:
    return _row_to_patch(row)


def read_patches(path: Path, limit: int | None = None) -> list[RealPatch]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No patch file at {path}")
    table = pq.read_table(path)
    metadata = table.schema.metadata or {}
    version = metadata.get(SCHEMA_VERSION_KEY, b"").decode() or None
    if version != SCHEMA_VERSION:
        raise PatchSchemaError(
            f"{path}: file metadata {SCHEMA_VERSION_KEY.decode()}={version!r}, "
            f"expected {SCHEMA_VERSION!r}"
        )
    names = metadata.get(FEATURE_NAMES_KEY)
    if names and tuple(json.loads(names.decode())) != FEATURES:
        raise PatchSchemaError(f"{path}: feature_names do not match the expected 14 features")
    if limit is not None:
        table = table.slice(0, limit)
    return [_row_to_patch(row) for row in table.to_pylist()]
