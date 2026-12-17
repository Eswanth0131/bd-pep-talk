## Write flattened patch arrays and extraction metadata to Parquet.

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Dict, Iterable, List, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .fragment import Fragment, FragmentConfig
from .parse import ParseConfig
from .patches import (FEATURE_NAMES, N_FEATURES, PATCH_SCHEMA_VERSION, Patch,
                      PatchConfig, SurfaceConfig)


def patch_schema(n_features: int = N_FEATURES) -> pa.Schema:
    return pa.schema([
        pa.field("patch_id", pa.string(), nullable=False),
        pa.field("schema_version", pa.string(), nullable=False),
        pa.field("source_id", pa.string(), nullable=False),
        pa.field("source_kind", pa.string(), nullable=False),
        pa.field("chain_id", pa.string(), nullable=False),
        pa.field("side", pa.string(), nullable=False),
        pa.field("fragment_id", pa.string()),
        pa.field("frag_res_start_seq", pa.int32()),
        pa.field("frag_res_start_icode", pa.string()),
        pa.field("frag_res_end_seq", pa.int32()),
        pa.field("frag_res_end_icode", pa.string()),
        pa.field("frag_sequence", pa.string()),
        pa.field("frag_length", pa.int16()),
        pa.field("center_point_index", pa.int32(), nullable=False),
        pa.field("center_residue_seq", pa.int32()),
        pa.field("center_residue_icode", pa.string()),
        pa.field("center_residue_name", pa.string()),
        pa.field("center_xyz", pa.list_(pa.float32(), 3), nullable=False),
        pa.field("center_normal", pa.list_(pa.float32(), 3), nullable=False),
        pa.field("frame", pa.list_(pa.float32(), 9), nullable=False),
        pa.field("n_points", pa.int16(), nullable=False),
        pa.field("n_points_padded", pa.int16(), nullable=False),
        pa.field("n_features", pa.int16(), nullable=False),
        pa.field("point_xyz", pa.list_(pa.float32()), nullable=False),
        pa.field("point_normal", pa.list_(pa.float32()), nullable=False),
        pa.field("point_feat", pa.list_(pa.float32()), nullable=False),
        pa.field("point_geo", pa.list_(pa.float32()), nullable=False),
        pa.field("point_mask", pa.list_(pa.bool_()), nullable=False),
        pa.field("is_interface", pa.bool_(), nullable=False),
    ])


def patch_to_row(p: Patch, fragment: Fragment | None = None) -> Dict:
    k = int(p.point_xyz.shape[0])
    return {
        "patch_id": p.patch_id,
        "schema_version": p.schema_version,
        "source_id": p.source_id,
        "source_kind": p.source_kind,
        "chain_id": p.chain_id,
        "side": p.side,
        "fragment_id": p.fragment_id,
        "frag_res_start_seq": fragment.res_start_seq if fragment else None,
        "frag_res_start_icode": fragment.res_start_icode if fragment else None,
        "frag_res_end_seq": fragment.res_end_seq if fragment else None,
        "frag_res_end_icode": fragment.res_end_icode if fragment else None,
        "frag_sequence": fragment.sequence if fragment else None,
        "frag_length": fragment.length if fragment else None,
        "center_point_index": p.center_point_index,
        "center_residue_seq": p.center_residue_seq,
        "center_residue_icode": p.center_residue_icode,
        "center_residue_name": p.center_residue_name,
        "center_xyz": [float(v) for v in p.center_xyz],
        "center_normal": [float(v) for v in p.center_normal],
        "frame": [float(v) for v in p.frame.ravel()],
        "n_points": p.n_points,
        "n_points_padded": k,
        "n_features": int(p.point_feat.shape[1]),
        "point_xyz": p.point_xyz.ravel().astype(np.float32).tolist(),
        "point_normal": p.point_normal.ravel().astype(np.float32).tolist(),
        "point_feat": p.point_feat.ravel().astype(np.float32).tolist(),
        "point_geo": p.point_geo.astype(np.float32).tolist(),
        "point_mask": p.point_mask.tolist(),
        "is_interface": bool(p.is_interface),
    }


def file_metadata(parse_config: ParseConfig,
                  surface_config: SurfaceConfig,
                  patch_config: PatchConfig,
                  fragment_config: FragmentConfig,
                  extra: Dict | None = None) -> Dict[bytes, bytes]:
    meta = {
        "peptalk.patch_schema_version": PATCH_SCHEMA_VERSION,
        "peptalk.feature_names": json.dumps(list(FEATURE_NAMES)),
        "peptalk.n_features": str(N_FEATURES),
        "peptalk.parse_config": json.dumps(asdict(parse_config)),
        "peptalk.surface_config": json.dumps(asdict(surface_config)),
        "peptalk.patch_config": json.dumps(asdict(patch_config)),
        "peptalk.fragment_config": json.dumps(asdict(fragment_config)),
    }
    if extra:
        meta.update({k: json.dumps(v) if not isinstance(v, str) else v
                     for k, v in extra.items()})
    return {k.encode(): v.encode() for k, v in meta.items()}


class PatchParquetWriter:
    ## Streaming writer: one row group per batch, nothing accumulated.

    def __init__(self, path: str, metadata: Dict[bytes, bytes] | None = None,
                 compression: str = "zstd"):
        self.schema = patch_schema()
        if metadata:
            self.schema = self.schema.with_metadata(metadata)
        self.path = path
        self._writer = pq.ParquetWriter(path, self.schema, compression=compression)
        self.n_rows = 0

    def write(self, rows: Sequence[Dict]) -> None:
        if not rows:
            return
        self._writer.write_table(pa.Table.from_pylist(list(rows), schema=self.schema))
        self.n_rows += len(rows)

    def close(self) -> None:
        self._writer.close()

    def __enter__(self) -> "PatchParquetWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def write_patches(rows: Sequence[Dict], path: str,
                  metadata: Dict[bytes, bytes] | None = None,
                  compression: str = "zstd") -> pq.FileMetaData:
    schema = patch_schema()
    if metadata:
        schema = schema.with_metadata(metadata)
    table = pa.Table.from_pylist(list(rows), schema=schema)
    pq.write_table(table, path, compression=compression)
    return pq.read_metadata(path)


REJECTION_SCHEMA = pa.schema([
    pa.field("source_id", pa.string(), nullable=False),
    pa.field("path", pa.string()),
    pa.field("stage", pa.string(), nullable=False),   ## parse | interface | patch
    pa.field("code", pa.string(), nullable=False),
    pa.field("reason", pa.string(), nullable=False),
    pa.field("detail", pa.string()),
])


def write_rejections(rows: Sequence[Dict], path: str) -> None:
    table = pa.Table.from_pylist(list(rows), schema=REJECTION_SCHEMA)
    pq.write_table(table, path, compression="zstd")
