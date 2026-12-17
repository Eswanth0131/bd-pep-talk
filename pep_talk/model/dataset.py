## Pair binder and target patches within the same complex by center distance (<= 12 A).
## Exclude same-complex and identical-peptide pairs from in-batch negatives.

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:  ## pyarrow is the only hard dependency of the loader itself
    import pyarrow as pa
    import pyarrow.dataset as pads
except ImportError as exc:  # pragma: no cover
    raise ImportError("pyarrow is required to read Phase 1 output") from exc

from .features import patch_input


COLUMNS = ("patch_id", "source_id", "side", "fragment_id", "frag_sequence",
           "center_xyz", "n_points_padded", "n_features",
           "point_xyz", "point_normal", "point_feat", "point_mask")


@dataclass(frozen=True)
class PairConfig:
    max_center_distance: float = 12.0
    n_points: int = 128
    n_features: int = 14
    include_normals: bool = True
    ## Points are already centered in a local frame.
    ## Subtracting the global center leaks crystal position into training.
    ## Keep the flag for compatibility with older checkpoints.
    center_points: bool = False
    max_pairs_per_complex: int = 0      ## 0 = no cap
    splits: Tuple[str, ...] = ()        ## complex ids to keep; () = all


@dataclass
class PatchArrays:
    patch_id: np.ndarray
    source_id: np.ndarray
    fragment_id: np.ndarray
    sequence: np.ndarray
    center: np.ndarray                  ## (N, 3)
    xyz: np.ndarray                     ## (N, P, 3)
    normal: np.ndarray                  ## (N, P, 3)
    feat: np.ndarray                    ## (N, P, F)
    mask: np.ndarray                    ## (N, P) bool

    def __len__(self) -> int:
        return len(self.patch_id)


def _reshape(flat: Sequence, n: int, p: int, k: int, dtype=np.float32):
    out = np.zeros((n, p, k), dtype=dtype)
    for i, row in enumerate(flat):
        a = np.asarray(row, dtype=dtype)
        if a.size == 0:
            continue
        a = a.reshape(-1, k)
        m = min(p, a.shape[0])
        out[i, :m] = a[:m]
    return out


def _column_to_array(column, n: int, p: int, k: int, dtype=np.float32):
    ## A flat list<float32> Parquet column as an (n, p, k) array.
    arr = column.combine_chunks() if hasattr(column, "combine_chunks") else column
    try:
        flat = arr.flatten().to_numpy(zero_copy_only=False)
    except (AttributeError, pa.ArrowInvalid):
        return _reshape(column.to_pylist(), n, p, k, dtype)
    if flat.size == n * p * k:
        ## Fixed-width rows can be loaded as one array.
        return np.ascontiguousarray(flat.reshape(n, p, k), dtype=dtype)
    ## Handle ragged rows individually.
    offs = np.asarray(arr.offsets if hasattr(arr, "offsets")
                      else range(0, flat.size + 1, p * k))
    out = np.zeros((n, p, k), dtype=dtype)
    for i in range(n):
        a = flat[offs[i]:offs[i + 1]]
        if a.size == 0:
            continue
        a = a.reshape(-1, k)
        m = min(p, a.shape[0])
        out[i, :m] = a[:m]
    return out


def load_side(root: str, side: str, cfg: PairConfig,
              keep_ids: Optional[set] = None) -> PatchArrays:
    dataset = pads.dataset(root, format="parquet")
    filt = pads.field("side") == side
    if keep_ids:
        ## Filter by split during the scan to avoid loading unrelated patches into RAM.
        filt = filt & pads.field("source_id").isin(sorted(keep_ids))
    table = dataset.to_table(columns=list(COLUMNS), filter=filt)
    src = np.asarray(table.column("source_id").to_pylist())
    n = table.num_rows
    p, f = cfg.n_points, cfg.n_features
    xyz = _column_to_array(table.column("point_xyz"), n, p, 3)
    nrm = _column_to_array(table.column("point_normal"), n, p, 3)
    fea = _column_to_array(table.column("point_feat"), n, p, f)
    msk = _column_to_array(table.column("point_mask"), n, p, 1,
                           dtype=np.uint8).reshape(n, p).astype(bool)
    center = _column_to_array(table.column("center_xyz"), n, 1, 3
                              ).reshape(n, 3)
    return PatchArrays(
        patch_id=np.asarray(table.column("patch_id").to_pylist()),
        source_id=src,
        fragment_id=np.asarray(table.column("fragment_id").to_pylist()),
        sequence=np.asarray(table.column("frag_sequence").to_pylist()),
        center=center.reshape(n, 3), xyz=xyz, normal=nrm, feat=fea, mask=msk)


def patch_arrays(table, cfg: PairConfig) -> PatchArrays:
    n = table.num_rows
    p, f = cfg.n_points, cfg.n_features
    return PatchArrays(
        patch_id=np.asarray(table.column("patch_id").to_pylist()),
        source_id=np.asarray(table.column("source_id").to_pylist()),
        fragment_id=np.asarray(table.column("fragment_id").to_pylist()),
        sequence=np.asarray(table.column("frag_sequence").to_pylist()),
        center=_column_to_array(table.column("center_xyz"), n, 1, 3
                                ).reshape(n, 3),
        xyz=_column_to_array(table.column("point_xyz"), n, p, 3),
        normal=_column_to_array(table.column("point_normal"), n, p, 3),
        feat=_column_to_array(table.column("point_feat"), n, p, f),
        mask=_column_to_array(table.column("point_mask"), n, p, 1,
                              dtype=np.uint8).reshape(n, p).astype(bool))


def build_pairs(binder: PatchArrays, target: PatchArrays,
                cfg: PairConfig) -> np.ndarray:
    ## (n_pairs, 2) indices into binder and target, nearest centre per binder.
    by_target: Dict[str, List[int]] = {}
    for j, s in enumerate(target.source_id):
        by_target.setdefault(s, []).append(j)
    pairs: List[Tuple[int, int]] = []
    per_complex: Dict[str, int] = {}
    for i, s in enumerate(binder.source_id):
        cand = by_target.get(s)
        if not cand:
            continue
        if cfg.max_pairs_per_complex and \
                per_complex.get(s, 0) >= cfg.max_pairs_per_complex:
            continue
        c = target.center[cand]
        d = np.linalg.norm(c - binder.center[i], axis=1)
        k = int(np.argmin(d))
        if d[k] > cfg.max_center_distance:
            continue
        pairs.append((i, cand[k]))
        per_complex[s] = per_complex.get(s, 0) + 1
    return np.asarray(pairs, dtype=np.int64).reshape(-1, 2)


def features(side: PatchArrays, rows: np.ndarray, cfg: PairConfig) -> np.ndarray:
    ## (B, P, C) input tensor for one tower.
    return patch_input(side.xyz[rows], side.normal[rows], side.feat[rows],
                       side.mask[rows], side.center[rows],
                       include_normals=cfg.include_normals,
                       subtract_center=cfg.center_points)


def group_keys(binder: PatchArrays, target: PatchArrays,
               pairs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    ## Per-pair complex id and binder sequence, for masking false negatives.
    return (binder.source_id[pairs[:, 0]], binder.sequence[pairs[:, 0]])


def feature_stats(x: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    ## Compute mean and standard deviation over valid points only.
    m = mask.reshape(-1).astype(bool)
    flat = x.reshape(-1, x.shape[-1])[m]
    mu = flat.mean(axis=0)
    sd = flat.std(axis=0)
    sd[sd < 1e-6] = 1.0
    return mu.astype(np.float32), sd.astype(np.float32)


def load_ids(path: str) -> set:
    with open(path) as fh:
        return {ln.strip() for ln in fh
                if ln.strip() and not ln.startswith("#")}
