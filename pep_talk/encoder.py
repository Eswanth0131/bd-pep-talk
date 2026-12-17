## Untrained 32-dimensional geometric descriptor (4 rings x 8 statistics).
## L2-normalize vectors for similarity search.

from __future__ import annotations

import numpy as np

from .patchdata import FEATURES, RealPatch

VERSION = "geom-ring-v1"
DIMENSION = 32

RING_EDGES = (0.0, 2.25, 4.5, 6.75, 9.0)
N_RINGS = len(RING_EDGES) - 1
STATS_PER_RING = 8
assert N_RINGS * STATS_PER_RING == DIMENSION

_FEATURE_STATS = ("shape_index", "mean_curv_5.0", "hydropathy",
                  "electrostatic_proxy", "buriedness")
_FEATURE_COLUMNS = tuple(FEATURES.index(name) for name in _FEATURE_STATS)

## Fixed scales from the original patch sample: inverse standard deviation,
## capped at 8 times the median scale (near-zero variance uses scale 1).
COMPONENT_SCALE = np.array([
    48.9188, 3.9118, 5.8299, 4.1086, 10.0599, 1.7809, 11.6680, 4.8952,
    23.8261, 1.4089, 2.3724, 6.5748, 16.3735, 2.0155, 13.6222, 6.3998,
    18.2276, 0.9085, 1.4620, 8.3992, 23.0829, 2.3962, 17.6542, 8.6041,
    13.6124, 0.5876, 0.9140, 4.1836, 15.9991, 3.0162, 28.3579, 3.5751,
], dtype=np.float32)
assert COMPONENT_SCALE.shape == (DIMENSION,)


def raw_descriptor(patch: RealPatch) -> np.ndarray:
    mask = patch.point_mask
    geo = patch.point_geo
    height = patch.point_xyz[:, 2]
    feats = patch.point_feat[:, _FEATURE_COLUMNS]
    total = max(int(mask.sum()), 1)

    out = np.zeros((N_RINGS, STATS_PER_RING), dtype=np.float32)
    for r in range(N_RINGS):
        low, high = RING_EDGES[r], RING_EDGES[r + 1]
        ## The outermost ring also absorbs anything beyond the nominal radius.
        inside = (geo >= low) & ((geo < high) if r < N_RINGS - 1 else np.ones_like(geo, bool))
        ring = mask & inside
        count = int(ring.sum())
        out[r, 0] = count / total
        if count:
            out[r, 1] = height[ring].mean()
            out[r, 2] = height[ring].std()
            out[r, 3:] = feats[ring].mean(axis=0)
    return out.reshape(DIMENSION)


class GeometricEncoder:

    version = VERSION
    dimension = DIMENSION

    def embed(self, patch: RealPatch) -> np.ndarray:
        ## Return a finite, unit-norm float32 vector of shape (32,).
        vector = raw_descriptor(patch) * COMPONENT_SCALE
        vector = np.nan_to_num(vector, nan=0.0, posinf=0.0, neginf=0.0)
        norm = float(np.linalg.norm(vector))
        if norm < 1e-8:  ## Avoid division by zero for degenerate patches.
            vector = np.zeros(self.dimension, dtype=np.float32)
            vector[0] = 1.0
            return vector
        return (vector / norm).astype(np.float32)

    def embed_many(self, patches: list[RealPatch]) -> np.ndarray:
        if not patches:
            return np.zeros((0, self.dimension), dtype=np.float32)
        return np.stack([self.embed(patch) for patch in patches])
