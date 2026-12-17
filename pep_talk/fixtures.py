from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pyarrow as pa

from .encoder import DIMENSION

VERSION = "fixture-rng-v1"
POINT = pa.list_(pa.field("element", pa.float32()), 3)
SCHEMA = pa.schema([
    pa.field("patch_id", pa.string(), nullable=False),
    pa.field("target_id", pa.string(), nullable=False),
    pa.field("points", pa.list_(pa.field("element", POINT), 4), nullable=False),
    pa.field("embedding_version", pa.string(), nullable=False),
    pa.field("synthetic", pa.bool_(), nullable=False),
], metadata={b"pep_talk_patch_schema": b"1"})


@dataclass(frozen=True)
class Patch:
    patch_id: str
    target_id: str
    seed: int
    points: tuple[tuple[float, float, float], ...]


class Embedder(Protocol):
    version: str
    dimension: int

    def embed(self, patch: Patch) -> np.ndarray: ...


class FixtureEmbedder:
    version = VERSION
    dimension = DIMENSION

    def embed(self, patch: Patch) -> np.ndarray:
        return np.random.default_rng(patch.seed).standard_normal(self.dimension, dtype=np.float32)


TARGETS = {
    "prism": {"name": "Amber Prism", "seed": 91, "offset": 1.2},
    "kite": {"name": "Blue Kite", "seed": 92, "offset": 1.8},
    "spire": {"name": "Violet Spire", "seed": 93, "offset": 2.3},
}


def patches(target_id: str) -> list[Patch]:
    target = TARGETS[target_id]
    o = target["offset"]
    return [
        Patch(f"{target_id}-{i}", target_id, target["seed"] + i * 100,
              ((0, 0, 0), (o, 0, 0), (0, 1 + i / 4, 0), (0, 0, 0.75)))
        for i in range(3)
    ]


def metadata() -> pa.Table:
    return pa.Table.from_pylist([
        dict(patch_id=p.patch_id, target_id=p.target_id, points=p.points,
             embedding_version=VERSION, synthetic=True)
        for target in TARGETS for p in patches(target)
    ], schema=SCHEMA)
