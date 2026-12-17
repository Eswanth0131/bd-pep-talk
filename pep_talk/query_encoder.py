## Encode query patches with the same checkpoint or descriptor as the library.

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

from .encoder import GeometricEncoder
from .patchdata import FEATURES, RealPatch

CHECKPOINT_ENV = "PEP_TALK_CHECKPOINT"

## Library patches use the binder tower; receptor queries use the target tower.
QUERY_SIDE = "target"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class QueryEncoderError(RuntimeError):
    pass


class GeometricQueryEncoder:

    source = "geom-descriptor"
    trained = False

    def __init__(self):
        self._encoder = GeometricEncoder()
        self.version = self._encoder.version
        self.dimension = self._encoder.dimension

    def embed_many(self, patches: list[RealPatch]) -> np.ndarray:
        return self._encoder.embed_many(patches)

    def info(self) -> dict:
        return {"source": self.source, "trained": False,
                "embedding_version": self.version, "dimension": self.dimension,
                "note": "hand-written descriptor, not trained; ranking is a "
                        "baseline, not a prediction"}


class CheckpointQueryEncoder:

    source = "checkpoint"
    trained = True

    def __init__(self, path: Path, device: str = "cpu", *,
                 side: str = QUERY_SIDE):
        import torch

        from .model.encoder import EncoderConfig, TwoTowerEncoder

        self.path = Path(path)
        if not self.path.exists():
            raise QueryEncoderError(f"no checkpoint at {self.path}")
        try:
            ck = torch.load(str(self.path), map_location="cpu", weights_only=False)
        except Exception as error:
            raise QueryEncoderError(f"{self.path} is not a readable checkpoint: {error}") from None
        for key in ("config", "state_dict", "feature_mean", "feature_std"):
            if key not in ck:
                raise QueryEncoderError(
                    f"{self.path} has no {key!r}; it was not written by "
                    "pep_talk.model.encoder.save_checkpoint")
        cfg = EncoderConfig(**ck["config"])
        model = TwoTowerEncoder(cfg)
        model.load_state_dict(ck["state_dict"])
        model.eval()
        self._torch = torch
        if side not in ("binder", "target"):
            raise QueryEncoderError(f"Unknown checkpoint tower: {side}")
        self.side = side
        self._tower = getattr(model, side)
        self.config = cfg
        self.version = ck.get("embed_contract_version", "unknown")
        self.dimension = int(cfg.embed_dim)
        self.normalised = bool(cfg.normalise_output)
        self.mu = np.asarray(ck["feature_mean"], dtype=np.float32)
        self.sd = np.asarray(ck["feature_std"], dtype=np.float32)
        extra = ck.get("extra") or {}
        pair_cfg = extra.get("pair_config") or {}
        ## Older checkpoints use the historical transform; flag the assumed setting.
        self.subtract_center = bool(pair_cfg.get("center_points", True))
        self.transform_from_checkpoint = "center_points" in pair_cfg
        self.epoch = extra.get("epoch")
        self.metrics = extra.get("metrics") or {}
        ## Hash the checkpoint bytes using the same method as the index builder.
        self.sha256 = _sha256(self.path)
        if not self.normalised:
            raise QueryEncoderError(
                f"{self.path} was trained with normalise_output=False. The index "
                "ranks by l2, which only matches cosine on unit vectors.")

    def embed_many(self, patches: list[RealPatch]) -> np.ndarray:
        from .model.features import patch_input, standardise

        if not patches:
            return np.zeros((0, self.dimension), dtype=np.float32)
        p = max(patch.point_xyz.shape[0] for patch in patches)
        n, f = len(patches), len(FEATURES)
        xyz = np.zeros((n, p, 3), dtype=np.float32)
        nrm = np.zeros((n, p, 3), dtype=np.float32)
        feat = np.zeros((n, p, f), dtype=np.float32)
        mask = np.zeros((n, p), dtype=bool)
        centre = np.zeros((n, 3), dtype=np.float32)
        for i, patch in enumerate(patches):
            k = patch.point_xyz.shape[0]
            xyz[i, :k] = patch.point_xyz
            nrm[i, :k] = patch.point_normal
            feat[i, :k] = patch.point_feat
            mask[i, :k] = patch.point_mask
            centre[i] = patch.center_xyz
        x = patch_input(xyz, nrm, feat, mask, centre,
                        subtract_center=self.subtract_center)
        x = standardise(x, mask, self.mu, self.sd)
        with self._torch.no_grad():
            z = self._tower(self._torch.from_numpy(x),
                            self._torch.from_numpy(mask))
        return z.cpu().numpy().astype(np.float32)

    def info(self) -> dict:
        return {
            "source": self.source,
            "trained": True,
            "embedding_version": self.version,
            "dimension": self.dimension,
            "checkpoint": str(self.path),
            "checkpoint_sha256": self.sha256,
            "tower": self.side,
            "epoch": self.epoch,
            "metrics": self.metrics,
            "input_transform": {
                "subtract_center": self.subtract_center,
                "from_checkpoint": self.transform_from_checkpoint,
            },
        }


def checkpoint_path() -> Path | None:
    value = os.environ.get(CHECKPOINT_ENV)
    return Path(value) if value else None


def for_library(library, checkpoint: Path | None = None):
    ## Require matching version, dimension and checkpoint hash before search.
    wanted_version = library.embedding_version
    wanted_dim = library.dimension
    path = checkpoint if checkpoint is not None else checkpoint_path()

    ## The query encoder must match the encoder used to build the library.
    if library.embedding_source == "encoder":
        encoder = GeometricQueryEncoder()
    elif path is not None:
        encoder = CheckpointQueryEncoder(path)
    else:
        raise QueryEncoderError(
            f"This library holds precomputed {wanted_version} vectors "
            f"({wanted_dim}-d) from a trained checkpoint, so an uploaded "
            f"structure has to be embedded by that same checkpoint. Set "
            f"{CHECKPOINT_ENV} to it and restart the API. Searching with the "
            "untrained descriptor encoder instead would query a different "
            "vector space and return meaningless rankings, so it is refused.")

    if encoder.version != wanted_version:
        raise QueryEncoderError(
            f"the library was built with embedding {wanted_version!r} but the "
            f"query encoder is {encoder.version!r}; they are different vector "
            "spaces. Rebuild the library from this checkpoint, or point "
            f"{CHECKPOINT_ENV} at the checkpoint the library was built with.")
    if int(encoder.dimension) != int(wanted_dim):
        raise QueryEncoderError(
            f"the library holds {wanted_dim}-d vectors but the query encoder "
            f"produces {encoder.dimension}-d")

    ## Version and dimension do not identify the weights.
    ## Compare the checkpoint hash with the manifest.
    wanted_sha = getattr(library, "checkpoint_sha256", None)
    got_sha = getattr(encoder, "sha256", None)
    if wanted_sha and got_sha and got_sha != wanted_sha:
        raise QueryEncoderError(
            f"this library's vectors were built by checkpoint "
            f"{wanted_sha[:12]}, but {CHECKPOINT_ENV} points at "
            f"{got_sha[:12]} ({getattr(encoder, 'path', '?')}). Both are "
            f"{wanted_version} at {wanted_dim}-d, so nothing further would "
            "complain -- and every ranking would come from a different vector "
            f"space than the index. Point {CHECKPOINT_ENV} at the checkpoint "
            "named in the library's manifest, or rebuild the library from "
            "this one.")
    return encoder
