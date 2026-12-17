## Shared preprocessing for training and inference: 3 xyz + 3 normals + 14 features.
## Mask padded points and use checkpoint-specific normalization.

from __future__ import annotations

import numpy as np


def patch_input(xyz: np.ndarray, normal: np.ndarray, feat: np.ndarray,
                mask: np.ndarray, center: np.ndarray | None = None,
                *, include_normals: bool = True,
                subtract_center: bool = True) -> np.ndarray:
    ## (B, P, C) float32 input tensor, before standardisation.
    xyz = np.asarray(xyz, dtype=np.float32)
    if subtract_center:
        if center is None:
            raise ValueError("subtract_center=True needs the patch centres")
        xyz = xyz - np.asarray(center, dtype=np.float32)[:, None, :]
    parts = [xyz]
    if include_normals:
        parts.append(np.asarray(normal, dtype=np.float32))
    parts.append(np.asarray(feat, dtype=np.float32))
    x = np.concatenate(parts, axis=2).astype(np.float32)
    x *= np.asarray(mask, dtype=bool)[:, :, None]
    return x


def standardise(x: np.ndarray, mask: np.ndarray, mu: np.ndarray,
                sd: np.ndarray) -> np.ndarray:
    ## Apply training statistics, then zero padded points.
    mu = np.asarray(mu, dtype=np.float32)
    sd = np.asarray(sd, dtype=np.float32)
    if mu.shape[-1] != x.shape[-1] or sd.shape[-1] != x.shape[-1]:
        raise ValueError(
            f"checkpoint statistics are {mu.shape[-1]}-channel but the input is "
            f"{x.shape[-1]}-channel; the patch schema and the checkpoint disagree")
    x = (np.asarray(x, dtype=np.float32) - mu) / sd
    x *= np.asarray(mask, dtype=bool)[:, :, None]
    return x.astype(np.float32)
