from pathlib import Path

import pytest

from pep_talk.library import build, open_library

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample_100.parquet"


@pytest.fixture(scope="session")
def sample_path() -> Path:
    assert SAMPLE.exists(), f"missing real patch sample at {SAMPLE}"
    return SAMPLE


@pytest.fixture(scope="session")
def library(tmp_path_factory, sample_path):
    ## A real library built once from the committed patch-v1 sample.
    destination = tmp_path_factory.mktemp("library") / "store"
    build(sample_path, destination)
    return open_library(destination)


## Checkpoint fixture: weights are untrained.
## Tests check the embedding contract, not retrieval accuracy.

@pytest.fixture(scope="session")
def checkpoint(tmp_path_factory, sample_path) -> Path:
    import numpy as np
    import torch
    from dataclasses import asdict

    from pep_talk.model.dataset import PairConfig
    from pep_talk.model.encoder import (EncoderConfig, TwoTowerEncoder,
                                        save_checkpoint)
    from pep_talk.patchdata import read_patches

    torch.manual_seed(0)
    config = EncoderConfig(embed_dim=64)
    model = TwoTowerEncoder(config)
    model.eval()

    ## feature statistics over the real sample, the way training computes them
    patches = read_patches(sample_path)
    rows = np.concatenate([
        np.concatenate([p.point_xyz, p.point_normal, p.point_feat], axis=1)[p.point_mask]
        for p in patches])
    mu = rows.mean(axis=0).astype(np.float32)
    sd = rows.std(axis=0).astype(np.float32)
    sd[sd < 1e-6] = 1.0

    path = tmp_path_factory.mktemp("checkpoint") / "encoder.pt"
    save_checkpoint(str(path), model, mu, sd,
                    extra={"epoch": 1,
                           "pair_config": asdict(PairConfig(center_points=False))})
    return path


@pytest.fixture(scope="session")
def trained_embeddings(tmp_path_factory, sample_path, checkpoint) -> Path:
    ## An `embed-v1` Parquet written by that checkpoint, both sides.
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch

    from pep_talk.model.encoder import (EMBED_CONTRACT_VERSION, EncoderConfig,
                                        TwoTowerEncoder)
    from pep_talk.model.features import patch_input, standardise
    from pep_talk.patchdata import read_patches

    ck = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    config = EncoderConfig(**ck["config"])
    model = TwoTowerEncoder(config)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    towers = {"binder": model.binder, "target": model.target}

    patches = read_patches(sample_path)
    ids, sides, vectors = [], [], []
    for side in ("binder", "target"):
        group = [p for p in patches if p.side == side]
        if not group:
            continue
        xyz = np.stack([p.point_xyz for p in group])
        nrm = np.stack([p.point_normal for p in group])
        feat = np.stack([p.point_feat for p in group])
        mask = np.stack([p.point_mask for p in group])
        x = patch_input(xyz, nrm, feat, mask, None, subtract_center=False)
        x = standardise(x, mask, ck["feature_mean"], ck["feature_std"])
        with torch.no_grad():
            z = towers[side](torch.from_numpy(x), torch.from_numpy(mask)).numpy()
        ids += [p.patch_id for p in group]
        sides += [side] * len(group)
        vectors.append(z.astype(np.float32))

    matrix = np.concatenate(vectors)
    path = tmp_path_factory.mktemp("embeddings") / "embeddings.parquet"
    schema = pa.schema([("patch_id", pa.string()), ("side", pa.string()),
                        ("embedding", pa.list_(pa.float32(), config.embed_dim)),
                        ("embed_contract_version", pa.string())])
    pq.write_table(pa.Table.from_arrays([
        pa.array(ids), pa.array(sides),
        pa.FixedSizeListArray.from_arrays(
            pa.array(matrix.reshape(-1), type=pa.float32()), config.embed_dim),
        pa.array([EMBED_CONTRACT_VERSION] * len(ids)),
    ], schema=schema), path)
    return path


@pytest.fixture(scope="session")
def trained_library(tmp_path_factory, sample_path, trained_embeddings):
    destination = tmp_path_factory.mktemp("trained") / "store"
    build(sample_path, destination, embeddings=trained_embeddings)
    return open_library(destination)
