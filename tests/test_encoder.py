## Test that the geometric descriptor depends on patch features.

import numpy as np

from pep_talk.encoder import DIMENSION, GeometricEncoder, raw_descriptor
from pep_talk.patchdata import read_patches


def test_contract_shape_dtype_and_unit_norm(sample_path):
    encoder = GeometricEncoder()
    for patch in read_patches(sample_path, limit=20):
        vector = encoder.embed(patch)
        assert vector.shape == (DIMENSION,)
        assert vector.dtype == np.float32
        assert np.isfinite(vector).all()
        assert np.linalg.norm(vector) == np.float32(1) or abs(np.linalg.norm(vector) - 1) < 1e-5


def test_deterministic(sample_path):
    encoder = GeometricEncoder()
    patch = read_patches(sample_path, limit=1)[0]
    assert np.array_equal(encoder.embed(patch), encoder.embed(patch))


def test_distinct_patches_get_distinct_embeddings(sample_path):
    encoder = GeometricEncoder()
    vectors = encoder.embed_many(read_patches(sample_path, limit=40))
    assert len({vector.tobytes() for vector in vectors}) == len(vectors)


def test_embedding_depends_on_the_point_cloud(sample_path):
    import dataclasses

    encoder = GeometricEncoder()
    patch = read_patches(sample_path, limit=1)[0]
    moved = dataclasses.replace(patch, point_xyz=patch.point_xyz * 1.5)
    assert not np.allclose(encoder.embed(patch), encoder.embed(moved))


def test_embedding_depends_on_the_chemical_features(sample_path):
    import dataclasses

    encoder = GeometricEncoder()
    patch = read_patches(sample_path, limit=1)[0]
    altered = dataclasses.replace(patch, point_feat=patch.point_feat + 0.25)
    assert not np.allclose(encoder.embed(patch), encoder.embed(altered))


def test_invariant_to_rotation_about_the_patch_normal(sample_path):
    ## The canonical frame leaves spin about the normal free; the descriptor ignores it.
    import dataclasses

    encoder = GeometricEncoder()
    angle = 0.7
    spin = np.array([[np.cos(angle), -np.sin(angle), 0],
                     [np.sin(angle), np.cos(angle), 0],
                     [0, 0, 1]], dtype=np.float32)
    for patch in read_patches(sample_path, limit=5):
        spun = dataclasses.replace(patch, point_xyz=patch.point_xyz @ spin.T)
        assert np.allclose(encoder.embed(patch), encoder.embed(spun), atol=1e-5)


def test_ring_occupancy_sums_to_one(sample_path):
    for patch in read_patches(sample_path, limit=10):
        rings = raw_descriptor(patch).reshape(4, 8)
        assert abs(rings[:, 0].sum() - 1.0) < 1e-5


def test_degenerate_patch_still_satisfies_the_contract(sample_path):
    import dataclasses

    encoder = GeometricEncoder()
    patch = read_patches(sample_path, limit=1)[0]
    empty = dataclasses.replace(patch, point_mask=np.zeros_like(patch.point_mask))
    vector = encoder.embed(empty)
    assert vector.shape == (DIMENSION,) and abs(np.linalg.norm(vector) - 1) < 1e-6
