import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pep_talk.patchdata import FEATURES, PatchSchemaError, read_patches


def test_reads_the_real_sample(sample_path):
    patches = read_patches(sample_path)
    assert len(patches) == 100
    assert {p.side for p in patches} == {"target", "binder"}
    assert all(p.is_interface for p in patches)
    for patch in patches:
        assert patch.point_xyz.shape == (patch.n_points, 3)
        assert patch.point_feat.shape == (patch.n_points, len(FEATURES))
        assert patch.point_geo.shape == (patch.n_points,)
        assert patch.frame.shape == (3, 3)
        assert np.isfinite(patch.point_xyz).all()


def test_binder_patches_carry_the_fragment_sequence(sample_path):
    binders = [p for p in read_patches(sample_path) if p.side == "binder"]
    assert len(binders) == 88
    assert all(p.frag_sequence and p.frag_length for p in binders)
    assert all(p.frag_sequence in p.label() for p in binders)


def test_frame_rows_end_in_the_centre_normal(sample_path):
    ## The stored frame's third row is the patch normal; local z maps onto it.
    for patch in read_patches(sample_path, limit=5):
        assert np.allclose(patch.frame[2], patch.center_normal, atol=1e-5)
        assert np.allclose(patch.frame @ patch.frame.T, np.eye(3), atol=1e-3)


def test_local_cloud_starts_at_the_patch_centre(sample_path):
    for patch in read_patches(sample_path, limit=5):
        assert np.allclose(patch.point_xyz[0], 0, atol=1e-5)
        assert np.allclose(patch.global_points()[0], patch.center_xyz, atol=1e-4)


def test_limit_is_honoured(sample_path):
    assert len(read_patches(sample_path, limit=7)) == 7


def test_rejects_a_file_without_patch_v1_metadata(tmp_path):
    path = tmp_path / "wrong.parquet"
    pq.write_table(pa.table({"patch_id": ["a"]}), path)
    with pytest.raises(PatchSchemaError, match="patch_schema_version"):
        read_patches(path)


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_patches(tmp_path / "absent.parquet")
