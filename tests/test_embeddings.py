## Test the precomputed embedding format and validation.

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pep_talk.embeddings import EmbeddingError, read_embeddings
from pep_talk.library import EMBEDDINGS, LibraryError, build, open_library
from pep_talk.patchdata import read_patches

DIM = 128


def write_embeddings(path: Path, patches, dim: int = DIM, normalise: bool = True,
                     version: str = "embed-v1", versions=None, skip=()):
    rng = np.random.default_rng(7)
    rows = [p for p in patches if p.patch_id not in skip]
    v = rng.standard_normal((len(rows), dim)).astype(np.float32)
    if normalise:
        v /= np.linalg.norm(v, axis=1, keepdims=True)
    table = pa.table({
        "patch_id": pa.array([p.patch_id for p in rows]),
        "source_id": pa.array([p.source_id for p in rows]),
        "side": pa.array([p.side for p in rows]),
        "frag_sequence": pa.array([getattr(p, "frag_sequence", "") or "" for p in rows]),
        "embedding": pa.FixedSizeListArray.from_arrays(
            pa.array(v.reshape(-1), type=pa.float32()), dim),
        "embed_contract_version": pa.array(
            versions if versions is not None else [version] * len(rows)),
    })
    pq.write_table(table, path)
    return path


@pytest.fixture(scope="module")
def embedded(tmp_path_factory, sample_path):
    d = tmp_path_factory.mktemp("embedded")
    emb = write_embeddings(d / "embeddings.parquet", read_patches(sample_path))
    manifest = build(sample_path, d / "store", embeddings=emb)
    return open_library(d / "store"), manifest


def test_reader_reports_width_and_normalisation(tmp_path, sample_path):
    e = read_embeddings(write_embeddings(tmp_path / "e.parquet",
                                         read_patches(sample_path)))
    assert e.dimension == DIM and e.version == "embed-v1"
    assert e.normalised and abs(e.mean_norm - 1.0) < 1e-5
    assert e.ids_for("binder") and e.ids_for("target")


def test_width_comes_from_the_file_not_a_constant(tmp_path, sample_path):
    ## Check that the index handles 128-dimensional vectors.
    patches = read_patches(sample_path)
    for dim in (32, 64, 128, 256):
        emb = write_embeddings(tmp_path / f"e{dim}.parquet", patches, dim=dim)
        manifest = build(sample_path, tmp_path / f"lib{dim}", embeddings=emb)
        assert manifest["dimension"] == dim
        assert manifest["embedding_source"] == "precomputed"


def test_library_uses_the_file_and_not_the_encoder(embedded):
    library, manifest = embedded
    assert manifest["embedding_version"] == "embed-v1"
    assert library.encoder is None, "an embedded library must not embed anything"
    assert library.rows() == manifest["library_rows"]


def test_search_returns_real_fragments(embedded):
    library, _ = embedded
    hits = library.search(library.query_patches[0], k=5)
    assert len(hits) == 5
    assert all(h.patch.side == "binder" for h in hits)
    assert all(h.patch.frag_sequence for h in hits)
    assert [h.distance for h in hits] == sorted(h.distance for h in hits)


def test_query_vectors_come_from_the_same_checkpoint(embedded):
    library, _ = embedded
    q = library.query_patches[0]
    assert np.allclose(library.vector_for(q), library.embeddings.get(q.patch_id))


def test_unnormalised_vectors_are_refused(tmp_path, sample_path):
    emb = write_embeddings(tmp_path / "raw.parquet", read_patches(sample_path),
                           normalise=False)
    with pytest.raises(LibraryError, match="unit length"):
        build(sample_path, tmp_path / "store", embeddings=emb)


def test_mixed_versions_are_refused(tmp_path, sample_path):
    patches = read_patches(sample_path)
    versions = ["embed-v1"] * len(patches)
    versions[0] = "embed-v2"
    emb = write_embeddings(tmp_path / "mixed.parquet", patches, versions=versions)
    with pytest.raises(EmbeddingError, match="mixes embedding versions"):
        read_embeddings(emb)


def test_missing_columns_are_refused(tmp_path):
    bad = tmp_path / "bad.parquet"
    pq.write_table(pa.table({"patch_id": pa.array(["a"])}), bad)
    with pytest.raises(EmbeddingError, match="missing"):
        read_embeddings(bad)


def test_a_query_without_an_embedding_is_an_error_not_a_fallback(tmp_path, sample_path):
    ## Reject incompatible query embeddings instead of searching a different vector space.
    patches = read_patches(sample_path)
    query = next(p for p in patches if p.side == "target")
    emb = write_embeddings(tmp_path / "part.parquet", patches,
                           skip={query.patch_id})
    build(sample_path, tmp_path / "store", embeddings=emb)
    library = open_library(tmp_path / "store")
    missing = next(p for p in library.query_patches
                   if p.patch_id == query.patch_id)
    with pytest.raises(LibraryError, match="no embedding"):
        library.search(missing, k=3)


def test_the_embeddings_file_travels_with_the_library(embedded):
    library, _ = embedded
    assert (library.path / EMBEDDINGS).exists()


def test_the_untrained_encoder_path_still_works(tmp_path, sample_path):
    manifest = build(sample_path, tmp_path / "store")
    assert manifest["embedding_source"] == "encoder"
    assert manifest["dimension"] == 32


def test_duplicate_patch_id_is_refused(tmp_path, sample_path):
    ## A colliding id would silently hand one patch the other's vector.
    patches = read_patches(sample_path)[:4]
    emb = write_embeddings(tmp_path / "dup.parquet", patches + patches[:1])
    with pytest.raises(EmbeddingError) as err:
        read_embeddings(emb)
    assert "duplicate patch_id" in str(err.value)
    assert patches[0].patch_id in str(err.value)
