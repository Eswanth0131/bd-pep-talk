import numpy as np
import pyarrow.parquet as pq

from pep_talk.fixtures import DIMENSION, SCHEMA, TARGETS, FixtureEmbedder, metadata, patches


def test_parquet_contract(tmp_path):
    path = tmp_path / "patches.parquet"
    pq.write_table(metadata(), path)
    table = pq.read_table(path)
    assert table.schema.equals(SCHEMA, check_metadata=True)
    rows = table.to_pylist()
    assert len({row["patch_id"] for row in rows}) == len(rows) == 9
    assert all(row["synthetic"] and row["target_id"] in TARGETS for row in rows)


def test_embedding_is_deterministic_and_versioned():
    embedder = FixtureEmbedder()
    a, b, _ = patches("prism")
    vector = embedder.embed(a)
    assert vector.shape == (DIMENSION,) and vector.dtype == np.float32
    assert np.array_equal(vector, embedder.embed(a))
    assert not np.array_equal(vector, embedder.embed(b))
    assert set(metadata()["embedding_version"].to_pylist()) == {embedder.version}
