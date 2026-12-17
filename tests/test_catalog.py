## Test catalog library building, reopening, retrieval and interrupted builds.

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from pep_talk import catalog as cat
from pep_talk.encoder import GeometricEncoder
from pep_talk.library import LibraryError, open_library
from pep_talk.patchdata import read_patches
from pep_talk.rerank import pose, rerank_score

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "data" / "sample_100.parquet"
BUILDER = ROOT / "scripts" / "build_afdb_library.py"


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("afdb") / "library"
    proc = subprocess.run(
        [sys.executable, str(BUILDER), "--patches", str(SAMPLE),
         "--out", str(out), "--placeholder", "--batch", "32"],
        capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-3000:]
    return out


def test_builder_refuses_to_guess_an_encoder(tmp_path):
    ## Neither --checkpoint nor --placeholder must not quietly pick one.
    proc = subprocess.run(
        [sys.executable, str(BUILDER), "--patches", str(SAMPLE),
         "--out", str(tmp_path / "lib")], capture_output=True, text=True)
    assert proc.returncode == 2
    assert "refusing to build" in proc.stderr
    assert not (tmp_path / "lib").exists()


def test_builder_refuses_both_routes_at_once(tmp_path):
    proc = subprocess.run(
        [sys.executable, str(BUILDER), "--patches", str(SAMPLE),
         "--out", str(tmp_path / "lib"), "--placeholder",
         "--checkpoint", "nope.pt"], capture_output=True, text=True)
    assert proc.returncode == 2


def test_placeholder_library_says_so_in_the_manifest(built):
    manifest = json.loads((built / "manifest.json").read_text())
    assert manifest["trained"] is False
    assert manifest["placeholder"] is True
    assert manifest["placeholder_reason"]
    assert manifest["catalog_version"] == cat.CATALOG_VERSION
    assert manifest["checkpoint"] is None
    assert manifest["synthetic"] is False


def test_library_reports_placeholder_through_the_api_properties(built):
    library = open_library(built)
    assert library.catalog is True
    assert library.trained is False
    assert library.placeholder is True
    assert "not meaningful" in library.placeholder_reason


def test_vectors_are_unit_length(built):
    ## The index ranks by l2, which only matches cosine on unit vectors.
    manifest = json.loads((built / "manifest.json").read_text())
    assert abs(manifest["mean_vector_norm"] - 1.0) < 1e-3


def test_raw_patches_are_not_copied_into_the_library(built):
    ## Catalog rows carry the payload; no raw patch Parquet copy is needed.
    assert not (built / "patches.parquet").exists()
    assert (built / "embeddings.parquet").exists()


def test_open_library_does_not_read_a_patch_list(built):
    library = open_library(built)
    assert library.patches == []
    assert library.query_patches == []
    assert library.targets() == []
    assert library.rows() == 88


def test_no_encoder_object_is_constructed(built):
    ## A catalog library's vectors came from elsewhere.
    library = open_library(built)
    assert library.encoder is None
    assert library.embeddings is None


def test_a_future_catalog_version_is_refused_not_served(built, tmp_path):
    import shutil
    copy = tmp_path / "copy"
    shutil.copytree(built, copy)
    manifest = json.loads((copy / "manifest.json").read_text())
    manifest["catalog_version"] = "catalog-v99"
    (copy / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(LibraryError, match="catalog-v99"):
        open_library(copy)


@pytest.fixture(scope="module")
def query_patch():
    return [p for p in read_patches(SAMPLE) if p.side == "target"][0]


def test_search_returns_catalog_rows_with_everything_rerank_needs(built, query_patch):
    library = open_library(built)
    vector = GeometricEncoder().embed(query_patch)
    hits = library.search_vector(vector, k=5)
    assert len(hits) == 5
    for hit in hits:
        row = hit.patch
        assert isinstance(row, cat.CatalogRow)
        assert row.frag_sequence, "a library hit without its sequence is useless"
        assert row.source_id
        assert row.point_xyz.shape == (128, 3)
        assert row.point_mask.shape == (128,)
        assert row.frame.shape == (3, 3)
        assert row.center_xyz.shape == (3,)
    assert [h.distance for h in hits] == sorted(h.distance for h in hits)


def test_a_catalog_hit_can_be_posed_and_rescored(built, query_patch):
    ## The re-ranker must work off a catalog row, not only a RealPatch.
    library = open_library(built)
    hits = library.search_vector(GeometricEncoder().embed(query_patch), k=3)
    for hit in hits:
        geometry = pose(query_patch, hit.patch)
        assert 0.0 <= geometry["clash_fraction"] <= 1.0
        assert geometry["point_pairs"] > 0
        assert np.isfinite(rerank_score(hit.distance, geometry))


def test_catalog_row_is_not_a_realpatch(built, query_patch):
    library = open_library(built)
    row = library.search_vector(GeometricEncoder().embed(query_patch), k=1)[0].patch
    assert not hasattr(row, "point_feat")
    assert not hasattr(row, "point_geo")


def test_geometry_round_trips_within_the_surface_sampling(built):
    ## float16 coordinates must lose less than the sampling that made them.
    import lancedb
    table = lancedb.connect(str(built / "lancedb")).open_table("vectors")
    rows = table.to_arrow().to_pylist()
    originals = {p.patch_id: p for p in read_patches(SAMPLE) if p.side == "binder"}
    worst_local = worst_global = 0.0
    for rec in rows:
        row = cat.row_from_record(rec, 128)
        original = originals[row.patch_id]
        worst_local = max(worst_local,
                          float(np.abs(row.point_xyz - original.point_xyz).max()))
        worst_global = max(worst_global,
                           float(np.abs(row.global_points()
                                        - original.global_points()).max()))
        assert row.frag_sequence == original.frag_sequence
        assert bool((row.point_mask == original.point_mask).all())
    assert worst_local < 0.01, worst_local
    assert worst_global < 0.01, worst_global


def test_a_library_row_is_far_smaller_than_a_patch_row():
    assert cat.bytes_per_row(128) < 1200
    ## a patch-v1 row measures ~4,252 bytes on real AFDB data
    assert cat.bytes_per_row(128) * 3 < 4252


def test_a_library_can_be_built_in_waves(tmp_path):
    out = tmp_path / "waved"
    first = subprocess.run(
        [sys.executable, str(BUILDER), "--patches", str(SAMPLE), "--out", str(out),
         "--placeholder", "--max-rows", "40", "--skip-index", "--batch", "16"],
        capture_output=True, text=True)
    assert first.returncode == 0, first.stderr[-2000:]
    second = subprocess.run(
        [sys.executable, str(BUILDER), "--patches", str(SAMPLE), "--out", str(out),
         "--placeholder", "--append", "--max-rows", "20", "--skip-index",
         "--batch", "16"], capture_output=True, text=True)
    assert second.returncode == 0, second.stderr[-2000:]

    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["waves"] == 2
    assert manifest["library_rows"] == 60
    assert manifest["rows_added_this_wave"] == 20
    assert manifest["index_type"] is None, "--skip-index must defer the index"

    indexed = subprocess.run(
        [sys.executable, str(BUILDER), "--patches", str(SAMPLE), "--out", str(out),
         "--placeholder", "--index-only"], capture_output=True, text=True)
    assert indexed.returncode == 0, indexed.stderr[-2000:]

    library = open_library(out)
    assert library.rows() == 60
    ids = [row["id"] for row in
           library.table.search().select(["id"]).limit(100).to_list()]
    assert sorted(ids) == list(range(60)), "ids must be contiguous across waves"


def test_appending_a_different_encoder_is_refused(tmp_path):
    ## Do not mix incompatible embedding spaces in one table.
    out = tmp_path / "mixed"
    subprocess.run(
        [sys.executable, str(BUILDER), "--patches", str(SAMPLE), "--out", str(out),
         "--placeholder", "--max-rows", "40", "--skip-index"],
        capture_output=True, text=True, check=True)
    manifest = json.loads((out / "manifest.json").read_text())
    manifest["embedding_version"] = "some-other-encoder-v9"
    (out / "manifest.json").write_text(json.dumps(manifest))
    proc = subprocess.run(
        [sys.executable, str(BUILDER), "--patches", str(SAMPLE), "--out", str(out),
         "--placeholder", "--append", "--skip-index"],
        capture_output=True, text=True)
    assert proc.returncode == 3
    assert "refusing to append" in proc.stderr


def test_a_catalog_library_can_be_verified_and_promoted(built, tmp_path):
    ## The store is how an index goes live, and it could not verify this one.
    import shutil

    from pep_talk.store import Pointer, promote, verify, versions_dir

    root = tmp_path / "store"
    version = "v20261213T0000-geom-ring-v1-32d"
    destination = versions_dir(root) / version
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(built, destination)

    report = verify(root, version)
    assert report["rows"] == 88
    assert report["test_query_hits"] > 0
    assert report["test_query_patch"].startswith("row ")

    promote(root, version)
    assert Pointer.read(root).version == version


def test_verify_catches_an_index_that_disagrees_with_its_table(built, tmp_path):
    import shutil

    from pep_talk.store import StoreError, verify, versions_dir

    root = tmp_path / "store"
    version = "v20261213T0000-geom-ring-v1-32d"
    destination = versions_dir(root) / version
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(built, destination)
    manifest = json.loads((destination / "manifest.json").read_text())
    manifest["library_rows"] = 999
    (destination / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(StoreError, match="rows"):
        verify(root, version)


def test_dropped_columns_are_named_and_not_retained():
    kept = set(cat.catalog_column_names())
    for name in cat.DROPPED_COLUMNS:
        assert name not in kept
    assert "point_xyz" in kept and "point_mask" in kept


def test_a_manifest_is_written_after_every_shard(tmp_path):
    ## A kill between shards must leave a library that still opens.
    shards = tmp_path / "shards"
    shards.mkdir()
    import pyarrow.parquet as pq
    table = pq.read_table(SAMPLE)
    half = table.num_rows // 2
    pq.write_table(table.slice(0, half), shards / "part-00000.parquet")
    pq.write_table(table.slice(half), shards / "part-00001.parquet")

    out = tmp_path / "library"
    proc = subprocess.run(
        [sys.executable, str(BUILDER), "--patches", str(shards),
         "--out", str(out), "--placeholder", "--batch", "16",
         "--max-rows", "20", "--skip-index"],
        capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-3000:]
    ## max-rows simulates stopping the build early.
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["library_rows"] == manifest["rows_added_this_wave"]
    assert manifest["library_rows"] > 0
    lib = open_library(str(out))
    assert lib.rows() == manifest["library_rows"]


def test_append_adopts_a_table_whose_manifest_was_never_written(tmp_path):
    ## The recovery path: real rows, no manifest, same encoder.
    shards = tmp_path / "shards"
    shards.mkdir()
    import pyarrow.parquet as pq
    table = pq.read_table(SAMPLE)
    half = table.num_rows // 2
    pq.write_table(table.slice(0, half), shards / "part-00000.parquet")
    pq.write_table(table.slice(half), shards / "part-00001.parquet")

    out = tmp_path / "library"
    first = subprocess.run(
        [sys.executable, str(BUILDER), "--patches", str(shards),
         "--out", str(out), "--placeholder", "--batch", "16",
         "--max-rows", "20", "--skip-index"],
        capture_output=True, text=True)
    assert first.returncode == 0, first.stderr[-3000:]
    rows_before = json.loads((out / "manifest.json").read_text())["library_rows"]

    (out / "manifest.json").unlink()

    second = subprocess.run(
        [sys.executable, str(BUILDER), "--patches", str(shards),
         "--out", str(out), "--placeholder", "--batch", "16",
         "--append", "--skip-index"],
        capture_output=True, text=True)
    assert second.returncode == 0, second.stderr[-3000:]
    assert "adopting" in second.stdout
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["adopted_after_interruption"] is True
    assert manifest["library_rows"] > rows_before
    lib = open_library(str(out))
    assert lib.rows() == manifest["library_rows"]


def test_the_manifest_names_the_checkpoint_it_was_built_from(built):
    manifest = json.loads((built / "manifest.json").read_text())
    for key in ("checkpoint_sha256", "encoder_epoch", "encoder_metrics",
                "encoder_pair_config", "benchmark_holdout_applied"):
        assert key in manifest, key
    ## AFDB has no labels or held-out benchmark targets.
    assert manifest["benchmark_holdout_applied"] is False


def test_catalog_demo_uses_live_index_and_can_pose_a_hit(built, monkeypatch):
    from fastapi.testclient import TestClient
    from pep_talk import api

    monkeypatch.setattr(api, "LIBRARY_PATH", built)
    monkeypatch.setattr(api, "STORE_PATH", None)
    monkeypatch.setattr(api, "STORE_LOCATION", None)
    monkeypatch.setenv("PEP_TALK_DEMO_PATCHES", str(SAMPLE))

    with TestClient(api.app) as client:
        live = client.app.state.handle.library()
        assert live.catalog and not live.patches
        registry = client.get("/targets").json()
        assert registry["targets"]
        assert registry["library_rows"] == live.rows()
        target = registry["targets"][0]["id"]
        response = client.get(f"/targets/{target}/demo?k=3")
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["library_location"] == live.location
        assert result["library_rows"] == live.rows()
        item = result["queries"][0]
        hit = item["hits"][0]
        candidate = live.patch_for_id(hit["id"])
        assert candidate.patch_id == hit["patch_id"]

        posed = client.get(f"/targets/{target}/pose",
                           params={"patch_id": item["patch_id"], "hit_id": hit["id"]})
        assert posed.status_code == 200, posed.text
        assert posed.json()["candidate_patch_id"] == hit["patch_id"]
        assert posed.json()["clash_pairs"] == hit["clash_pairs"]


def test_catalog_upload_pose_uses_catalog_rows(built, monkeypatch):
    import time
    from fastapi.testclient import TestClient
    from pep_talk import api

    monkeypatch.setattr(api, "LIBRARY_PATH", built)
    monkeypatch.setattr(api, "STORE_PATH", None)
    monkeypatch.setattr(api, "STORE_LOCATION", None)

    with TestClient(api.app) as client:
        structure = ROOT / "tests/data/1XDT_R.pdb"
        parsed = client.post("/upload", files={"file": (structure.name, structure.read_bytes())})
        assert parsed.status_code == 200, parsed.text
        upload_id = parsed.json()["upload_id"]
        preview = client.get(f"/upload/{upload_id}/structure")
        assert preview.status_code == 200
        assert preview.headers["x-structure-format"] == "pdb"
        assert preview.text == structure.read_text()

        response = client.post(f"/upload/{upload_id}/search", json={"max_patches": 2, "k": 2})
        assert response.status_code == 200, response.text
        job_id = response.json()["job_id"]
        for _ in range(600):
            status = client.get(f"/jobs/{job_id}").json()
            if status["status"] in ("done", "error"):
                break
            time.sleep(0.2)
        assert status["status"] == "done", status
        result = status["result"]
        assert result["library_location"] == client.app.state.handle.library().location
        item = result["queries"][0]
        hit = item["hits"][0]
        posed = client.get(f"/jobs/{job_id}/pose",
                           params={"patch_id": item["patch_id"], "hit_id": hit["id"]})
        assert posed.status_code == 200, posed.text
        assert posed.json()["candidate_patch_id"] == hit["patch_id"]
