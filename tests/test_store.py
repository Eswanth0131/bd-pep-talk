## Test versioned libraries, promotion and live library swaps.

import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from pep_talk import api
from pep_talk import store as st
from pep_talk.patchdata import read_patches
from test_embeddings import write_embeddings

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample_100.parquet"


@pytest.fixture
def root(tmp_path):
    return tmp_path / "store"


@pytest.fixture
def embeddings_file(tmp_path, sample_path):
    return write_embeddings(tmp_path / "embeddings.parquet", read_patches(sample_path))


def test_build_writes_a_version_and_leaves_the_pointer_alone(root, sample_path):
    manifest = st.build(sample_path, root)
    assert manifest["version"].endswith("-32d")
    assert st.list_versions(root) == [manifest["version"]]
    assert not (root / st.POINTER).exists(), "building must not change what is live"
    with pytest.raises(st.StoreError, match="No library is promoted"):
        st.resolve(root)


def test_the_version_name_states_the_contract_and_the_width(root, sample_path,
                                                            embeddings_file):
    untrained = st.build(sample_path, root)
    trained = st.build(sample_path, root, embeddings=embeddings_file)
    assert "geom-ring-v1" in untrained["version"] and untrained["version"].endswith("-32d")
    assert "embed-v1" in trained["version"] and trained["version"].endswith("-128d")


def test_nothing_half_built_is_left_behind(root, sample_path):
    st.build(sample_path, root)
    staging = root / st.STAGING
    assert not any(staging.iterdir()) if staging.exists() else True


def test_a_failed_build_leaves_no_version(root, tmp_path):
    with pytest.raises(Exception):
        st.build(tmp_path / "does-not-exist.parquet", root)
    assert st.list_versions(root) == []


def test_two_versions_coexist(root, sample_path, embeddings_file):
    a = st.build(sample_path, root)["version"]
    b = st.build(sample_path, root, embeddings=embeddings_file)["version"]
    assert set(st.list_versions(root)) == {a, b}
    assert (st.version_path(root, a) / "manifest.json").exists()
    assert (st.version_path(root, b) / "manifest.json").exists()


def test_verify_runs_a_real_query(root, sample_path):
    version = st.build(sample_path, root)["version"]
    report = st.verify(root, version)
    assert report["rows"] == 88
    assert report["test_query_hits"] == 5
    assert report["test_query_patch"]


def test_verify_refuses_a_wrong_patch_schema(root, sample_path):
    version = st.build(sample_path, root)["version"]
    path = st.version_path(root, version) / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["patch_schema_version"] = "patch-v9"
    path.write_text(json.dumps(manifest))
    with pytest.raises(st.StoreError, match="patch schema is 'patch-v9'"):
        st.verify(root, version)


def test_verify_refuses_an_unknown_embedding_contract(root, sample_path):
    ## Reject indexes whose embeddings cannot be reproduced by the query encoder.
    version = st.build(sample_path, root)["version"]
    path = st.version_path(root, version) / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["embedding_version"] = "embed-v7-from-the-future"
    path.write_text(json.dumps(manifest))
    with pytest.raises(st.StoreError, match="is not one of"):
        st.verify(root, version)


def test_verify_refuses_an_empty_library(root, sample_path):
    version = st.build(sample_path, root)["version"]
    path = st.version_path(root, version) / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["library_rows"] = 0
    path.write_text(json.dumps(manifest))
    with pytest.raises(st.StoreError, match="no indexed rows"):
        st.verify(root, version)


def test_verify_catches_a_manifest_that_disagrees_with_the_table(root, sample_path):
    version = st.build(sample_path, root)["version"]
    path = st.version_path(root, version) / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["library_rows"] = 87
    path.write_text(json.dumps(manifest))
    with pytest.raises(st.StoreError, match="LanceDB holds 88 rows"):
        st.verify(root, version)


def test_verify_catches_a_missing_lancedb_table(root, sample_path):
    import shutil
    version = st.build(sample_path, root)["version"]
    shutil.rmtree(st.version_path(root, version) / "lancedb")
    with pytest.raises(st.StoreError, match="not servable"):
        st.verify(root, version)


def test_promote_makes_a_version_live(root, sample_path):
    version = st.build(sample_path, root)["version"]
    report = st.promote(root, version, note="first")
    assert report["promoted"] == version and report["previous"] is None
    assert st.resolve(root) == st.version_path(root, version)
    assert st.Pointer.read(root).note == "first"


def test_promote_verifies_first(root, sample_path):
    version = st.build(sample_path, root)["version"]
    path = st.version_path(root, version) / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["library_rows"] = 0
    path.write_text(json.dumps(manifest))
    with pytest.raises(st.StoreError):
        st.promote(root, version)
    assert not (root / st.POINTER).exists(), "a bad version must never go live"


def test_rollback_is_just_promoting_the_old_version(root, sample_path, embeddings_file):
    old = st.build(sample_path, root)["version"]
    new = st.build(sample_path, root, embeddings=embeddings_file)["version"]
    st.promote(root, old)
    st.promote(root, new)
    assert st.Pointer.read(root).version == new
    back = st.promote(root, old, note="rollback")
    assert back["previous"] == new
    assert st.Pointer.read(root).version == old


def test_build_promote_does_both(root, sample_path):
    manifest = st.build(sample_path, root, promote=True)
    assert st.Pointer.read(root).version == manifest["version"]
    assert manifest["verified"]["test_query_hits"] == 5


def test_status_marks_the_live_version(root, sample_path, embeddings_file):
    a = st.build(sample_path, root)["version"]
    b = st.build(sample_path, root, embeddings=embeddings_file)["version"]
    st.promote(root, b)
    report = st.status(root)
    assert report["current"] == b
    assert report["versions"][b]["live"] is True
    assert report["versions"][a]["live"] is False
    assert report["versions"][b]["embedding_source"] == "precomputed"


def test_gc_never_removes_the_live_version(root, sample_path, embeddings_file):
    old = st.build(sample_path, root)["version"]
    new = st.build(sample_path, root, embeddings=embeddings_file)["version"]
    st.promote(root, old)
    removed = st.gc(root, keep=1)
    assert new not in removed or old in st.list_versions(root)
    assert old in st.list_versions(root), "the live version must survive gc"


def test_a_corrupt_pointer_is_an_error_not_a_crash(root, sample_path):
    st.build(sample_path, root, promote=True)
    (root / st.POINTER).write_text("{not json")
    with pytest.raises(st.StoreError, match="not readable JSON"):
        st.Pointer.read(root)


def test_the_pointer_is_replaced_in_one_step(root, sample_path):
    ## Write the pointer to a temporary file, then rename it atomically.
    version = st.build(sample_path, root, promote=True)["version"]
    before = (root / st.POINTER).read_text()
    st.Pointer(version=version, promoted_at="x").write(root)
    assert json.loads((root / st.POINTER).read_text())["version"] == version
    assert before != (root / st.POINTER).read_text()
    assert not list(root.glob(f".{st.POINTER}.*.tmp")), "no temp file left behind"


def test_handle_picks_up_a_promote_without_reopening(root, sample_path,
                                                     embeddings_file):
    old = st.build(sample_path, root)["version"]
    st.promote(root, old)
    handle = st.LibraryHandle(root)
    assert handle.library().embedding_version == "geom-ring-v1"
    assert handle.swaps == 0

    new = st.build(sample_path, root, embeddings=embeddings_file)["version"]
    assert handle.library().embedding_version == "geom-ring-v1", \
        "building must not change what is served"

    st.promote(root, new)
    live = handle.library()
    assert live.embedding_version == "embed-v1"
    assert live.dimension == 128
    assert handle.version == new and handle.swaps == 1


def test_handle_does_not_reparse_the_pointer_every_call(root, sample_path,
                                                        monkeypatch):
    st.build(sample_path, root, promote=True)
    handle = st.LibraryHandle(root)
    handle.library()
    reads = []
    original = st.Pointer.read
    monkeypatch.setattr(st.Pointer, "read",
                        classmethod(lambda cls, r: (reads.append(r),
                                                    original.__func__(cls, r))[1]))
    for _ in range(20):
        handle.library()
    assert reads == [], "an unchanged pointer must cost a stat, not a parse"


def test_a_bad_promote_does_not_take_the_site_down(root, sample_path,
                                                   embeddings_file):
    ## Keep serving the previous version when promotion fails.
    good = st.build(sample_path, root)["version"]
    st.promote(root, good)
    handle = st.LibraryHandle(root)
    assert handle.library().rows() == 88

    bad = st.build(sample_path, root, embeddings=embeddings_file)["version"]
    manifest_path = st.version_path(root, bad) / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["embedding_version"] = "embed-v9-unsupported"
    manifest_path.write_text(json.dumps(manifest))
    ## bypass promote's verification, as a hand-edited pointer would
    st.Pointer(version=bad, promoted_at="x").write(root)

    live = handle.library()
    assert live.embedding_version == "geom-ring-v1", "kept serving the good one"
    assert handle.version == good
    assert "not servable" in handle.last_error
    assert handle.info()["last_error_at"]


def test_handle_raises_if_nothing_was_ever_promoted(root, sample_path):
    st.build(sample_path, root)
    with pytest.raises(st.StoreError, match="No library is promoted"):
        st.LibraryHandle(root).library()


@pytest.fixture
def store_client(root, sample_path, monkeypatch):
    st.build(sample_path, root, promote=True)
    monkeypatch.setattr(api, "STORE_PATH", root)
    with TestClient(api.app) as client:
        yield client


def test_the_api_serves_the_promoted_version(store_client, root):
    body = store_client.get("/health").json()
    assert body["status"] == "ready"
    assert body["rows"] == 88
    assert body["store"]["live_version"] == st.Pointer.read(root).version
    assert body["trained"] is False


def test_the_site_keeps_working_across_a_swap(store_client, root, sample_path,
                                              embeddings_file):
    before = store_client.get("/targets/1UUG/demo?k=5").json()
    assert before["embedding_version"] == "geom-ring-v1"
    assert before["dimension"] == 32
    assert len(before["queries"][0]["hits"]) == 5

    new = st.build(sample_path, root, embeddings=embeddings_file)["version"]
    ## still the old index while the new one is only built, not promoted
    assert store_client.get("/targets").json()["embedding_version"] == "geom-ring-v1"

    st.promote(root, new, note="trained checkpoint")

    after = store_client.get("/targets/1UUG/demo?k=5").json()
    assert after["embedding_version"] == "embed-v1"
    assert after["dimension"] == 128
    assert after["trained"] is True
    assert len(after["queries"][0]["hits"]) == 5
    assert all(hit["frag_sequence"] for hit in after["queries"][0]["hits"])
    ## the two indexes are different spaces, so the ranking must have moved
    assert [h["patch_id"] for h in after["queries"][0]["hits"]] != \
           [h["patch_id"] for h in before["queries"][0]["hits"]]

    health = store_client.get("/health").json()
    assert health["store"]["live_version"] == new
    assert health["store"]["swaps_since_start"] == 1
    assert health["trained"] is True


def test_targets_and_demo_work_on_the_trained_route(root, sample_path,
                                                    embeddings_file, monkeypatch):
    st.build(sample_path, root, embeddings=embeddings_file, promote=True)
    monkeypatch.setattr(api, "STORE_PATH", root)
    with TestClient(api.app) as client:
        assert client.get("/targets").status_code == 200
        body = client.get("/targets/1UUG/demo?k=3").json()
        assert body["embedding_version"] == "embed-v1"
        assert body["dimension"] == 128
        assert len(body["queries"][0]["hits"]) == 3


def test_reload_reports_the_swap(store_client, root, sample_path, embeddings_file):
    new = st.build(sample_path, root, embeddings=embeddings_file)["version"]
    st.promote(root, new)
    body = store_client.post("/reload").json()
    assert body["swapped"] is True
    assert body["live_version"] == new
    assert store_client.post("/reload").json()["swapped"] is False


def test_health_reports_a_bad_promote_instead_of_hiding_it(store_client, root,
                                                           sample_path,
                                                           embeddings_file):
    bad = st.build(sample_path, root, embeddings=embeddings_file)["version"]
    path = st.version_path(root, bad) / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["dimension"] = -1
    path.write_text(json.dumps(manifest))
    st.Pointer(version=bad, promoted_at="x").write(root)

    body = store_client.get("/health").json()
    assert body["status"] == "ready (stale)"
    assert body["embedding_version"] == "geom-ring-v1", "still the working index"
    assert "not servable" in body["store"]["last_error"]
    assert store_client.get("/targets/1UUG/demo?k=3").status_code == 200


def test_the_legacy_pinned_mode_still_works(library, monkeypatch):
    monkeypatch.setattr(api, "STORE_PATH", None)
    monkeypatch.setattr(api, "LIBRARY_PATH", library.path)
    with TestClient(api.app) as client:
        body = client.get("/health").json()
        assert body["rows"] == 88
        assert body["store"]["hot_swap"] is False


def test_cli_build_verify_promote(root, sample_path, capsys):
    st.main(["build", str(sample_path), str(root)])
    version = json.loads(capsys.readouterr().out)["version"]
    st.main(["verify", str(root), version])
    assert json.loads(capsys.readouterr().out)["test_query_hits"] == 5
    st.main(["promote", str(root), version])
    assert json.loads(capsys.readouterr().out)["promoted"] == version
    st.main(["status", str(root)])
    assert json.loads(capsys.readouterr().out)["current"] == version


def test_export_then_import_round_trips_a_version(root, tmp_path, sample_path):
    version = st.build(sample_path, root)["version"]
    drive = tmp_path / "drive"
    report = st.export(root, version, drive)
    assert (drive / version / "manifest.json").exists()
    assert report["bytes"] > 0
    assert not list(drive.glob(".*.copying")), "no half-copied directory left"

    other = tmp_path / "local-store"
    imported = st.import_version(drive / version, other)
    assert imported["verified"]["rows"] == 88
    assert st.list_versions(other) == [version]
    st.promote(other, version)
    assert st.resolve(other) == st.version_path(other, version)


def test_import_refuses_a_directory_that_is_not_a_library(tmp_path, root):
    (tmp_path / "junk").mkdir()
    with pytest.raises(st.StoreError, match="not a library directory"):
        st.import_version(tmp_path / "junk", root)


def test_export_refuses_to_overwrite(root, tmp_path, sample_path):
    version = st.build(sample_path, root)["version"]
    drive = tmp_path / "drive"
    st.export(root, version, drive)
    with pytest.raises(st.StoreError, match="already exists"):
        st.export(root, version, drive)
