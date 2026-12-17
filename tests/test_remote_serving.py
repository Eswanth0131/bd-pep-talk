## Test the remote store protocol with a fake S3 client and real local LanceDB queries.

import json
from pathlib import Path

import numpy as np
import pytest

from pep_talk import api, library as lib, remotes, store as st
from pep_talk.remotes import COMPLETE, POINTER, S3Remote
from tests.test_remotes import FakeS3


@pytest.fixture
def pushed(tmp_path, sample_path, monkeypatch):
    ## A built version pushed to a fake bucket, searchable in place.
    root = tmp_path / "store"
    version = st.build(sample_path, root)["version"]
    client = FakeS3(tmp_path)
    def fake_parse(location, client=None, **kw):
        rest = str(location).split("://")[1].split("/")
        return remotes.S3Remote(rest[0], "/".join(rest[1:]),
                                client=client or FakeS3.shared)

    FakeS3.shared = client
    monkeypatch.setattr(remotes, "parse_remote", fake_parse)
    monkeypatch.setattr(st, "parse_remote", remotes.parse_remote)
    remote = remotes.parse_remote("s3://bucket/libs")
    remote.push(st.version_path(root, version), version)

    import lancedb
    real_connect = lancedb.connect
    local_db = str(st.version_path(root, version) / "lancedb")
    monkeypatch.setattr(lib.lancedb, "connect",
                        lambda uri, **kwargs: real_connect(local_db))
    return remote, version, root


## the marker is still the commit

def test_a_version_without_the_marker_is_not_searched(pushed):
    remote, version, _ = pushed
    del remote.client.objects[f"bucket/libs/{version}/{COMPLETE}"]
    with pytest.raises(lib.LibraryError, match="_COMPLETE"):
        lib.open_remote_library(remote, version)


def test_a_version_without_a_manifest_is_not_searched(pushed):
    remote, version, _ = pushed
    del remote.client.objects[f"bucket/libs/{version}/manifest.json"]
    with pytest.raises(lib.LibraryError, match="manifest"):
        lib.open_remote_library(remote, version)


def test_a_catalog_library_from_another_contract_is_refused(pushed, monkeypatch):
    ## Reject catalog versions with incompatible payload columns.
    remote, version, _ = pushed
    key = f"bucket/libs/{version}/manifest.json"
    manifest = json.loads(remote.client.objects[key])
    manifest["catalog_version"] = "catalog-v99"
    remote.client.objects[key] = json.dumps(manifest).encode()
    with pytest.raises(lib.LibraryError, match="catalog-v99"):
        lib.open_remote_library(remote, version)


def test_a_patch_list_library_needs_its_sidecars_somewhere(pushed):
    remote, version, _ = pushed
    with pytest.raises(lib.LibraryError, match="sidecar"):
        lib.open_remote_library(remote, version, cache=None)


def test_a_patch_list_library_is_searchable_once_cached(pushed, tmp_path):
    remote, version, _ = pushed
    library = lib.open_remote_library(remote, version, cache=tmp_path / "cache")
    assert library.remote is True
    assert library.location.startswith("s3://bucket/libs/")
    assert library.rows() == 88
    assert library.search(library.query_patches[0], k=3)


def test_without_a_pointer_the_newest_complete_version_serves(pushed):
    remote, version, _ = pushed
    assert st.remote_live_version(remote) == (version, st.remote_live_version(remote)[1])
    name, source = st.remote_live_version(remote)
    assert name == version and "no current.json" in source


def test_the_pointer_wins_when_there_is_one(pushed):
    remote, version, _ = pushed
    remote.write_json({"version": "something-else"}, POINTER)
    name, source = st.remote_live_version(remote)
    assert (name, source) == ("something-else", "pointer")


def test_an_empty_prefix_says_how_to_fill_it(tmp_path, monkeypatch):
    client = FakeS3(tmp_path)
    remote = S3Remote("bucket", "libs", client=client)
    with pytest.raises(st.StoreError, match="store push"):
        st.remote_live_version(remote)


def test_an_incomplete_upload_is_not_listed_as_live(pushed):
    remote, version, _ = pushed
    del remote.client.objects[f"bucket/libs/{version}/{COMPLETE}"]
    with pytest.raises(st.StoreError, match="no complete library version"):
        st.remote_live_version(remote)


def test_remote_verify_runs_a_real_query(pushed):
    _, version, _ = pushed
    report = st.verify_remote("s3://bucket/libs", version)
    assert report["test_query_hits"] == 5
    assert report["remote"] == "s3://bucket/libs"
    assert report["rows"] == 88


def test_remote_promote_verifies_before_it_points(pushed):
    remote, version, _ = pushed
    with pytest.raises(st.StoreError):
        st.promote_remote("s3://bucket/libs", "not-a-version")
    assert remote.read_pointer() is None, \
        "a version that cannot be verified must not become the live one"
    report = st.promote_remote("s3://bucket/libs", version, note="first")
    assert report["promoted"] == version and report["previous"] is None
    assert remote.read_pointer()["version"] == version


def test_remote_status_marks_the_live_version(pushed):
    _, version, _ = pushed
    st.promote_remote("s3://bucket/libs", version)
    report = st.remote_status("s3://bucket/libs")
    assert report["current"] == version
    assert report["versions"][version]["live"] is True
    assert report["versions"][version]["rows"] == 88


def test_the_handle_serves_and_reports_where_it_is_reading_from(pushed, tmp_path):
    handle = st.RemoteLibraryHandle("s3://bucket/libs", cache=tmp_path / "cache")
    library = handle.library()
    assert library.rows() == 88
    info = handle.info()
    assert info["mode"] == "object store, searched in place"
    assert info["live_version"] == handle.version
    assert "no current.json" in info["live_version_from"]


def test_the_handle_does_not_re_read_the_pointer_every_request(pushed, tmp_path):
    ## Cache pointer reads to avoid a network round trip per query.
    remote, version, _ = pushed
    handle = st.RemoteLibraryHandle("s3://bucket/libs", cache=tmp_path / "cache")
    handle.library()
    calls = {"n": 0}
    original = remote.read_pointer

    def counted():
        calls["n"] += 1
        return original()

    remote.read_pointer = counted
    handle.remote = remote
    for _ in range(5):
        handle.library()
    assert calls["n"] == 0
    handle.ttl = 0
    handle.library()
    assert calls["n"] == 1


def test_a_bad_promotion_leaves_the_working_library_serving(pushed, tmp_path):
    remote, version, _ = pushed
    handle = st.RemoteLibraryHandle("s3://bucket/libs", cache=tmp_path / "cache",
                                    ttl=0)
    assert handle.library().rows() == 88
    remote.write_json({"version": "gone"}, POINTER)
    assert handle.library().rows() == 88, "the old library keeps serving"
    assert handle.version == version
    assert "gone" in handle.last_error or "StoreError" in handle.last_error


def test_the_handle_swaps_when_the_pointer_moves(pushed, tmp_path):
    ## A promotion becomes visible at the next pointer refresh.
    remote, version, _ = pushed
    handle = st.RemoteLibraryHandle("s3://bucket/libs", cache=tmp_path / "cache",
                                    ttl=0)
    handle.library()
    assert handle.swaps == 0
    remote.push(st.version_path(pushed[2], version), version + "-b")
    st.promote_remote("s3://bucket/libs", version + "-b")
    handle.library()
    assert handle.version == version + "-b"
    assert handle.swaps == 1


@pytest.mark.parametrize("location,remote", [
    ("s3://bucket/prefix", True),
    ("s3a://bucket/prefix", True),
    ("S3://bucket/prefix", True),
    (".store", False),
    ("/var/lib/pep-talk/.store", False),
    ("C:/stores/.store", False),
])
def test_what_counts_as_a_remote_location(location, remote):
    assert st.is_remote_location(location) is remote


def test_local_is_the_default_and_wins_when_both_are_set(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "STORE_PATH", tmp_path / ".store")
    monkeypatch.setattr(api, "STORE_LOCATION", "s3://bucket/libs")
    assert api.store_location() == tmp_path / ".store"
    monkeypatch.setattr(api, "STORE_PATH", None)
    assert api.store_location() == "s3://bucket/libs"


def test_open_handle_picks_the_handle_from_the_location(tmp_path, pushed):
    assert isinstance(st.open_handle("s3://bucket/libs"), st.RemoteLibraryHandle)
    assert isinstance(st.open_handle(tmp_path), st.LibraryHandle)


def test_search_many_returns_the_callers_order(library):
    vectors = [library.vector_for(p) for p in library.query_patches[:6]]
    serial = [library.search_vector(v, k=3) for v in vectors]
    concurrent = library.search_many(vectors, k=3, workers=4)
    assert [[h.id for h in hits] for hits in concurrent] == \
           [[h.id for h in hits] for hits in serial]


def test_a_local_library_searches_one_at_a_time(library):
    assert library.remote is False
    assert library.search_workers == 1


def test_the_worker_count_can_be_overridden_by_environment(library, monkeypatch):
    monkeypatch.setenv("PEP_TALK_SEARCH_WORKERS", "7")
    assert library.search_workers == 7
    monkeypatch.setenv("PEP_TALK_SEARCH_WORKERS", "nonsense")
    assert library.search_workers == 1


def test_credentials_never_appear_in_what_is_reported(pushed, tmp_path,
                                                      monkeypatch):
    ## The storage options carry a secret key. Nothing the API or the CLI prints may contain it.
    monkeypatch.setenv("PEPTALK_AWS_ACCESS_KEY_ID", "AKIAEXAMPLEKEY")
    monkeypatch.setenv("PEPTALK_AWS_SECRET_ACCESS_KEY", "s3cr3t-do-not-print")
    remote, version, _ = pushed
    assert remote.storage_options()["aws_secret_access_key"] == "s3cr3t-do-not-print"
    handle = st.RemoteLibraryHandle("s3://bucket/libs", cache=tmp_path / "cache")
    handle.library()
    printed = json.dumps([handle.info(), st.remote_status("s3://bucket/libs"),
                          st.verify_remote("s3://bucket/libs", version)])
    assert "s3cr3t-do-not-print" not in printed
    assert "AKIAEXAMPLEKEY" not in printed
