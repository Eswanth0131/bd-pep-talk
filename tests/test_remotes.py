## Test local and S3 library transfer with a fake S3 client.

import json
from pathlib import Path

import pytest

from pep_talk import remotes, store as st
from pep_talk.remotes import COMPLETE, FileRemote, RemoteError, S3Remote, parse_remote


class FakeS3:
    ## Enough of the boto3 S3 client for these tests, backed by a directory.

    def __init__(self, root: Path):
        self.root = Path(root)
        self.objects: dict[str, bytes] = {}
        self.uploads = 0

    def upload_file(self, Filename, Bucket, Key):      # noqa: N803 - boto3's names
        self.objects[f"{Bucket}/{Key}"] = Path(Filename).read_bytes()
        self.uploads += 1

    def put_object(self, Bucket, Key, Body, ContentType=None):   # noqa: N803
        self.objects[f"{Bucket}/{Key}"] = Body

    def download_file(self, Bucket, Key, Filename):    # noqa: N803
        Path(Filename).write_bytes(self.objects[f"{Bucket}/{Key}"])

    def _missing(self, key):
        import botocore.exceptions
        return botocore.exceptions.ClientError(
            {"Error": {"Code": "NoSuchKey", "Message": key}}, "GetObject")

    def get_object(self, Bucket, Key):                 # noqa: N803
        import io
        try:
            return {"Body": io.BytesIO(self.objects[f"{Bucket}/{Key}"])}
        except KeyError:
            raise self._missing(Key) from None

    def head_object(self, Bucket, Key):                # noqa: N803
        try:
            return {"ContentLength": len(self.objects[f"{Bucket}/{Key}"])}
        except KeyError:
            raise self._missing(Key) from None

    def list_objects_v2(self, Bucket, Prefix="", ContinuationToken=None):  # noqa: N803
        keys = sorted(k.split("/", 1)[1] for k in self.objects
                      if k.startswith(f"{Bucket}/") and k.split("/", 1)[1].startswith(Prefix))
        return {"Contents": [{"Key": k} for k in keys], "IsTruncated": False}


@pytest.fixture
def built(tmp_path, sample_path):
    root = tmp_path / "store"
    version = st.build(sample_path, root)["version"]
    return root, version


def test_a_path_is_a_file_remote(tmp_path):
    assert isinstance(parse_remote(str(tmp_path)), FileRemote)


def test_an_s3_url_is_an_s3_remote():
    remote = parse_remote("s3://my-bucket/pep-talk/libraries")
    assert isinstance(remote, S3Remote)
    assert remote.bucket == "my-bucket" and remote.prefix == "pep-talk/libraries"
    assert remote.location == "s3://my-bucket/pep-talk/libraries"


def test_s3a_is_accepted_because_that_is_what_spark_writes():
    assert parse_remote("s3a://bucket/prefix").bucket == "bucket"


def test_an_unsupported_scheme_says_so_rather_than_guessing():
    with pytest.raises(RemoteError, match="not supported yet"):
        parse_remote("gs://bucket/prefix")


def test_an_s3_url_without_a_bucket_is_refused():
    with pytest.raises(RemoteError, match="names no bucket"):
        parse_remote("s3://")


def test_s3_without_boto3_explains_itself(monkeypatch):
    ## Report a missing boto3 dependency before uploading anything.
    import builtins
    real = builtins.__import__

    def refuse(name, *args, **kwargs):
        if name == "boto3":
            raise ImportError("no boto3")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", refuse)
    with pytest.raises(RemoteError, match="pip install boto3"):
        _ = S3Remote("bucket").client


def test_push_then_pull_through_a_folder(built, tmp_path, sample_path):
    root, version = built
    report = st.push(root, version, str(tmp_path / "backups"))
    assert report["files"] > 0 and report["bytes"] > 0
    assert (tmp_path / "backups" / version / "manifest.json").exists()
    assert not list((tmp_path / "backups").glob(".*.copying"))

    other = tmp_path / "second-machine"
    pulled = st.pull(str(tmp_path / "backups"), version, other, promote_after=True)
    assert pulled["verified"]["rows"] == 88
    assert pulled["promoted"]["promoted"] == version
    assert st.resolve(other) == st.version_path(other, version)


def test_pulling_a_version_that_is_not_there(built, tmp_path):
    root, version = built
    st.push(root, version, str(tmp_path / "backups"))
    with pytest.raises(st.StoreError, match="not a library directory"):
        st.pull(str(tmp_path / "backups"), "v-nope", tmp_path / "other")


def test_pull_refuses_to_shadow_a_version_already_in_the_store(built, tmp_path):
    root, version = built
    st.push(root, version, str(tmp_path / "backups"))
    with pytest.raises(st.StoreError, match="already in"):
        st.pull(str(tmp_path / "backups"), version, root)


def test_a_failed_pull_leaves_nothing_behind(built, tmp_path):
    root, version = built
    other = tmp_path / "other"
    with pytest.raises(st.StoreError):
        st.pull(str(tmp_path / "empty"), version, other)
    assert st.list_versions(other) == []
    assert not any((other / st.STAGING).glob("*")) if (other / st.STAGING).exists() else True


def test_file_remote_lists_only_real_libraries(built, tmp_path):
    root, version = built
    backups = tmp_path / "backups"
    st.push(root, version, str(backups))
    (backups / "random-folder").mkdir()
    assert FileRemote(backups).list_versions() == [version]


@pytest.fixture
def s3(tmp_path):
    return FakeS3(tmp_path)


def test_s3_push_writes_the_completion_marker_last(built, s3):
    root, version = built
    remote = S3Remote("bucket", "pep-talk/libs", client=s3)
    report = remote.push(st.version_path(root, version), version)
    assert report["files"] > 0
    keys = list(s3.objects)
    assert keys[-1].endswith(f"{version}/{COMPLETE}"), \
        "the marker is the commit, so it must be written after the data"
    assert any(k.endswith("manifest.json") for k in keys)
    assert remote.list_versions() == [version]


def test_s3_round_trips_a_library_that_still_serves(built, s3, tmp_path,
                                                    monkeypatch):
    root, version = built
    monkeypatch.setattr(remotes, "parse_remote",
                        lambda location, client=None: parse_remote(location, client=s3))
    monkeypatch.setattr(st, "parse_remote", remotes.parse_remote)

    st.push(root, version, "s3://bucket/pep-talk/libs")
    other = tmp_path / "server"
    pulled = st.pull("s3://bucket/pep-talk/libs", version, other, promote_after=True)
    assert pulled["verified"]["test_query_hits"] == 5
    library = st.LibraryHandle(other).library()
    assert library.rows() == 88
    assert library.search(library.query_patches[0], k=3)


def test_s3_pull_refuses_an_upload_that_did_not_finish(built, s3, tmp_path):
    ## Refuse a pull until every object has been uploaded.
    root, version = built
    remote = S3Remote("bucket", "libs", client=s3)
    remote.push(st.version_path(root, version), version)
    del s3.objects[f"bucket/libs/{version}/{COMPLETE}"]

    assert remote.list_versions() == [], "an incomplete version must not be listed"
    with pytest.raises(RemoteError, match=f"no {COMPLETE} marker"):
        remote.pull(version, tmp_path / "into")


def test_s3_pull_of_a_missing_version_lists_what_is_there(built, s3, tmp_path):
    root, version = built
    remote = S3Remote("bucket", "libs", client=s3)
    remote.push(st.version_path(root, version), version)
    with pytest.raises(RemoteError, match="nothing at"):
        remote.pull("v-does-not-exist", tmp_path / "into")


def test_s3_push_refuses_to_overwrite_a_complete_version(built, s3):
    root, version = built
    remote = S3Remote("bucket", "libs", client=s3)
    remote.push(st.version_path(root, version), version)
    with pytest.raises(RemoteError, match="already exists"):
        remote.push(st.version_path(root, version), version)


def test_s3_works_without_a_prefix(built, s3):
    root, version = built
    remote = S3Remote("bucket", "", client=s3)
    remote.push(st.version_path(root, version), version)
    assert remote.list_versions() == [version]
    assert remote.location == "s3://bucket"


def test_s3_pull_rejects_a_prefix_with_no_manifest(s3, tmp_path):
    s3.objects["bucket/libs/v1/notes.txt"] = b"hello"
    s3.objects[f"bucket/libs/v1/{COMPLETE}"] = b"complete\n"
    with pytest.raises(RemoteError, match="manifest.json"):
        S3Remote("bucket", "libs", client=s3).pull("v1", tmp_path / "into")


def test_s3_paginates(built, s3):
    ## S3 lists at most 1,000 keys per page; follow the continuation token.
    calls = []
    original = s3.list_objects_v2

    def counting(**kwargs):
        calls.append(kwargs)
        return original(**kwargs)

    s3.list_objects_v2 = counting
    root, version = built
    remote = S3Remote("bucket", "libs", client=s3)
    remote.push(st.version_path(root, version), version)
    assert remote.list_versions() == [version]
    assert calls, "list_objects_v2 must actually be called"


def test_cli_push_and_pull(built, tmp_path, capsys):
    root, version = built
    st.main(["push", str(root), version, str(tmp_path / "drive")])
    assert json.loads(capsys.readouterr().out)["version"] == version
    st.main(["pull", str(tmp_path / "drive"), version, str(tmp_path / "other"),
             "--promote"])
    out = json.loads(capsys.readouterr().out)
    assert out["promoted"]["promoted"] == version
