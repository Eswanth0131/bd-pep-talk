## Where built libraries are kept: a local folder, a Drive mount, or S3.

from __future__ import annotations

import os
import shutil
from pathlib import Path
from urllib.parse import urlparse

MANIFEST = "manifest.json"

## Write the completion marker last; S3 does not support atomic directory rename.
COMPLETE = "_COMPLETE"

## Names the live version. Same format as the local store's pointer.
POINTER = "current.json"


def peptalk_credentials() -> dict:
    ## Prefer PEPTALK_AWS_* to credentials from the container environment.
    ## Fall back to the default AWS credential chain.
    key = os.environ.get("PEPTALK_AWS_ACCESS_KEY_ID")
    secret = os.environ.get("PEPTALK_AWS_SECRET_ACCESS_KEY")
    if not (key and secret):
        return {}
    found = {"aws_access_key_id": key, "aws_secret_access_key": secret,
             "region_name": os.environ.get("PEPTALK_AWS_REGION")
             or os.environ.get("AWS_REGION") or "us-east-1"}
    token = os.environ.get("PEPTALK_AWS_SESSION_TOKEN")
    if token:
        found["aws_session_token"] = token
    return found


class RemoteError(RuntimeError):
    pass


class Remote:

    location: str

    def list_versions(self) -> list[str]:
        raise NotImplementedError

    def push(self, directory: Path, version: str) -> dict:
        raise NotImplementedError

    def pull(self, version: str, into: Path) -> dict:
        raise NotImplementedError


def _files(directory: Path) -> list[Path]:
    return sorted(p for p in Path(directory).rglob("*") if p.is_file())


class FileRemote(Remote):

    def __init__(self, root: Path):
        self.root = Path(root)
        self.location = str(self.root)

    def list_versions(self) -> list[str]:
        if not self.root.exists():
            return []
        return sorted(p.name for p in self.root.iterdir()
                      if p.is_dir() and (p / MANIFEST).exists())

    def push(self, directory: Path, version: str) -> dict:
        directory = Path(directory)
        self.root.mkdir(parents=True, exist_ok=True)
        final = self.root / version
        if final.exists():
            raise RemoteError(f"{final} already exists")
        scratch = self.root / f".{version}.copying"
        shutil.rmtree(scratch, ignore_errors=True)
        shutil.copytree(directory, scratch)
        os.replace(scratch, final)          ## atomic rename
        return {"location": str(final),
                "bytes": sum(f.stat().st_size for f in _files(final)),
                "files": len(_files(final))}

    def pull(self, version: str, into: Path) -> dict:
        source = self.root / version
        if not (source / MANIFEST).exists():
            raise RemoteError(
                f"{source} is not a library directory (no {MANIFEST}). "
                f"Versions here: {self.list_versions() or 'none'}")
        into = Path(into)
        shutil.rmtree(into, ignore_errors=True)
        shutil.copytree(source, into)
        return {"source": str(source), "files": len(_files(into)),
                "bytes": sum(f.stat().st_size for f in _files(into))}


class S3Remote(Remote):
    ## An S3 prefix. Needs boto3; tests pass in a fake client.

    def __init__(self, bucket: str, prefix: str = "", client=None):
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        self.location = f"s3://{bucket}/{self.prefix}" if self.prefix else f"s3://{bucket}"
        self._client = client

    @property
    def client(self):
        if self._client is None:
            try:
                import boto3                       # noqa: PLC0415
            except ImportError as error:
                raise RemoteError(
                    "S3 needs boto3, which is not installed: `pip install boto3`. "
                    "Credentials come from the usual AWS chain (environment, "
                    "~/.aws/credentials, or an instance role) -- this code never "
                    "takes them as arguments."
                ) from error
            found = peptalk_credentials()
            if found:
                self._client = boto3.session.Session(**found).client("s3")
            else:
                self._client = boto3.client("s3")
        return self._client

    def storage_options(self) -> dict:
        ## Same credentials as client, in Lance's format.
        ## Otherwise Lance uses the standard AWS environment credentials.
        found = peptalk_credentials()
        if not found:
            region = os.environ.get("AWS_REGION")
            return {"region": region} if region else {}
        options = {
            "aws_access_key_id": found["aws_access_key_id"],
            "aws_secret_access_key": found["aws_secret_access_key"],
            "region": found["region_name"],
        }
        if found.get("aws_session_token"):
            options["aws_session_token"] = found["aws_session_token"]
        return options

    def uri(self, *parts: str) -> str:
        return f"s3://{self.bucket}/{self._key(*parts)}".rstrip("/")

    def _key(self, *parts: str) -> str:
        return "/".join([p for p in (self.prefix, *parts) if p])

    def _list(self, prefix: str) -> list[str]:
        keys, token = [], None
        while True:
            kwargs = {"Bucket": self.bucket, "Prefix": prefix}
            if token:
                kwargs["ContinuationToken"] = token
            page = self.client.list_objects_v2(**kwargs)
            keys += [item["Key"] for item in page.get("Contents", [])]
            token = page.get("NextContinuationToken")
            if not page.get("IsTruncated") or not token:
                return keys

    def list_versions(self) -> list[str]:
        ## Only versions with a _COMPLETE marker.
        base = self._key("")
        versions = []
        for key in self._list(base):
            tail = key[len(base):].lstrip("/") if base else key
            parts = tail.split("/")
            if len(parts) == 2 and parts[1] == COMPLETE:
                versions.append(parts[0])
        return sorted(versions)

    ## Small reads for serving straight from S3: pointer, manifest, marker.
    def read_json(self, *parts: str) -> dict | None:
        import botocore.exceptions                   # noqa: PLC0415
        try:
            body = self.client.get_object(
                Bucket=self.bucket, Key=self._key(*parts))["Body"].read()
        except botocore.exceptions.ClientError as error:
            code = error.response.get("Error", {}).get("Code", "")
            if code in ("NoSuchKey", "404", "NotFound"):
                return None
            raise RemoteError(f"{self.location}: {code or error}") from None
        try:
            import json                              # noqa: PLC0415
            return json.loads(body)
        except ValueError as error:
            raise RemoteError(
                f"{self.uri(*parts)} is not readable JSON: {error}") from None

    def write_json(self, data: dict, *parts: str) -> str:
        import json                                  # noqa: PLC0415
        key = self._key(*parts)
        self.client.put_object(Bucket=self.bucket, Key=key,
                               Body=(json.dumps(data, indent=2) + "\n").encode(),
                               ContentType="application/json")
        return self.uri(*parts)

    def is_complete(self, version: str) -> bool:
        import botocore.exceptions                   # noqa: PLC0415
        try:
            self.client.head_object(Bucket=self.bucket,
                                    Key=self._key(version, COMPLETE))
            return True
        except botocore.exceptions.ClientError:
            return False

    def fetch(self, version: str, relative: str, into: Path,
              max_bytes: int | None = None) -> int | None:
        ## Download one file of a version, or None if missing.
        ## max_bytes stops a multi-GB download at startup.
        import botocore.exceptions                   # noqa: PLC0415
        key = self._key(version, relative)
        try:
            head = self.client.head_object(Bucket=self.bucket, Key=key)
        except botocore.exceptions.ClientError:
            return None
        size = int(head["ContentLength"])
        if max_bytes is not None and size > max_bytes:
            raise RemoteError(
                f"{self.uri(version, relative)} is {size / 1e9:.2f} GB, over the "
                f"{max_bytes / 1e9:.2f} GB this mode will download. Pull the "
                f"version to local disk instead (`store pull`).")
        into = Path(into)
        into.parent.mkdir(parents=True, exist_ok=True)
        self.client.download_file(self.bucket, key, str(into))
        return size

    def read_pointer(self) -> dict | None:
        return self.read_json(POINTER)

    def push(self, directory: Path, version: str, *, progress=None,
             resume: bool = False) -> dict:
        ## Upload every file, marker last. progress runs after each file;
        ## resume skips objects already there at the same size.
        directory = Path(directory)
        if version in self.list_versions():
            raise RemoteError(f"{self.location}/{version} already exists")
        files = _files(directory)
        if not files:
            raise RemoteError(f"{directory} has no files to upload")
        sizes = {}
        if resume:
            base = self._key(version)
            for key in self._list(base + "/"):
                head = self.client.head_object(Bucket=self.bucket, Key=key)
                sizes[key] = int(head["ContentLength"])
        total = 0
        for done, path in enumerate(files, start=1):
            relative = path.relative_to(directory).as_posix()
            key = self._key(version, relative)
            size = path.stat().st_size
            if sizes.get(key) != size:
                self.client.upload_file(str(path), self.bucket, key)
            total += size
            if progress is not None:
                progress(done, len(files), total, relative)
        ## Marker last: the version is visible only after this.
        self.client.put_object(Bucket=self.bucket, Key=self._key(version, COMPLETE),
                               Body=b"complete\n")
        return {"location": f"{self.location}/{version}", "bytes": total,
                "files": len(files)}

    def pull(self, version: str, into: Path) -> dict:
        base = self._key(version)
        keys = self._list(base + "/")
        if not keys:
            raise RemoteError(
                f"nothing at {self.location}/{version}. "
                f"Versions there: {self.list_versions() or 'none'}")
        if f"{base}/{COMPLETE}" not in keys:
            raise RemoteError(
                f"{self.location}/{version} has no {COMPLETE} marker, so its "
                f"upload did not finish. Refusing to pull a partial library.")
        into = Path(into)
        shutil.rmtree(into, ignore_errors=True)
        into.mkdir(parents=True)
        for key in keys:
            relative = key[len(base) + 1:]
            if relative == COMPLETE:
                continue
            destination = into / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            self.client.download_file(self.bucket, key, str(destination))
        if not (into / MANIFEST).exists():
            raise RemoteError(f"{self.location}/{version} has no {MANIFEST}")
        return {"source": f"{self.location}/{version}", "files": len(_files(into)),
                "bytes": sum(f.stat().st_size for f in _files(into))}


def parse_remote(location: str, client=None) -> Remote:
    text = str(location)
    parsed = urlparse(text)
    if parsed.scheme in ("s3", "s3a"):
        if not parsed.netloc:
            raise RemoteError(f"{text} names no bucket")
        return S3Remote(parsed.netloc, parsed.path.lstrip("/"), client=client)
    if parsed.scheme in ("gs", "https", "http", "abfs", "abfss"):
        raise RemoteError(
            f"{parsed.scheme}:// is not supported yet. Supported: a local or "
            f"mounted path, or s3://bucket/prefix.")
    return FileRemote(Path(text))
