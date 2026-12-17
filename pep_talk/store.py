## Versioned library storage and promotion, locally or on S3.

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .library import (Library, build as build_library, open_library,
                      open_remote_library)
from .patchdata import SCHEMA_VERSION
from .remotes import POINTER as REMOTE_POINTER, RemoteError, parse_remote

POINTER = "current.json"
VERSIONS = "versions"
STAGING = "staging"

## Supported embedding contracts: geom-ring-v1 (untrained) and embed-v1 (checkpoint).
SUPPORTED_EMBEDDINGS = ("embed-v1", "geom-ring-v1")


class StoreError(RuntimeError):
    pass


def _utc_stamp() -> str:
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


def version_name(embedding_version: str, dimension: int, stamp: str | None = None) -> str:
    safe = "".join(c if c.isalnum() or c in "-._" else "-" for c in embedding_version)
    return f"v{stamp or _utc_stamp()}-{safe}-{int(dimension)}d"


@dataclass(frozen=True)
class Pointer:
    version: str
    promoted_at: str
    note: str = ""

    @classmethod
    def read(cls, root: Path) -> "Pointer":
        path = Path(root) / POINTER
        if not path.exists():
            raise StoreError(
                f"No library is promoted in {root}: {POINTER} is missing. "
                f"Build one with `python -m pep_talk.store build <patches> {root}` "
                f"and promote it with `python -m pep_talk.store promote {root} <version>`."
            )
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError as error:
            raise StoreError(f"{path} is not readable JSON: {error}") from None
        if not data.get("version"):
            raise StoreError(f"{path} names no version")
        return cls(version=str(data["version"]),
                   promoted_at=str(data.get("promoted_at", "")),
                   note=str(data.get("note", "")))

    def write(self, root: Path) -> None:
        ## Replace the pointer in one step, so no reader ever sees it empty.
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        final = root / POINTER
        temp = root / f".{POINTER}.{os.getpid()}.tmp"
        temp.write_text(json.dumps({
            "version": self.version,
            "promoted_at": self.promoted_at,
            "note": self.note,
        }, indent=2) + "\n")
        os.replace(temp, final)


def versions_dir(root: Path) -> Path:
    return Path(root) / VERSIONS


def list_versions(root: Path) -> list[str]:
    directory = versions_dir(root)
    if not directory.exists():
        return []
    return sorted(p.name for p in directory.iterdir()
                  if p.is_dir() and (p / "manifest.json").exists())


def version_path(root: Path, version: str) -> Path:
    path = versions_dir(root) / version
    if not path.is_dir():
        known = list_versions(root)
        raise StoreError(f"No version {version!r} in {root}. Present: {known or 'none'}")
    return path


def _current_version(root: Path) -> str | None:
    try:
        return Pointer.read(root).version
    except StoreError:
        return None


def resolve(root: Path) -> Path:
    return version_path(Path(root), Pointer.read(root).version)


def build(source: Path, root: Path, embeddings: Path | None = None,
          version: str | None = None, promote: bool = False) -> dict:
    ## Build a new version into `root`, without disturbing the live one.
    source, root = Path(source), Path(root)
    staging = root / STAGING
    staging.mkdir(parents=True, exist_ok=True)
    versions_dir(root).mkdir(parents=True, exist_ok=True)

    ## Build in a temporary directory, then name it from the manifest.
    scratch = staging / f"build-{os.getpid()}-{_utc_stamp()}.partial"
    if scratch.exists():
        shutil.rmtree(scratch)
    try:
        manifest = build_library(source, scratch, embeddings=embeddings)
        name = version or version_name(manifest["embedding_version"],
                                       manifest["dimension"])
        final = versions_dir(root) / name
        if final.exists():
            raise StoreError(f"version {name!r} already exists in {root}")
        os.replace(scratch, final)
    finally:
        if scratch.exists():
            shutil.rmtree(scratch, ignore_errors=True)

    manifest = dict(manifest, version=name, path=str(final))
    (final / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if promote:
        report = verify(root, name)
        Pointer(version=name, promoted_at=_utc_stamp(),
                note="promoted by build --promote").write(root)
        manifest["verified"] = report
    return manifest


def check_manifest(manifest: dict) -> list[str]:
    ## Contract problems that make a library unservable. Empty list = servable.
    problems = []
    schema = manifest.get("patch_schema_version")
    if schema != SCHEMA_VERSION:
        problems.append(
            f"patch schema is {schema!r}, this build reads {SCHEMA_VERSION!r}")
    embedding = manifest.get("embedding_version")
    if embedding not in SUPPORTED_EMBEDDINGS:
        problems.append(
            f"embedding contract {embedding!r} is not one of "
            f"{list(SUPPORTED_EMBEDDINGS)}; the query side could not reproduce "
            f"these vectors")
    dimension = manifest.get("dimension")
    if not isinstance(dimension, int) or dimension <= 0:
        problems.append(f"dimension {dimension!r} is not a positive integer")
    if not manifest.get("library_rows"):
        problems.append("the library has no indexed rows")
    if manifest.get("normalised") is not True and manifest.get("metric") == "l2":
        problems.append("vectors are not unit length but the metric is l2, so "
                        "l2 ranking will not match cosine")
    return problems


def verify(root: Path, version: str | None = None, k: int = 5) -> dict:
    root = Path(root)
    version = version or Pointer.read(root).version
    path = version_path(root, version)
    problems, manifest = [], {}
    try:
        manifest = json.loads((path / "manifest.json").read_text())
        problems += check_manifest(manifest)
    except (OSError, json.JSONDecodeError) as error:
        problems.append(f"manifest unreadable: {error}")

    queried, hits = None, 0
    if not problems:
        more, queried, hits = query_check(lambda: open_library(path), manifest, k)
        problems += more

    if problems:
        raise StoreError(f"version {version!r} in {root} is not servable:\n  - "
                         + "\n  - ".join(problems))
    return _verify_report(version, manifest, queried, hits)


def query_check(open_it, manifest: dict, k: int = 5):
    ## Open a library and run a real query through it. Shared by both stores.
    problems: list[str] = []
    queried, hits = None, 0
    try:
        library = open_it()
        rows = library.rows()
        if rows != manifest.get("library_rows"):
            problems.append(f"LanceDB holds {rows} rows, the manifest says "
                            f"{manifest.get('library_rows')}")
        if library.catalog:
            ## Check that an indexed vector retrieves its own row; catalog libraries have no saved queries.
            sample = library.table.search().select(["id", "vector"]).limit(1).to_list()
            if not sample:
                problems.append("the table is empty, so nothing can be searched")
            else:
                queried = f"row {sample[0]['id']}"
                results = library.search_vector(
                    np.asarray(sample[0]["vector"], dtype=np.float32), k=k)
                hits = len(results)
                if hits == 0:
                    problems.append("a real query returned no hits")
                elif results[0].id != int(sample[0]["id"]):
                    problems.append(
                        f"row {sample[0]['id']} did not retrieve itself "
                        f"(got {results[0].id} at distance "
                        f"{results[0].distance:.4f}); the index and the "
                        f"table disagree")
        elif not library.query_patches:
            problems.append("no query-side patches, so nothing can be searched")
        else:
            queried = library.query_patches[0]
            hits = len(library.search(queried, k=k))
            if hits == 0:
                problems.append("a real query returned no hits")
    except Exception as error:   # noqa: BLE001 - report every problem, don't crash
        problems.append(f"{type(error).__name__}: {error}")
    return problems, queried, hits


def _verify_report(version: str, manifest: dict, queried, hits: int) -> dict:
    return {
        "version": version,
        "rows": manifest.get("library_rows"),
        "embedding_version": manifest.get("embedding_version"),
        "embedding_source": manifest.get("embedding_source"),
        "dimension": manifest.get("dimension"),
        "index_type": manifest.get("index_type") or "exact scan",
        ## a RealPatch on the patch-list route, a row label on the catalog one
        "test_query_patch": (queried if isinstance(queried, str)
                             else queried.patch_id if queried is not None else None),
        "test_query_hits": hits,
        "verified_at": _utc_stamp(),
    }


def promote(root: Path, version: str, note: str = "") -> dict:
    ## Make `version` live, after verifying it. The pointer swap is one rename.
    root = Path(root)
    report = verify(root, version)
    previous = _current_version(root)
    Pointer(version=version, promoted_at=_utc_stamp(), note=note).write(root)
    report["promoted"] = version
    report["previous"] = previous
    return report


def _version_summary(manifest: dict, live: bool) -> dict:
    return {
        "rows": manifest.get("library_rows"),
        "embedding_version": manifest.get("embedding_version"),
        "dimension": manifest.get("dimension"),
        "index_type": manifest.get("index_type") or "exact scan",
        "built_at": manifest.get("built_at"),
        "live": live,
    }


def status(root: Path) -> dict:
    root = Path(root)
    versions = list_versions(root)
    current, error = None, None
    try:
        current = Pointer.read(root).version
    except StoreError as e:
        error = str(e)
    rows = {}
    for name in versions:
        try:
            m = json.loads((versions_dir(root) / name / "manifest.json").read_text())
            rows[name] = _version_summary(m, name == current)
            rows[name]["embedding_source"] = m.get("embedding_source")
        except (OSError, json.JSONDecodeError) as e:
            rows[name] = {"error": str(e)}
    return {"root": str(root), "current": current, "pointer_error": error,
            "versions": rows}


def push(root: Path, version: str, destination: str, client=None) -> dict:
    source = version_path(Path(root), version)
    remote = parse_remote(destination, client=client)
    try:
        report = remote.push(source, version)
    except RemoteError as error:
        raise StoreError(str(error)) from None
    return {"version": version, "remote": remote.location, **report}


def pull(location: str, version: str, root: Path, promote_after: bool = False,
         client=None) -> dict:
    root = Path(root)
    remote = parse_remote(location, client=client)
    final = versions_dir(root) / version
    if final.exists():
        raise StoreError(f"version {version!r} is already in {root}")
    versions_dir(root).mkdir(parents=True, exist_ok=True)
    (root / STAGING).mkdir(parents=True, exist_ok=True)
    scratch = root / STAGING / f"{version}.pulling"
    try:
        report = remote.pull(version, scratch)
    except RemoteError as error:
        shutil.rmtree(scratch, ignore_errors=True)
        raise StoreError(str(error)) from None
    os.replace(scratch, final)
    out = {"version": version, "remote": remote.location, "path": str(final),
           **report, "verified": verify(root, version)}
    if promote_after:
        out["promoted"] = promote(root, version, note=f"pulled from {remote.location}")
    return out


def export(root: Path, version: str, destination: Path) -> dict:
    report = push(root, version, str(destination))
    return {"version": version, "path": report["location"],
            "bytes": report["bytes"]}


def import_version(source: Path, root: Path, verify_after: bool = True) -> dict:
    source = Path(source)
    if not (source / "manifest.json").exists():
        raise StoreError(f"{source} is not a library directory (no manifest.json)")
    report = pull(str(source.parent), source.name, root)
    if not verify_after:
        report.pop("verified", None)
    return report


def gc(root: Path, keep: int = 2) -> list[str]:
    ## Delete old versions, never the live one and never the newest `keep`.
    root = Path(root)
    current = _current_version(root)
    versions = list_versions(root)
    survivors = set(versions[-keep:]) | ({current} if current else set())
    removed = []
    for name in versions:
        if name in survivors:
            continue
        shutil.rmtree(versions_dir(root) / name, ignore_errors=True)
        removed.append(name)
    shutil.rmtree(root / STAGING, ignore_errors=True)
    return removed


class _Handle:
    ## State and swap logic shared by the local and remote handles.

    def __init__(self, verify_on_load: bool):
        self.verify_on_load = verify_on_load
        self._library: Library | None = None
        self._version: str | None = None
        self._swaps = 0
        self.last_error: str | None = None
        self.last_error_at: str | None = None
        self.loaded_at: str | None = None

    @property
    def version(self) -> str | None:
        return self._version

    @property
    def swaps(self) -> int:
        return self._swaps

    def _note_error(self, error: Exception) -> None:
        self.last_error = f"{type(error).__name__}: {error}"
        self.last_error_at = _utc_stamp()

    def _swap_to(self, version: str, candidate: Library) -> None:
        problems = check_manifest(candidate.manifest)
        if problems:
            raise StoreError("; ".join(problems))
        ## Rebind only after validation so readers never see a partial swap.
        previous, self._library = self._library, candidate
        self._version = version
        self.loaded_at = _utc_stamp()
        if previous is not None:
            self._swaps += 1


class LibraryHandle(_Handle):

    def __init__(self, root: Path, verify_on_load: bool = True):
        super().__init__(verify_on_load)
        self.root = Path(root)
        self._signature: tuple | None = None

    def _pointer_signature(self) -> tuple | None:
        try:
            st = (self.root / POINTER).stat()
        except OSError:
            return None
        return (st.st_mtime_ns, st.st_size, getattr(st, "st_ino", 0))

    def library(self) -> Library:
        ## The live library, swapping to a newly promoted version if there is one.
        signature = self._pointer_signature()
        if self._library is not None and signature == self._signature:
            return self._library
        try:
            pointer = Pointer.read(self.root)
            if pointer.version != self._version:
                if self.verify_on_load:
                    verify(self.root, pointer.version)
                self._swap_to(pointer.version, open_library(
                    version_path(self.root, pointer.version)))
            self._signature = signature
            self.last_error = self.last_error_at = None
        except Exception as error:                   # noqa: BLE001
            self._note_error(error)
            ## Keep serving the previous library if promotion fails.
            self._signature = signature
            if self._library is None:
                raise
        return self._library

    def info(self) -> dict:
        return {
            "store_root": str(self.root),
            "live_version": self._version,
            "loaded_at": self.loaded_at,
            "swaps_since_start": self._swaps,
            "available_versions": list_versions(self.root),
            "last_error": self.last_error,
            "last_error_at": self.last_error_at,
        }


## Remote stores use the same completion marker, manifest and promotion checks.

## Schemes that mean "search it where it is" rather than "a directory".
REMOTE_SCHEMES = ("s3", "s3a")


def is_remote_location(location) -> bool:
    return str(location).split("://", 1)[0].lower() in REMOTE_SCHEMES \
        if "://" in str(location) else False


def remote_live_version(remote) -> tuple[str, str]:
    pointer = remote.read_pointer()
    if pointer and pointer.get("version"):
        return str(pointer["version"]), "pointer"
    versions = remote.list_versions()
    if not versions:
        raise StoreError(
            f"{remote.location} holds no complete library version. "
            f"Push one with `store push <root> <version> {remote.location}`.")
    return versions[-1], "newest complete version (no current.json)"


def verify_remote(location: str, version: str | None = None, k: int = 5,
                  client=None, cache: Path | None = None) -> dict:
    ## Verify a version on an object store, without downloading its vectors.
    remote = parse_remote(location, client=client)
    source = "given"
    if version is None:
        version, source = remote_live_version(remote)
    problems: list[str] = []
    manifest = remote.read_json(version, "manifest.json") or {}
    if not manifest:
        problems.append(f"no manifest.json at {remote.location}/{version}")
    else:
        problems += check_manifest(manifest)
    queried, hits = None, 0
    if not problems:
        with tempfile.TemporaryDirectory(prefix="peptalk-verify-") as scratch:
            more, queried, hits = query_check(
                lambda: open_remote_library(remote, version,
                                            cache=cache or Path(scratch)),
                manifest, k)
        problems += more
    if problems:
        raise StoreError(f"version {version!r} at {remote.location} is not "
                         f"servable:\n  - " + "\n  - ".join(problems))
    report = _verify_report(version, manifest, queried, hits)
    report["remote"] = remote.location
    report["version_source"] = source
    return report


def promote_remote(location: str, version: str, note: str = "",
                   client=None) -> dict:
    ## Write the pointer object on a remote prefix, after verifying it.
    remote = parse_remote(location, client=client)
    if not hasattr(remote, "write_json"):
        raise StoreError(f"{remote.location} is a directory, not an object "
                         f"store; use `promote` instead.")
    report = verify_remote(location, version, client=client)
    previous = (remote.read_pointer() or {}).get("version")
    remote.write_json({"version": version, "promoted_at": _utc_stamp(),
                       "note": note}, REMOTE_POINTER)
    report["promoted"] = version
    report["previous"] = previous
    return report


def remote_status(location: str, client=None) -> dict:
    remote = parse_remote(location, client=client)
    versions = remote.list_versions()
    live, source, error = None, None, None
    try:
        live, source = remote_live_version(remote)
    except StoreError as e:
        error = str(e)
    rows = {}
    for name in versions:
        manifest = remote.read_json(name, "manifest.json") or {}
        rows[name] = _version_summary(manifest, name == live)
        rows[name]["catalog_version"] = manifest.get("catalog_version")
    return {"remote": remote.location, "current": live, "pointer": source,
            "pointer_error": error, "versions": rows}


class RemoteLibraryHandle(_Handle):

    ## Poll the remote pointer at intervals instead of on every request.
    DEFAULT_TTL = 15.0

    def __init__(self, location: str, verify_on_load: bool = True,
                 ttl: float | None = None, client=None, cache: Path | None = None):
        ## Cache legacy sidecars in a scratch directory; catalogs need no sidecars.
        super().__init__(verify_on_load)
        self.location = str(location)
        self.remote = parse_remote(self.location, client=client)
        self.ttl = self.DEFAULT_TTL if ttl is None else float(ttl)
        self.cache = Path(cache) if cache is not None else Path(
            tempfile.mkdtemp(prefix="peptalk-remote-"))
        self._version_source: str | None = None
        self._checked_at = 0.0

    @property
    def root(self):
        return self.location

    def library(self) -> Library:
        now = time.monotonic()
        if self._library is not None and (now - self._checked_at) < self.ttl:
            return self._library
        try:
            version, source = remote_live_version(self.remote)
            if version != self._version:
                if self.verify_on_load:
                    verify_remote(self.location, version,
                                  client=getattr(self.remote, "_client", None))
                self._swap_to(version, open_remote_library(
                    self.remote, version, cache=self.cache))
                self._version_source = source
            self._checked_at = now
            self.last_error = self.last_error_at = None
        except Exception as error:                   # noqa: BLE001
            self._note_error(error)
            self._checked_at = now
            if self._library is None:
                raise
        return self._library

    def info(self) -> dict:
        return {
            "mode": "object store, searched in place",
            "store_root": self.location,
            "live_version": self._version,
            "live_version_from": self._version_source,
            "pointer_ttl_seconds": self.ttl,
            "loaded_at": self.loaded_at,
            "swaps_since_start": self._swaps,
            "available_versions": self.remote.list_versions(),
            "search_workers": (self._library.search_workers
                               if self._library is not None else None),
            "last_error": self.last_error,
            "last_error_at": self.last_error_at,
        }


def open_handle(location, verify_on_load: bool = True):
    if is_remote_location(location):
        return RemoteLibraryHandle(str(location), verify_on_load=verify_on_load)
    return LibraryHandle(Path(location), verify_on_load=verify_on_load)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Versioned patch-library store: build, verify, promote")
    sub = parser.add_subparsers(dest="command", required=True)

    b = sub.add_parser("build", help="build a new version; does not go live")
    b.add_argument("source", type=Path, help="a patch-v1 Parquet file")
    b.add_argument("root", type=Path, help="the store directory")
    b.add_argument("--embeddings", type=Path, default=None,
                   help="an embed-v1 Parquet from a frozen checkpoint")
    b.add_argument("--version", default=None, help="override the version name")
    b.add_argument("--promote", action="store_true",
                   help="verify and promote in the same step")

    v = sub.add_parser("verify", help="check a version is servable")
    v.add_argument("root", type=Path)
    v.add_argument("version", nargs="?", default=None, help="default: the live one")

    p = sub.add_parser("promote", help="point the site at a version")
    p.add_argument("root", type=Path)
    p.add_argument("version")
    p.add_argument("--note", default="")

    s = sub.add_parser("status", help="what is in the store and what is live")
    s.add_argument("root", type=Path)

    e = sub.add_parser("export", help="copy a version out, e.g. to Google Drive")
    e.add_argument("root", type=Path)
    e.add_argument("version")
    e.add_argument("destination", type=Path)

    i = sub.add_parser("import", help="copy a version in, e.g. from Google Drive")
    i.add_argument("source", type=Path, help="a library directory")
    i.add_argument("root", type=Path)

    ps = sub.add_parser("push", help="send a version to its durable home "
                                     "(a folder, a Drive mount, or s3://bucket/prefix)")
    ps.add_argument("root", type=Path)
    ps.add_argument("version")
    ps.add_argument("destination", help="a path or s3://bucket/prefix")
    ps.add_argument("--promote", action="store_true",
                    help="also point the remote at it (writes current.json there, "
                         "after verifying the uploaded copy)")

    pl = sub.add_parser("pull", help="bring a version down and verify it")
    pl.add_argument("location", help="a path or s3://bucket/prefix")
    pl.add_argument("version")
    pl.add_argument("root", type=Path)
    pl.add_argument("--promote", action="store_true",
                    help="make it live once it verifies")

    rs = sub.add_parser("remote-status",
                        help="what an s3:// prefix holds and which version is live")
    rs.add_argument("location", help="s3://bucket/prefix")

    rv = sub.add_parser("remote-verify",
                        help="verify a version where it lies, without downloading it")
    rv.add_argument("location", help="s3://bucket/prefix")
    rv.add_argument("version", nargs="?", default=None, help="default: the live one")

    rp = sub.add_parser("remote-promote",
                        help="point an s3:// prefix at a version, after verifying it")
    rp.add_argument("location", help="s3://bucket/prefix")
    rp.add_argument("version")
    rp.add_argument("--note", default="")

    g = sub.add_parser("gc", help="delete old versions")
    g.add_argument("root", type=Path)
    g.add_argument("--keep", type=int, default=2)

    args = parser.parse_args(argv)
    commands = {
        "build": lambda: build(args.source, args.root, embeddings=args.embeddings,
                               version=args.version, promote=args.promote),
        "verify": lambda: verify(args.root, args.version),
        "promote": lambda: promote(args.root, args.version, note=args.note),
        "status": lambda: status(args.root),
        "export": lambda: export(args.root, args.version, args.destination),
        "import": lambda: import_version(args.source, args.root),
        "push": lambda: _push_command(args),
        "remote-status": lambda: remote_status(args.location),
        "remote-verify": lambda: verify_remote(args.location, args.version),
        "remote-promote": lambda: promote_remote(args.location, args.version,
                                                 note=args.note),
        "pull": lambda: pull(args.location, args.version, args.root,
                             promote_after=args.promote),
        "gc": lambda: {"removed": gc(args.root, keep=args.keep)},
    }
    print(json.dumps(commands[args.command](), indent=2))


def _push_command(args) -> dict:
    report = push(args.root, args.version, args.destination)
    if args.promote:
        report["promoted_remote"] = promote_remote(
            args.destination, args.version, note="promoted by push --promote")
    return report

if __name__ == "__main__":
    main()
