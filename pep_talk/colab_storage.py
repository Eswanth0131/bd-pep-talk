## Publish and verify training artifacts on the Colab Drive mount.

from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def identity(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_bytes())


def write_json(path, value, fence=lambda: None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    data = (canonical(value) + "\n").encode()
    try:
        tmp.write_bytes(data)
        if tmp.read_bytes() != data:
            raise OSError(f"JSON readback failed: {tmp}")
        fence()
        tmp.replace(path)
        if path.read_bytes() != data:
            raise OSError(f"Manifest readback failed: {path}")
    finally:
        tmp.unlink(missing_ok=True)


@contextmanager
def drive_lease(run, ttl=300, interval=20):
    ## Single writer with expiry after a disconnected runtime stops renewing.
    lock = run / ".writer"
    token = uuid.uuid4().hex
    lease = lock / token

    def last_write():
        try:
            files = list(lock.iterdir())
            return max(p.stat().st_mtime for p in (files or [lock]))
        except FileNotFoundError:
            return None

    while True:
        try:
            lock.mkdir()
            lease.touch(exist_ok=False)
            break
        except FileExistsError:
            previous = last_write()
            if previous is None:
                continue
            remaining = ttl - (time.time() - previous)
            if remaining > 0:
                ## Let a disconnected runtime's lease expire before retrying.
                print(f"Writer lease present. Checking again in {min(remaining, interval):.0f}s",
                      flush=True)
                time.sleep(max(1, min(remaining, interval)))
                updated = last_write()
                if updated is not None and updated > previous:
                    raise RuntimeError("Another runtime is renewing this run's writer lease")
                continue
            retired = lock.with_name(f".expired-{uuid.uuid4().hex}")
            try:
                lock.rename(retired)
            except FileNotFoundError:
                continue
            ## Remove only the expired directory moved by this contender.
            shutil.rmtree(retired)

    def fence():
        if not lease.is_file() or time.time() - lease.stat().st_mtime >= ttl:
            raise RuntimeError("Drive writer lease lost. Run All to reacquire it.")

    done = threading.Event()

    def refresh():
        while not done.wait(interval):
            try:
                fence()
                os.utime(lease)
            except (RuntimeError, OSError):
                return

    worker = threading.Thread(target=refresh, daemon=True)
    worker.start()
    try:
        yield fence
    finally:
        done.set()
        worker.join()
        if lease.is_file():
            lease.unlink()
            lock.rmdir()


class DriveStore:
    def __init__(self, root, fence):
        self.root = Path(root)
        self.fence = fence

    def path(self, ref):
        rel = Path(ref["path"])
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"Invalid published path: {rel}")
        return self.root / rel

    def valid(self, ref):
        try:
            p = self.path(ref)
            return p.stat().st_size == ref["bytes"] and digest(p) == ref["sha256"]
        except (FileNotFoundError, KeyError, ValueError):
            return False

    def publish(self, src, group, verify=None, *, name=None):
        ## Copy to an immutable name unless publishing a final public alias.
        self.fence()
        src = Path(src)
        dst = self.root / (name or f"objects/{group}/{uuid.uuid4().hex}-{src.name}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        ref = {"path": dst.relative_to(self.root).as_posix(),
               "bytes": src.stat().st_size, "sha256": digest(src)}
        dest = dst if name is None else dst.with_name(f".{uuid.uuid4().hex}-{dst.name}")
        try:
            shutil.copyfile(src, dest)
            if dest.stat().st_size != ref["bytes"] or digest(dest) != ref["sha256"]:
                raise OSError(f"Drive readback failed: {dest}")
            if verify is not None:
                verify(dest)
            self.fence()
            if name is not None:
                dest.replace(dst)
                if not self.valid(ref):
                    raise OSError(f"Final readback failed: {dst}")
        except BaseException:
            dest.unlink(missing_ok=True)
            raise
        return ref

    def put(self, name, value):
        write_json(self.root / name, value, self.fence)

    def get(self, name):
        try:
            return read_json(self.root / name)
        except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
            return None

    def referenced(self, name, key="files"):
        value = self.get(name)
        if value and all(self.valid(ref) for ref in value[key].values()):
            return value
        return None

    def prune(self, ref):
        self.fence()
        self.path(ref).unlink(missing_ok=True)
