## Validate uploads and run searches as background jobs with progress reporting.

from __future__ import annotations

import shutil
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import query as query_mod
from . import query_encoder as encoder_mod
from .library import Library
from .pipeline import rank_queries
from .query import ParsedUpload, UploadError

## Expire temporary uploads after this interval.
UPLOAD_TTL_SECONDS = 60 * 60

## How many uploads to keep around at once.
MAX_UPLOADS = 32

## Keep finished jobs long enough for clients to retrieve the result.
JOB_TTL_SECONDS = 60 * 60


@dataclass
class Job:

    id: str
    upload_id: str
    status: str = "queued"          ## queued | running | done | error
    stage: str = "waiting for a worker"
    progress: float = 0.0
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    result: dict | None = None
    error: dict | None = None
    ## Store query patches in memory for pose requests, not in the ranking JSON.
    patches: dict = field(default_factory=dict)
    library: Library | None = field(default=None, repr=False)

    def as_dict(self, with_result: bool = True) -> dict:
        out = {
            "job_id": self.id,
            "upload_id": self.upload_id,
            "status": self.status,
            "stage": self.stage,
            "progress": round(float(self.progress), 3),
            "queued_seconds": round((self.started_at or time.time()) - self.created_at, 2),
            "elapsed_seconds": round(
                (self.finished_at or time.time()) - (self.started_at or self.created_at), 2),
        }
        if self.error:
            out["error"] = self.error
        if with_result and self.result is not None:
            out["result"] = self.result
        return out


class UploadStore:

    def __init__(self, root: Path | None = None, workers: int = 1):
        self.root = Path(root) if root else Path(tempfile.mkdtemp(prefix="peptalk-uploads-"))
        self.root.mkdir(parents=True, exist_ok=True)
        self._uploads: dict[str, tuple[ParsedUpload, Path, float]] = {}
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=workers,
                                        thread_name_prefix="peptalk-upload")


    def save(self, data: bytes, filename: str) -> tuple[str, Path]:
        ## Save the file under a generated upload ID, not its supplied path.
        if len(data) > query_mod.MAX_UPLOAD_BYTES:
            raise UploadError("FILE_TOO_LARGE", f"{len(data) / 1e6:.1f} MB")
        if not data:
            raise UploadError("EMPTY_FILE", filename)
        upload_id = uuid.uuid4().hex[:12]
        suffix = _suffix_of(filename)
        directory = self.root / upload_id
        directory.mkdir(parents=True)
        path = directory / f"upload{suffix}"
        path.write_bytes(data)
        return upload_id, path

    def parse(self, data: bytes, filename: str) -> tuple[str, ParsedUpload]:
        self._evict()
        upload_id, path = self.save(data, filename)
        source_id = _source_id(filename, upload_id)
        try:
            parsed = query_mod.parse_upload(path, source_id, filename=filename)
        except UploadError:
            shutil.rmtree(path.parent, ignore_errors=True)
            raise
        with self._lock:
            self._uploads[upload_id] = (parsed, path, time.time())
        return upload_id, parsed

    def _entry(self, upload_id: str) -> tuple[ParsedUpload, Path, float]:
        with self._lock:
            entry = self._uploads.get(upload_id)
        if entry is None:
            raise KeyError(upload_id)
        return entry

    def get(self, upload_id: str) -> ParsedUpload:
        return self._entry(upload_id)[0]

    def file_for(self, upload_id: str) -> Path:
        return self._entry(upload_id)[1]

    def uploads(self) -> list[dict]:
        with self._lock:
            items = list(self._uploads.items())
        return [{"upload_id": uid, "source_id": parsed.source_id,
                 "filename": parsed.filename, "age_seconds": round(time.time() - at, 1)}
                for uid, (parsed, _, at) in items]


    def start(self, upload_id: str, library_source: Callable[[], Library],
              **options) -> Job:
        ## Queue a search over an upload. Returns at once.
        parsed = self.get(upload_id)
        job = Job(id=uuid.uuid4().hex[:12], upload_id=upload_id)
        with self._lock:
            self._jobs[job.id] = job
        self._pool.submit(self._run, job, parsed, library_source, options)
        return job

    def job(self, job_id: str) -> Job:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(job_id)
        return job

    def jobs(self) -> list[dict]:
        with self._lock:
            items = list(self._jobs.values())
        return [job.as_dict(with_result=False)
                for job in sorted(items, key=lambda j: -j.created_at)]

    def _run(self, job: Job, parsed: ParsedUpload,
             library_source: Callable[[], Library], options: dict) -> None:
        job.status, job.started_at = "running", time.time()

        def progress(stage: str, fraction: float) -> None:
            job.stage, job.progress = stage, float(fraction)

        try:
            job.library = library_source()
            job.result = search_upload(job.library, parsed,
                                       progress=progress,
                                       keep_patches=job.patches, **options)
            job.status, job.stage, job.progress = "done", "done", 1.0
        except UploadError as error:
            job.status, job.stage = "error", "rejected"
            job.error = error.as_dict()
        except encoder_mod.QueryEncoderError as error:
            job.status, job.stage = "error", "no usable encoder"
            job.error = {"code": "NO_QUERY_ENCODER", "reason": str(error),
                         "detail": ""}
        except Exception as error:                 # noqa: BLE001
            job.status, job.stage = "error", "failed"
            job.error = {"code": type(error).__name__, "reason": str(error),
                         "detail": ""}
        finally:
            job.finished_at = time.time()
            self._evict()


    def _evict(self) -> None:
        now = time.time()
        with self._lock:
            stale = [uid for uid, (_, _, at) in self._uploads.items()
                     if now - at > UPLOAD_TTL_SECONDS]
            if len(self._uploads) - len(stale) > MAX_UPLOADS:
                oldest = sorted(self._uploads.items(), key=lambda kv: kv[1][2])
                stale += [uid for uid, _ in
                          oldest[:len(self._uploads) - len(stale) - MAX_UPLOADS]]
            paths = [self._uploads.pop(uid)[1] for uid in set(stale)
                     if uid in self._uploads]
            for job_id, job in list(self._jobs.items()):
                if job.finished_at and now - job.finished_at > JOB_TTL_SECONDS:
                    self._jobs.pop(job_id, None)
        for path in paths:
            shutil.rmtree(path.parent, ignore_errors=True)

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
        shutil.rmtree(self.root, ignore_errors=True)


def search_upload(library: Library, parsed: ParsedUpload,
                  chains: list[str] | None = None,
                  k: int = 8, rerank: bool = True,
                  max_patches: int = query_mod.DEFAULT_MAX_PATCHES,
                  spacing: float = query_mod.QUERY_CENTER_SPACING,
                  strategy: str = "buriedness",
                  checkpoint: Path | None = None,
                  progress: Callable[[str, float], None] | None = None,
                  keep_patches: dict | None = None) -> dict:
    started = time.perf_counter()
    if progress:
        progress("checking the query encoder", 0.0)
    encoder = encoder_mod.for_library(library, checkpoint=checkpoint)

    surface_cfg, patch_cfg, provenance = query_mod.configs_from_library(library)
    queries, stats = query_mod.target_patches(
        parsed, chains=chains, surface_config=surface_cfg,
        patch_config=patch_cfg, max_patches=max_patches, spacing=spacing,
        strategy=strategy,
        progress=(lambda stage, f: progress(stage, 0.05 + 0.45 * f)) if progress else None)
    extract_seconds = time.perf_counter() - started

    if progress:
        progress(f"embedding {len(queries)} patches", 0.5)
    embed_started = time.perf_counter()
    vectors = encoder.embed_many(queries)
    embed_seconds = time.perf_counter() - embed_started

    search_started = time.perf_counter()
    result = rank_queries(
        library, queries, k=k, rerank=rerank, vectors=vectors,
        progress=(lambda stage, f: progress(stage, 0.55 + 0.45 * f)) if progress else None)
    search_seconds = time.perf_counter() - search_started

    ## Include patch locations so the UI can group results by site.
    if keep_patches is not None:
        keep_patches.update({patch.patch_id: patch for patch in queries})

    sites = {patch.patch_id: query_mod.patch_site(patch) for patch in queries}
    for item in result["queries"]:
        item["site"] = sites.get(item["patch_id"])

    result["target_id"] = parsed.source_id
    result["upload"] = parsed.as_dict()
    result["query_extraction"] = {**stats, "config_provenance": provenance}
    result["query_encoder"] = encoder.info()
    result["timings_seconds"] = {
        "extract": round(extract_seconds, 2),
        "embed": round(embed_seconds, 2),
        "search_and_rerank": round(search_seconds, 2),
        "total": round(time.perf_counter() - started, 2),
    }
    ## The untrained descriptor is a baseline and scored below chance on the 4-pair sample.
    result["interpretation"] = (
        "Ranked by a trained encoder." if encoder.trained else
        "Ranked by the untrained geometric descriptor, which is a baseline, "
        "not a prediction. The ordering is not evidence that a fragment binds.")
    return result


def _suffix_of(filename: str) -> str:
    name = (filename or "").lower()
    for suffix in sorted(query_mod.ALLOWED_SUFFIXES, key=len, reverse=True):
        if name.endswith(suffix):
            return suffix
    return Path(name).suffix or ".pdb"


def _source_id(filename: str, upload_id: str) -> str:
    ## A short label for the upload, from the filename, kept to safe characters.
    stem = Path(filename or "").name.split(".")[0]
    safe = "".join(c for c in stem if c.isalnum() or c in "-_")[:24]
    return safe.upper() or f"UPLOAD{upload_id[:6].upper()}"
