## FastAPI endpoints for target retrieval, uploads and library status.
## PEP_TALK_STORE takes precedence over PEP_TALK_LIBRARY.

from contextlib import asynccontextmanager
import gzip
from os import environ
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from .library import Library, LibraryError, open_library
from .patchdata import PatchSchemaError, read_patches
from .pipeline import rank_queries, run_query
from .query import DEFAULT_MAX_PATCHES, QUERY_CENTER_SPACING, UploadError
from .query_encoder import QueryEncoderError, for_library
from .store import StoreError, is_remote_location, open_handle
from .upload import UploadStore

## Fixed library path; build it with python -m pep_talk.library build.
LIBRARY_PATH = Path(environ.get("PEP_TALK_LIBRARY", ".library"))

## A versioned store: a directory, or an `s3://bucket/prefix` searched in
## place. Build and promote with `python -m pep_talk.store`.
STORE_LOCATION = environ.get("PEP_TALK_STORE") or None
STORE_PATH = (None if STORE_LOCATION is None or is_remote_location(STORE_LOCATION)
              else Path(STORE_LOCATION))


class StaticHandle:

    def __init__(self, path: Path):
        self.root = Path(path)
        self._library = open_library(self.root)
        self.last_error = None

    def library(self) -> Library:
        return self._library

    @property
    def version(self):
        return None

    def info(self) -> dict:
        return {
            "mode": "pinned library directory",
            "library_path": str(self.root),
            "hot_swap": False,
            "note": "set PEP_TALK_STORE to a versioned store to swap without a restart",
        }


def store_location():
    ## The store to serve, local path or remote URI. Local wins if both are set.
    if STORE_PATH is not None:
        return STORE_PATH
    if STORE_LOCATION is not None and is_remote_location(STORE_LOCATION):
        return STORE_LOCATION
    return None


def make_handle():
    location = store_location()
    if location is not None:
        handle = open_handle(location)
        handle.library()          ## fail fast at startup if nothing is promoted
        return handle
    return StaticHandle(LIBRARY_PATH)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.handle = make_handle()
    app.state.uploads = UploadStore()
    try:
        yield
    finally:
        app.state.uploads.close()


app = FastAPI(title="Pep Talk", lifespan=lifespan)


def handle(request: Request):
    return request.app.state.handle


def library(request: Request) -> Library:
    ## The live library. Raises 503 rather than serving something incompatible.
    try:
        return handle(request).library()
    except (StoreError, LibraryError) as error:
        raise HTTPException(503, str(error)) from None


@app.get("/health")
def health(request: Request):
    store = handle(request)
    try:
        live = store.library()
    except (StoreError, LibraryError) as error:
        return {"status": "unavailable", "error": str(error), "store": store.info()}
    info = store.info()
    return {
        "status": "ready" if not info.get("last_error") else "ready (stale)",
        "synthetic": False,
        "rows": live.rows(),
        "library_path": live.location,
        "embedding_version": live.embedding_version,
        "embedding_source": live.embedding_source,
        "trained": live.trained,
        "library_source": live.library_source,
        "placeholder": live.placeholder,
        "dimension": live.dimension,
        "store": info,
        "manifest": live.manifest,
    }


@app.post("/reload", description=(
    'Re-read the pointer now instead of on the next request.\n'
    '\n'
    'The handle notices a promote on its own, so this is a convenience for a\n'
    'deploy script that wants the swap to have happened before it reports\n'
    'success -- and a place for the error to surface if the new version is bad.'
))
def reload(request: Request):
    ## Re-read the pointer now instead of on the next request.
    store = handle(request)
    before = store.version
    live = library(request)
    return {
        "previous_version": before,
        "live_version": store.version,
        "swapped": before != store.version,
        "rows": live.rows(),
        "embedding_version": live.embedding_version,
        "last_error": store.info().get("last_error"),
    }


def demo_patches(store: Library):
    ## Demo Parquet supplies only query patches; all candidates come from the live index.
    if not store.catalog:
        return store.query_patches
    path = Path(environ.get("PEP_TALK_DEMO_PATCHES",
                            str(Path(__file__).resolve().parents[1] / "data/sample_100.parquet")))
    if not path.is_file():
        return []
    try:
        patches = read_patches(path)
    except (OSError, PatchSchemaError) as error:
        raise HTTPException(503, f"Cannot load demo query patches: {error}") from None
    n_points = store.manifest.get("n_points")
    return [patch for patch in patches if patch.side == "target"
            and (n_points is None or patch.point_xyz.shape[0] == int(n_points))]


def demo_targets(store: Library) -> list[dict]:
    if not store.catalog:
        return store.targets()
    groups = {}
    for patch in demo_patches(store):
        groups.setdefault(patch.source_id, []).append(patch)
    return [
        {"id": source_id,
         "name": f"{source_id} chain {'/'.join(sorted({p.chain_id for p in group}))}",
         "query_patches": len(group)}
        for source_id, group in sorted(groups.items())
    ]


@app.get("/targets")
def targets(request: Request):
    store = library(request)
    return {
        "synthetic": False,
        "embedding_version": store.embedding_version,
        "embedding_source": store.embedding_source,
        "trained": store.trained,
        "dimension": store.dimension,
        "library_rows": store.rows(),
        "library_source": store.library_source,
        "placeholder": store.placeholder,
        "library_location": store.location,
        "index_type": store.manifest["index_type"] or "exact scan",
        "targets": demo_targets(store),
    }


@app.get("/targets/{target_id}/demo")
def demo(request: Request, target_id: str, k: int = Query(8, ge=1, le=30),
         rerank: bool = Query(True)):
    store = library(request)
    try:
        if not store.catalog:
            return run_query(store, target_id, k=k, rerank=rerank)
        queries = [patch for patch in demo_patches(store) if patch.source_id == target_id]
        if not queries:
            raise KeyError(target_id)
        encoder = for_library(store)
        result = rank_queries(store, queries, k=k, rerank=rerank,
                              vectors=encoder.embed_many(queries))
        result["target_id"] = target_id
        result["query_encoder"] = encoder.info()
        return result
    except KeyError:
        raise HTTPException(404, f"No query patches for target {target_id!r}") from None
    except (LibraryError, QueryEncoderError) as error:
        raise HTTPException(503, str(error)) from None


class SearchRequest(BaseModel):

    chains: list[str] | None = Field(
        default=None,
        description="Chains to treat as the target surface. Defaults to every "
                    "chain that is not peptide-sized; all selected chains go "
                    "into one surface.")
    k: int = Field(default=8, ge=1, le=50,
                   description="Fragments to return per target patch")
    max_patches: int = Field(default=DEFAULT_MAX_PATCHES, ge=1, le=2048,
                             description="Query patches to search with")
    spacing: float = Field(default=QUERY_CENTER_SPACING, ge=1.0, le=20.0,
                           description="Minimum distance between patch centres, A")
    strategy: str = Field(default="buriedness",
                          pattern="^(buriedness|uniform)$",
                          description="How patch centres are ranked")
    rerank: bool = True


def uploads(request: Request) -> UploadStore:
    return request.app.state.uploads


@app.post("/upload", description=(
    'Parse an uploaded structure and describe it. Nothing is searched yet.\n'
    '\n'
    'Synchronous because parsing is fast and because this is where a file is\n'
    'refused: the reason code comes straight from the ingestion parser, so a\n'
    'user is told it was the resolution, or the lack of a polymer chain, rather\n'
    'than that something went wrong.'
))
async def upload(request: Request, file: UploadFile = File(...)):
    data = await file.read()
    try:
        upload_id, parsed = uploads(request).parse(data, file.filename or "upload.pdb")
    except UploadError as error:
        raise HTTPException(400, error.as_dict()) from None

    ## Check encoder compatibility before starting a search job.
    encoder_info: dict
    try:
        encoder_info = for_library(library(request)).info()
    except (QueryEncoderError, LibraryError) as error:
        encoder_info = {"available": False, "reason": str(error)}
    else:
        encoder_info["available"] = True

    return {"upload_id": upload_id, **parsed.as_dict(),
            "query_encoder": encoder_info,
            "defaults": {"k": 8, "max_patches": DEFAULT_MAX_PATCHES,
                         "spacing": QUERY_CENTER_SPACING,
                         "strategy": "buriedness"}}


@app.post("/upload/{upload_id}/search", description=(
    'Queue the search. Poll `/jobs/{job_id}` for progress and the result.'
))
def search_upload(request: Request, upload_id: str, body: SearchRequest | None = None):
    ## Queue the search. Poll `/jobs/{job_id}` for progress and the result.
    options = (body or SearchRequest()).model_dump()
    store = uploads(request)
    ## Pin the library version when the worker starts.
    live = handle(request)
    try:
        job = store.start(upload_id, live.library, **options)
    except KeyError:
        raise HTTPException(404, f"No upload {upload_id!r}; upload it again") from None
    return job.as_dict()


@app.get("/jobs/{job_id}")
def job_status(request: Request, job_id: str):
    try:
        return uploads(request).job(job_id).as_dict()
    except KeyError:
        raise HTTPException(404, f"No job {job_id!r}") from None


@app.get("/jobs")
def job_list(request: Request):
    return {"jobs": uploads(request).jobs(),
            "uploads": uploads(request).uploads()}


## Compute the selected pose on demand instead of returning all point clouds.


def contact_residues(structure, posed_points, cutoff: float = 4.5) -> list[dict]:
    ## Residues of the uploaded protein that the posed seed actually touches.
    import numpy as np
    from scipy.spatial import cKDTree

    points = np.asarray(posed_points, dtype=np.float64)
    if not len(points):
        return []
    tree = cKDTree(points)
    out = []
    for chain_id in sorted(structure.chains):
        for residue in structure.chains[chain_id].residues:
            if not residue.coords:
                continue
            hits = tree.query_ball_point(np.asarray(residue.coords, dtype=np.float64),
                                         cutoff, return_length=True)
            touching = int(np.count_nonzero(hits))
            if touching:
                out.append({
                    "chain_id": chain_id,
                    "resseq": residue.resseq,
                    "icode": residue.icode.strip(),
                    "resname": residue.resname,
                    "atoms_in_contact": touching,
                })
    return sorted(out, key=lambda r: (-r["atoms_in_contact"], r["chain_id"], r["resseq"]))


def pose_payload(query, candidate, hit_id: int) -> dict:
    from .rerank import pose as compute_pose

    geometry = compute_pose(query, candidate)
    geometry["query_patch_id"] = query.patch_id
    geometry["candidate_patch_id"] = candidate.patch_id
    geometry["candidate_label"] = candidate.label()
    geometry["candidate"] = {
        "id": hit_id,
        "patch_id": candidate.patch_id,
        "source_id": candidate.source_id,
        "chain_id": candidate.chain_id,
        "frag_sequence": candidate.frag_sequence,
        "frag_length": candidate.frag_length,
        "fragment_id": candidate.fragment_id,
    }
    return geometry


@app.get("/jobs/{job_id}/pose", description=(
    'The pose of one retrieved seed against one patch of an uploaded protein.'
))
def job_pose(request: Request, job_id: str, patch_id: str, hit_id: int):
    try:
        job = uploads(request).job(job_id)
    except KeyError:
        raise HTTPException(404, f"No job {job_id!r}") from None
    query = job.patches.get(patch_id)
    if query is None:
        raise HTTPException(
            404, f"Job {job_id!r} has no query patch {patch_id!r}. Its patches are "
                 "kept only while the job is; run the search again.")
    if job.library is None:
        raise HTTPException(404, "The search has not resolved its library")
    try:
        candidate = job.library.patch_for_id(hit_id)
    except KeyError:
        raise HTTPException(404, f"No library patch {hit_id}") from None
    payload = pose_payload(query, candidate, hit_id)
    try:
        parsed = uploads(request).get(job.upload_id)
    except KeyError:
        parsed = None
    if parsed is not None:
        payload["contact_residues"] = contact_residues(parsed.structure,
                                                       payload["posed_points"])
    return payload


def structure_response(path: Path):
    if not path.exists():
        raise HTTPException(404, "the uploaded file has been cleaned up")
    suffix = "".join(path.suffixes).lower()
    if suffix.endswith(".gz"):
        with gzip.open(path, "rt", errors="replace") as handle:
            text = handle.read()
    else:
        text = path.read_text(errors="replace")
    fmt = "mmcif" if "cif" in suffix else "pdb"
    return PlainTextResponse(text, headers={"x-structure-format": fmt})


@app.get("/upload/{upload_id}/structure", description=(
    'Preview a parsed upload before starting a search.'
))
def upload_structure(request: Request, upload_id: str):
    ## Preview a parsed upload before starting a search.
    try:
        path = uploads(request).file_for(upload_id)
    except KeyError:
        raise HTTPException(404, f"No upload {upload_id!r}") from None
    return structure_response(path)


@app.get("/jobs/{job_id}/structure")
def job_structure(request: Request, job_id: str):
    store = uploads(request)
    try:
        job = store.job(job_id)
        path = store.file_for(job.upload_id)
    except KeyError:
        raise HTTPException(404, f"No structure for job {job_id!r}") from None
    return structure_response(path)


@app.get("/targets/{target_id}/pose", description=(
    "The same, for one of the library's own demo targets."
))
def target_pose(request: Request, target_id: str, patch_id: str, hit_id: int):
    store = library(request)
    query = next((p for p in demo_patches(store)
                  if p.source_id == target_id and p.patch_id == patch_id), None)
    if query is None:
        raise HTTPException(404, f"No query patch {patch_id!r} on target {target_id!r}")
    try:
        candidate = store.patch_for_id(hit_id)
    except KeyError:
        raise HTTPException(404, f"No library patch {hit_id}") from None
    return pose_payload(query, candidate, hit_id)
