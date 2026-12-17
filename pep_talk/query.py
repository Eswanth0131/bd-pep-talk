## Extract query patches from uploaded PDB/mmCIF files using the library settings.
## Cover the full target surface; no known binding interface is required.

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.spatial import cKDTree

from .ingestion import patches as patch_mod
from .ingestion.parse import (REJECT_CODES, Chain, InterfaceConfig, ParseConfig,
                              Rejection, Structure, parse_structure)
from .ingestion.patches import PatchConfig, SurfaceConfig
from .ingestion.writer import patch_to_row
from .patchdata import RealPatch, patch_from_row

## Cap uploads at 25 MB to limit parser memory use.
MAX_UPLOAD_BYTES = 25 * 1024 * 1024

ALLOWED_SUFFIXES = (".pdb", ".pdb.gz", ".ent", ".ent.gz", ".pdb1", ".cif",
                    ".cif.gz", ".mmcif", ".mmcif.gz", ".txt")

## Reason codes this module adds to the parser's 13.
QUERY_REJECT_CODES = {
    "FILE_TOO_LARGE": f"file is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB",
    "EMPTY_FILE": "file is empty",
    "NOT_A_STRUCTURE": "file does not look like a PDB or mmCIF structure",
    "CHAIN_NOT_FOUND": "a requested chain is not in the parsed structure",
    "NO_CHAIN_SELECTED": "no chain was selected to search",
    "NO_SURFACE": "no solvent-accessible surface points could be sampled",
    "NO_PATCHES": "no surface patch could be extracted from the selection",
}

ALL_REJECT_CODES = {**REJECT_CODES, **QUERY_REJECT_CODES}

## Use the same peptide-length window as interface assignment.
PEPTIDE_WINDOW = (InterfaceConfig().peptide_min_residues,
                  InterfaceConfig().peptide_max_residues)

## Space query centers further apart for a whole-surface search.
## The patch radius and features stay unchanged.
QUERY_CENTER_SPACING = 4.5

## Each query patch requires a separate search and rerank.
DEFAULT_MAX_PATCHES = 150


class UploadError(Exception):

    def __init__(self, code: str, detail: str = ""):
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}" if detail else code)

    @property
    def reason(self) -> str:
        return ALL_REJECT_CODES.get(self.code, "unknown reason code")

    def as_dict(self) -> dict:
        return {"code": self.code, "reason": self.reason, "detail": self.detail}


@dataclass(frozen=True)
class ChainInfo:

    chain_id: str
    n_residues: int
    n_segments: int
    sequence: str
    looks_like_peptide: bool
    selected: bool

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class ParsedUpload:

    source_id: str
    structure: Structure
    chains: tuple[ChainInfo, ...]
    experiment: str | None
    resolution: float | None
    filename: str

    @property
    def default_chains(self) -> tuple[str, ...]:
        return tuple(c.chain_id for c in self.chains if c.selected)

    def as_dict(self) -> dict:
        notes = dict(self.structure.notes)
        return {
            "source_id": self.source_id,
            "filename": self.filename,
            "experiment": self.experiment,
            "resolution": self.resolution,
            "n_residues": self.structure.n_residues,
            "chains": [c.as_dict() for c in self.chains],
            "default_chains": list(self.default_chains),
            "parser_notes": notes,
            "dropped_hetero_atoms": int(notes.get("HETERO_DROPPED", 0)),
            "warnings": warnings_for(self),
        }


def warnings_for(upload: ParsedUpload) -> list[str]:
    ## Report parser warnings and dropped non-protein atoms.
    out: list[str] = []
    notes = upload.structure.notes
    if notes.get("HETERO_DROPPED"):
        out.append(
            f"{notes['HETERO_DROPPED']} atoms were dropped as waters, ions, "
            "ligands or nucleic acid: only protein atoms are searched.")
    peptides = [c for c in upload.chains if c.looks_like_peptide]
    if peptides:
        ids = ", ".join(c.chain_id for c in peptides)
        out.append(
            f"Chain {ids} is short enough to be a bound peptide and is not "
            "selected. Its surface is excluded, so the site it occupies stays "
            "open for the search.")
    if notes.get("CHAIN_BREAK"):
        out.append(f"{notes['CHAIN_BREAK']} chain breaks: the model has gaps.")
    if notes.get("INCOMPLETE_SIDECHAIN"):
        out.append(f"{notes['INCOMPLETE_SIDECHAIN']} residues have incomplete "
                   "side chains and were kept as deposited.")
    return out


def check_upload(path: Path, filename: str | None = None) -> None:
    ## Cheap checks before the parser is handed an untrusted file.
    path = Path(path)
    name = (filename or path.name).lower()
    size = path.stat().st_size
    if size == 0:
        raise UploadError("EMPTY_FILE", name)
    if size > MAX_UPLOAD_BYTES:
        raise UploadError("FILE_TOO_LARGE", f"{size / 1e6:.1f} MB")
    if not name.endswith(ALLOWED_SUFFIXES):
        raise UploadError("UNKNOWN_FORMAT",
                          f"{name} (expected one of {', '.join(ALLOWED_SUFFIXES)})")


def parse_upload(path: Path, source_id: str, filename: str | None = None,
                 parse_config: ParseConfig | None = None) -> ParsedUpload:
    path = Path(path)
    check_upload(path, filename)
    cfg = parse_config or ParseConfig()
    parsed = parse_structure(str(path), source_id=source_id, config=cfg)
    if isinstance(parsed, Rejection):
        raise UploadError(parsed.code, parsed.detail)

    chains = describe_chains(parsed)
    if not any(c.selected for c in chains):   # pragma: no cover - defensive
        raise UploadError("NO_POLYMER_CHAIN", "no chain survived filtering")
    return ParsedUpload(
        source_id=source_id, structure=parsed, chains=chains,
        experiment=parsed.experiment, resolution=parsed.resolution,
        filename=filename or path.name)


def describe_chains(structure: Structure) -> tuple[ChainInfo, ...]:
    low, high = PEPTIDE_WINDOW
    infos = []
    for chain_id in sorted(structure.chains):
        chain: Chain = structure.chains[chain_id]
        n = len(chain.residues)
        infos.append(ChainInfo(
            chain_id=chain_id, n_residues=n, n_segments=len(chain.segments),
            sequence=chain.sequence, looks_like_peptide=low <= n <= high,
            selected=True))
    if any(not c.looks_like_peptide for c in infos):
        infos = [replace(c, selected=not c.looks_like_peptide) for c in infos]
    return tuple(infos)


def configs_from_library(library) -> tuple[SurfaceConfig, PatchConfig, dict]:
    ## Use the same surface and patch settings used to build the library.
    import pyarrow.parquet as pq

    from .library import PARQUET

    provenance = {"source": "library metadata", "patch_schema_version": None}
    surface, patch = SurfaceConfig(), PatchConfig()
    path = Path(library.path) / PARQUET
    try:
        meta = pq.read_schema(path).metadata or {}
    except Exception as error:                     # pragma: no cover
        provenance = {"source": f"defaults ({type(error).__name__})"}
        return surface, patch, provenance

    def load(key: str, default):
        raw = meta.get(f"peptalk.{key}".encode())
        if raw is None:
            return default, False
        try:
            return type(default)(**json.loads(raw.decode())), True
        except Exception:                          # pragma: no cover
            return default, False

    surface, got_surface = load("surface_config", surface)
    patch, got_patch = load("patch_config", patch)
    version = meta.get(b"peptalk.patch_schema_version")
    provenance = {
        "source": "library metadata" if (got_surface and got_patch) else "defaults",
        "surface_config_from_library": got_surface,
        "patch_config_from_library": got_patch,
        "patch_schema_version": version.decode() if version else None,
    }
    return surface, patch, provenance


def buriedness(surface, atoms, radius: float) -> np.ndarray:
    ## Heavy atoms within `radius` of each surface point, over the whole surface.
    tree = cKDTree(atoms.xyz)
    counts = tree.query_ball_point(surface.points, radius, return_length=True)
    return np.asarray(counts, dtype=np.float32)


def viable_centers(surface, patch_config: PatchConfig) -> np.ndarray:
    ## Points with enough surface around them to fill a patch.
    tree = cKDTree(surface.points)
    counts = tree.query_ball_point(surface.points, patch_config.geodesic_radius,
                                   return_length=True)
    return np.asarray(counts) >= patch_config.n_points


def select_centers(surface, atoms, patch_config: PatchConfig,
                   max_patches: int = DEFAULT_MAX_PATCHES,
                   spacing: float = QUERY_CENTER_SPACING,
                   strategy: str = "buriedness") -> np.ndarray:
    ## Choose query patch centres over a whole protein surface.
    m = len(surface.points)
    if m == 0:
        return np.zeros(0, dtype=np.int64)
    key = surface.canon if len(surface.canon) == m else surface.points
    lexicographic = np.lexsort((key[:, 2], key[:, 1], key[:, 0]))
    viable = viable_centers(surface, patch_config)
    lexicographic = lexicographic[viable[lexicographic]]
    if lexicographic.size == 0:                    # pragma: no cover
        return np.zeros(0, dtype=np.int64)
    if strategy == "uniform":
        order = lexicographic
        score = None
    elif strategy == "buriedness":
        score = buriedness(surface, atoms, patch_config.buriedness_radius)
        ## Use a stable lexicographic order to break ties consistently.
        order = lexicographic[np.argsort(-score[lexicographic], kind="stable")]
    else:
        raise ValueError(f"unknown centre strategy {strategy!r}")

    chosen: list[int] = []
    chosen_xyz: list[np.ndarray] = []
    spacing2 = float(spacing) ** 2
    for i in order:
        point = surface.points[i]
        if any(float(((point - q) ** 2).sum()) < spacing2 for q in chosen_xyz):
            continue
        chosen.append(int(i))
        chosen_xyz.append(point)
        if len(chosen) >= max_patches:
            break
    return np.asarray(chosen, dtype=np.int64)


def target_patches(upload: ParsedUpload, chains: Sequence[str] | None = None,
                   surface_config: SurfaceConfig | None = None,
                   patch_config: PatchConfig | None = None,
                   max_patches: int = DEFAULT_MAX_PATCHES,
                   spacing: float = QUERY_CENTER_SPACING,
                   strategy: str = "buriedness",
                   progress=None) -> tuple[list[RealPatch], dict]:
    wanted = tuple(chains) if chains else upload.default_chains
    if not wanted:
        raise UploadError("NO_CHAIN_SELECTED")
    missing = [c for c in wanted if c not in upload.structure.chains]
    if missing:
        raise UploadError("CHAIN_NOT_FOUND", ", ".join(missing))

    surf_cfg = surface_config or SurfaceConfig()
    patch_cfg = patch_config or PatchConfig()
    selected = [upload.structure.chains[c] for c in sorted(wanted)]
    residues = [r for c in sorted(selected, key=lambda c: c.chain_id) for r in c.residues]

    if progress:
        progress("sampling surface", 0.0)
    atoms, surface, graph = patch_mod.build_surface_once(residues, surf_cfg)
    if len(surface.points) == 0:
        raise UploadError("NO_SURFACE", f"{len(residues)} residues")

    if progress:
        progress("choosing patch centres", 0.25)
    centers = select_centers(surface, atoms, patch_cfg, max_patches=max_patches,
                             spacing=spacing, strategy=strategy)
    if centers.size == 0:                          # pragma: no cover
        raise UploadError("NO_PATCHES", "no centre survived the spacing rule")

    if progress:
        progress(f"extracting {centers.size} patches", 0.35)
    chain_label = "+".join(sorted(wanted))
    extracted = patch_mod.extract_patches(
        residues, source_id=upload.source_id, chain_id=chain_label,
        side="target", source_kind="upload",
        surface_config=surf_cfg, patch_config=patch_cfg,
        precomputed=(atoms, surface, graph), centers=centers)
    if not extracted:
        raise UploadError("NO_PATCHES", f"{centers.size} centres, 0 patches")

    ## Skip patches that could not fill all 128 points; the index expects full patches.
    full = [p for p in extracted if int(p.point_mask.sum()) >= patch_cfg.n_points]
    dropped = len(extracted) - len(full)
    if not full:
        raise UploadError(
            "NO_PATCHES",
            f"{len(extracted)} patches extracted, none with a full "
            f"{patch_cfg.n_points}-point neighbourhood")

    ## Validate query patches with the same reader used for library patches.
    query = [patch_from_row(patch_to_row(p)) for p in full]
    stats = {
        "chains_searched": list(sorted(wanted)),
        "residues_searched": len(residues),
        "surface_points": int(len(surface.points)),
        "centers_considered": int(len(surface.points)),
        "center_strategy": strategy,
        "center_spacing": float(spacing),
        "max_patches": int(max_patches),
        "query_patches": len(query),
        "patches_dropped_incomplete": int(dropped),
        "geodesic_radius": float(patch_cfg.geodesic_radius),
        "points_per_patch": int(patch_cfg.n_points),
    }
    return query, stats


def patch_site(patch: RealPatch) -> dict:
    ## Where on the uploaded protein a query patch sits, for the UI.
    return {
        "patch_id": patch.patch_id,
        "chain_id": patch.chain_id,
        "center_residue": patch.center_residue_name,
        "center_xyz": [round(float(v), 2) for v in patch.center_xyz],
        "center_normal": [round(float(v), 3) for v in patch.center_normal],
        "buriedness": round(float(patch.point_feat[0, -1]), 4),
        "n_points": int(patch.point_mask.sum()),
    }
