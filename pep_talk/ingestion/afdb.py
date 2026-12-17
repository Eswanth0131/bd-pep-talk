## Filter AFDB chains by pLDDT, fragment them and extract binder patches.
## AFDB entries are unlabeled and are used for retrieval, not training pairs.

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import fragment as frag_mod
from . import patches as patch_mod
from .fragment import FragmentConfig
from .parse import Chain, ParseConfig, Rejection, Residue, parse_structure
from .patches import PatchConfig, SurfaceConfig
from .writer import patch_to_row

AFDB_REJECT_CODES = {
    "LOW_CONFIDENCE": "no run of residues long enough met min_plddt",
    "NO_FRAGMENTS": "confident segments produced no fragment passing FragmentConfig",
    "NOT_AFDB_FILENAME": "filename is not AF-<accession>-F<n>-model_v<n>",
}

## AFDB ships one chain per file, always named A.
AFDB_CHAIN_ID = "A"

_AFDB_NAME = re.compile(
    r"^AF-(?P<accession>[A-Z0-9]+)-F(?P<fragment>\d+)-model_v(?P<version>\d+)"
    r"\.(?:cif|pdb)(?:\.gz)?$"
)


@dataclass(frozen=True)
class AfdbConfig:
    ## Frozen settings can be serialized to Spark workers.

    ## Minimum residue pLDDT (70 is the AFDB confident threshold). Set 0 to disable.
    min_plddt: float = 70.0

    ## Minimum length of a confident segment, before fragmentation.
    min_confident_run: int = 8

    ## Reject chains with too few confident residues overall.
    min_confident_frac: float = 0.0

    ## Cap fragments per entry (0 = unlimited). Each fragment needs its own surface.
    max_fragments_per_entry: int = 0


def parse_afdb_filename(name: str) -> Optional[Dict[str, str]]:
    ## `AF-P0A6F5-F1-model_v6.pdb.gz` -> accession, fragment index, version.
    m = _AFDB_NAME.match(os.path.basename(name))
    if m is None:
        return None
    return dict(m.groupdict())


def afdb_source_id(name: str) -> Optional[str]:
    parts = parse_afdb_filename(name)
    if parts is None:
        return None
    return f"{parts['accession']}-F{parts['fragment']}"


def residue_plddt(residues: Sequence[Residue]) -> np.ndarray:
    ## Mean B-factor per residue, which in an AFDB file is its pLDDT.
    out = np.zeros(len(residues), dtype=np.float64)
    for i, r in enumerate(residues):
        if r.bfactors:
            out[i] = float(np.mean(r.bfactors))
    return out


def confident_segments(chain: Chain, config: AfdbConfig
                       ) -> Tuple[Chain, np.ndarray]:
    ## A copy of `chain` whose segments are its confident runs.
    plddt = residue_plddt(chain.residues)
    if config.min_plddt <= 0:
        return chain, plddt

    ok = plddt >= config.min_plddt
    segments: List[Tuple[int, int]] = []
    for seg_start, seg_end in chain.segments:
        run_start = None
        for i in range(seg_start, seg_end):
            if ok[i] and run_start is None:
                run_start = i
            elif not ok[i] and run_start is not None:
                if i - run_start >= config.min_confident_run:
                    segments.append((run_start, i))
                run_start = None
        if run_start is not None and seg_end - run_start >= config.min_confident_run:
            segments.append((run_start, seg_end))

    narrowed = Chain(chain_id=chain.chain_id, residues=chain.residues,
                     segments=segments)
    return narrowed, plddt


def afdb_parse_config(base: Optional[ParseConfig] = None) -> ParseConfig:
    ## `ParseConfig` with the two experimental-only checks turned off.
    base = base or ParseConfig()
    return ParseConfig(
        min_chain_residues=base.min_chain_residues,
        max_nonstandard_frac=base.max_nonstandard_frac,
        max_missing_backbone_frac=base.max_missing_backbone_frac,
        max_breaks_per_100=base.max_breaks_per_100,
        max_ca_gap=base.max_ca_gap,
        max_resolution=None,
        reject_theoretical=False,
        keep_elements=base.keep_elements,
    )


def _reject(source_id: str, code: str, detail: str, path: str, stage: str) -> Dict:
    return {"source_id": source_id, "path": path, "stage": stage, "code": code,
            "reason": AFDB_REJECT_CODES.get(code, Rejection(source_id, code).reason),
            "detail": detail}


def process_afdb_entry(path: str,
                       source_id: Optional[str] = None,
                       parse_cfg: Optional[ParseConfig] = None,
                       surf_cfg: SurfaceConfig = SurfaceConfig(),
                       patch_cfg: PatchConfig = PatchConfig(),
                       frag_cfg: FragmentConfig = FragmentConfig(),
                       afdb_cfg: AfdbConfig = AfdbConfig(),
                       ) -> Tuple[List[Dict], List[Dict], Dict]:
    parse_cfg = parse_cfg or afdb_parse_config()
    if source_id is None:
        source_id = afdb_source_id(path)
        if source_id is None:
            stem = os.path.basename(path).split(".")[0]
            return [], [_reject(stem, "NOT_AFDB_FILENAME",
                                os.path.basename(path), path, "parse")], {}

    t0 = time.time()
    s = parse_structure(path, source_id=source_id, config=parse_cfg)
    if isinstance(s, Rejection):
        return [], [{"source_id": source_id, "path": path, "stage": "parse",
                     "code": s.code, "reason": s.reason, "detail": s.detail}], {}

    ## Use the surviving chain rather than assuming its ID is A.
    chains = sorted(s.chains.values(), key=lambda c: c.chain_id)
    chain = chains[0]
    n_res = len(chain.residues)

    narrowed, plddt = confident_segments(chain, afdb_cfg)
    n_confident = sum(e - b for b, e in narrowed.segments)
    stats: Dict = {
        "source_id": source_id,
        "n_residues": n_res,
        "n_confident_residues": n_confident,
        "mean_plddt": round(float(plddt.mean()), 2) if n_res else 0.0,
        "n_confident_segments": len(narrowed.segments),
        "notes": dict(s.notes),
        "t_parse_s": round(time.time() - t0, 3),
    }

    if not narrowed.segments:
        return [], [_reject(source_id, "LOW_CONFIDENCE",
                            f"mean pLDDT {stats['mean_plddt']}, no run of "
                            f">={afdb_cfg.min_confident_run} residues at "
                            f">={afdb_cfg.min_plddt}", path, "confidence")], stats
    if n_res and n_confident < afdb_cfg.min_confident_frac * n_res:
        return [], [_reject(source_id, "LOW_CONFIDENCE",
                            f"{n_confident}/{n_res} residues confident, below "
                            f"{afdb_cfg.min_confident_frac:.2f}", path,
                            "confidence")], stats

    frags = frag_mod.fragment_chain(narrowed, source_id=source_id,
                                    source_kind="afdb", config=frag_cfg)
    if afdb_cfg.max_fragments_per_entry > 0:
        frags = frags[:afdb_cfg.max_fragments_per_entry]
    stats["n_fragments"] = len(frags)
    if not frags:
        return [], [_reject(source_id, "NO_FRAGMENTS",
                            f"{len(narrowed.segments)} confident segments, "
                            f"{n_confident} residues", path, "fragment")], stats

    t1 = time.time()
    rows: List[Dict] = []
    for f in frags:
        ## No interface to mine, so centres cover the whole fragment surface.
        for p in patch_mod.extract_patches(
                f.residues, source_id=source_id, chain_id=f.chain_id,
                side="binder", fragment_id=f.fragment_id, source_kind="afdb",
                surface_config=surf_cfg, patch_config=patch_cfg):
            row = patch_to_row(p, fragment=f)
            rows.append(row)

    stats["n_patches"] = len(rows)
    stats["t_patches_s"] = round(time.time() - t1, 2)
    stats["t_total_s"] = round(time.time() - t0, 2)
    ## Report mean confidence over residues included in fragments.
    used = np.zeros(n_res, dtype=bool)
    for f in frags:
        used[f.start_index:f.start_index + f.length] = True
    stats["mean_plddt_indexed"] = (round(float(plddt[used].mean()), 2)
                                   if used.any() else 0.0)
    return rows, [], stats
