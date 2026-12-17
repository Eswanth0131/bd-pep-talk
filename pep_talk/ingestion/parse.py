## Read PDB/mmCIF structures, filter atoms and residues, and log rejection reasons.
## Preserve chain IDs, insertion codes and contiguous backbone segments.

from __future__ import annotations

import gzip
import io
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import chem


## Codes that reject the whole structure.
REJECT_CODES = {
    "UNREADABLE": "file could not be opened or decoded",
    "UNKNOWN_FORMAT": "extension is neither PDB nor mmCIF",
    "NO_ATOM_RECORDS": "no ATOM/HETATM records found",
    "NO_POLYMER_CHAIN": "no chain reached min_chain_residues after filtering",
    "EXCESSIVE_NONSTANDARD": "unmappable residues exceeded max_nonstandard_frac",
    "EXCESSIVE_MISSING_BACKBONE": "residues dropped for missing backbone exceeded max_missing_backbone_frac",
    "EXCESSIVE_CHAIN_BREAKS": "chain breaks per 100 residues exceeded max_breaks_per_100",
    "THEORETICAL_MODEL": "EXPDTA marks the entry as a theoretical/predicted model",
    "LOW_RESOLUTION": "diffraction resolution worse than max_resolution",
    "REQUESTED_CHAINS_ABSENT": "the chains the caller asked for are not in the file",
    "NO_INTERFACE": "no inter-chain contact found (assign_interface)",
    "NO_PEPTIDE_CHAIN": "no chain in the peptide length window (assign_interface)",
    "NO_RECEPTOR_CHAIN": "no chain above receptor_min_residues (assign_interface)",
}

## Codes that are counted but do not reject.
NOTE_CODES = (
    "MODEL_1_ONLY",
    "ALTLOC_RESOLVED",
    "MICROHETEROGENEITY",
    "NONSTD_MAPPED",
    "NONSTANDARD_RESIDUE_DROPPED",
    "INCOMPLETE_SIDECHAIN",
    "RESIDUE_DROPPED_NO_BACKBONE",
    "HYDROGENS_STRIPPED",
    "HETERO_DROPPED",
    "CHAIN_BREAK",
    "INSERTION_CODE",
    "NONSTANDARD_ATOM_DROPPED",
    "MALFORMED_COORDINATES",
    "MALFORMED_OCCUPANCY",
    "MALFORMED_BFACTOR",
    "ELEMENT_INFERRED_FROM_NAME",
)


@dataclass(frozen=True)
class ParseConfig:
    ## All thresholds in one frozen object, so a Spark task carries its config.
    min_chain_residues: int = 4
    max_nonstandard_frac: float = 0.20
    max_missing_backbone_frac: float = 0.25
    max_breaks_per_100: float = 20.0
    max_ca_gap: float = 4.5
    max_resolution: Optional[float] = 3.5   ## None disables the check
    reject_theoretical: bool = True
    keep_elements: Tuple[str, ...] = ("C", "N", "O", "S", "SE")


@dataclass
class Residue:
    resname: str          ## standard parent name (post-mapping)
    orig_resname: str     ## as deposited
    resseq: int
    icode: str
    chain_id: str
    atom_names: List[str] = field(default_factory=list)
    elements: List[str] = field(default_factory=list)
    coords: List[Tuple[float, float, float]] = field(default_factory=list)
    bfactors: List[float] = field(default_factory=list)
    complete_sidechain: bool = True
    was_modified: bool = False

    @property
    def label(self) -> str:
        return f"{self.resseq}{self.icode.strip()}"

    def atom(self, name: str) -> Optional[np.ndarray]:
        try:
            return np.asarray(self.coords[self.atom_names.index(name)], dtype=np.float64)
        except ValueError:
            return None


@dataclass
class Chain:
    chain_id: str
    residues: List[Residue]
    ## Half-open residue index ranges for contiguous backbone segments.
    segments: List[Tuple[int, int]]

    @property
    def sequence(self) -> str:
        return "".join(chem.one_letter(r.resname) for r in self.residues)


@dataclass
class Structure:
    source_id: str
    chains: Dict[str, Chain]
    notes: Dict[str, int]
    experiment: Optional[str] = None
    resolution: Optional[float] = None
    path: Optional[str] = None

    @property
    def n_residues(self) -> int:
        return sum(len(c.residues) for c in self.chains.values())


@dataclass
class Rejection:
    source_id: str
    code: str
    detail: str = ""
    path: Optional[str] = None

    @property
    def reason(self) -> str:
        return REJECT_CODES.get(self.code, "unknown code")


_RawAtom = Tuple[str, int, str, str, str, str, float, float, float, float, float, str]
## (chain, resseq, icode, resname, atom_name, altloc, x, y, z, occupancy, bfactor, element)


def _open_text(path: str) -> str:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", errors="replace") as fh:  # type: ignore[operator]
        return fh.read()


def _read_pdb_atoms(text: str) -> Tuple[List[_RawAtom], Dict[str, int], Optional[str], Optional[float]]:
    atoms: List[_RawAtom] = []
    notes: Dict[str, int] = {}
    experiment = None
    resolution = None
    in_model = False
    seen_model = False
    for line in text.splitlines():
        rec = line[:6]
        if rec == "MODEL ":
            if seen_model:
                in_model = False
                _bump(notes, "MODEL_1_ONLY")
                continue
            seen_model = True
            in_model = True
            continue
        if rec == "ENDMDL":
            in_model = False
            continue
        if rec == "EXPDTA":
            experiment = line[10:].strip() or experiment
            continue
        if rec == "TITLE " and experiment is None:
            ## AFDB PDBs lack EXPDTA; use the title to identify predictions in that case.
            up = line[10:].upper()
            if "ALPHAFOLD" in up or "PREDICTION" in up:
                experiment = "PREDICTED MODEL (from TITLE)"
            continue
        if rec == "REMARK" and line[6:10].strip() == "2" and "RESOLUTION" in line:
            for tok in line.split():
                try:
                    val = float(tok)
                except ValueError:
                    continue
                if 0.1 < val < 100.0:
                    resolution = val
                    break
            continue
        if rec not in ("ATOM  ", "HETATM"):
            continue
        if seen_model and not in_model:
            continue
        try:
            atom_name = line[12:16].strip()
            altloc = line[16].strip()
            resname = line[17:20].strip()
            chain_id = line[20:22].strip() or "_"
            resseq = int(line[22:26])
            icode = line[26]
            x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
        except (ValueError, IndexError):
            _bump(notes, "MALFORMED_COORDINATES")
            continue
        ## Coordinates are required; occupancy and B-factor may be missing.
        ## Occupancy resolves alternate locations.
        try:
            occ = float(line[54:60]) if line[54:60].strip() else 1.0
        except ValueError:
            occ = 1.0
            _bump(notes, "MALFORMED_OCCUPANCY")
        try:
            bfac = float(line[60:66]) if line[60:66].strip() else 0.0
        except ValueError:
            bfac = 0.0
            _bump(notes, "MALFORMED_BFACTOR")
        try:
            element = line[76:78].strip().upper() or chem.element_from_atom_name(line[12:16])
        except IndexError:
            element = chem.element_from_atom_name(line[12:16])
        if element not in chem.VDW_RADII:
            ## a charge or a radius sitting in the element column
            element = chem.element_from_atom_name(line[12:16])
            _bump(notes, "ELEMENT_INFERRED_FROM_NAME")
        atoms.append((chain_id, resseq, icode, resname, atom_name, altloc,
                      x, y, z, occ, bfac, element))
    return atoms, notes, experiment, resolution


def _read_cif_atoms(text: str) -> Tuple[List[_RawAtom], Dict[str, int], Optional[str], Optional[float]]:
    ## Minimal mmCIF reader: the `_atom_site` loop plus two metadata items.
    atoms: List[_RawAtom] = []
    notes: Dict[str, int] = {}
    experiment = None
    resolution = None
    ma_model = False
    lines = text.splitlines()
    i = 0
    first_model: Optional[str] = None
    while i < len(lines):
        line = lines[i]
        s = line.strip()
        if s.startswith("_ma_model_list."):
            ## ModelArchive tags identify predicted mmCIF structures without an experimental method.
            ma_model = True
        if s.startswith("_exptl.method"):
            experiment = s.split(None, 1)[1].strip().strip("'\"") if len(s.split(None, 1)) > 1 else None
        elif s.startswith("_refine.ls_d_res_high"):
            parts = s.split()
            if len(parts) > 1:
                try:
                    resolution = float(parts[1])
                except ValueError:
                    pass
        if s == "loop_":
            j = i + 1
            tags: List[str] = []
            while j < len(lines) and lines[j].strip().startswith("_"):
                tags.append(lines[j].strip())
                j += 1
            if tags and tags[0].startswith("_atom_site."):
                idx = {t.split(".", 1)[1]: k for k, t in enumerate(tags)}
                need = ("group_PDB", "label_atom_id", "label_comp_id", "Cartn_x",
                        "Cartn_y", "Cartn_z", "type_symbol")
                if all(n in idx for n in need):
                    k = j
                    while k < len(lines):
                        row = lines[k].strip()
                        if not row or row.startswith("#") or row.startswith("_") or row == "loop_":
                            break
                        fields = _split_cif_row(row)
                        k += 1
                        if len(fields) < len(tags):
                            continue
                        model = fields[idx["pdbx_PDB_model_num"]] if "pdbx_PDB_model_num" in idx else "1"
                        if first_model is None:
                            first_model = model
                        elif model != first_model:
                            _bump(notes, "MODEL_1_ONLY")
                            continue
                        try:
                            x = float(fields[idx["Cartn_x"]])
                            y = float(fields[idx["Cartn_y"]])
                            z = float(fields[idx["Cartn_z"]])
                        except ValueError:
                            continue
                        chain_id = _cif_val(fields, idx, "auth_asym_id") or _cif_val(fields, idx, "label_asym_id") or "_"
                        seq_raw = _cif_val(fields, idx, "auth_seq_id") or _cif_val(fields, idx, "label_seq_id") or "0"
                        try:
                            resseq = int(seq_raw)
                        except ValueError:
                            continue
                        icode = _cif_val(fields, idx, "pdbx_PDB_ins_code") or " "
                        if icode in (".", "?"):
                            icode = " "
                        altloc = _cif_val(fields, idx, "label_alt_id") or ""
                        if altloc in (".", "?"):
                            altloc = ""
                        occ_raw = _cif_val(fields, idx, "occupancy") or "1.0"
                        bf_raw = _cif_val(fields, idx, "B_iso_or_equiv") or "0.0"
                        try:
                            occ = float(occ_raw)
                        except ValueError:
                            occ = 1.0
                        try:
                            bfac = float(bf_raw)
                        except ValueError:
                            bfac = 0.0
                        atoms.append((
                            chain_id, resseq, icode,
                            fields[idx["label_comp_id"]].strip().upper(),
                            fields[idx["label_atom_id"]].strip().strip('"').upper(),
                            altloc, x, y, z, occ, bfac,
                            fields[idx["type_symbol"]].strip().upper(),
                        ))
                    i = k
                    continue
            i = j
            continue
        i += 1
    if experiment is None and ma_model:
        experiment = "PREDICTED MODEL (ModelArchive _ma_model_list)"
    return atoms, notes, experiment, resolution


def _cif_val(fields: Sequence[str], idx: Dict[str, int], key: str) -> Optional[str]:
    if key not in idx:
        return None
    v = fields[idx[key]].strip()
    return None if v in (".", "?") else v


def _split_cif_row(row: str) -> List[str]:
    out: List[str] = []
    i = 0
    n = len(row)
    while i < n:
        while i < n and row[i].isspace():
            i += 1
        if i >= n:
            break
        if row[i] in "'\"":
            q = row[i]
            i += 1
            start = i
            while i < n and row[i] != q:
                i += 1
            out.append(row[start:i])
            i += 1
        else:
            start = i
            while i < n and not row[i].isspace():
                i += 1
            out.append(row[start:i])
    return out


def parse_structure(path: str,
                    source_id: Optional[str] = None,
                    config: ParseConfig = ParseConfig(),
                    *, chain_ids: Optional[set] = None):
    if source_id is None:
        source_id = os.path.basename(path).split(".")[0]

    lower = path.lower()
    try:
        text = _open_text(path)
    except Exception as exc:  # noqa: BLE001 - any read failure is a rejection
        return Rejection(source_id, "UNREADABLE", f"{type(exc).__name__}: {exc}", path)

    if lower.endswith((".cif", ".cif.gz", ".mmcif", ".mmcif.gz")):
        raw, notes, experiment, resolution = _read_cif_atoms(text)
    elif lower.endswith((".pdb", ".pdb.gz", ".ent", ".ent.gz", ".pdb1", ".txt")):
        raw, notes, experiment, resolution = _read_pdb_atoms(text)
    else:
        return Rejection(source_id, "UNKNOWN_FORMAT", os.path.basename(path), path)

    if not raw:
        return Rejection(source_id, "NO_ATOM_RECORDS", "", path)

    if chain_ids is not None:
        ## Keep only requested chains before constructing the surface.
        raw = [atom for atom in raw if atom[0] in chain_ids]
        if not raw:
            return Rejection(source_id, "REQUESTED_CHAINS_ABSENT",
                             str(sorted(chain_ids)), path)

    if config.reject_theoretical and experiment:
        up = experiment.upper()
        if "THEORETICAL" in up or "PREDICT" in up:
            return Rejection(source_id, "THEORETICAL_MODEL", experiment, path)

    if (config.max_resolution is not None and resolution is not None
            and experiment and "DIFFRACTION" in experiment.upper()
            and resolution > config.max_resolution):
        return Rejection(source_id, "LOW_RESOLUTION", f"{resolution:.2f} A", path)

    structure = _build(source_id, raw, notes, config)
    if isinstance(structure, Rejection):
        structure.path = path
        return structure
    structure.experiment = experiment
    structure.resolution = resolution
    structure.path = path
    return structure


def _bump(notes: Dict[str, int], code: str, n: int = 1) -> None:
    notes[code] = notes.get(code, 0) + n


def _build(source_id: str, raw: List[_RawAtom], notes: Dict[str, int],
           config: ParseConfig):
    ## Remove hydrogens and non-protein elements.
    kept: List[_RawAtom] = []
    n_h = 0
    for a in raw:
        el = a[11]
        if el in ("H", "D"):
            n_h += 1
            continue
        if el not in config.keep_elements:
            continue
        kept.append(a)
    if n_h:
        _bump(notes, "HYDROGENS_STRIPPED", n_h)

    ## Group atoms by residue and resolve alternate locations.
    ## residue key preserves the insertion code
    by_res: Dict[Tuple[str, int, str], Dict[str, _RawAtom]] = {}
    res_order: List[Tuple[str, int, str]] = []
    name_votes: Dict[Tuple[str, int, str], Dict[str, float]] = {}
    n_altloc = 0
    n_hetero = 0

    for a in kept:
        chain_id, resseq, icode, resname, atom_name, altloc, x, y, z, occ, bfac, el = a
        standard = resname in chem.STANDARD_AA
        mapped = chem.MODRES_MAP.get(resname)
        if not standard and not mapped:
            ## waters, ions, ligands, unrecognised codes
            n_hetero += 1
            continue
        key = (chain_id, resseq, icode)
        if key not in by_res:
            by_res[key] = {}
            res_order.append(key)
            name_votes[key] = {}
        slot = by_res[key]
        prev = slot.get(atom_name)
        if prev is None:
            slot[atom_name] = a
        else:
            n_altloc += 1
            ## highest occupancy wins; tie -> lowest altloc letter
            if (occ, -ord(altloc or "{")) > (prev[9], -ord(prev[5] or "{")):
                slot[atom_name] = a
        votes = name_votes[key]
        votes[resname] = votes.get(resname, 0.0) + occ

    if n_altloc:
        _bump(notes, "ALTLOC_RESOLVED", n_altloc)
    if n_hetero:
        _bump(notes, "HETERO_DROPPED", n_hetero)

    residues_by_chain: Dict[str, List[Residue]] = {}
    n_dropped_backbone = 0
    n_dropped_nonstd = 0
    n_total_res = len(res_order)

    for key in res_order:
        chain_id, resseq, icode = key
        slot = by_res[key]
        ## Use the residue name associated with the retained CA atom.
        ca = slot.get("CA")
        if ca is not None:
            orig_resname = ca[3]
        else:
            orig_resname = max(name_votes[key].items(), key=lambda kv: kv[1])[0]
        if len(name_votes[key]) > 1:
            _bump(notes, "MICROHETEROGENEITY")

        if orig_resname in chem.STANDARD_AA:
            resname = orig_resname
            was_mod = False
        else:
            parent = chem.MODRES_MAP.get(orig_resname)
            if not parent:
                n_dropped_nonstd += 1
                continue
            resname = parent
            was_mod = True
            _bump(notes, "NONSTD_MAPPED")

        allowed = chem.ALLOWED_ATOMS[resname]
        atom_names: List[str] = []
        elements: List[str] = []
        coords: List[Tuple[float, float, float]] = []
        bfacs: List[float] = []
        n_atom_dropped = 0
        for atom_name, a in slot.items():
            if atom_name not in allowed:
                n_atom_dropped += 1
                continue
            atom_names.append(atom_name)
            elements.append(a[11])
            coords.append((a[6], a[7], a[8]))
            bfacs.append(a[10])
        if n_atom_dropped:
            _bump(notes, "NONSTANDARD_ATOM_DROPPED", n_atom_dropped)

        if not all(nm in atom_names for nm in chem.REQUIRED_BACKBONE):
            n_dropped_backbone += 1
            _bump(notes, "RESIDUE_DROPPED_NO_BACKBONE")
            continue

        ## Track side-chain completeness without rejecting the residue.
        expected = set(chem.SIDECHAIN_ATOMS[resname])
        complete = expected.issubset(set(atom_names))
        if not complete:
            _bump(notes, "INCOMPLETE_SIDECHAIN")
        if icode.strip():
            _bump(notes, "INSERTION_CODE")

        residues_by_chain.setdefault(chain_id, []).append(Residue(
            resname=resname, orig_resname=orig_resname, resseq=resseq,
            icode=icode, chain_id=chain_id, atom_names=atom_names,
            elements=elements, coords=coords, bfactors=bfacs,
            complete_sidechain=complete, was_modified=was_mod,
        ))

    if n_dropped_nonstd:
        _bump(notes, "NONSTANDARD_RESIDUE_DROPPED", n_dropped_nonstd)

    denom = max(1, n_total_res)
    if n_dropped_nonstd / denom > config.max_nonstandard_frac:
        return Rejection(source_id, "EXCESSIVE_NONSTANDARD",
                         f"{n_dropped_nonstd}/{n_total_res}")
    if n_dropped_backbone / denom > config.max_missing_backbone_frac:
        return Rejection(source_id, "EXCESSIVE_MISSING_BACKBONE",
                         f"{n_dropped_backbone}/{n_total_res}")

    ## Split chains at backbone breaks.
    chains: Dict[str, Chain] = {}
    total_breaks = 0
    total_kept = 0
    for chain_id, residues in residues_by_chain.items():
        residues.sort(key=lambda r: (r.resseq, r.icode))
        if len(residues) < config.min_chain_residues:
            continue
        segments = _segment(residues, config.max_ca_gap)
        total_breaks += len(segments) - 1
        total_kept += len(residues)
        if len(segments) - 1:
            _bump(notes, "CHAIN_BREAK", len(segments) - 1)
        chains[chain_id] = Chain(chain_id, residues, segments)

    if not chains:
        return Rejection(source_id, "NO_POLYMER_CHAIN",
                         f"{len(residues_by_chain)} chains below min length")

    if total_kept and (100.0 * total_breaks / total_kept) > config.max_breaks_per_100:
        return Rejection(source_id, "EXCESSIVE_CHAIN_BREAKS",
                         f"{total_breaks} breaks / {total_kept} residues")

    return Structure(source_id=source_id, chains=chains, notes=notes)


def _segment(residues: List[Residue], max_ca_gap: float) -> List[Tuple[int, int]]:
    ## Split a residue list at numbering gaps and CA-CA distance breaks.
    segments: List[Tuple[int, int]] = []
    start = 0
    for i in range(1, len(residues)):
        prev, cur = residues[i - 1], residues[i]
        broken = False
        ## numbering gap (insertion codes make consecutive resseq legitimate)
        if cur.resseq - prev.resseq > 1:
            broken = True
        ca_prev, ca_cur = prev.atom("CA"), cur.atom("CA")
        if ca_prev is not None and ca_cur is not None:
            if float(np.linalg.norm(ca_cur - ca_prev)) > max_ca_gap:
                broken = True
        if broken:
            segments.append((start, i))
            start = i
    segments.append((start, len(residues)))
    return segments


@dataclass(frozen=True)
class InterfaceConfig:
    peptide_min_residues: int = 5
    peptide_max_residues: int = 30
    receptor_min_residues: int = 50
    contact_cutoff: float = 5.0        ## heavy-atom distance, Angstrom
    min_contact_atoms: int = 20


@dataclass
class Interface:
    source_id: str
    peptide_chain: str
    receptor_chains: Tuple[str, ...]
    n_contact_atoms: int
    peptide_interface_residues: Tuple[int, ...]   ## indices into the peptide chain
    receptor_interface_residues: Dict[str, Tuple[int, ...]]


def residue_atom_array(residues: Sequence[Residue]) -> Tuple[np.ndarray, np.ndarray]:
    ## Atom coordinates and the residue index of each atom.
    xyz: List[Tuple[float, float, float]] = []
    ridx: List[int] = []
    for i, r in enumerate(residues):
        xyz.extend(r.coords)
        ridx.extend([i] * len(r.coords))
    if not xyz:
        return np.zeros((0, 3)), np.zeros((0,), dtype=np.int64)
    return np.asarray(xyz, dtype=np.float64), np.asarray(ridx, dtype=np.int64)


def chain_atom_array(chain: Chain) -> Tuple[np.ndarray, np.ndarray]:
    return residue_atom_array(chain.residues)


def assign_interface(structure: Structure,
                     config: InterfaceConfig = InterfaceConfig()):
    ## Pick the peptide chain and its receptor chains by actual contact.
    from scipy.spatial import cKDTree

    peptide_candidates = [c for c in structure.chains.values()
                          if config.peptide_min_residues <= len(c.residues) <= config.peptide_max_residues]
    receptor_candidates = [c for c in structure.chains.values()
                           if len(c.residues) >= config.receptor_min_residues]
    if not peptide_candidates:
        return Rejection(structure.source_id, "NO_PEPTIDE_CHAIN",
                         f"chain lengths {sorted(len(c.residues) for c in structure.chains.values())}")
    if not receptor_candidates:
        return Rejection(structure.source_id, "NO_RECEPTOR_CHAIN",
                         f"chain lengths {sorted(len(c.residues) for c in structure.chains.values())}")

    best = None
    for pep in sorted(peptide_candidates, key=lambda c: c.chain_id):
        pxyz, pridx = chain_atom_array(pep)
        if len(pxyz) == 0:
            continue
        ptree = cKDTree(pxyz)
        total = 0
        pep_res: set = set()
        rec_res: Dict[str, set] = {}
        rec_chains: List[str] = []
        for rec in sorted(receptor_candidates, key=lambda c: c.chain_id):
            if rec.chain_id == pep.chain_id:
                continue
            rxyz, rridx = chain_atom_array(rec)
            if len(rxyz) == 0:
                continue
            pairs = ptree.query_ball_point(rxyz, config.contact_cutoff)
            n = 0
            hits: set = set()
            for ri, plist in enumerate(pairs):
                if plist:
                    n += len(plist)
                    hits.add(int(rridx[ri]))
                    for pi in plist:
                        pep_res.add(int(pridx[pi]))
            if n:
                total += n
                rec_chains.append(rec.chain_id)
                rec_res[rec.chain_id] = hits
        if total >= config.min_contact_atoms:
            cand = (total, pep.chain_id, tuple(rec_chains), pep_res, rec_res)
            if best is None or (cand[0], ) > (best[0], ):
                best = cand

    if best is None:
        return Rejection(structure.source_id, "NO_INTERFACE",
                         f"fewer than {config.min_contact_atoms} contact atoms")

    total, pep_id, rec_ids, pep_res, rec_res = best
    return Interface(
        source_id=structure.source_id,
        peptide_chain=pep_id,
        receptor_chains=rec_ids,
        n_contact_atoms=total,
        peptide_interface_residues=tuple(sorted(pep_res)),
        receptor_interface_residues={k: tuple(sorted(v)) for k, v in rec_res.items()},
    )
