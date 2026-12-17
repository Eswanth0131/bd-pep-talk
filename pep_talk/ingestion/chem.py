## Chemical reference tables and atom/residue lookup functions.

from __future__ import annotations

## van der Waals radii (Angstrom), Bondi 1964 / Rowland & Taylor 1996.
VDW_RADII = {
    "H": 1.20, "D": 1.20,
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "F": 1.47,
    "P": 1.80,
    "S": 1.80,
    "CL": 1.75,
    "SE": 1.90,
    "BR": 1.85,
    "I": 1.98,
    "MG": 1.73, "ZN": 1.39, "FE": 2.00, "CA": 2.31, "MN": 1.97,
    "NA": 2.27, "K": 2.75, "CU": 1.40, "NI": 1.63, "CO": 2.00,
}
DEFAULT_VDW = 1.70


STANDARD_AA = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

## Map supported modified residues to their standard parent; drop unmapped residues.
MODRES_MAP = {
    "MSE": "MET",
    "SEC": "CYS", "SEP": "SER", "TPO": "THR", "PTR": "TYR",
    "CSO": "CYS", "CSD": "CYS", "OCS": "CYS", "CME": "CYS", "CSS": "CYS",
    "CSX": "CYS", "SMC": "CYS", "CAS": "CYS",
    "MLY": "LYS", "MLZ": "LYS", "M3L": "LYS", "ALY": "LYS", "KCX": "LYS",
    "LLP": "LYS", "M2L": "LYS",
    "HYP": "PRO",
    "PCA": "GLN",
    "MEN": "ASN", "SNN": "ASN",
    "ASQ": "ASP", "BHD": "ASP", "PHD": "ASP",
    "CGU": "GLU", "PCA_": "GLU",
    "HIC": "HIS", "MHS": "HIS", "NEP": "HIS", "HIP": "HIS",
    "TRQ": "TRP", "TRO": "TRP", "TRF": "TRP",
    "MVA": "VAL", "DVA": "VAL",
    "FME": "MET", "MHO": "MET", "OMT": "MET",
    "AIB": "ALA", "DAL": "ALA", "ORN": "ALA",
    "AGM": "ARG", "ARO": "ARG", "DAR": "ARG",
    "MLE": "LEU", "DLE": "LEU", "NLE": "LEU",
    "IIL": "ILE", "DIL": "ILE",
    "SAC": "SER", "DSN": "SER", "MIS": "SER",
    "DTH": "THR", "ALO": "THR",
    "DPN": "PHE", "PHI": "PHE", "PFF": "PHE",
    "DTY": "TYR", "TYS": "TYR", "YOF": "TYR", "TYI": "TYR",
    "DGL": "GLU", "GMA": "GLU",
    "DGN": "GLN",
    "GL3": "GLY", "GLZ": "GLY", "SAR": "GLY",
    "DPR": "PRO",
    "DAS": "ASP",
    "DSG": "ASN",
    "DHI": "HIS",
    "DTR": "TRP",
    "DCY": "CYS",
    "DLY": "LYS",
    "UNK": None,  ## Known residue with no unambiguous standard parent.
}

## Expected heavy atoms for side-chain completeness and modified-residue cleanup.
BACKBONE_ATOMS = ("N", "CA", "C", "O")
REQUIRED_BACKBONE = ("N", "CA", "C")  ## O may be missing at a chain terminus

SIDECHAIN_ATOMS = {
    "ALA": ("CB",),
    "ARG": ("CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"),
    "ASN": ("CB", "CG", "OD1", "ND2"),
    "ASP": ("CB", "CG", "OD1", "OD2"),
    "CYS": ("CB", "SG"),
    "GLN": ("CB", "CG", "CD", "OE1", "NE2"),
    "GLU": ("CB", "CG", "CD", "OE1", "OE2"),
    "GLY": (),
    "HIS": ("CB", "CG", "ND1", "CD2", "CE1", "NE2"),
    "ILE": ("CB", "CG1", "CG2", "CD1"),
    "LEU": ("CB", "CG", "CD1", "CD2"),
    "LYS": ("CB", "CG", "CD", "CE", "NZ"),
    "MET": ("CB", "CG", "SD", "CE"),
    "PHE": ("CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"),
    "PRO": ("CB", "CG", "CD"),
    "SER": ("CB", "OG"),
    "THR": ("CB", "OG1", "CG2"),
    "TRP": ("CB", "CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"),
    "TYR": ("CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"),
    "VAL": ("CB", "CG1", "CG2"),
}
ALLOWED_ATOMS = {
    r: frozenset(BACKBONE_ATOMS + sc + ("OXT",)) for r, sc in SIDECHAIN_ATOMS.items()
}

## Kyte & Doolittle hydropathy index.
HYDROPATHY = {
    "ILE": 4.5, "VAL": 4.2, "LEU": 3.8, "PHE": 2.8, "CYS": 2.5,
    "MET": 1.9, "ALA": 1.8, "GLY": -0.4, "THR": -0.7, "SER": -0.8,
    "TRP": -0.9, "TYR": -1.3, "PRO": -1.6, "HIS": -3.2, "GLU": -3.5,
    "GLN": -3.5, "ASP": -3.5, "ASN": -3.5, "LYS": -3.9, "ARG": -4.5,
}

## Formal side-chain charges at pH 7 for the screened-Coulomb proxy.
## This is not a Poisson-Boltzmann calculation (MaSIF uses APBS).
FORMAL_CHARGES = {
    ("ARG", "NH1"): 0.5, ("ARG", "NH2"): 0.5,
    ("LYS", "NZ"): 1.0,
    ("ASP", "OD1"): -0.5, ("ASP", "OD2"): -0.5,
    ("GLU", "OE1"): -0.5, ("GLU", "OE2"): -0.5,
    ("HIS", "ND1"): 0.05, ("HIS", "NE2"): 0.05,
}

## Hydrogen-bond donor / acceptor heavy atoms.
HBOND_DONORS = frozenset({
    ("ANY", "N"),
    ("ARG", "NE"), ("ARG", "NH1"), ("ARG", "NH2"),
    ("ASN", "ND2"), ("GLN", "NE2"),
    ("HIS", "ND1"), ("HIS", "NE2"),
    ("LYS", "NZ"), ("TRP", "NE1"),
    ("SER", "OG"), ("THR", "OG1"), ("TYR", "OH"), ("CYS", "SG"),
})
HBOND_ACCEPTORS = frozenset({
    ("ANY", "O"), ("ANY", "OXT"),
    ("ASN", "OD1"), ("ASP", "OD1"), ("ASP", "OD2"),
    ("GLN", "OE1"), ("GLU", "OE1"), ("GLU", "OE2"),
    ("HIS", "ND1"), ("HIS", "NE2"),
    ("SER", "OG"), ("THR", "OG1"), ("TYR", "OH"),
    ("MET", "SD"), ("CYS", "SG"),
})


def is_donor(resname: str, atom: str) -> bool:
    return ("ANY", atom) in HBOND_DONORS or (resname, atom) in HBOND_DONORS


def is_acceptor(resname: str, atom: str) -> bool:
    return ("ANY", atom) in HBOND_ACCEPTORS or (resname, atom) in HBOND_ACCEPTORS


def vdw_radius(element: str) -> float:
    return VDW_RADII.get(element.upper(), DEFAULT_VDW)


def one_letter(resname: str) -> str:
    if resname in STANDARD_AA:
        return STANDARD_AA[resname]
    parent = MODRES_MAP.get(resname)
    if parent:
        return STANDARD_AA.get(parent, "X")
    return "X"


def element_from_atom_name(name: str) -> str:
    ## Fallback element inference for files with a blank element column.
    name = name.strip()
    if not name:
        return "C"
    ## Leading-digit atom names denote hydrogen in the PDB convention.
    if name[0].isdigit():
        return "H"
    two = name[:2].upper()
    if two in ("SE", "ZN", "MG", "FE", "MN", "CL", "BR", "NA", "CU", "NI", "CO"):
        return two
    return name[0].upper()
