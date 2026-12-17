## Load and filter annotated Propedia peptide-protein complexes.
## Reference: Martins et al., BMC Bioinformatics (2021); https://bioinfo.dcc.ufmg.br/propedia2

from __future__ import annotations

import csv
import gzip
import os
from dataclasses import dataclass
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

## Column positions in propedia26_v17.tsv.  The file has no header row.
COL_ID = 0
COL_RECEPTOR_LEN = 1
COL_PEPTIDE_LEN = 2
COL_PEPTIDE_SEQ = 3
COL_TITLE = 4
COL_CLASS = 5
COL_RESOLUTION = 12
COL_METHOD = 13

## Use the complex archive, containing the receptor and peptide together.
DOWNLOAD_BASE = "https://bioinfo.dcc.ufmg.br/propedia2/public/download"
BULK_ARCHIVES = {
    "complex": f"{DOWNLOAD_BASE}/complex.zip",
    "peptide": f"{DOWNLOAD_BASE}/peptide.zip",
    "receptor": f"{DOWNLOAD_BASE}/receptor.zip",
    "interface": f"{DOWNLOAD_BASE}/interface.zip",
}
## Per-complex URL, for a filtered subset or for retrying individual failures.
PER_COMPLEX_URL = "https://bioinfo.dcc.ufmg.br/propedia2/public/data/db/pdb/{first}/{cid}.pdb"


@dataclass(frozen=True)
class PropediaEntry:
    complex_id: str          ## e.g. "1WRZ-B-A"
    pdb_id: str              ## "1WRZ"
    peptide_chain: str       ## "B"
    receptor_chain: str      ## "A"
    peptide_len: int
    receptor_len: int
    peptide_seq: str
    title: str
    complex_class: str
    resolution: Optional[float]
    method: str              ## "XRAY", "NMR", "EM", ...

    @property
    def filename(self) -> str:
        return f"{self.complex_id}.pdb"

    @property
    def shard(self) -> str:
        ## Propedia shards its files by the PDB id's first character.
        return self.complex_id[0]


@dataclass(frozen=True)
class TableFilter:
    min_peptide_len: int = 8
    max_peptide_len: int = 30
    min_receptor_len: int = 50
    max_resolution: Optional[float] = 3.5
    methods: Tuple[str, ...] = ("XRAY",)
    ## Optional sequence deduplication with clusters/seq100_clusters-NR.tsv.
    nonredundant_list: Optional[str] = None
    require_sequence: bool = True


def _open(path: str):
    return gzip.open(path, "rt", errors="replace") if path.endswith(".gz") \
        else open(path, "rt", errors="replace")


def parse_complex_id(cid: str) -> Optional[Tuple[str, str, str]]:
    ## '1WRZ-B-A' -> ('1WRZ', 'B', 'A'). None if it does not fit the shape.
    parts = cid.strip().split("-")
    if len(parts) != 3:
        return None
    pdb, pep, rec = parts
    if not pdb or not pep or not rec:
        return None
    return pdb.upper(), pep, rec


def load_table(path: str, filt: TableFilter = TableFilter()
               ) -> Tuple[List[PropediaEntry], Dict[str, int]]:
    drops: Dict[str, int] = {}

    def drop(reason: str) -> None:
        drops[reason] = drops.get(reason, 0) + 1

    nr: Optional[set] = None
    if filt.nonredundant_list:
        nr = set()
        with _open(filt.nonredundant_list) as fh:
            for line in fh:
                for tok in line.replace(",", "\t").split():
                    if parse_complex_id(tok):
                        nr.add(tok.strip())

    kept: List[PropediaEntry] = []
    seen: set = set()

    with _open(path) as fh:
        for row in csv.reader(fh, delimiter="\t"):
            if len(row) <= COL_METHOD:
                drop("SHORT_ROW")
                continue
            cid = row[COL_ID].strip()
            parsed = parse_complex_id(cid)
            if not parsed:
                drop("BAD_COMPLEX_ID")
                continue
            if cid in seen:
                drop("DUPLICATE_ROW")
                continue
            seen.add(cid)
            pdb_id, pep_ch, rec_ch = parsed

            try:
                rec_len = int(row[COL_RECEPTOR_LEN])
                pep_len = int(row[COL_PEPTIDE_LEN])
            except ValueError:
                drop("BAD_LENGTHS")
                continue

            seq = row[COL_PEPTIDE_SEQ].strip().upper()
            if filt.require_sequence and not seq:
                drop("NO_PEPTIDE_SEQUENCE")
                continue
            ## Check the peptide length to catch swapped receptor and peptide columns.
            if seq and abs(len(seq) - pep_len) > 1:
                drop("LENGTH_SEQUENCE_MISMATCH")
                continue

            if not (filt.min_peptide_len <= pep_len <= filt.max_peptide_len):
                drop("PEPTIDE_LENGTH_OUT_OF_RANGE")
                continue
            if rec_len < filt.min_receptor_len:
                drop("RECEPTOR_TOO_SHORT")
                continue

            method = row[COL_METHOD].strip().upper()
            if filt.methods and method not in filt.methods:
                drop(f"METHOD_{method or 'BLANK'}")
                continue

            res_raw = row[COL_RESOLUTION].strip()
            resolution = None
            if res_raw:
                try:
                    resolution = float(res_raw)
                except ValueError:
                    resolution = None
            if (filt.max_resolution is not None and method == "XRAY"):
                if resolution is None:
                    drop("NO_RESOLUTION")
                    continue
                if resolution > filt.max_resolution:
                    drop("LOW_RESOLUTION")
                    continue

            if nr is not None and cid not in nr:
                drop("REDUNDANT")
                continue

            kept.append(PropediaEntry(
                complex_id=cid, pdb_id=pdb_id, peptide_chain=pep_ch,
                receptor_chain=rec_ch, peptide_len=pep_len,
                receptor_len=rec_len, peptide_seq=seq,
                title=row[COL_TITLE].strip() if len(row) > COL_TITLE else "",
                complex_class=row[COL_CLASS].strip() if len(row) > COL_CLASS else "",
                resolution=resolution, method=method,
            ))
    return kept, drops


def write_manifest(entries: Sequence[PropediaEntry], path: str) -> None:
    ## One line per complex: id, pdb, peptide chain, receptor chain, length.
    with open(path, "w") as fh:
        fh.write("#complex_id\tpdb_id\tpeptide_chain\treceptor_chain\t"
                 "peptide_len\treceptor_len\tresolution\tmethod\tpeptide_seq\n")
        for e in entries:
            fh.write(f"{e.complex_id}\t{e.pdb_id}\t{e.peptide_chain}\t"
                     f"{e.receptor_chain}\t{e.peptide_len}\t{e.receptor_len}\t"
                     f"{'' if e.resolution is None else e.resolution}\t"
                     f"{e.method}\t{e.peptide_seq}\n")


def read_manifest(path: str) -> List[PropediaEntry]:
    out: List[PropediaEntry] = []
    with _open(path) as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 8:
                continue
            res = None
            if f[6]:
                try:
                    res = float(f[6])
                except ValueError:
                    res = None
            out.append(PropediaEntry(
                complex_id=f[0], pdb_id=f[1], peptide_chain=f[2],
                receptor_chain=f[3], peptide_len=int(f[4]),
                receptor_len=int(f[5]), peptide_seq=f[8] if len(f) > 8 else "",
                title="", complex_class="", resolution=res, method=f[7]))
    return out


def locate(entry: PropediaEntry, root: str) -> Optional[str]:
    ## Find a complex's PDB file under `root`, trying the layouts Propedia uses.
    candidates = (
        os.path.join(root, entry.filename),
        os.path.join(root, entry.shard, entry.filename),
        os.path.join(root, "complex", entry.filename),
        os.path.join(root, "complex", entry.shard, entry.filename),
        os.path.join(root, entry.filename + ".gz"),
        os.path.join(root, entry.shard, entry.filename + ".gz"),
    )
    for c in candidates:
        if os.path.exists(c):
            return c
    return None


def summarise(entries: Sequence[PropediaEntry]) -> Dict[str, object]:
    if not entries:
        return {"n": 0}
    lens = sorted(e.peptide_len for e in entries)
    classes: Dict[str, int] = {}
    for e in entries:
        classes[e.complex_class or "(none)"] = classes.get(e.complex_class or "(none)", 0) + 1
    top = sorted(classes.items(), key=lambda kv: -kv[1])[:8]
    return {
        "n": len(entries),
        "distinct_pdb_entries": len({e.pdb_id for e in entries}),
        "distinct_peptide_sequences": len({e.peptide_seq for e in entries if e.peptide_seq}),
        "peptide_len_min": lens[0],
        "peptide_len_median": lens[len(lens) // 2],
        "peptide_len_max": lens[-1],
        "top_classes": top,
    }
