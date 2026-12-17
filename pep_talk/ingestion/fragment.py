## Extract contiguous 8-30 residue fragments without crossing chain breaks.
## Keep source, chain and residue IDs for provenance.

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

from . import chem
from .parse import Chain, Residue


@dataclass(frozen=True)
class FragmentConfig:
    lengths: Tuple[int, ...] = (8, 12, 16, 20, 25, 30)
    stride: int = 4
    min_length: int = 8
    max_length: int = 30
    ## Minimum fraction of residues with complete side chains.
    min_complete_sidechain_frac: float = 0.70
    ## Minimum overlap with the interface residues.
    min_interface_residues: int = 0
    ## Reject fragments dominated by one amino acid.
    max_homopolymer_frac: float = 0.60
    ## Reject unknown residues (X).
    drop_unknown_residues: bool = True


@dataclass
class Fragment:
    fragment_id: str
    source_id: str
    source_kind: str          ## "pdb" | "afdb" | ...
    chain_id: str
    segment_index: int
    start_index: int          ## index into Chain.residues
    length: int
    res_start_seq: int
    res_start_icode: str
    res_end_seq: int
    res_end_icode: str
    sequence: str
    n_complete_sidechain: int
    n_interface_residues: int
    residues: Sequence[Residue]   ## not serialised; carried for patch extraction

    @property
    def provenance(self) -> str:
        a = f"{self.res_start_seq}{self.res_start_icode.strip()}"
        b = f"{self.res_end_seq}{self.res_end_icode.strip()}"
        return f"{self.source_id}:{self.chain_id}:{a}-{b}"


def _fragment_id(source_id: str, chain_id: str, seg: int,
                 start: int, length: int, sequence: str) -> str:
    payload = f"{source_id}|{chain_id}|{seg}|{start}|{length}|{sequence}"
    digest = hashlib.sha1(payload.encode()).hexdigest()[:10]
    return f"{source_id}_{chain_id}_{start}_{length}_{digest}"


def fragment_chain(chain: Chain,
                   source_id: str,
                   source_kind: str = "pdb",
                   config: FragmentConfig = FragmentConfig(),
                   interface_residues: Iterable[int] = ()) -> List[Fragment]:
    iface = set(int(i) for i in interface_residues)
    out: List[Fragment] = []
    lengths = tuple(L for L in sorted(set(config.lengths))
                    if config.min_length <= L <= config.max_length)

    for seg_index, (seg_start, seg_end) in enumerate(chain.segments):
        seg_len = seg_end - seg_start
        for L in lengths:
            if L > seg_len:
                continue
            last_start = seg_end - L
            starts = list(range(seg_start, last_start + 1, max(1, config.stride)))
            ## Include a window at the chain end so C-terminal residues are covered.
            if starts and starts[-1] != last_start:
                starts.append(last_start)
            for start in starts:
                residues = chain.residues[start:start + L]
                frag = _make_fragment(residues, chain, source_id, source_kind,
                                      seg_index, start, L, iface, config)
                if frag is not None:
                    out.append(frag)
    return out


def _make_fragment(residues: Sequence[Residue], chain: Chain, source_id: str,
                   source_kind: str, seg_index: int, start: int, L: int,
                   iface: set, config: FragmentConfig) -> Optional[Fragment]:
    sequence = "".join(chem.one_letter(r.resname) for r in residues)

    if config.drop_unknown_residues and "X" in sequence:
        return None

    n_complete = sum(1 for r in residues if r.complete_sidechain)
    if n_complete < config.min_complete_sidechain_frac * L:
        return None

    counts: dict = {}
    for ch in sequence:
        counts[ch] = counts.get(ch, 0) + 1
    if max(counts.values()) / L >= config.max_homopolymer_frac:
        return None

    n_iface = sum(1 for i in range(start, start + L) if i in iface)
    if n_iface < config.min_interface_residues:
        return None

    first, last = residues[0], residues[-1]
    return Fragment(
        fragment_id=_fragment_id(source_id, chain.chain_id, seg_index, start, L, sequence),
        source_id=source_id,
        source_kind=source_kind,
        chain_id=chain.chain_id,
        segment_index=seg_index,
        start_index=start,
        length=L,
        res_start_seq=first.resseq,
        res_start_icode=first.icode,
        res_end_seq=last.resseq,
        res_end_icode=last.icode,
        sequence=sequence,
        n_complete_sidechain=n_complete,
        n_interface_residues=n_iface,
        residues=residues,
    )


def whole_segments_as_fragments(chain: Chain, source_id: str,
                                source_kind: str = "pdb",
                                config: FragmentConfig = FragmentConfig(),
                                interface_residues: Iterable[int] = ()) -> List[Fragment]:
    ## Emit each contiguous segment whose length is already in [min, max].
    iface = set(int(i) for i in interface_residues)
    out: List[Fragment] = []
    for seg_index, (seg_start, seg_end) in enumerate(chain.segments):
        L = seg_end - seg_start
        if not (config.min_length <= L <= config.max_length):
            continue
        frag = _make_fragment(chain.residues[seg_start:seg_end], chain, source_id,
                              source_kind, seg_index, seg_start, L, iface, config)
        if frag is not None:
            out.append(frag)
    return out
