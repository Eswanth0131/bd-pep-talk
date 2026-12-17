## Extract interface patches and write Parquet shards.

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

## Limit BLAS/OpenMP threads before loading NumPy to avoid oversubscription.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np

from . import fragment as frag_mod
from . import patches as patch_mod
from . import propedia as prop_mod
from .fragment import Fragment, FragmentConfig
from .parse import (Chain, InterfaceConfig, ParseConfig, Rejection,
                    assign_interface, parse_structure, residue_atom_array)
from .patches import PatchConfig, SurfaceConfig
from .writer import (PatchParquetWriter, file_metadata, patch_to_row,
                     write_rejections)


def merge_chains(chains: Sequence[Chain]) -> List:
    out: List = []
    for c in sorted(chains, key=lambda c: c.chain_id):
        out.extend(c.residues)
    return out


def contact_residues(res_a: Sequence, res_b: Sequence, cutoff: float = 5.0
                     ) -> Tuple[List[int], List[int], int]:
    ## Residue indices in contact across two residue lists, + contact count.
    from scipy.spatial import cKDTree
    axyz, aridx = residue_atom_array(res_a)
    bxyz, bridx = residue_atom_array(res_b)
    if len(axyz) == 0 or len(bxyz) == 0:
        return [], [], 0
    pairs = cKDTree(axyz).query_ball_point(bxyz, cutoff)
    a_hits, b_hits, n = set(), set(), 0
    for bi, alist in enumerate(pairs):
        if alist:
            n += len(alist)
            b_hits.add(int(bridx[bi]))
            for ai in alist:
                a_hits.add(int(aridx[ai]))
    return sorted(a_hits), sorted(b_hits), n


def _reject_row(r: Rejection, stage: str) -> Dict:
    return {"source_id": r.source_id, "path": r.path, "stage": stage,
            "code": r.code, "reason": r.reason, "detail": r.detail}


def _binder_rows(fragment: Fragment, interface, surf_cfg, patch_cfg) -> List[Dict]:
    ## Convert chain-wide interface indices to fragment-local indices.
    local_iface = [i - fragment.start_index for i in interface
                   if fragment.start_index <= i < fragment.start_index + fragment.length]
    patches = patch_mod.extract_patches(
        fragment.residues, source_id=fragment.source_id, chain_id=fragment.chain_id,
        side="binder", fragment_id=fragment.fragment_id, source_kind=fragment.source_kind,
        surface_config=surf_cfg, patch_config=patch_cfg,
        interface_residue_indices=local_iface, centers_on_interface_only=True)
    return [patch_to_row(p, fragment=fragment) for p in patches]


def _peptide_fragments(chain, source_id, source_kind, interface, frag_cfg):
    ## Keep intact peptides when possible; fall back to sliding windows.
    options = dict(source_id=source_id, source_kind=source_kind, config=frag_cfg,
                   interface_residues=interface)
    return (frag_mod.whole_segments_as_fragments(chain, **options)
            or frag_mod.fragment_chain(chain, **options))


def process_pair(path_a: str, path_b: str, source_id: str,
                 parse_cfg: ParseConfig, surf_cfg: SurfaceConfig,
                 patch_cfg: PatchConfig, frag_cfg: FragmentConfig,
                 ) -> Tuple[List[Dict], List[Dict], Dict]:
    rejections: List[Dict] = []
    notes: Counter = Counter()

    sa = parse_structure(path_a, source_id=f"{source_id}_A", config=parse_cfg)
    if isinstance(sa, Rejection):
        return [], [_reject_row(sa, "parse")], {}
    sb = parse_structure(path_b, source_id=f"{source_id}_B", config=parse_cfg)
    if isinstance(sb, Rejection):
        return [], [_reject_row(sb, "parse")], {}
    notes.update(sa.notes)
    notes.update(sb.notes)

    ## All chains in each file belong to that side of the interface.
    res_a = merge_chains(list(sa.chains.values()))
    res_b = merge_chains(list(sb.chains.values()))
    a_iface, b_iface, n_contacts = contact_residues(res_a, res_b, 5.0)
    if n_contacts < 20:
        return [], [_reject_row(Rejection(source_id, "NO_INTERFACE",
                                          f"{n_contacts} contact atoms", path_a), "interface")], {}

    rows: List[Dict] = []
    stats: Dict = {"n_contacts": n_contacts,
                   "n_iface_res_target": len(a_iface),
                   "n_iface_res_binder": len(b_iface)}

    t0 = time.time()
    target_patches = patch_mod.extract_patches(
        res_a, source_id=source_id, chain_id="A", side="target",
        source_kind="pdb", surface_config=surf_cfg, patch_config=patch_cfg,
        interface_residue_indices=a_iface, centers_on_interface_only=True)
    stats["t_target_s"] = round(time.time() - t0, 2)
    stats["n_target_patches"] = len(target_patches)
    for p in target_patches:
        rows.append(patch_to_row(p))

    ## Build each binder surface from the isolated fragment, like a free peptide.
    t0 = time.time()
    n_fragments = 0
    n_bp = 0
    offset = 0
    for cb in sorted(sb.chains.values(), key=lambda c: c.chain_id):
        local_iface = sorted(i - offset for i in b_iface
                             if 0 <= i - offset < len(cb.residues))
        frags = frag_mod.fragment_chain(
            cb, source_id=source_id, source_kind="pdb", config=frag_cfg,
            interface_residues=local_iface)
        n_fragments += len(frags)
        for f in frags:
            binder_rows = _binder_rows(f, local_iface, surf_cfg, patch_cfg)
            rows.extend(binder_rows)
            n_bp += len(binder_rows)
        offset += len(cb.residues)
    stats["n_fragments"] = n_fragments
    stats["t_binder_s"] = round(time.time() - t0, 2)
    stats["n_binder_patches"] = n_bp
    stats["notes"] = dict(notes)
    return rows, rejections, stats


def process_complex(path: str, source_id: str,
                    parse_cfg: ParseConfig, iface_cfg: InterfaceConfig,
                    surf_cfg: SurfaceConfig, patch_cfg: PatchConfig,
                    frag_cfg: FragmentConfig,
                    ) -> Tuple[List[Dict], List[Dict], Dict]:
    s = parse_structure(path, source_id=source_id, config=parse_cfg)
    if isinstance(s, Rejection):
        return [], [_reject_row(s, "parse")], {}
    iface = assign_interface(s, iface_cfg)
    if isinstance(iface, Rejection):
        iface.path = path
        return [], [_reject_row(iface, "interface")], {}

    rows: List[Dict] = []
    stats: Dict = {"n_contacts": iface.n_contact_atoms, "notes": dict(s.notes),
                   "peptide_chain": iface.peptide_chain,
                   "receptor_chains": list(iface.receptor_chains)}

    ## Merge receptor chains so interfaces between chains stay buried.
    ## Exclude the peptide to match the unbound target used during search.
    receptor_chains = [s.chains[rc] for rc in iface.receptor_chains]
    receptor_residues = merge_chains(receptor_chains)

    ## Shift per-chain interface indices into the merged chain.
    merged_iface: List[int] = []
    offset = 0
    for chain in sorted(receptor_chains, key=lambda c: c.chain_id):
        for i in iface.receptor_interface_residues.get(chain.chain_id, ()):
            merged_iface.append(i + offset)
        offset += len(chain.residues)

    n_tp = 0
    for p in patch_mod.extract_patches(
            receptor_residues, source_id=source_id,
            chain_id="+".join(sorted(iface.receptor_chains)), side="target",
            source_kind="pdb", surface_config=surf_cfg, patch_config=patch_cfg,
            interface_residue_indices=sorted(merged_iface),
            centers_on_interface_only=True):
        rows.append(patch_to_row(p))
        n_tp += 1
    stats["n_target_patches"] = n_tp

    pep = s.chains[iface.peptide_chain]
    frags = _peptide_fragments(pep, source_id, "pdb",
                               iface.peptide_interface_residues, frag_cfg)
    stats["n_fragments"] = len(frags)
    for f in frags:
        rows.extend(_binder_rows(f, iface.peptide_interface_residues, surf_cfg, patch_cfg))
    stats["n_binder_patches"] = len(rows) - n_tp
    return rows, [], stats


def process_propedia(entry, path: str,
                     parse_cfg: ParseConfig, iface_cfg: InterfaceConfig,
                     surf_cfg: SurfaceConfig,
                     patch_cfg: PatchConfig, frag_cfg: FragmentConfig,
                     *, named_chains_only: bool = False,
                     ) -> Tuple[List[Dict], List[Dict], Dict]:
    chain_ids = ({entry.peptide_chain, entry.receptor_chain}
                 if named_chains_only else None)
    s = parse_structure(path, source_id=entry.complex_id, config=parse_cfg,
                        chain_ids=chain_ids)
    if isinstance(s, Rejection):
        return [], [_reject_row(s, "parse")], {}

    pep = s.chains.get(entry.peptide_chain)
    rec = s.chains.get(entry.receptor_chain)
    if pep is None:
        return [], [_reject_row(Rejection(
            entry.complex_id, "PEPTIDE_CHAIN_ABSENT",
            f"table says chain {entry.peptide_chain}; file has "
            f"{sorted(s.chains)}", path), "interface")], {}
    if rec is None:
        return [], [_reject_row(Rejection(
            entry.complex_id, "RECEPTOR_CHAIN_ABSENT",
            f"table says chain {entry.receptor_chain}; file has "
            f"{sorted(s.chains)}", path), "interface")], {}

    ## Use all non-peptide chains as the receptor unless named_chains_only is set.
    ## Neighboring receptor chains occlude each other's surfaces.
    receptor_chains = ([rec] if named_chains_only else
                       [c for cid, c in sorted(s.chains.items())
                        if cid != entry.peptide_chain])
    receptor_residues = merge_chains(receptor_chains)

    rec_iface, pep_iface, n_contacts = contact_residues(
        receptor_residues, pep.residues, iface_cfg.contact_cutoff)
    if n_contacts < iface_cfg.min_contact_atoms:
        return [], [_reject_row(Rejection(
            entry.complex_id, "NO_INTERFACE",
            f"{n_contacts} contact atoms (floor "
            f"{iface_cfg.min_contact_atoms}) between chains "
            f"{entry.receptor_chain} and {entry.peptide_chain}",
            path), "interface")], {}

    rows: List[Dict] = []
    stats: Dict = {"n_contacts": n_contacts, "notes": dict(s.notes),
                   "peptide_chain": entry.peptide_chain,
                   "receptor_chains": [c.chain_id for c in receptor_chains],
                   "peptide_len_table": entry.peptide_len,
                   "peptide_len_parsed": len(pep.residues),
                   "resolution": entry.resolution, "method": entry.method,
                   "n_iface_res_target": len(rec_iface),
                   "n_iface_res_binder": len(pep_iface)}

    n_tp = 0
    for p in patch_mod.extract_patches(
            receptor_residues, source_id=entry.complex_id,
            chain_id=entry.receptor_chain, side="target", source_kind="propedia",
            surface_config=surf_cfg, patch_config=patch_cfg,
            interface_residue_indices=rec_iface,
            centers_on_interface_only=True):
        rows.append(patch_to_row(p))
        n_tp += 1
    stats["n_target_patches"] = n_tp

    frags = _peptide_fragments(pep, entry.complex_id, "propedia", pep_iface, frag_cfg)
    stats["n_fragments"] = len(frags)
    for f in frags:
        rows.extend(_binder_rows(f, pep_iface, surf_cfg, patch_cfg))
    stats["n_binder_patches"] = len(rows) - n_tp
    return rows, [], stats


def job_label(mode: str, job) -> str:
    return str(job[0].complex_id if mode == "propedia" else job[0])


def job_path(mode: str, job) -> str:
    return str(job[-1])


def run_one(mode: str, job, parse_cfg, iface_cfg, surf_cfg, patch_cfg, frag_cfg):
    if mode == "propedia":
        entry, path = job
        return process_propedia(entry, path, parse_cfg, iface_cfg, surf_cfg,
                                patch_cfg,
                                frag_cfg)
    if mode == "pair":
        sid, pa_, pb_ = job
        return process_pair(pa_, pb_, sid, parse_cfg, surf_cfg, patch_cfg,
                            frag_cfg)
    sid, p = job
    return process_complex(p, sid, parse_cfg, iface_cfg, surf_cfg, patch_cfg,
                           frag_cfg)


_POOL_CFG: Optional[Tuple] = None


def _pool_init(cfgs: Tuple) -> None:
    global _POOL_CFG
    _POOL_CFG = cfgs


def _pool_task(packed):
    ## Return per-entry failures instead of aborting the worker pool.
    mode, job = packed
    label = job_label(mode, job)
    try:
        rows, rej, st = run_one(mode, job, *_POOL_CFG)  # type: ignore[misc]
        return label, rows, rej, st, None
    except Exception as exc:  # noqa: BLE001 - an unexpected failure is a data point
        return label, [], [], None, f"{type(exc).__name__}: {exc}"


class ShardedWriter:
    ## Patches written as a directory of Parquet shards, not one file.

    def __init__(self, out_dir: str, metadata=None, rows_per_shard: int = 50000,
                 tag: str = "0"):
        self.dir = out_dir
        os.makedirs(self.dir, exist_ok=True)
        self.metadata = metadata
        self.rows_per_shard = max(1, rows_per_shard)
        self.tag = tag
        self.n_rows = 0
        self.shards: List[str] = []
        self._w: Optional[PatchParquetWriter] = None
        self._rows_in_shard = 0

    def _open(self) -> None:
        name = f"part-{self.tag}-{len(self.shards):05d}.parquet"
        path = os.path.join(self.dir, name)
        self._w = PatchParquetWriter(path, metadata=self.metadata)
        self.shards.append(path)
        self._rows_in_shard = 0

    def write(self, rows: Sequence[Dict]) -> None:
        if not rows:
            return
        if self._w is None:
            self._open()
        self._w.write(rows)
        self.n_rows += len(rows)
        self._rows_in_shard += len(rows)
        if self._rows_in_shard >= self.rows_per_shard:
            self._w.close()
            self._w = None

    def close(self) -> None:
        if self._w is not None:
            self._w.close()
            self._w = None

    def total_bytes(self) -> int:
        return sum(os.path.getsize(p) for p in self.shards
                   if os.path.exists(p))


def read_done(path: str) -> set:
    if not os.path.exists(path):
        return set()
    with open(path) as fh:
        return {line.strip() for line in fh if line.strip()}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Pep Talk Phase 1 pipeline")
    ap.add_argument("--mode", choices=("peptide", "pair", "propedia"), required=True)
    ap.add_argument("--manifest", help="mode=propedia: the filtered manifest")
    ap.add_argument("--structures", help="mode=propedia: folder of downloaded complexes")
    ap.add_argument("--inputs", nargs="*", default=[],
                    help="mode=peptide: structure files")
    ap.add_argument("--pairs", help="mode=pair: file with '<id> <file_a> <file_b>' per line")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--patch-points", type=int, default=128)
    ap.add_argument("--geodesic-radius", type=float, default=9.0)
    ap.add_argument("--center-spacing", type=float, default=3.0)
    ap.add_argument("--max-patches", type=int, default=2048)
    ap.add_argument("--surface-spacing", type=float, default=1.0)
    ap.add_argument("--frag-lengths", default="10,16,24",
                    help="window lengths to cut; the full 8..30 range is a "
                         "~23x multiplier on library size, so it is opt-in")
    ap.add_argument("--frag-stride", type=int, default=8)
    ap.add_argument("--frag-min-interface-residues", type=int, default=4,
                    help="binder fragments must touch the interface this much; "
                         "0 keeps every window (library mode, Phase 3)")
    ap.add_argument("--workers", type=int, default=1,
                    help="worker processes; 0 means one per CPU.  Each handles "
                         "whole structures, so scaling is close to linear")
    ap.add_argument("--resume", action="store_true",
                    help="skip ids already listed in <out>/done.txt and write "
                         "new shards alongside the existing ones")
    ap.add_argument("--rows-per-shard", type=int, default=50000)
    ap.add_argument("--contact-cutoff", type=float,
                    default=InterfaceConfig.contact_cutoff,
                    help="heavy-atom distance in Angstrom that counts as a "
                         "contact between the peptide and the receptor")
    ap.add_argument("--min-contact-atoms", type=int,
                    default=InterfaceConfig.min_contact_atoms,
                    help="how many contacting atom pairs a complex needs "
                         "before it counts as an interface at all. Propedia "
                         "calls some pairs a complex that have only a couple "
                         "of atoms within the cutoff, which look more like "
                         "crystal packing than binding; this is the floor "
                         "that excludes them, and lowering it admits more "
                         "complexes and more marginal ones.")
    ap.add_argument("--shuffle-seed", type=int, default=0,
                    help="shuffle the job order with this seed before --limit, "
                         "so a truncated run is a random sample of the input "
                         "rather than its alphabetical head.  0 keeps order")
    args = ap.parse_args(argv)

    from ..build_info import announce
    announce()

    os.makedirs(args.out, exist_ok=True)
    all_rejects_pre: List[Dict] = []
    parse_cfg = ParseConfig()
    iface_cfg = InterfaceConfig(contact_cutoff=args.contact_cutoff,
                                min_contact_atoms=args.min_contact_atoms)
    surf_cfg = SurfaceConfig(target_spacing=args.surface_spacing)
    patch_cfg = PatchConfig(geodesic_radius=args.geodesic_radius,
                            n_points=args.patch_points,
                            center_spacing=args.center_spacing,
                            max_patches=args.max_patches)
    frag_cfg = FragmentConfig(
        lengths=tuple(int(x) for x in args.frag_lengths.split(",") if x.strip()),
        stride=args.frag_stride,
        min_interface_residues=args.frag_min_interface_residues)

    jobs: List[Tuple] = []
    if args.mode == "propedia":
        if not (args.manifest and args.structures):
            ap.error("--manifest and --structures are required for --mode propedia")
        missing = 0
        for e in prop_mod.read_manifest(args.manifest):
            found = prop_mod.locate(e, args.structures)
            if found is None:
                missing += 1
                all_rejects_pre.append({
                    "source_id": e.complex_id, "path": None, "stage": "fetch",
                    "code": "STRUCTURE_NOT_DOWNLOADED",
                    "reason": "manifest row has no file under --structures",
                    "detail": e.filename})
                continue
            jobs.append((e, found))
        if missing:
            print(f"{missing:,} manifest rows have no downloaded structure; "
                  f"they are recorded as STRUCTURE_NOT_DOWNLOADED", file=sys.stderr)
    elif args.mode == "pair":
        if not args.pairs:
            ap.error("--pairs is required for --mode pair")
        with open(args.pairs) as fh:
            for line in fh:
                parts = line.split()
                if len(parts) == 3:
                    jobs.append(tuple(parts))
    else:
        for p in args.inputs:
            jobs.append((os.path.basename(p).split(".")[0], p))
    if args.shuffle_seed:
        ## Shuffle with a seed so --limit does not select an alphabetical slice.
        import random
        random.Random(args.shuffle_seed).shuffle(jobs)
    done_path = os.path.join(args.out, "done.txt")
    done = read_done(done_path) if args.resume else set()
    if done:
        before = len(jobs)
        jobs = [j for j in jobs if job_label(args.mode, j) not in done]
        print(f"resuming: {before - len(jobs):,} of {before:,} already done",
              file=sys.stderr)
    ## Apply --limit after filtering completed inputs so resuming makes progress.
    if args.limit:
        jobs = jobs[:args.limit]
    if not args.resume and os.path.exists(done_path):
        os.remove(done_path)

    meta = file_metadata(parse_cfg, surf_cfg, patch_cfg, frag_cfg,
                         extra={"peptalk.phase": "1", "peptalk.mode": args.mode})
    writer = ShardedWriter(os.path.join(args.out, "patches"), metadata=meta,
                           rows_per_shard=args.rows_per_shard,
                           tag=time.strftime("%Y%m%d%H%M%S"))

    all_rejects: List[Dict] = list(all_rejects_pre)
    all_stats: List[Dict] = []
    notes_total: Counter = Counter()
    t_start = time.time()
    n_workers = args.workers if args.workers > 0 else (os.cpu_count() or 1)
    n_workers = max(1, min(n_workers, max(1, len(jobs))))
    done_fh = open(done_path, "a", buffering=1)

    paths = {job_label(args.mode, j): job_path(args.mode, j) for j in jobs}

    def consume(i: int, label: str, rows, rej, st, err) -> None:
        if err is not None:
            all_rejects.append({"source_id": label, "path": paths.get(label),
                                "stage": "patch", "code": "UNEXPECTED_ERROR",
                                "reason": "unhandled exception in the pipeline",
                                "detail": err})
            print(f"[{i}/{len(jobs)}] {label}  ERROR {err}", file=sys.stderr)
            ## Record deterministic failures as completed inputs.
            done_fh.write(label + "\n")
            return
        ## Flush each structure to keep memory bounded.
        writer.write(rows)
        all_rejects.extend(rej)
        if st:
            st["source_id"] = label
            notes_total.update(st.pop("notes", {}))
            all_stats.append(st)
        done_fh.write(label + "\n")
        rate = i / max(1e-9, time.time() - t_start)
        eta = (len(jobs) - i) / rate if rate else 0
        print(f"[{i}/{len(jobs)}] {label}  patches={writer.n_rows}  "
              f"rejects={len(all_rejects)}  {rate*3600:.0f}/h  "
              f"eta={eta/3600:.1f}h", flush=True)

    if n_workers == 1:
        for i, job in enumerate(jobs, 1):
            label = job_label(args.mode, job)
            try:
                rows, rej, st = run_one(args.mode, job, parse_cfg, iface_cfg,
                                        surf_cfg, patch_cfg, frag_cfg)
                err = None
            except Exception as exc:  # noqa: BLE001
                rows, rej, st, err = [], [], None, f"{type(exc).__name__}: {exc}"
            consume(i, label, rows, rej, st, err)
            del rows
    else:
        cfgs = (parse_cfg, iface_cfg, surf_cfg, patch_cfg, frag_cfg)
        ctx = mp.get_context("spawn" if sys.platform == "win32" else "fork")
        packed = [(args.mode, j) for j in jobs]
        print(f"running {len(jobs):,} structures on {n_workers} workers",
              file=sys.stderr)
        with ctx.Pool(n_workers, initializer=_pool_init,
                      initargs=(cfgs,)) as pool:
            ## Small chunks balance workers when structures have different processing costs.
            for i, out in enumerate(
                    pool.imap_unordered(_pool_task, packed, chunksize=1), 1):
                consume(i, *out)
                del out

    writer.close()
    done_fh.close()
    elapsed = time.time() - t_start
    n_patches = writer.n_rows
    n_bytes = writer.total_bytes()

    rej_path = os.path.join(args.out, "rejections.parquet")
    write_rejections(all_rejects, rej_path)

    report = {
        "n_inputs": len(jobs),
        "n_patches": n_patches,
        "contact_cutoff": iface_cfg.contact_cutoff,
        "min_contact_atoms": iface_cfg.min_contact_atoms,
        "n_rejected": len(all_rejects),
        "rejection_counts": dict(Counter(r["code"] for r in all_rejects)),
        "parser_notes": dict(notes_total),
        "elapsed_s": round(elapsed, 1),
        "s_per_input": round(elapsed / max(1, len(jobs)), 2),
        "workers": n_workers,
        "core_seconds_per_input": round(elapsed * n_workers / max(1, len(jobs)), 2),
        "inputs_per_hour": round(len(jobs) / max(1e-9, elapsed) * 3600, 1),
        "shards": len(writer.shards),
        "parquet_bytes": n_bytes,
        "bytes_per_patch": round(n_bytes / n_patches, 1) if n_patches else 0,
        "per_structure": all_stats,
    }
    with open(os.path.join(args.out, "report.json"), "w") as fh:
        json.dump(report, fh, indent=2)

    print("\n=== Phase 1 report ===")
    print(json.dumps({k: v for k, v in report.items() if k != "per_structure"},
                     indent=2))

    ## Fail if no patches were extracted; an empty run is not a successful ingestion.
    if n_patches == 0:
        top = sorted(report["rejection_counts"].items(),
                     key=lambda kv: -kv[1])[:3]
        print("\n*** NO PATCHES WERE EXTRACTED -- this run produced nothing. "
              f"{report['n_rejected']:,} inputs were rejected. "
              f"Top reasons: {top}. "
              "If that reason is STRUCTURE_NOT_DOWNLOADED, the structures "
              "never arrived: check the fetch step's failed.txt before "
              "running anything downstream.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
