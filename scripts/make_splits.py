#!/usr/bin/env python3
## Build leakage-aware 85/10/5 training, validation and test splits.

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Sequence, Set, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pep_talk.ingestion.propedia import read_manifest  # noqa: E402

SPLITS = ("train", "val", "test")
DEFAULT_SHARES = (0.85, 0.10, 0.05)


class Union:
    ## Union-find for merging overlapping interface clusters.

    def __init__(self) -> None:
        self.parent: Dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            ## Choose the smaller root so grouping is deterministic.
            lo, hi = sorted((ra, rb))
            self.parent[hi] = lo


def load_groups(path: str) -> List[List[str]]:
    groups: List[List[str]] = []
    with open(path) as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            members = [m.strip() for m in parts[-1].split(",") if m.strip()]
            if parts[0].strip() and "-" in parts[0]:
                members.append(parts[0].strip())   ## the NR layout's own id
            if len(members) > 1:
                groups.append(members)
    return groups


def load_clusters(path: str) -> Dict[str, str]:
    ## `I0<TAB>659<TAB>id, id, id` -> {complex_id: cluster_name}.
    member_of: Dict[str, str] = {}
    with open(path) as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            name, members = parts[0].strip(), parts[-1]
            for cid in members.split(","):
                cid = cid.strip()
                if cid:
                    member_of[cid] = name
    return member_of


def assign(clusters: Dict[str, List[str]], shares: Sequence[float],
           forced_test: Set[str]) -> Dict[str, str]:
    ## Assign whole clusters by decreasing size, breaking ties by name.
    total = sum(len(v) for v in clusters.values())
    quota = {s: shares[i] * total for i, s in enumerate(SPLITS)}
    filled = {s: 0 for s in SPLITS}
    out: Dict[str, str] = {}

    ## benchmark clusters first, outside the quota logic
    for name in sorted(forced_test):
        if name in clusters:
            out[name] = "test"
            filled["test"] += len(clusters[name])

    order = sorted((n for n in clusters if n not in out),
                   key=lambda n: (-len(clusters[n]), n))
    for name in order:
        size = len(clusters[name])
        ## Assign to the split with the lowest filled fraction of its quota.
        best = min(SPLITS, key=lambda s: ((filled[s] + size) / quota[s]
                                          if quota[s] else float("inf"), s))
        out[name] = best
        filled[best] += size
    return out


def main() -> int:
    ap = argparse.ArgumentParser(
        description=(
        'Split Propedia complexes by interface cluster (85/10/5).'
    ), formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--clusters", required=True,
                    help="Propedia clusters/interface.tsv")
    ap.add_argument("--also-group", default="",
                    help="comma-separated extra Propedia cluster files to "
                         "merge in, e.g. clusters/seq100_clusters-NR.tsv")
    ap.add_argument("--no-group-by-pdb", action="store_true",
                    help="do NOT force complexes from the same PDB entry into "
                         "the same split (not recommended)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shares", default="0.85,0.10,0.05")
    ap.add_argument("--holdout-pdb", default="",
                    help="comma-separated PDB ids for the final benchmark; "
                         "their whole interface clusters are forced into test")
    args = ap.parse_args()

    shares = tuple(float(x) for x in args.shares.split(","))
    if len(shares) != 3 or abs(sum(shares) - 1.0) > 1e-6:
        ap.error("--shares needs three numbers summing to 1")

    entries = read_manifest(args.manifest)
    ids = {e.complex_id for e in entries}
    member_of = load_clusters(args.clusters)

    ## Merge interface clusters, sequence clusters and shared PDB IDs with union-find.
    ## Keep each resulting group in one split to avoid leakage.
    uf = Union()
    relations = {"interface_cluster": 0, "extra_cluster": 0, "same_pdb_entry": 0}

    covered: Set[str] = set()
    for members in load_groups(args.clusters):
        inside = [m for m in members if m in ids]
        covered.update(inside)
        for m in inside[1:]:
            uf.union(inside[0], m)
            relations["interface_cluster"] += 1

    for extra in (x.strip() for x in args.also_group.split(",") if x.strip()):
        for members in load_groups(extra):
            inside = [m for m in members if m in ids]
            for m in inside[1:]:
                uf.union(inside[0], m)
                relations["extra_cluster"] += 1

    if not args.no_group_by_pdb:
        by_pdb: Dict[str, List[str]] = {}
        for e in entries:
            by_pdb.setdefault(e.pdb_id, []).append(e.complex_id)
        for members in by_pdb.values():
            for m in members[1:]:
                uf.union(members[0], m)
                relations["same_pdb_entry"] += 1

    clusters: Dict[str, List[str]] = {}
    for e in entries:
        clusters.setdefault(uf.find(e.complex_id), []).append(e.complex_id)
    unclustered = sorted(ids - covered)

    holdout_pdbs = {p.strip().upper() for p in args.holdout_pdb.split(",") if p.strip()}
    forced: Set[str] = set()
    forced_ids: List[str] = []
    if holdout_pdbs:
        for name, members in clusters.items():
            if any(m.split("-")[0].upper() in holdout_pdbs for m in members):
                forced.add(name)
                forced_ids.extend(members)

    placement = assign(clusters, shares, forced)

    by_split: Dict[str, List[str]] = {s: [] for s in SPLITS}
    for name, split in placement.items():
        by_split[split].extend(sorted(clusters[name]))

    seen: Dict[str, str] = {}
    straddle = []
    for split, ids in by_split.items():
        for cid in ids:
            if cid in seen:
                straddle.append(cid)
            seen[cid] = split
    cluster_split: Dict[str, Set[str]] = {}
    for cid, split in seen.items():
        cluster_split.setdefault(uf.find(cid), set()).add(split)
    bad = {k: sorted(v) for k, v in cluster_split.items() if len(v) > 1}

    os.makedirs(args.out, exist_ok=True)
    for split, ids in by_split.items():
        with open(os.path.join(args.out, f"{split}.txt"), "w") as fh:
            for cid in sorted(ids):
                fh.write(cid + "\n")

    total = len(seen)
    report = {
        "n_complexes": total,
        "n_groups": len(clusters),
        "n_singleton_groups": sum(1 for v in clusters.values() if len(v) == 1),
        "n_rows_absent_from_interface_file": len(unclustered),
        "merge_relations_applied": relations,
        "requested_shares": dict(zip(SPLITS, shares)),
        "actual": {s: {"complexes": len(by_split[s]),
                       "share": round(len(by_split[s]) / total, 4),
                       "clusters": sum(1 for n, sp in placement.items() if sp == s)}
                   for s in SPLITS},
        "largest_cluster": max((len(v) for v in clusters.values()), default=0),
        "holdout_pdbs": sorted(holdout_pdbs),
        "holdout_complexes_forced_to_test": len(forced_ids),
        "duplicate_ids_across_splits": straddle,
        "clusters_straddling_splits": bad,
    }
    with open(os.path.join(args.out, "split_report.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2)[:2600])

    if straddle or bad:
        print("\nSPLIT IS NOT CLEAN -- see the report", file=sys.stderr)
        return 1
    print("\nno complex and no interface cluster appears in more than one split")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
