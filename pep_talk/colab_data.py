## Validate training inputs, write ingestion shards and load bounded batches.

from __future__ import annotations

import gzip
import json
import os
import random
import re
import shutil
import threading
import time
import urllib.error
import urllib.request
import zlib
from collections import Counter, OrderedDict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from .colab_storage import digest, identity
from .ingestion.parse import ParseConfig, _read_cif_atoms, _read_pdb_atoms
from .ingestion.propedia import locate, read_manifest
from .ingestion.run_phase1 import (FragmentConfig, InterfaceConfig,
                                   PatchConfig, SurfaceConfig,
                                   process_propedia)
from .ingestion.writer import PatchParquetWriter, file_metadata, patch_schema
from .model.dataset import COLUMNS, PairConfig, build_pairs, features, patch_arrays
from .model.features import standardise

SPLITS = {"train": ("train_subset.txt", 6000), "val": ("val.txt", 2351),
          "test": ("test.txt", 1175)}
PARSE_CFG = ParseConfig()
IFACE_CFG = InterfaceConfig()
SURF_CFG = SurfaceConfig()
PATCH_CFG = PatchConfig()
FRAG_CFG = FragmentConfig()
PHASE1 = (PARSE_CFG, IFACE_CFG, SURF_CFG, PATCH_CFG, FRAG_CFG)
META_CFG = (PARSE_CFG, SURF_CFG, PATCH_CFG, FRAG_CFG)
PAIR = PairConfig()
GIB = 2**30
CHUNK = 32
CACHE_BYTES = 2 * GIB
SCHEMA = patch_schema()


def ids(path):
    result = [line.strip() for line in path.read_text().splitlines()
              if line.strip() and not line.lstrip().startswith("#")]
    if not result or len(result) != len(set(result)):
        raise ValueError(f"Missing, empty or duplicate IDs in {path}")
    return result


def cohort(repo, fixture=False):
    data = repo / "data"
    manifest = data / "propedia_manifest_subset.tsv"
    entries = read_manifest(str(manifest))
    by_id = {x.complex_id: x for x in entries}
    raw = ids(manifest)
    if (len(entries) != len(by_id) or len(raw) != len(entries)
            or any(not re.fullmatch(r"[0-9A-Za-z]{4}", e.pdb_id)
                   or not re.fullmatch(r"[0-9A-Za-z]+-[0-9A-Za-z]+-[0-9A-Za-z]+", e.complex_id)
                   or e.peptide_chain == e.receptor_chain for e in entries)):
        raise ValueError("Malformed or nonunique manifest entries")
    files = [manifest, data / "splits" / "split_report.json"]
    membership = {}
    for split, (name, count) in SPLITS.items():
        path = data / "splits" / name
        files.append(path)
        members = ids(path)
        if not fixture and len(members) != count:
            raise ValueError(f"{name}: expected {count}, got {len(members)}")
        membership[split] = members
    all_ids = [i for split in membership.values() for i in split]
    if len(all_ids) != len(set(all_ids)) or set(all_ids) != set(by_id):
        raise ValueError("Split membership must be disjoint and equal the subset manifest")
    if not fixture:
        train = data / "splits" / "train.txt"
        files.append(train)
        population = ids(train)
        if (len(population) != 19986 or set(population) & set(membership["val"] + membership["test"])
                or set(random.Random(0).sample(population, 6000)) != set(membership["train"])):
            raise ValueError("Saved training sample disagrees with the ordered population")
    return by_id, membership, {p.relative_to(repo).as_posix(): digest(p) for p in files}


def chunks(membership):
    for split, members in membership.items():
        for i in range(0, len(members), CHUNK):
            yield split, f"{split}-{i//CHUNK:04d}", members[i:i + CHUNK]


class StageError(RuntimeError):
    def __init__(self, message, affected, retry):
        super().__init__(message)
        self.affected = affected
        self.retry = retry


def status(stage, done, total, started, checkpoint):
    print(f"{stage}: {done:,} complete, {total - done:,} remaining | "
          f"{time.monotonic() - started:.1f}s | Drive: {checkpoint}", flush=True)


def coordinate_mapping(path, pdb_id):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="ascii") as stream:
        content = stream.read()
    cif = ".cif" in path.suffixes
    if cif:
        keywords = re.search(r"(?im)^_struct_keywords\.pdbx_keywords\s+([^\r\n]+)", content)
        classification = keywords.group(1).strip().strip("'\"") if keywords else ""
        match = re.search(r"(?im)^_entry\.id\s+(\S+)", content)
        entry_id = match.group(1).strip("'\"") if match else ""
        atoms = _read_cif_atoms(content)[0]
    else:
        header = next((line for line in content.splitlines() if line.startswith("HEADER")), "")
        entry_id = header[62:66].strip()
        classification = header[10:50].strip()
        ## Do not mark truncated downloads as exclusions.
        if not any(line.strip() == "END" for line in content.splitlines()[-10:]):
            raise ValueError(f"PDB end record missing: {path.name}")
        atoms = _read_pdb_atoms(content)[0]
    if entry_id.upper() != pdb_id.upper() or not atoms:
        raise ValueError(f"Coordinate entry ID or atom records failed verification: {path.name}")
    if classification in {".", "?"} or classification.startswith(("_", ";", "#")):
        classification = ""
    return {atom[0] for atom in atoms}, classification


def download(url, path, attempts=5):
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "PepTalk-Colab/1"})
            with urllib.request.urlopen(request, timeout=60) as response, path.open("wb") as dst:
                shutil.copyfileobj(response, dst, length=1024 * 1024)
                declared = response.headers.get("Content-Length")
                if declared and dst.tell() != int(declared):
                    raise OSError("Truncated coordinate download")
            return True
        except urllib.error.HTTPError as error:
            if error.code in (404, 410):
                return False
            if error.code not in (408, 425, 429) and error.code < 500:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            pass
        except OSError as error:
            if error.errno is not None:
                raise
        if attempt + 1 < attempts:
            time.sleep(min(30, 2**attempt) + random.SystemRandom().random())
    raise OSError(f"Exhausted transient retries for {url}")


def get_coordinates(entry, store, legacy, work, entry_lock):
    name = f"coordinates/{entry.complex_id}.json"
    saved = store.get(name)
    if saved:
        if "file" not in saved:
            return saved
        if "legacy" not in saved and store.valid(saved["file"]):
            return saved
        if "legacy" in saved:
            path = legacy / saved["legacy"]
            if path.is_file() and path.stat().st_size == saved["file"]["bytes"] and digest(path) == saved["file"]["sha256"]:
                return saved
    expected = {entry.peptide_chain, entry.receptor_chain}
    old = locate(entry, str(legacy))
    if old:
        old = Path(old)
        try:
            chains, classification = coordinate_mapping(old, entry.pdb_id)
            if expected <= chains:
                row = {"legacy": old.relative_to(legacy).as_posix(),
                       "file": {"bytes": old.stat().st_size, "sha256": digest(old)},
                       "format": "pdb", "classification": classification}
                store.put(name, row)
                return row
        except (ValueError, EOFError, gzip.BadGzipFile, zlib.error):
            pass

    with entry_lock:
        return fetch_mapped_coordinates(entry, store, work, name, expected)


def fetch_mapped_coordinates(entry, store, work, name, expected):
    mappings = {}
    errors = {}
    for ext in ("pdb", "cif"):
        cached_name = f"rcsb/{entry.pdb_id}.{ext}.json"
        cached = store.referenced(cached_name)
        if cached:
            observed = cached["chains"]
            mappings[ext] = observed
            if expected <= set(observed):
                result = {"file": cached["files"]["entry"], "format": ext,
                          "classification": cached["classification"]}
                store.put(name, result)
                return result
            continue
        src = work / f"{entry.complex_id}.{ext}"
        try:
            if not download(f"https://files.rcsb.org/download/{entry.pdb_id}.{ext}", src):
                mappings[ext] = None
                continue
            observed, classification = coordinate_mapping(src, entry.pdb_id)
            mappings[ext] = sorted(observed)
            ref = store.publish(src, "coordinates",
                                verify=lambda path: coordinate_mapping(path, entry.pdb_id))
            store.put(cached_name, {"files": {"entry": ref}, "chains": sorted(observed),
                                    "classification": classification})
            if expected <= observed:
                result = {"file": ref, "format": ext, "classification": classification}
                store.put(name, result)
                return result
        except (ValueError, OSError) as error:
            errors[ext] = str(error)
        finally:
            src.unlink(missing_ok=True)
    if errors:
        raise StageError(f"Coordinate retries/verification failed: {errors}", [entry.complex_id],
                         "Run All to retry the affected coordinate source.")
    code = "ENTRY_NOT_FOUND" if all(v is None for v in mappings.values()) else "CHAIN_MAPPING_ABSENT"
    result = {"code": code, "mappings": mappings, "expected": sorted(expected),
              "retrieved_entry": any(v is not None for v in mappings.values())}
    store.put(name, result)
    return result


def extract_one(job):
    entry, path = job
    return process_propedia(entry, str(path), *PHASE1, named_chains_only=True)


def shard_layout(path):
    pf = pq.ParquetFile(path)
    if not pf.schema_arrow.equals(SCHEMA, check_metadata=False):
        raise ValueError(f"Unexpected patch schema in {path}")
    layout = {}
    for group in range(pf.num_row_groups):
        table = pf.read_row_group(group, columns=["source_id", "side", "patch_id"])
        if not len(table):
            continue
        members = pc.unique(table["source_id"]).to_pylist()
        if len(members) != 1 or members[0] in layout:
            raise ValueError("A durable row group must contain exactly one complete complex")
        patches = table["patch_id"].to_pylist()
        sides = Counter(table["side"].to_pylist())
        if set(sides) - {"binder", "target"} or None in patches or len(patches) != len(set(patches)):
            raise ValueError(f"Unexpected sides or duplicate patches for {members[0]}")
        layout[members[0]] = {"group": group, "rows": len(patches), "sides": dict(sides)}
    return layout


def extract(chunk, entries, coordinates, store, legacy, work, pool):
    split, key, members = chunk
    coords = {i: coordinates[i] for i in members}
    ## Identify inputs by content and final outcome, not object name.
    source_hash = identity({i: (r["file"]["sha256"] if "file" in r else r)
                            for i, r in coords.items()})
    pointer = f"shards/{key}.json"
    old = store.referenced(pointer)
    if old and old["inputs"] == source_hash and old["members"] == members:
        return old
    local = work / f"{key}.parquet"
    jobs = []
    records = {}
    for i, row in coords.items():
        if "file" in row:
            path = legacy / row["legacy"] if "legacy" in row else store.path(row["file"])
            ## A local copy keeps parser I/O off the Drive mount.
            suffix = ".pdb.gz" if path.suffix == ".gz" else f".{row['format']}"
            scratch = work / f"{i}{suffix}"
            shutil.copyfile(path, scratch)
            if digest(scratch) != row["file"]["sha256"]:
                raise StageError("Coordinate changed after inventory", [i], "Run All to revalidate coordinates.")
            jobs.append((entries[i], scratch))
        else:
            records[i] = {"code": row["code"], "detail": row,
                          "retrieved": row["retrieved_entry"], "mapped": False, "extracted": False}
    meta = file_metadata(*META_CFG, extra={"peptalk.run_chunk": key})
    try:
        with PatchParquetWriter(str(local), metadata=meta) as writer:
            results = pool.map(extract_one, jobs) if pool else map(extract_one, jobs)
            for (entry, _), (rows, rejects, stats) in zip(jobs, results, strict=True):
                i = entry.complex_id
                errors = {"UNREADABLE", "UNKNOWN_FORMAT", "NO_ATOM_RECORDS", "REQUESTED_CHAINS_ABSENT"}
                if any(r["code"] in errors for r in rejects):
                    raise StageError(f"Unverified parser failure: {rejects}", [i],
                                     "Run All to retry parsing the verified coordinates.")
                records[i] = {"retrieved": True, "mapped": True, "extracted": bool(rows),
                              "detail": rejects or stats}
                if rejects:
                    records[i]["code"] = rejects[0]["code"]
                elif not rows:
                    records[i]["code"] = "NO_PATCHES"
                if any(r["source_id"] != i for r in rows):
                    raise ValueError(f"Phase 1 returned rows outside {i}")
                writer.write(rows)
        layout = shard_layout(local)
        if set(layout) != {i for i, r in records.items() if r["extracted"]}:
            raise ValueError("Shard row groups and extraction ledger disagree")
        ref = store.publish(local, "shards", verify=lambda p: require_layout(p, layout))
        result = {"files": {"patches": ref}, "key": key, "split": split, "inputs": source_hash,
                  "members": members, "layout": layout, "records": records}
        store.put(pointer, result)
        if old:
            store.prune(old["files"]["patches"])
        return result
    finally:
        local.unlink(missing_ok=True)
        for _, scratch in jobs:
            scratch.unlink(missing_ok=True)


def require_layout(path, expected):
    if shard_layout(path) != expected:
        raise ValueError(f"Unexpected rows after Drive readback: {path}")


def coordinate_stage(chunk_list, entries, store, legacy, work, progress):
    total = sum(len(chunk[2]) for chunk in chunk_list)
    started = time.monotonic()
    all_records = {}
    locks = {entry.pdb_id: threading.Lock() for entry in entries.values()}
    with ThreadPoolExecutor(max_workers=12) as pool:
        for _, key, members in chunk_list:
            progress["affected_ids"] = members
            records = pool.map(lambda i: get_coordinates(entries[i], store, legacy, work,
                                                         locks[entries[i].pdb_id]), members)
            for i, row in zip(members, records, strict=True):
                all_records[i] = row
                if row.get("classification") and not entries[i].complex_class:
                    entries[i] = replace(entries[i], complex_class=row["classification"])
            status("Coordinates", len(all_records), total, started, f"coordinates/{members[-1]}.json")
    return all_records


def extraction_stage(chunk_list, entries, coordinates, store, legacy, work, progress, workers):
    total = sum(len(chunk[2]) for chunk in chunk_list)
    started = time.monotonic()
    shards = []
    if workers > 1:
        import multiprocessing as mp
        pool = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"))
    else:
        pool = None
    try:
        for chunk in chunk_list:
            progress["affected_ids"] = chunk[2]
            shards.append(extract(chunk, entries, coordinates, store, legacy, work, pool))
            if len(shards) == 1:
                project_storage(shards[0], coordinates, store, work, total)
            status("Extraction", sum(len(x["members"]) for x in shards), total, started,
                   f"shards/{chunk[1]}.json")
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)
    return shards


def project_storage(first, coordinates, store, work, total):
    sample = first["members"]
    shard_bytes = first["files"]["patches"]["bytes"]
    per_complex = shard_bytes / len(sample)
    projected = int(per_complex * total)
    coordinate_bytes = sum(row.get("file", {}).get("bytes", 0) for row in coordinates.values())
    committed = set()
    for pointer in (store.root / "shards").glob("*.json"):
        existing = store.get(pointer.relative_to(store.root))
        if existing and existing.get("files"):
            committed.add(existing["files"]["patches"]["path"])
    current = sum((store.root / p).stat().st_size for p in committed if (store.root / p).is_file())
    scratch = min(CACHE_BYTES, projected) + 2 * shard_bytes + 512 * 2**20
    remaining = max(0, projected - current) + 2 * shard_bytes + 512 * 2**20
    free_drive = shutil.disk_usage(store.root).free
    free_local = shutil.disk_usage(work).free
    report = {"sample_complexes": len(sample), "sample_patch_bytes": shard_bytes,
              "verified_coordinate_bytes": coordinate_bytes, "projected_patch_bytes": projected,
              "projected_scratch_bytes": scratch, "projected_remaining_drive_bytes": remaining,
              "drive_mount_reported_free": free_drive, "scratch_free": free_local}
    print(f"First-chunk storage estimate: {json.dumps(report)}", flush=True)
    if free_local < scratch or free_drive < remaining:
        raise StageError("Projected storage shortfall: "
                         f"scratch {max(0, scratch - free_local) / GIB:.2f} GiB, "
                         f"Drive {max(0, remaining - free_drive) / GIB:.2f} GiB",
                         sample, "Free space on Drive or restart on a runtime with more scratch.")
    store.put("storage_projection.json", report)


def complex_arrays(table, cfg=PAIR):
    return tuple(patch_arrays(table.filter(pc.equal(table["side"], side)), cfg)
                 for side in ("binder", "target"))


def scan_complexes(paths, keep, cfg=PAIR, batch_rows=256, window=32):
    ## Filter at scan time and assemble complete complexes across input files.
    dataset = ds.dataset([str(p) for p in paths], format="parquet")
    ordered = sorted(keep)
    for start in range(0, len(ordered), window):
        members = ordered[start:start + window]
        batches = {i: [] for i in members}
        scanner = dataset.scanner(columns=list(COLUMNS),
                                  filter=ds.field("source_id").isin(members),
                                  batch_size=batch_rows, batch_readahead=1, fragment_readahead=1)
        for batch in scanner.to_batches():
            table = pa.Table.from_batches([batch])
            for i in pc.unique(table["source_id"]).to_pylist():
                batches[i].append(table.filter(pc.equal(table["source_id"], i)))
        for i, tables in batches.items():
            if tables:
                yield i, complex_arrays(pa.concat_tables(tables), cfg)


def read_complex(pf, group):
    table = pa.Table.from_batches(list(pf.iter_batches(
        row_groups=[group], columns=list(COLUMNS), batch_size=256, use_threads=False)))
    return complex_arrays(table)


def pair_stage(shards, store, work, progress):
    started = time.monotonic()
    split_parts = {split: [] for split in SPLITS}
    split_hashes = {split: [] for split in SPLITS}
    ledger = {}
    count = 0
    sums, squares = np.zeros(20), np.zeros(20)
    stats_cursor = 0
    prefix = "start"
    for cursor, shard in enumerate(shards):
        split, key = shard["split"], shard["key"]
        progress["affected_ids"] = shard["members"]
        source = shard["files"]["patches"]
        shard_id = identity({"sha": source["sha256"], "pair": asdict(PAIR)})
        checkpoint = f"pairs/{key}.json"
        saved = store.referenced(checkpoint)
        if not saved or saved["input"] != shard_id:
            records = {}
            pairs = {}
            local_n = 0
            local_sum, local_sq = np.zeros(20), np.zeros(20)
            pf = pq.ParquetFile(store.path(source))
            for i in shard["members"]:
                row = dict(shard["records"][i])
                group = shard["layout"].get(i)
                row["pairs"] = 0
                if group:
                    binder, target = read_complex(pf, group["group"])
                    matched = build_pairs(binder, target, PAIR)
                    row["pairs"] = len(matched)
                    if len(matched):
                        if not binder.mask[matched[:, 0]].any(axis=1).all() or not target.mask[matched[:, 1]].any(axis=1).all():
                            raise ValueError(f"An eligible patch has no real points for {i}")
                        pairs[i] = matched.astype(np.int32)
                        if split == "train":
                            x = features(binder, matched[:, 0], PAIR)[binder.mask[matched[:, 0]]].astype(np.float64)
                            if not np.isfinite(x).all():
                                raise ValueError(f"Nonfinite training features for {i}")
                            local_n += len(x)
                            local_sum += x.sum(axis=0)
                            local_sq += np.square(x).sum(axis=0)
                        row["sequences"] = binder.sequence[matched[:, 0]].tolist()
                    else:
                        row["code"] = ("NO_BINDER_PATCHES" if not len(binder) else
                                       "NO_TARGET_PATCHES" if not len(target) else "NO_NEARBY_PAIRS")
                records[i] = row
            local = work / f"{key}.npz"
            np.savez_compressed(local, **pairs)
            try:
                ref = store.publish(local, "pairs", verify=lambda p: load_pair_refs(p, records))
            finally:
                local.unlink(missing_ok=True)
            saved = {"files": {"index": ref}, "input": shard_id, "records": records,
                     "stats": [local_n, local_sum.tolist(), local_sq.tolist()]}
            store.put(checkpoint, saved)
        records = saved["records"]
        indices = load_pair_refs(store.path(saved["files"]["index"]), records)
        for i in shard["members"]:
            record = {k: v for k, v in records[i].items() if k != "sequences"}
            ledger[i] = {**record, "split": split}
            if i in indices:
                group = shard["layout"][i]["group"]
                split_parts[split].append((key, source, group, i, indices[i], records[i]["sequences"]))
        split_hashes[split].append((shard_id, saved["files"]["index"]["sha256"]))
        if split == "train":
            n, first, second = saved["stats"]
            count += n
            sums += first
            squares += second
            stats_cursor += 1
            prefix = identity([prefix, shard_id, saved["files"]["index"]["sha256"]])
            store.put("train_stats_running.json", {"next_shard": stats_cursor, "prefix": prefix,
                      "points": count, "sum": sums.tolist(), "squares": squares.tolist()})
        status("Pair index", cursor + 1, len(shards), started, checkpoint)
    if not count or any(not parts for parts in split_parts.values()):
        raise ValueError("All splits must have eligible pairs and training must have valid points")
    if any(not r["pairs"] and not r.get("code") for r in ledger.values()):
        raise ValueError("An input has neither eligible pairs nor a verified exclusion")
    mu = sums / count
    sd = np.sqrt(np.maximum(squares / count - np.square(mu), 0))
    sd[sd < 1e-6] = 1
    mu, sd = mu.astype(np.float32), sd.astype(np.float32)
    frozen = {"split_hashes": split_hashes, "mean": mu.tolist(), "std": sd.tolist(),
              "train_points": count, "train_prefix": prefix}
    store.put("frozen_data.json", frozen)
    return split_parts, ledger, mu, sd, identity(frozen)


def load_pair_refs(path, records):
    with np.load(path, allow_pickle=False) as index:
        refs = {i: index[i] for i in index.files}
    if (set(refs) != {i for i, r in records.items() if r["pairs"]}
            or any(rows.shape != (records[i]["pairs"], 2) or rows.dtype != np.int32
                   or len(np.unique(rows[:, 0])) != len(rows)
                   or np.any(rows < 0) for i, rows in refs.items())):
        raise ValueError(f"Pair index failed verification: {path}")
    return refs


class PatchCache:
    ## Bound both local shard bytes and decoded complex bytes.

    def __init__(self, store, work, disk_bytes=CACHE_BYTES, ram_bytes=384 * 2**20):
        self.store = store
        self.work = work / "patch_cache"
        self.work.mkdir(exist_ok=True)
        self.disk_limit = disk_bytes
        self.ram_limit = ram_bytes
        self.local = OrderedDict()
        self.decoded = OrderedDict()
        self.disk_bytes = self.ram_bytes = 0

    def get(self, key, ref, group):
        cache_key = (key, ref["sha256"], group)
        if cache_key in self.decoded:
            self.decoded.move_to_end(cache_key)
            return self.decoded[cache_key][0]
        sha = ref["sha256"]
        path = self.work / f"{sha}.parquet"
        if sha not in self.local:
            size = ref["bytes"]
            while self.local and self.disk_bytes + size > self.disk_limit:
                old, n = self.local.popitem(last=False)
                (self.work / f"{old}.parquet").unlink()
                self.disk_bytes -= n
            if size > self.disk_limit:
                raise OSError(f"Shard exceeds local cache budget: {size:,} bytes")
            if not path.is_file() or path.stat().st_size != size or digest(path) != sha:
                shutil.copyfile(self.store.path(ref), path)
                if digest(path) != sha:
                    path.unlink()
                    raise OSError(f"Patch cache readback failed: {key}")
            self.local[sha] = size
            self.disk_bytes += size
        self.local.move_to_end(sha)
        arrays = read_complex(pq.ParquetFile(path), group)
        size = sum(a.nbytes for side in arrays for a in vars(side).values())
        while self.decoded and self.ram_bytes + size > self.ram_limit:
            _, (_, n) = self.decoded.popitem(last=False)
            self.ram_bytes -= n
        if size <= self.ram_limit:
            self.decoded[cache_key] = (arrays, size)
            self.ram_bytes += size
        return arrays


class PairIndex:
    def __init__(self, parts, cache, mean, std):
        self.parts = parts
        self.cache = cache
        self.mean, self.std = mean, std
        self.offsets = np.cumsum([0] + [len(part[4]) for part in parts])
        self.complex_id = np.repeat([p[3] for p in parts], np.diff(self.offsets))
        self.sequence = np.concatenate([np.asarray(p[5]) for p in parts])

    def __len__(self):
        return int(self.offsets[-1])

    def batch(self, indices):
        point_shape = (len(indices), PAIR.n_points)
        xb = np.empty((*point_shape, len(self.mean)), dtype=np.float32)
        xt = np.empty_like(xb)
        mb = np.empty(point_shape, dtype=bool)
        mt = np.empty_like(mb)
        locations = np.searchsorted(self.offsets[1:], indices, side="right")
        for location in np.unique(locations):
            positions = np.flatnonzero(locations == location)
            key, ref, group, i, refs, _ = self.parts[location]
            binder, target = self.cache.get(key, ref, group)
            if binder.source_id[0] != i or target.source_id[0] != i:
                raise ValueError(f"Patch index resolved to the wrong complex: {i}")
            rows = refs[indices[positions] - self.offsets[location]]
            for side, col, x, mask in ((binder, 0, xb, mb), (target, 1, xt, mt)):
                take = rows[:, col]
                m = side.mask[take]
                x[positions] = standardise(features(side, take, PAIR), m, self.mean, self.std)
                mask[positions] = m
        return xb, mb, xt, mt
