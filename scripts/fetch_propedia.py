#!/usr/bin/env python3
## Download Propedia complexes, with RCSB as a fallback.

from __future__ import annotations

import argparse
import concurrent.futures as cf
import os
import ssl
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pep_talk.ingestion.propedia import (BULK_ARCHIVES, PER_COMPLEX_URL,  # noqa: E402
                                     read_manifest)

USER_AGENT = "peptalk-phase1/1.0 (academic course project; structure download)"
## Retry transient download failures, not missing entries.
TRANSIENT = (ConnectionResetError, TimeoutError, ssl.SSLError,
             urllib.error.URLError, OSError)


def _request(url: str, offset: int = 0) -> urllib.request.Request:
    headers = {"User-Agent": USER_AGENT}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    return urllib.request.Request(url, headers=headers)


def fetch_one(url: str, dest: str, retries: int = 5, timeout: int = 90) -> str:
    ## Download one small file. 'skip' | 'ok' | 'fail:<reason>'.
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return "skip"
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    tmp = dest + ".part"
    delay = 2.0
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(_request(url), timeout=timeout) as r, \
                    open(tmp, "wb") as fh:
                declared = r.headers.get("Content-Length")
                got = 0
                while True:
                    chunk = r.read(1 << 16)
                    if not chunk:
                        break
                    fh.write(chunk)
                    got += len(chunk)
            if got == 0:
                raise ValueError("empty response")
            if declared is not None and got != int(declared):
                ## Detect truncated transfers even if the file exists.
                raise ConnectionResetError(
                    f"short read: {got} of {declared} bytes")
            os.replace(tmp, dest)
            return "ok"
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return "fail:404"
            if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(delay)
                delay *= 2
                continue
            return f"fail:http{e.code}"
        except TRANSIENT as e:
            if attempt < retries - 1:
                time.sleep(delay)
                delay *= 2
                continue
            return f"fail:{type(e).__name__}"
        except Exception as e:  # noqa: BLE001
            return f"fail:{type(e).__name__}"
        finally:
            if os.path.exists(tmp) and not os.path.exists(dest):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
    return "fail:retries"


def fetch_resumable(url: str, dest: str, retries: int = 20,
                    timeout: int = 300) -> str:
    ## Resume a partial archive download.
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return "skip"
    tmp = dest + ".part"
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    delay = 3.0
    for attempt in range(retries):
        have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
        try:
            with urllib.request.urlopen(_request(url, have), timeout=timeout) as r:
                resuming = r.status == 206
                if have and not resuming:
                    have = 0  ## Restart if the server ignores the Range header.
                mode = "ab" if (have and resuming) else "wb"
                total = r.headers.get("Content-Length")
                total_i = (int(total) + have) if total else 0
                with open(tmp, mode) as fh:
                    got = have
                    last = time.time()
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        fh.write(chunk)
                        got += len(chunk)
                        if time.time() - last > 5:
                            pct = f" ({100.0 * got / total_i:.1f}%)" if total_i else ""
                            print(f"    {got / 1e6:,.0f} MB{pct}", flush=True)
                            last = time.time()
            os.replace(tmp, dest)
            return "ok"
        except urllib.error.HTTPError as e:
            if e.code == 416:
                os.replace(tmp, dest)
                return "ok"
            if e.code == 404:
                return "fail:404"
            if attempt < retries - 1:
                time.sleep(delay)
                delay = min(delay * 1.7, 60)
                continue
            return f"fail:http{e.code}"
        except TRANSIENT as e:
            got = os.path.getsize(tmp) if os.path.exists(tmp) else 0
            print(f"    {type(e).__name__} after {got / 1e6:,.0f} MB; "
                  f"resuming (attempt {attempt + 2}/{retries})", flush=True)
            if attempt < retries - 1:
                time.sleep(delay)
                delay = min(delay * 1.7, 60)
                continue
            return f"fail:{type(e).__name__}"
    return "fail:retries"


RCSB_PDB_URL = "https://files.rcsb.org/download/{pdb_id}.pdb"

## Abort early after repeated identical failures to avoid wasting a long run.
ABORT_AFTER = 40


class AllFailing(RuntimeError):
    pass


def _trim_to_chains(text: str, chains) -> str:
    ## One RCSB entry, cut down to the two chains the manifest names.
    keep = set(chains)
    out = []
    for line in text.splitlines(True):
        rec = line[:6]
        if rec in ("ATOM  ", "HETATM", "ANISOU"):
            if len(line) > 21 and line[21] in keep:
                out.append(line)
        elif rec == "TER   ":
            if len(line) > 21 and line[21] in keep:
                out.append(line)
        elif rec.startswith(("MODEL ", "ENDMDL")):
            out.append(line)
        elif rec.startswith(("HEADER", "EXPDTA", "REMARK", "CRYST1", "SEQRES",
                             "MODRES", "HETNAM", "TITLE ")):
            out.append(line)
    if not any(l.startswith("ATOM  ") for l in out):
        return ""
    if out and not out[-1].endswith("\n"):
        ## Ensure END starts on its own line.
        out[-1] += "\n"
    out.append("END\n")
    return "".join(out)


def route_rcsb(manifest: str, out: str, workers: int, limit: int,
               cache: str = "", keep_entries: bool = False,
               retries: int = 5) -> int:
    ## Fetch each entry from RCSB and keep the two chains the manifest names.
    entries = read_manifest(manifest)
    if limit:
        entries = entries[:limit]
    print(f"{len(entries):,} complexes from {manifest}")
    print(f"RCSB route: one entry per complex, trimmed to the named chains, "
          f"{workers} connections")

    cache = cache or os.path.join(out, "_entries")
    os.makedirs(cache, exist_ok=True)
    counts = {"ok": 0, "skip": 0, "fail": 0}
    failures = []

    ## Remaining complexes per PDB entry.
    pending = {}
    for e in entries:
        pending[e.pdb_id] = pending.get(e.pdb_id, 0) + 1
    pending_lock = threading.Lock()

    def release(pdb_id: str) -> None:
        if keep_entries:
            return
        with pending_lock:
            pending[pdb_id] -= 1
            last = pending[pdb_id] <= 0
        if last:
            try:
                os.remove(os.path.join(cache, f"{pdb_id}.pdb"))
            except OSError:
                pass

    def one(e):
        try:
            return _one(e)
        finally:
            release(e.pdb_id)

    def _one(e):
        dest = os.path.join(out, e.shard, e.filename)
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            return e.complex_id, "skip"
        raw = os.path.join(cache, f"{e.pdb_id}.pdb")
        status = fetch_one(RCSB_PDB_URL.format(pdb_id=e.pdb_id), raw,
                           retries=retries)
        if status.startswith("fail"):
            return e.complex_id, status
        try:
            with open(raw, errors="replace") as fh:
                trimmed = _trim_to_chains(fh.read(),
                                          (e.peptide_chain, e.receptor_chain))
        except OSError as exc:
            return e.complex_id, f"fail:{type(exc).__name__}"
        if not trimmed:
            ## Report absent annotated chains separately from network errors.
            return e.complex_id, "fail:chains_absent"
        os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
        tmp = dest + ".part"
        with open(tmp, "w") as fh:
            fh.write(trimmed)
        os.replace(tmp, dest)
        return e.complex_id, "ok"

    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        for i, (cid, status) in enumerate(ex.map(one, entries), 1):
            key = "fail" if status.startswith("fail") else status
            counts[key] += 1
            if key == "fail":
                failures.append((cid, status))
            if i >= ABORT_AFTER and counts["ok"] == 0 and counts["skip"] == 0:
                reasons = {s for _, s in failures}
                raise AllFailing(
                    f"the first {i} requests all failed "
                    f"({', '.join(sorted(reasons))}). Stopping rather than "
                    f"making {len(entries) - i:,} more. Check that "
                    f"files.rcsb.org is reachable from here before retrying.")
            if i % 200 == 0 or i == len(entries):
                rate = i / max(1e-9, time.time() - t0)
                print(f"[{i}/{len(entries)}] ok={counts['ok']} "
                      f"skip={counts['skip']} fail={counts['fail']} "
                      f"{rate * 3600:.0f}/h "
                      f"eta={(len(entries) - i) / max(rate, 1e-9) / 3600:.1f}h",
                      flush=True)
    if failures:
        os.makedirs(out, exist_ok=True)
        fp = os.path.join(out, "failed.txt")
        with open(fp, "w") as fh:
            for cid, status in failures:
                fh.write(f"{cid}\t{status}\n")
        print(f"{len(failures):,} failures written to {fp}")
    print(f"done: {counts}  in {(time.time() - t0) / 60:.1f} min")
    return 0 if counts["ok"] or counts["skip"] else 1


def route_per_complex(manifest: str, out: str, workers: int, limit: int) -> int:
    entries = read_manifest(manifest)
    if limit:
        entries = entries[:limit]
    print(f"{len(entries):,} complexes from {manifest}")
    print(f"writing to {out}, {workers} connections, sharded by first character")

    counts = {"ok": 0, "skip": 0, "fail": 0}
    failures = []

    def one(e):
        url = PER_COMPLEX_URL.format(first=e.shard, cid=e.complex_id)
        dest = os.path.join(out, e.shard, e.filename)
        return e.complex_id, fetch_one(url, dest)

    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        for i, (cid, status) in enumerate(ex.map(one, entries), 1):
            key = "fail" if status.startswith("fail") else status
            counts[key] += 1
            if key == "fail":
                failures.append((cid, status))
            if i % 200 == 0 or i == len(entries):
                rate = i / max(1e-6, time.time() - t0)
                print(f"  {i:,}/{len(entries):,}  ok={counts['ok']:,} "
                      f"skip={counts['skip']:,} fail={counts['fail']:,}  "
                      f"{rate:.1f}/s", flush=True)

    if failures:
        fp = os.path.join(out, "failed.txt")
        with open(fp, "w") as fh:
            for cid, status in failures:
                fh.write(f"{cid}\t{status}\n")
        print(f"\n{len(failures):,} failures listed in {fp}")
        print("Re-run the SAME command to retry them; files already on disk "
              "are skipped, so nothing is downloaded twice.")
    print(f"done: {counts}")
    return 0


def route_bulk(out: str, which: str, extract: bool) -> int:
    os.makedirs(out, exist_ok=True)
    url = BULK_ARCHIVES[which]
    dest = os.path.join(out, f"{which}.zip")
    print(f"{url}\n  -> {dest}")
    status = fetch_resumable(url, dest)
    print(f"  {status}")
    if status.startswith("fail"):
        print("\nIf this keeps failing part way through, use the per-complex "
              "route instead:\n  python fetch_propedia.py --manifest "
              "propedia_manifest.tsv --out " + out)
        return 1
    if extract:
        ## Extract the third-party archive into a separate empty directory.
        target = os.path.join(out, which)
        os.makedirs(target, exist_ok=True)
        print(f"extracting into {target}")
        with zipfile.ZipFile(dest) as z:
            bad = z.testzip()
            if bad:
                print(f"  archive is corrupt at {bad}; delete {dest} and retry")
                return 1
            z.extractall(target)
        print(f"  extracted {len(os.listdir(target)):,} top-level entries")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=(
        'Download Propedia complexes using the selected source.'
    ), formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--route", choices=("rcsb", "per-complex", "bulk"),
                    default="rcsb",
                    help="rcsb (DEFAULT): one PDB entry per complex from "
                         "files.rcsb.org, trimmed to the two named chains. "
                         "per-complex: Propedia's own server, which returned "
                         "HTTP 500 for every request on Dec 13 2026. "
                         "bulk: Propedia's complex.zip.")
    ap.add_argument("--manifest", help="per-complex route: the manifest to follow")
    ap.add_argument("--out", required=True)
    ap.add_argument("--which", choices=tuple(BULK_ARCHIVES), default="complex",
                    help="bulk route: which archive (default complex)")
    ap.add_argument("--workers", type=int, default=4,
                    help="keep this modest; it is a university server")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-extract", action="store_true")
    ap.add_argument("--cache", default="",
                    help="rcsb route: where whole entries are held before "
                         "trimming (default <out>/_entries). Put this on "
                         "local disk, not on cloud storage.")
    ap.add_argument("--keep-entries", action="store_true",
                    help="rcsb route: keep the whole downloaded entries. Off "
                         "by default because they are several times the size "
                         "of the trimmed output and are almost never reused.")
    args = ap.parse_args()

    if args.route in ("rcsb", "per-complex"):
        if not args.manifest:
            ap.error(f"--manifest is required for the {args.route} route")
        try:
            if args.route == "rcsb":
                return route_rcsb(args.manifest, args.out, args.workers,
                                  args.limit, args.cache, args.keep_entries)
            return route_per_complex(args.manifest, args.out, args.workers,
                                     args.limit)
        except AllFailing as e:
            print(f"\nSTOPPED: {e}", file=sys.stderr)
            return 2
    return route_bulk(args.out, args.which, not args.no_extract)


if __name__ == "__main__":
    raise SystemExit(main())
