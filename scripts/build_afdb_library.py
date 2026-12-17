## Stream patch shards through the encoder into a searchable LanceDB library.

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from typing import Dict, List, Optional, Sequence

import lancedb
import numpy as np
import pyarrow as pa
import pyarrow.dataset as pads
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pep_talk import catalog as cat                                # noqa: E402
from pep_talk.library import (EMBEDDINGS, LANCEDB, LIBRARY_SIDE,    # noqa: E402
                              MANIFEST, MIN_ROWS_FOR_INDEX)
from pep_talk.retrieval import TABLE, create_index                  # noqa: E402

PATCH_COLUMNS = list(cat.SOURCE_COLUMNS) + [
    "point_normal", "point_feat", "n_features"]


def library_schema(dimension: int, n_points: int) -> pa.Schema:
    return pa.schema([pa.field("id", pa.int64()),
                      pa.field("vector", pa.list_(pa.float32(), int(dimension)))]
                     + cat.catalog_fields(n_points))


def embeddings_schema(dimension: int) -> pa.Schema:
    return pa.schema([
        ("patch_id", pa.string()), ("source_id", pa.string()),
        ("chain_id", pa.string()), ("side", pa.string()),
        ("fragment_id", pa.string()), ("frag_sequence", pa.string()),
        ("frag_length", pa.int32()), ("is_interface", pa.bool_()),
        ("center_xyz", pa.list_(pa.float32(), 3)),
        ("center_normal", pa.list_(pa.float32(), 3)),
        ("frame", pa.list_(pa.float32(), 9)),
        ("embedding", pa.list_(pa.float32(), int(dimension))),
        ("embed_contract_version", pa.string()),
    ])


def reshape_column(table: pa.Table, name: str, n: int, p: int, k: int,
                   dtype=np.float32) -> np.ndarray:
    ## (n, p, k) from a patch-v1 flat `list<float>` column, without Python lists.
    column = table.column(name).combine_chunks()
    flat = np.asarray(column.flatten().to_numpy(zero_copy_only=False), dtype=dtype)
    if flat.size == n * p * k:
        return flat.reshape(n, p, k)
    out = np.zeros((n, p, k), dtype=dtype)
    for i, row in enumerate(column.to_pylist()):
        a = np.asarray(row, dtype=dtype)
        m = min(a.size, p * k)
        out[i].reshape(-1)[:m] = a[:m]
    return out


def mask_column(table: pa.Table, n: int, p: int) -> np.ndarray:
    column = table.column("point_mask").combine_chunks()
    flat = np.asarray(column.flatten().to_numpy(zero_copy_only=False), dtype=bool)
    if flat.size == n * p:
        return flat.reshape(n, p)
    out = np.zeros((n, p), dtype=bool)
    for i, row in enumerate(column.to_pylist()):
        a = np.asarray(row, dtype=bool)
        out[i, :min(p, a.size)] = a[:min(p, a.size)]
    return out


class TrainedEncoder:
    ## A frozen checkpoint, applied exactly as training applied it.

    def __init__(self, path: str, device: str):
        import torch
        from pep_talk.model.encoder import EncoderConfig, TwoTowerEncoder
        self._torch = torch
        ck = torch.load(path, map_location="cpu", weights_only=False)
        cfg = EncoderConfig(**ck["config"])
        model = TwoTowerEncoder(cfg)
        model.load_state_dict(ck["state_dict"])
        model.eval().to(device)
        self.model = model
        self.cfg = cfg
        self.device = device
        self.mu = np.asarray(ck["feature_mean"], dtype=np.float32)
        self.sd = np.asarray(ck["feature_std"], dtype=np.float32)
        self.version = ck.get("embed_contract_version", "unknown")
        self.dimension = int(cfg.embed_dim)
        self.normalised = bool(cfg.normalise_output)
        pair_cfg = (ck.get("extra") or {}).get("pair_config") or {}
        ## Older checkpoints used center subtraction by default.
        self.subtract_center = bool(pair_cfg.get("center_points", True))
        extra = ck.get("extra") or {}
        self.epoch = extra.get("epoch", ck.get("epoch"))
        metrics = extra.get("metrics", ck.get("metrics"))
        self.metrics = metrics if isinstance(metrics, dict) else None
        self.pair_config = pair_cfg or None
        self.sha256 = _sha256(path)
        self.tower = {"binder": model.binder, "target": model.target}

    def embed(self, side: str, xyz, nrm, fea, msk, centre) -> np.ndarray:
        from pep_talk.model.features import patch_input, standardise
        x = patch_input(xyz, nrm, fea, msk, centre,
                        subtract_center=self.subtract_center)
        x = standardise(x, msk, self.mu, self.sd)
        with self._torch.no_grad():
            z = self.tower[side](self._torch.from_numpy(x).to(self.device),
                                 self._torch.from_numpy(msk).to(self.device))
        return z.cpu().numpy().astype(np.float32)


class PlaceholderEncoder:
    ## The untrained hand-written descriptor, used only when asked for.

    def __init__(self):
        from pep_talk.encoder import GeometricEncoder
        self._enc = GeometricEncoder()
        self.version = self._enc.version
        self.dimension = int(self._enc.dimension)
        self.normalised = True
        self.subtract_center = False
        self.sha256 = None

    def embed(self, side: str, xyz, nrm, fea, msk, centre) -> np.ndarray:
        from pep_talk.patchdata import RealPatch
        rows = []
        for i in range(xyz.shape[0]):
            rows.append(RealPatch(
                patch_id="", source_id="", chain_id="", side=side,
                is_interface=False, frag_sequence=None, fragment_id=None,
                frag_length=None, center_residue_name=None,
                center_xyz=centre[i], center_normal=np.array([0, 0, 1], np.float32),
                frame=np.eye(3, dtype=np.float32), point_xyz=xyz[i],
                point_normal=nrm[i], point_feat=fea[i],
                point_geo=np.zeros(xyz.shape[1], np.float32), point_mask=msk[i]))
        return np.asarray(self._enc.embed_many(rows), dtype=np.float32)


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def shard_paths(patches: str) -> List[str]:
    if os.path.isfile(patches):
        return [patches]
    return [os.path.join(patches, n) for n in sorted(os.listdir(patches))
            if n.endswith(".parquet")]


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=(
        'Embed patch shards in batches and build or extend a LanceDB index.'
    ),
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patches", required=True, help="shard directory or one parquet")
    ap.add_argument("--out", required=True, help="library directory to create")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--placeholder", action="store_true",
                    help="build with the untrained encoder, labelled as such")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--side", default=LIBRARY_SIDE)
    ap.add_argument("--delete-raw", action="store_true",
                    help="delete each patch shard once it has been embedded")
    ap.add_argument("--device", default=None)
    ap.add_argument("--index-partitions", type=int, default=0,
                    help="0 picks sqrt(rows), capped so partitions stay well fed")
    ap.add_argument("--max-rows", type=int, default=0, help="stop after N rows")
    ap.add_argument("--append", action="store_true",
                    help="add to an existing library instead of creating one. "
                         "Lets the embed pass run BEHIND a still-running "
                         "extraction, consuming and deleting finished shards, "
                         "so raw patches never all exist at once")
    ap.add_argument("--skip-index", action="store_true",
                    help="do not build the ANN index yet; the last wave builds "
                         "it once over the whole table, because an IVF index "
                         "trained on a fraction of the rows has the wrong "
                         "centroids for the rest")
    ap.add_argument("--index-only", action="store_true",
                    help="build the ANN index over an existing table and stop")
    ap.add_argument("--source-label", default=None,
                    help="where these patches came from, recorded in the "
                         "manifest and shown by the site. The site must not "
                         "assert its own provenance in hardcoded copy: the "
                         "library is swapped at run time, so the claim goes "
                         "stale the moment a different library is promoted")
    ap.add_argument("--report", default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    if not args.checkpoint and not args.placeholder:
        print("refusing to build: no --checkpoint given.\n"
              "Pass --checkpoint PATH for a real library, or --placeholder to\n"
              "build an honestly-labelled index with the untrained encoder.",
              file=sys.stderr)
        return 2
    if args.checkpoint and args.placeholder:
        print("--checkpoint and --placeholder are mutually exclusive",
              file=sys.stderr)
        return 2

    out = args.out
    if os.path.exists(out) and not (args.append or args.index_only):
        if not args.overwrite:
            print(f"{out} exists; pass --overwrite, or --append to add to it",
                  file=sys.stderr)
            return 2
        shutil.rmtree(out)
    if (args.append or args.index_only) and not os.path.exists(
            os.path.join(out, MANIFEST)):
        ## Append can recover a table without a manifest; index-only needs the encoder provenance.
        if not (args.append and os.path.isdir(os.path.join(out, LANCEDB))):
            print(f"no library at {out} to "
                  f"{'index' if args.index_only else 'append to'}",
                  file=sys.stderr)
            return 2

    if args.checkpoint:
        import torch
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        enc = TrainedEncoder(args.checkpoint, device)
        if enc.subtract_center:
            print("refusing to build: this checkpoint was trained with the patch\n"
                  "centre subtracted (pair_config.center_points is true, or absent\n"
                  "which means the same). Its vectors encode where each protein sat\n"
                  "in its deposited file, so retrieval would not survive a\n"
                  "translation and an uploaded structure could never match.\n"
                  "Retrain with center_points false.", file=sys.stderr)
            return 3
        if not enc.normalised:
            print("refusing to build: checkpoint does not L2-normalise its output,\n"
                  "and the index ranks by l2, which only matches cosine on unit\n"
                  "vectors.", file=sys.stderr)
            return 3
    else:
        enc = PlaceholderEncoder()

    if args.index_only:
        with open(os.path.join(out, MANIFEST)) as fh:
            manifest = json.load(fh)
        db = lancedb.connect(os.path.join(out, LANCEDB))
        table = db.open_table(TABLE)
        rows = int(table.count_rows())
        partitions = args.index_partitions or max(1, int(np.sqrt(rows)))
        t0 = time.time()
        create_index(table, partitions=partitions)
        manifest.update({"index_type": "IVF_FLAT", "index_partitions": partitions,
                         "index_seconds": round(time.time() - t0, 2),
                         "library_rows": rows, "total_patches": rows,
                         "indexed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                     time.gmtime())})
        with open(os.path.join(out, MANIFEST), "w") as fh:
            json.dump(manifest, fh, indent=2)
            fh.write("\n")
        print(json.dumps(manifest, indent=2))
        return 0

    shards = shard_paths(args.patches)
    if not shards:
        print(f"no parquet shards under {args.patches}", file=sys.stderr)
        return 2

    os.makedirs(out, exist_ok=True)
    db = lancedb.connect(os.path.join(out, LANCEDB))
    emb_writer: Optional[pq.ParquetWriter] = None
    table = None
    schema: Optional[pa.Schema] = None
    n_points: Optional[int] = None
    prior = {}

    rows_total = 0
    adopted = False
    if args.append:
        manifest_path = os.path.join(out, MANIFEST)
        if not os.path.exists(manifest_path) and os.path.isdir(
                os.path.join(out, LANCEDB)):
            ## Recover an interrupted table build. The supplied encoder must match the existing rows.
            try:
                existing = lancedb.connect(
                    os.path.join(out, LANCEDB)).open_table(TABLE)
            except Exception:
                existing = None
            if existing is not None and int(existing.count_rows()) > 0:
                adopted = True
                print(f"adopting {int(existing.count_rows()):,} existing rows "
                      f"with no manifest (an interrupted build). Their vectors "
                      f"are assumed to come from this same encoder "
                      f"({enc.version}"
                      f"{', ' + enc.sha256[:12] if enc.sha256 else ''}); if "
                      f"they do not, delete the table and start again.",
                      flush=True)
                prior = {"embedding_version": enc.version,
                         "trained": bool(args.checkpoint),
                         "checkpoint_sha256": enc.sha256,
                         "adopted_after_interruption": True}
        if not adopted:
            with open(manifest_path) as fh:
                prior = json.load(fh)
        if prior.get("embedding_version") != enc.version:
            print(f"refusing to append: the library holds "
                  f"{prior.get('embedding_version')!r} vectors and this encoder "
                  f"is {enc.version!r}. Mixing two encoders in one index makes "
                  f"every distance between them meaningless.", file=sys.stderr)
            return 3
        if bool(prior.get("trained")) != bool(args.checkpoint):
            print("refusing to append: one wave is trained and the other is a "
                  "placeholder.", file=sys.stderr)
            return 3
        if prior.get("checkpoint_sha256") != enc.sha256:
            print(f"refusing to append: the library was built from checkpoint "
                  f"{prior.get('checkpoint_sha256')} and this is {enc.sha256}.",
                  file=sys.stderr)
            return 3
        table = db.open_table(TABLE)
        ## Continue IDs from the existing table row count.
        rows_total = int(table.count_rows())
        n_points = prior.get("n_points")
        if n_points is None:
            ## Read vector width from the table so appended rows have the same shape.
            field = table.schema.field("point_xyz")
            n_points = int(field.type.list_size) // 3
            print(f"read n_points={n_points} from the existing table",
                  flush=True)
        schema = library_schema(enc.dimension, n_points)
        emb_writer = pq.ParquetWriter(
            os.path.join(out, f"embeddings-{rows_total:012d}.parquet"),
            embeddings_schema(enc.dimension), compression="zstd")
        print(f"appending to {rows_total:,} existing rows", flush=True)
    rows_at_start = rows_total
    norms: List[float] = []
    sources: set = set()
    t_start = time.time()
    t_embed = 0.0
    shards_done = 0
    raw_bytes = 0

    def _snapshot(index_type=None, partitions=None, t_index=0.0):
        mean_norm = float(np.mean(norms)) if norms else 0.0
        manifest = {
            "patch_schema_version": "patch-v1",
            "catalog_version": cat.CATALOG_VERSION,
            "embedding_version": enc.version,
            "embedding_source": "checkpoint" if args.checkpoint else "encoder",
            "dimension": enc.dimension,
            "n_points": n_points,
            "normalised": True,
            "mean_vector_norm": round(mean_norm, 6),
            "metric": "l2",
            "index_type": index_type,
            "index_partitions": partitions,
            "library_rows": rows_total,
            "rows_added_this_wave": rows_total - rows_at_start,
            "waves": int(prior.get("waves", 0)) + 1,
            "adopted_after_interruption": bool(
                prior.get("adopted_after_interruption")),
            "query_patches": 0,
            "total_patches": rows_total,
            "distinct_sources": len(sources),
            "library_source": args.source_label or os.path.basename(
                os.path.abspath(args.patches)),
            "source_patches_dir": os.path.abspath(args.patches),
            "shards_consumed": int(prior.get("shards_consumed", 0)) + shards_done,
            "raw_patch_bytes": int(prior.get("raw_patch_bytes", 0)) + raw_bytes,
            "raw_deleted": bool(args.delete_raw),
            "embed_seconds": round(t_embed, 2),
            "index_seconds": round(t_index, 2),
            "build_seconds": round(time.time() - t_start, 2),
            "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "synthetic": False,
            ## Expose whether vectors are trained, and why if they are not.
            "trained": bool(args.checkpoint),
            "placeholder": bool(args.placeholder),
            "placeholder_reason": (None if args.checkpoint else
                                   "built with the untrained GeometricEncoder; "
                                   "retrieval quality is not meaningful, timings "
                                   "and index structure are"),
            "checkpoint": os.path.abspath(args.checkpoint) if args.checkpoint else None,
            "checkpoint_sha256": enc.sha256,
            "encoder_epoch": getattr(enc, "epoch", None),
            "encoder_metrics": getattr(enc, "metrics", None),
            "encoder_pair_config": getattr(enc, "pair_config", None),
            ## The AFDB library is unlabeled; no benchmark target was held out.
            "benchmark_holdout_applied": False,
        }
        return manifest

    def _write_manifest(manifest):
        tmp = os.path.join(out, MANIFEST + ".partial")
        with open(tmp, "w") as fh:
            json.dump(manifest, fh, indent=2)
            fh.write("\n")
        os.replace(tmp, os.path.join(out, MANIFEST))

    for sp in shards:
        ## Apply the row cap to this append wave only.
        if args.max_rows and (rows_total - rows_at_start) >= args.max_rows:
            break
        raw_bytes += os.path.getsize(sp)
        dataset = pads.dataset(sp, format="parquet")
        for batch in dataset.to_batches(columns=PATCH_COLUMNS,
                                        batch_size=args.batch):
            if batch.num_rows == 0:
                continue
            tbl = pa.Table.from_batches([batch])
            side_col = np.asarray(tbl.column("side").to_pylist())
            sel = side_col == args.side
            if not sel.any():
                continue
            sub = tbl.filter(pa.array(sel))
            n = sub.num_rows
            added = rows_total - rows_at_start
            if args.max_rows and added + n > args.max_rows:
                sub = sub.slice(0, args.max_rows - added)
                n = sub.num_rows
                if n == 0:
                    break

            p = int(np.max(sub.column("n_points_padded").to_numpy()))
            f = int(np.max(sub.column("n_features").to_numpy()))
            if n_points is None:
                n_points = p
                schema = library_schema(enc.dimension, n_points)
            elif p != n_points:
                raise SystemExit(
                    f"{sp} pads patches to {p} points but the library is built "
                    f"at {n_points}; a fixed-size column cannot hold both. "
                    f"Re-extract with one PatchConfig.")

            xyz = reshape_column(sub, "point_xyz", n, p, 3)
            nrm = reshape_column(sub, "point_normal", n, p, 3)
            fea = reshape_column(sub, "point_feat", n, p, f)
            msk = mask_column(sub, n, p)
            centre = reshape_column(sub, "center_xyz", n, 1, 3).reshape(n, 3)

            t0 = time.time()
            z = enc.embed(args.side, xyz, nrm, fea, msk, centre)
            t_embed += time.time() - t0
            norms.append(float(np.linalg.norm(z, axis=1).mean()))
            sources.update(sub.column("source_id").to_pylist())

            payload = cat.payload_arrays(sub, n_points)
            ids = np.arange(rows_total, rows_total + n, dtype=np.int64)
            arrays = [pa.array(ids),
                      pa.FixedSizeListArray.from_arrays(
                          pa.array(z.reshape(-1), type=pa.float32()), enc.dimension)]
            arrays += [payload[fld.name] for fld in cat.catalog_fields(n_points)]
            rec = pa.Table.from_arrays(arrays, schema=schema)

            if table is None:
                table = db.create_table(TABLE, rec, mode="overwrite")
            else:
                table.add(rec)
            if emb_writer is None:
                emb_writer = pq.ParquetWriter(
                    os.path.join(out, EMBEDDINGS),
                    embeddings_schema(enc.dimension), compression="zstd")

            emb_writer.write_table(pa.Table.from_arrays([
                payload["patch_id"], payload["source_id"], payload["chain_id"],
                payload["side"], payload["fragment_id"], payload["frag_sequence"],
                payload["frag_length"], payload["is_interface"],
                payload["center_xyz"], payload["center_normal"], payload["frame"],
                pa.FixedSizeListArray.from_arrays(
                    pa.array(z.reshape(-1), type=pa.float32()), enc.dimension),
                pa.array([enc.version] * n, type=pa.string()),
            ], schema=embeddings_schema(enc.dimension)))

            rows_total += n
            if rows_total % 100_000 < args.batch:
                rate = rows_total / max(time.time() - t_start, 1e-9)
                print(f"  {rows_total:,} rows  {rate:.0f} rows/s", flush=True)

        shards_done += 1
        if args.delete_raw:
            os.remove(sp)
        ## Update the manifest per shard so interrupted builds can resume.
        if table is not None and rows_total > 0:
            _write_manifest(_snapshot())

    if emb_writer is not None:
        emb_writer.close()
    if table is None or rows_total == 0:
        print("no rows written: did any shard hold "
              f"{args.side!r} patches?", file=sys.stderr)
        return 4

    index_type = None
    partitions = None
    t_index = 0.0
    if args.skip_index:
        index_type = None
    elif rows_total >= MIN_ROWS_FOR_INDEX:
        ## Use roughly sqrt(n) IVF partitions to leave enough training vectors per centroid.
        partitions = args.index_partitions or max(1, int(np.sqrt(rows_total)))
        t0 = time.time()
        create_index(table, partitions=partitions)
        t_index = time.time() - t0
        index_type = "IVF_FLAT"

    mean_norm = float(np.mean(norms)) if norms else 0.0
    manifest = _snapshot(index_type, partitions, t_index)
    _write_manifest(manifest)

    if args.report:
        with open(args.report, "w") as fh:
            json.dump(manifest, fh, indent=2)
    print(json.dumps(manifest, indent=2))
    if abs(mean_norm - 1.0) > 1e-3:
        print(f"\nWARNING: mean vector norm is {mean_norm:.6f}, not 1.0; the "
              f"index ranks by l2 and only matches cosine on unit vectors.",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
