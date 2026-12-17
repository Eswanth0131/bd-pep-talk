## Export patch embeddings and checkpoint metadata to Parquet in batches.

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from typing import Dict, List, Optional

import numpy as np
import pyarrow as pa
import pyarrow.dataset as pads
import pyarrow.parquet as pq
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pep_talk.model.encoder import TwoTowerEncoder, EncoderConfig  # noqa: E402
from pep_talk.model.features import patch_input, standardise  # noqa: E402

READ_COLUMNS = ["patch_id", "source_id", "chain_id", "side", "fragment_id",
                "frag_sequence", "frag_length", "center_xyz", "center_normal",
                "frame", "n_points_padded", "n_features", "point_xyz",
                "point_normal", "point_feat", "point_mask", "is_interface"]


def out_schema(dim: int) -> pa.Schema:
    return pa.schema([
        ("patch_id", pa.string()),
        ("source_id", pa.string()),
        ("chain_id", pa.string()),
        ("side", pa.string()),
        ("fragment_id", pa.string()),
        ("frag_sequence", pa.string()),
        ("frag_length", pa.int16()),
        ("is_interface", pa.bool_()),
        ("center_xyz", pa.list_(pa.float32(), 3)),
        ("center_normal", pa.list_(pa.float32(), 3)),
        ("frame", pa.list_(pa.float32(), 9)),
        ("embedding", pa.list_(pa.float32(), dim)),
        ("embed_contract_version", pa.string()),
    ])


def reshape(flat, n: int, p: int, k: int) -> np.ndarray:
    out = np.zeros((n, p, k), dtype=np.float32)
    for i, row in enumerate(flat):
        a = np.asarray(row, dtype=np.float32)
        if a.size == 0:
            continue
        a = a.reshape(-1, k)
        m = min(p, a.shape[0])
        out[i, :m] = a[:m]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Embed Phase 1 patches")
    ap.add_argument("--patches", required=True, help="shard dir or parquet file")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--sides", default="binder,target",
                    help="binder is the searchable library; target is the "
                         "query side.  Both by default")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--interface-only", action="store_true",
                    help="keep only patches flagged as interface patches")
    args = ap.parse_args(argv)

    from pep_talk.build_info import announce
    announce()

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = EncoderConfig(**ck["config"])
    model = TwoTowerEncoder(cfg)
    model.load_state_dict(ck["state_dict"])
    model.eval().to(args.device)
    mu = np.asarray(ck["feature_mean"], dtype=np.float32)
    sd = np.asarray(ck["feature_std"], dtype=np.float32)
    version = ck.get("embed_contract_version", "unknown")
    ## Legacy checkpoints default to subtracting the patch center.
    pair_cfg = (ck.get("extra") or {}).get("pair_config") or {}
    subtract_center = bool(pair_cfg.get("center_points", True))
    towers = {"binder": model.binder, "target": model.target}
    sides = [s.strip() for s in args.sides.split(",") if s.strip()]

    dataset = pads.dataset(args.patches, format="parquet")
    schema = out_schema(cfg.embed_dim)
    writer = pq.ParquetWriter(args.out, schema, compression="zstd")
    counts: Dict[str, int] = {s: 0 for s in sides}
    norms: List[float] = []

    try:
        for batch in dataset.to_batches(columns=READ_COLUMNS,
                                        batch_size=args.batch):
            if batch.num_rows == 0:
                continue
            tbl = pa.Table.from_batches([batch])
            side_col = np.asarray(tbl.column("side").to_pylist())
            iface = np.asarray(tbl.column("is_interface").to_pylist(), dtype=bool)
            for side in sides:
                sel = side_col == side
                if args.interface_only:
                    sel = sel & iface
                if not sel.any():
                    continue
                sub = tbl.filter(pa.array(sel))
                n = sub.num_rows
                p = int(np.max(sub.column("n_points_padded").to_numpy()))
                f = int(np.max(sub.column("n_features").to_numpy()))
                xyz = reshape(sub.column("point_xyz").to_pylist(), n, p, 3)
                nrm = reshape(sub.column("point_normal").to_pylist(), n, p, 3)
                fea = reshape(sub.column("point_feat").to_pylist(), n, p, f)
                msk = np.zeros((n, p), dtype=bool)
                for i, row in enumerate(sub.column("point_mask").to_pylist()):
                    a = np.asarray(row, dtype=bool)
                    msk[i, :min(p, a.size)] = a[:min(p, a.size)]
                centre = np.asarray(sub.column("center_xyz").to_pylist(),
                                    dtype=np.float32).reshape(n, 3)
                ## Reuse training preprocessing and checkpoint feature statistics.
                x = patch_input(xyz, nrm, fea, msk, centre,
                                subtract_center=subtract_center)
                x = standardise(x, msk, mu, sd)
                with torch.no_grad():
                    z = towers[side](torch.from_numpy(x).to(args.device),
                                     torch.from_numpy(msk).to(args.device))
                z = z.cpu().numpy().astype(np.float32)
                norms.append(float(np.linalg.norm(z, axis=1).mean()))
                writer.write_table(pa.Table.from_arrays([
                    sub.column("patch_id").combine_chunks(),
                    sub.column("source_id").combine_chunks(),
                    sub.column("chain_id").combine_chunks(),
                    sub.column("side").combine_chunks(),
                    sub.column("fragment_id").combine_chunks(),
                    sub.column("frag_sequence").combine_chunks(),
                    sub.column("frag_length").combine_chunks(),
                    sub.column("is_interface").combine_chunks(),
                    sub.column("center_xyz").combine_chunks(),
                    sub.column("center_normal").combine_chunks(),
                    sub.column("frame").combine_chunks(),
                    pa.FixedSizeListArray.from_arrays(
                        pa.array(z.reshape(-1), type=pa.float32()),
                        cfg.embed_dim),
                    pa.array([version] * n, type=pa.string()),
                ], schema=schema))
                counts[side] += n
    finally:
        writer.close()

    report = {
        "out": args.out,
        "bytes": os.path.getsize(args.out),
        "rows": sum(counts.values()),
        "rows_by_side": counts,
        "bytes_per_row": round(os.path.getsize(args.out) /
                               max(1, sum(counts.values())), 1),
        "contract": {
            "embed_contract_version": version,
            "embed_dim": cfg.embed_dim,
            "dtype": "float32",
            "normalised": bool(cfg.normalise_output),
            "mean_vector_norm": round(float(np.mean(norms)), 6) if norms else None,
            "metric": "cosine == dot == l2 ordering on unit vectors",
            "vector_column": "embedding",
            "id_column": "patch_id",
        },
        "encoder_config": ck["config"],
        "input_transform": {"subtract_center": subtract_center,
                            "from_checkpoint": "center_points" in pair_cfg},
        "checkpoint": os.path.abspath(args.checkpoint),
        "checkpoint_sha256": hashlib.sha256(
            open(args.checkpoint, "rb").read()).hexdigest()[:16],
    }
    with open(os.path.splitext(args.out)[0] + "_report.json", "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
