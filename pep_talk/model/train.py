## Train the two-tower encoder using InfoNCE and save checkpoints.

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from .dataset import (PairConfig, build_pairs, features, feature_stats,
                      load_ids, load_side)
from .encoder import (EncoderConfig, TwoTowerEncoder, collapse_report,
                      info_nce, recall_at_k, save_checkpoint)


## RAM per pair at float16: 2 sides x 128 points x 20 channels x 2 bytes, plus masks.
BYTES_PER_PAIR = 2 * 128 * 20 * 2 + 2 * 128


def available_ram_bytes() -> int:
    ## Usable RAM, read from cgroup limits first.
    for path, kind in (("/sys/fs/cgroup/memory.max", "v2"),
                       ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "v1")):
        try:
            raw = open(path).read().strip()
        except OSError:
            continue
        if raw and raw != "max":
            limit = int(raw)
            if 0 < limit < (1 << 50):
                return limit
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError):
        return 8 * 2 ** 30


class SplitTensors:

    def __init__(self, xb, mb, xt, mt, complex_id, sequence):
        self.xb, self.mb, self.xt, self.mt = xb, mb, xt, mt
        self.complex_id = complex_id
        self.sequence = sequence

    def __len__(self) -> int:
        return self.xb.shape[0]

    def to(self, device):
        self.xb = self.xb.to(device); self.mb = self.mb.to(device)
        self.xt = self.xt.to(device); self.mt = self.mt.to(device)
        return self


def prepare(patches: str, cfg: PairConfig, keep: Optional[set],
            max_pairs: int = 0) -> Tuple[SplitTensors, Dict]:
    binder = load_side(patches, "binder", cfg, keep)
    target = load_side(patches, "target", cfg, keep)
    pairs = build_pairs(binder, target, cfg)
    n_before = len(pairs)
    if max_pairs and len(pairs) > max_pairs:
        ## Sample random pairs rather than the PDB-sorted prefix.
        rng = np.random.default_rng(0)
        pairs = pairs[np.sort(rng.choice(len(pairs), max_pairs, replace=False))]
    xb = features(binder, pairs[:, 0], cfg)
    xt = features(target, pairs[:, 1], cfg)
    st = SplitTensors(
        torch.from_numpy(xb), torch.from_numpy(binder.mask[pairs[:, 0]]),
        torch.from_numpy(xt), torch.from_numpy(target.mask[pairs[:, 1]]),
        binder.source_id[pairs[:, 0]], binder.sequence[pairs[:, 0]])
    info = {"n_binder_patches": len(binder), "n_target_patches": len(target),
            "n_pairs": int(len(pairs)), "n_pairs_available": int(n_before),
            "n_complexes_with_pairs": int(len(set(st.complex_id)))}
    return st, info


def standardise(st: SplitTensors, mu: torch.Tensor, sd: torch.Tensor) -> None:
    ## Standardise in float32, then keep the result as float16.
    xb = (st.xb.float() - mu) / sd
    xt = (st.xt.float() - mu) / sd
    xb *= st.mb.unsqueeze(-1)
    xt *= st.mt.unsqueeze(-1)
    st.xb = xb.half()
    st.xt = xt.half()


def false_negative_mask(complex_id: np.ndarray, sequence: np.ndarray,
                        device) -> torch.Tensor:
    ## (B, B) bool: True where an off-diagonal entry must be ignored.
    same_complex = complex_id[:, None] == complex_id[None, :]
    same_seq = sequence[:, None] == sequence[None, :]
    m = np.logical_or(same_complex, same_seq)
    np.fill_diagonal(m, False)          ## the positive itself stays
    return torch.from_numpy(m).to(device)


def interleave_by_complex(complex_id: np.ndarray, rng) -> np.ndarray:
    ## An epoch order that spreads each complex's pairs across batches.
    buckets: Dict[str, List[int]] = {}
    for i, c in enumerate(complex_id):
        buckets.setdefault(c, []).append(i)
    keys = list(buckets)
    rng.shuffle(keys)
    for k in keys:
        rng.shuffle(buckets[k])
    order: List[int] = []
    pos = {k: 0 for k in keys}
    live = list(keys)
    while live:
        nxt = []
        for k in live:
            order.append(buckets[k][pos[k]])
            pos[k] += 1
            if pos[k] < len(buckets[k]):
                nxt.append(k)
        live = nxt
    return np.asarray(order, dtype=np.int64)


def evaluate(model: TwoTowerEncoder, st: SplitTensors, device,
             chunk: int = 512, cap: int = 4000) -> Dict:
    model.eval()
    n = min(len(st), cap)
    zb, zt = [], []
    with torch.no_grad():
        for i in range(0, n, chunk):
            sl = slice(i, min(i + chunk, n))
            b, t = model(st.xb[sl].to(device).float(), st.mb[sl].to(device),
                         st.xt[sl].to(device).float(), st.mt[sl].to(device))
            zb.append(b); zt.append(t)
    zb = torch.cat(zb); zt = torch.cat(zt)
    out = recall_at_k(zb, zt)
    out.update({f"collapse_{k}": v for k, v in collapse_report(zb).items()})
    model.train()
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Pep Talk Phase 2 encoder training")
    ap.add_argument("--patches", required=True,
                    help="Phase 1 shard directory or parquet file")
    ap.add_argument("--splits", help="folder holding train.txt/val.txt/test.txt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--embed-dim", type=int, default=128)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--max-center-distance", type=float, default=12.0)
    ap.add_argument("--max-pairs-per-complex", type=int, default=0)
    ap.add_argument("--max-train-pairs", type=int, default=0,
                    help="hard cap on training pairs; 0 means use whatever the "
                         "RAM budget allows")
    ap.add_argument("--max-val-pairs", type=int, default=20_000,
                    help="validation pairs held in memory.  A fixed number on "
                         "purpose: recall@k depends on the size of the "
                         "candidate pool, so runs are only comparable at the "
                         "same cap (evaluate() then scores the first 4,000)")
    ap.add_argument("--ram-fraction", type=float, default=0.45,
                    help="share of RAM the in-memory training split may use. "
                         "The rest is for the validation split, the pair "
                         "construction and the Parquet reader")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--amp", action="store_true", help="mixed precision on GPU")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument("--resume", action="store_true",
                    help="continue from <out>/encoder_last.pt if it exists, "
                         "restoring optimiser, scheduler, epoch and RNG state")
    ap.add_argument("--save-every", type=int, default=1,
                    help="epochs between writes of encoder_last.pt")
    ap.add_argument("--no-interleave-complexes", dest="interleave_complexes",
                    action="store_false",
                    help="shuffle pairs freely instead of spreading each "
                         "complex across batches")
    args = ap.parse_args(argv)

    from ..build_info import announce
    announce()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    device = torch.device(args.device)

    pair_cfg = PairConfig(max_center_distance=args.max_center_distance,
                          max_pairs_per_complex=args.max_pairs_per_complex)

    splits: Dict[str, Optional[set]] = {"train": None, "val": None}
    if args.splits:
        for name in ("train", "val"):
            p = os.path.join(args.splits, f"{name}.txt")
            splits[name] = load_ids(p) if os.path.exists(p) else None

    ## Cap the number of pairs based on available RAM; each split is loaded into memory.
    ram = available_ram_bytes()
    budget = int(ram * args.ram_fraction)
    cap = max(10_000, budget // BYTES_PER_PAIR)
    if args.max_train_pairs and args.max_train_pairs < cap:
        cap = args.max_train_pairs
    print(f"RAM {ram/2**30:.1f} GB, using up to {budget/2**30:.1f} GB for the "
          f"training split -> at most {cap:,} pairs "
          f"({BYTES_PER_PAIR/1024:.1f} KB each)", flush=True)

    t0 = time.time()
    train, train_info = prepare(args.patches, pair_cfg, splits["train"], cap)
    val, val_info = prepare(args.patches, pair_cfg, splits["val"],
                            args.max_val_pairs)
    print(json.dumps({"train": train_info, "val": val_info,
                      "load_s": round(time.time() - t0, 1)}, indent=2),
          flush=True)
    if len(train) == 0:
        raise SystemExit("no training pairs: check --patches and --splits")

    mu, sd = feature_stats(train.xb.float().numpy(), train.mb.numpy())
    mu_t = torch.from_numpy(mu); sd_t = torch.from_numpy(sd)
    standardise(train, mu_t, sd_t)
    if len(val):
        standardise(val, mu_t, sd_t)

    enc_cfg = EncoderConfig(in_channels=train.xb.shape[-1], width=args.width,
                            depth=args.depth, embed_dim=args.embed_dim,
                            dropout=args.dropout)
    model = TwoTowerEncoder(enc_cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    steps_per_epoch = max(1, len(train) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch,
        pct_start=0.2)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")

    history: list = []
    best = -1.0
    rng = np.random.default_rng(args.seed)
    start_epoch = 1
    last_path = os.path.join(args.out, "encoder_last.pt")
    if args.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device, weights_only=False)
        ts = ck.get("train_state") or {}
        model.load_state_dict(ck["state_dict"])
        if ts.get("optimizer"):
            opt.load_state_dict(ts["optimizer"])
        ## Resume the one-cycle scheduler only if the total epoch count is unchanged.
        ## Otherwise rebuild it and fast-forward.
        total_steps = args.epochs * steps_per_epoch
        stored = (ts.get("scheduler") or {}).get("total_steps")
        if ts.get("scheduler") and stored == total_steps:
            sched.load_state_dict(ts["scheduler"])
        else:
            for _ in range(min(int(ts.get("epoch", 0)) * steps_per_epoch,
                               total_steps - 1)):
                sched.step()
        if ts.get("scaler") and scaler.is_enabled():
            scaler.load_state_dict(ts["scaler"])
        if ts.get("numpy_rng") is not None:
            rng.bit_generator.state = ts["numpy_rng"]
        if ts.get("torch_rng") is not None:
            torch.set_rng_state(torch.as_tensor(ts["torch_rng"],
                                                dtype=torch.uint8))
        history = list(ck.get("extra", {}).get("history") or [])
        best = float(ts.get("best", -1.0))
        start_epoch = int(ts.get("epoch", 0)) + 1
        print(f"resuming from epoch {start_epoch} "
              f"(best val recall@10 so far {best:.4f})", flush=True)
        if start_epoch > args.epochs:
            print("already finished; nothing to do")
            return 0

    def _train_state(epoch: int) -> dict:
        return {"epoch": epoch, "best": best,
                "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(),
                "scaler": scaler.state_dict() if scaler.is_enabled() else None,
                "numpy_rng": rng.bit_generator.state,
                "torch_rng": torch.get_rng_state().tolist()}

    for epoch in range(start_epoch, args.epochs + 1):
        order = (interleave_by_complex(train.complex_id, rng)
                 if args.interleave_complexes else rng.permutation(len(train)))
        tot, nb, masked = 0.0, 0, 0.0
        for s in range(steps_per_epoch):
            idx = order[s * args.batch:(s + 1) * args.batch]
            if len(idx) < 4:
                continue
            fn = false_negative_mask(train.complex_id[idx],
                                     train.sequence[idx], device)
            b = len(idx)
            masked += float(fn.sum()) / max(1, b * (b - 1))
            xb = train.xb[idx].to(device, non_blocking=True).float()
            mb = train.mb[idx].to(device, non_blocking=True)
            xt = train.xt[idx].to(device, non_blocking=True).float()
            mt = train.mt[idx].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=scaler.is_enabled()):
                zb, zt = model(xb, mb, xt, mt)
                loss = info_nce(zb, zt, model.scale(), fn)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += float(loss.detach()); nb += 1
        rec = {"epoch": epoch, "loss": round(tot / max(1, nb), 4),
               "frac_negatives_masked": round(masked / max(1, nb), 4),
               "lr": round(sched.get_last_lr()[0], 6),
               "temperature": round(float(1.0 / model.scale().exp()), 4)}
        if len(val) and epoch % args.eval_every == 0:
            rec.update({k: round(v, 4) for k, v in
                        evaluate(model, val, device).items()})
            score = rec.get("recall@10", 0.0)
            if score > best:
                best = score
                save_checkpoint(os.path.join(args.out, "encoder_best.pt"),
                                model, mu, sd,
                                extra={"epoch": epoch, "metrics": rec,
                                       "train_info": train_info,
                                       "pair_config": asdict(pair_cfg),
                                       "args": vars(args)})
        history.append(rec)
        print(json.dumps(rec), flush=True)
        if epoch % args.save_every == 0 or epoch == args.epochs:
            save_checkpoint(last_path, model, mu, sd,
                            extra={"epoch": epoch, "history": history,
                                   "train_info": train_info,
                                   "pair_config": asdict(pair_cfg),
                                   "args": vars(args)},
                            train_state=_train_state(epoch))
            with open(os.path.join(args.out, "history.json"), "w") as fh:
                json.dump({"history": history, "train": train_info,
                           "val": val_info, "args": vars(args)}, fh, indent=2)

    save_checkpoint(last_path, model, mu, sd,
                    extra={"epoch": args.epochs, "history": history,
                           "train_info": train_info,
                           "pair_config": asdict(pair_cfg),
                           "args": vars(args)},
                    train_state=_train_state(args.epochs))
    with open(os.path.join(args.out, "history.json"), "w") as fh:
        json.dump({"history": history, "train": train_info, "val": val_info,
                   "args": vars(args)}, fh, indent=2)
    print(f"\nbest val recall@10: {best:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
