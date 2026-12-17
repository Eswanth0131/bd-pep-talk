## Resumable encoder training and blocked retrieval evaluation.

from __future__ import annotations

import hashlib
import json
import math
import random
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .colab_data import PAIR, status
from .colab_storage import identity
from .model.encoder import EncoderConfig, TwoTowerEncoder, info_nce, save_checkpoint
from .model.train import false_negative_mask, interleave_by_complex

KS = (1, 5, 10)
RESUME_STEPS = 250
EMBED_BLOCK = 4096
QUERY_BLOCK = 512
CANDIDATE_BLOCK = 8192
EPOCH_SHARD_WINDOW = 4


def load_checkpoint(path, device="cpu"):
    state = torch.load(path, map_location=device, weights_only=False)
    if (state.get("embed_contract_version") != "embed-v1"
            or not all(torch.isfinite(t).all() for t in state["state_dict"].values())
            or not np.isfinite(state["feature_mean"]).all()
            or not np.isfinite(state["feature_std"]).all()
            or not (np.asarray(state["feature_std"]) > 0).all()):
        raise ValueError(f"Invalid or nonfinite encoder checkpoint: {path}")
    return state


def model_hash(model):
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def rng_state(device):
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "cpu": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}


def restore_rng(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)


def epoch_order(index, seed, epoch):
    ## Shuffle shard windows, then round-robin across complexes in each window.
    rng = np.random.default_rng([seed, epoch])
    groups = {}
    for j, part in enumerate(index.parts):
        groups.setdefault(part[0], []).append(j)
    keys = rng.permutation(list(groups))
    windows = []
    for start in range(0, len(keys), EPOCH_SHARD_WINDOW):
        locations = [j for key in keys[start:start + EPOCH_SHARD_WINDOW] for j in groups[key]]
        rows = np.concatenate([np.arange(index.offsets[j], index.offsets[j + 1]) for j in locations])
        windows.append(rows[interleave_by_complex(index.complex_id[rows], rng)])
    order = np.concatenate(windows)
    if len(order) != len(index) or not np.array_equal(np.sort(order), np.arange(len(index))):
        raise ValueError("Training order has missing or duplicate pair references")
    return order


def batch_limits(n, batch):
    if n < 4 or batch < 4:
        raise ValueError("InfoNCE training requires at least four pairs per batch")
    steps = math.ceil(n / batch)
    if n < 4 * steps:
        raise ValueError(f"Cannot partition {n} pairs into non-skipped batches of at most {batch}")
    cuts = np.minimum(np.arange(steps + 1) * batch, n)
    if steps > 1 and n - cuts[-2] < 4:
        cuts[-2] = n - 4
    return cuts


def to_device(batch, device):
    return [torch.from_numpy(x).to(device) for x in batch]


def train_batch(model, opt, scaler, data, negative, device, amp_dtype):
    use_amp = device.type == "cuda"
    ## Restore BatchNorm buffers and RNG before retrying a skipped FP16 step.
    buffers = [(b, b.detach().clone()) for b in model.buffers()] if scaler.is_enabled() else []
    initial_rng = rng_state(device) if buffers else None
    for attempt in range(8):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
            zb, zt = model(*data)
        ## Keep the softmax and its accumulation in FP32.
        loss = info_nce(zb.float(), zt.float(), model.scale(), negative)
        if not torch.isfinite(loss):
            raise ValueError("Training loss is nonfinite")
        scaler.scale(loss).backward()
        scale = scaler.get_scale()
        if not scaler.is_enabled():
            torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() >= scale:
            return float(loss.detach())
        with torch.no_grad():
            for buffer, initial in buffers:
                buffer.copy_(initial)
        restore_rng(initial_rng, device)
    raise ValueError("AMP could not produce a finite optimizer step after eight attempts")


def scaler_for(amp, device):
    return torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp == "float16"),
                                init_scale=4096.0)


def resolve_schedule(store, index, device, settings, frozen):
    key = f"training/{frozen}/schedule.json"
    saved = store.get(key)
    if saved:
        if saved["amp"] == "bfloat16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("This run needs a Colab GPU with bfloat16 support")
        if saved["device_type"] != device.type:
            raise RuntimeError(f"Run schedule requires {saved['device_type']}")
    amp = (saved["amp"] if saved else "bfloat16"
           if device.type == "cuda" and torch.cuda.is_bf16_supported() else "float16")
    dtype = torch.bfloat16 if amp == "bfloat16" else torch.float16
    candidates = [saved["batch"]] if saved else [settings["batch"], 256, 128, 64, 32, 16, 8]
    for batch in dict.fromkeys(c for c in candidates if 4 <= c <= settings["batch"]):
        cuts = batch_limits(len(index), batch)
        data = model = opt = negative = None
        try:
            cfg = EncoderConfig(embed_dim=settings["embed_dim"])
            model = TwoTowerEncoder(cfg).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=1e-4)
            size = min(batch, len(index))
            data = to_device(index.batch(np.arange(size)), device)
            negative = false_negative_mask(index.complex_id[:size], index.sequence[:size], device)
            train_batch(model, opt, scaler_for(amp, device), data, negative, device, dtype)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
        except torch.cuda.OutOfMemoryError:
            if saved:
                raise RuntimeError(f"GPU cannot fit the frozen batch size {batch}. Use a larger GPU.") from None
            if device.type == "cuda":
                torch.cuda.empty_cache()
            continue
        finally:
            del data, model, opt, negative
        schedule = {"batch": batch, "steps_per_epoch": len(cuts) - 1,
                    "epochs": settings["epochs"], "lr": settings["lr"],
                    "amp": amp if device.type == "cuda" else "disabled",
                    "device_type": device.type}
        if saved and schedule != saved:
            raise ValueError("Frozen training schedule disagrees with the eligible pair index")
        if not saved:
            store.put(key, schedule)
        return schedule, cuts
    raise RuntimeError("No supported training batch fits this GPU")


def recovery_manifests(store, frozen):
    root = store.root / "training" / frozen / "recovery"
    return sorted(root.glob("*.json"), reverse=True)


def recover(store, frozen, schedule):
    for path in recovery_manifests(store, frozen):
        manifest = store.get(path.relative_to(store.root))
        if not manifest or not store.valid(manifest["state"]):
            continue
        best = manifest.get("best")
        if best and not store.valid(best):
            continue
        try:
            checkpoint = load_checkpoint(store.path(manifest["state"]))
        except (RuntimeError, ValueError, EOFError, KeyError):
            continue
        state = checkpoint["train_state"]
        if state["data"] == frozen and state["schedule"] == schedule and state["best_ref"] == best:
            return checkpoint, manifest["state"]
    return None, None


def save_recovery(model, index, optimizer, scheduler, scaler, state, store, work, frozen, device):
    path = work / "recovery.pt"
    state.update(optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                 scaler=scaler.state_dict(), rng=rng_state(device))
    save_checkpoint(str(path), model, index.mean, index.std,
                    extra={"epoch": len(state["history"]), "history": state["history"],
                           "pair_config": asdict(PAIR)}, train_state=state)
    ref = store.publish(path, "recovery", verify=load_checkpoint)
    path.unlink()
    generation = f"{state['global_step']:012d}-{len(state['history']):04d}-{time.time_ns()}"
    name = f"training/{frozen}/recovery/{generation}.json"
    store.put(name, {"state": ref, "best": state["best_ref"]})
    kept = 0
    for old in recovery_manifests(store, frozen):
        manifest = store.get(old.relative_to(store.root))
        if manifest and kept < 2 and store.valid(manifest["state"]) and (
                not manifest["best"] or store.valid(manifest["best"])):
            kept += 1
            continue
        if manifest:
            store.prune(manifest["state"])
        store.fence()
        old.unlink(missing_ok=True)
    return ref


def choose_top(scores, indices, k):
    k = min(k, scores.shape[1])
    top = torch.topk(scores, k, sorted=False).values
    cutoff = top.min(dim=1, keepdim=True).values
    ## Break ties in top-k by the lowest candidate index.
    sentinel = torch.iinfo(indices.dtype).max
    tie_order = torch.where(scores == cutoff, indices, sentinel)
    tie_slots = torch.topk(tie_order, k, largest=False, sorted=False).indices
    high_slots = torch.topk(scores, k, sorted=False).indices
    high_scores = scores.gather(1, high_slots)
    high_ids = indices.gather(1, high_slots)
    tie_ids = tie_order.gather(1, tie_slots)
    combined = torch.cat((high_scores.masked_fill(high_scores == cutoff, -torch.inf),
                          cutoff.expand_as(top).masked_fill(tie_ids == sentinel, -torch.inf)), dim=1)
    ids = torch.cat((high_ids, tie_ids), dim=1)
    by_id = torch.argsort(ids, dim=1, stable=True)
    by_score = torch.argsort(combined.gather(1, by_id), dim=1, descending=True, stable=True)[:, :k]
    chosen = by_id.gather(1, by_score)
    return combined.gather(1, chosen), ids.gather(1, chosen)


@torch.inference_mode()
def blocked_topk(query, candidates, k, device, block=CANDIDATE_BLOCK):
    q = torch.as_tensor(query, device=device)
    best = None
    for start in range(0, len(candidates), block):
        c = torch.as_tensor(candidates[start:start + block], device=device)
        similarity = q @ c.T
        ids = torch.arange(start, start + len(c), device=device).expand(len(q), -1)
        part = choose_top(similarity, ids, k)
        if best is None:
            best = part
        else:
            best = choose_top(torch.cat((best[0], part[0]), dim=1),
                               torch.cat((best[1], part[1]), dim=1), k)
    return best[1].cpu().numpy()


def npz(path, keys):
    with np.load(path, allow_pickle=False) as arrays:
        return tuple(arrays[key] for key in keys)


def verified_block(store, work, group, ordinal, key, keys, compute, verify):
    pointer = f"{group}/{ordinal:06d}.json"
    saved = store.referenced(pointer)
    if saved and saved["key"] == key:
        values = npz(store.path(saved["files"]["block"]), keys)
        verify(values)
        return values
    values = compute()
    verify(values)
    path = work / f"eval-{ordinal}.npz"
    np.savez(path, **dict(zip(keys, values, strict=True)))
    try:
        ref = store.publish(path, "eval", verify=lambda p: verify(npz(p, keys)))
        store.put(pointer, {"files": {"block": ref}, "key": key})
    finally:
        path.unlink(missing_ok=True)
    return values


def quality(embeddings):
    ## Mean off-diagonal cosine and the baseline's centered effective rank.
    n, d = embeddings.shape
    sums, gram = np.zeros(d), np.zeros((d, d))
    norm2 = 0.0
    for start in range(0, n, EMBED_BLOCK):
        b = embeddings[start:start + EMBED_BLOCK].astype(np.float64)
        sums += b.sum(axis=0)
        gram += b.T @ b
        norm2 += np.square(b).sum()
    spectrum = np.maximum(np.linalg.eigvalsh(gram - np.outer(sums, sums) / n), 0)
    p = spectrum / max(spectrum.sum(), 1e-12)
    return {"mean_cosine": float((sums @ sums - norm2) / max(1, n * (n - 1))),
            "effective_rank": float(np.exp(-np.sum(p * np.log(np.maximum(p, 1e-12)))))}


@torch.inference_mode()
def evaluate(model, index, entries, store, work, device, frozen, label):
    model.eval()
    n = len(index)
    signature = identity({"model": model_hash(model), "data": frozen, "stage": label})
    group = f"evaluation/{label}/{signature}"
    existing = store.referenced(f"{group}/metrics.json")
    if existing is not None:
        return json.loads(store.path(existing["files"]["metrics"]).read_bytes())
    started = time.monotonic()
    d = model.cfg.embed_dim
    embeddings = np.lib.format.open_memmap(work / "eval_embeddings.npy", mode="w+",
                                          dtype=np.float32, shape=(2, n, d))
    try:
        for ordinal, start in enumerate(range(0, n, EMBED_BLOCK)):
            stop = min(n, start + EMBED_BLOCK)

            def encode():
                binders, targets = [], []
                for first in range(start, stop, 256):
                    data = to_device(index.batch(np.arange(first, min(stop, first + 256))), device)
                    zb, zt = model(*data)
                    binders.append(zb.cpu().numpy())
                    targets.append(zt.cpu().numpy())
                return np.concatenate(binders), np.concatenate(targets)

            def check_vectors(values):
                for value in values:
                    if (value.shape != (stop - start, d) or value.dtype != np.float32
                            or not np.isfinite(value).all()
                            or not np.allclose(np.linalg.norm(value, axis=1), 1, atol=3e-5)):
                        raise ValueError("Invalid evaluation embedding block")

            values = verified_block(store, work, f"{group}/encode", ordinal, signature,
                                    ("binder", "target"), encode, check_vectors)
            embeddings[:, start:stop] = values
            status(f"{label} embeddings", stop, n, started, f"{group}/encode/{ordinal:06d}.json")

        hits = np.empty((n, len(KS)), dtype=bool)
        for ordinal, start in enumerate(range(0, n, QUERY_BLOCK)):
            stop = min(n, start + QUERY_BLOCK)

            def score():
                result = blocked_topk(embeddings[1, start:stop], embeddings[0], max(KS), device)
                positive = result == np.arange(start, stop)[:, None]
                return (np.stack([positive[:, :k].any(axis=1) for k in KS], axis=1),)

            def check_hits(values):
                if values[0].shape != (stop - start, len(KS)) or values[0].dtype != np.bool_:
                    raise ValueError("Invalid evaluation hit block")

            hits[start:stop], = verified_block(store, work, f"{group}/score", ordinal, signature,
                                               ("hits",), score, check_hits)
            if ordinal % 10 == 0 or stop == n:
                status(f"{label} retrieval", stop, n, started, f"{group}/score/{ordinal:06d}.json")

        def by(field):
            categories = np.array([field(entries[i]) for i in index.complex_id])
            return {str(category): recall(hits[categories == category])
                    for category in np.unique(categories)}

        metrics = {**recall(hits), "n_candidates": n,
                   **{f"chance@{k}": min(k, n) / n for k in KS},
                   "binder": quality(embeddings[0]), "target": quality(embeddings[1]),
                   "subgroups": {"class": by(lambda x: x.complex_class or "unknown"),
                                 "peptide_length": by(lambda x: x.peptide_len)},
                   "repeated_targets": "One query per pair, matching its paired binder row only",
                   "tie_policy": "Score descending, then binder row ascending"}
        json.dumps(metrics, allow_nan=False)
        path = work / "eval_metrics.json"
        path.write_text(json.dumps(metrics, allow_nan=False), encoding="utf-8")
        ref = store.publish(path, "eval", verify=lambda p: json.loads(p.read_bytes()))
        store.put(f"{group}/metrics.json", {"files": {"metrics": ref}})
        ## Save metrics and score blocks so held-out evaluation can resume.
        for pointer in (store.root / group / "encode").glob("*.json"):
            saved = store.get(pointer.relative_to(store.root))
            if saved:
                store.prune(saved["files"]["block"])
        return metrics
    finally:
        del embeddings
        (work / "eval_embeddings.npy").unlink(missing_ok=True)


def recall(hits):
    return {"n_queries": len(hits), **{f"recall@{k}": float(hits[:, j].mean())
                                     for j, k in enumerate(KS)}}


def train(index, val, entries, store, work, device, settings, frozen, progress):
    schedule, cuts = resolve_schedule(store, index, device, settings, frozen)
    print(f"Resolved schedule: {json.dumps(schedule)}", flush=True)
    seed = settings["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.use_deterministic_algorithms(True)
    model = TwoTowerEncoder(EncoderConfig(embed_dim=settings["embed_dim"])).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=settings["lr"], total_steps=schedule["steps_per_epoch"] * settings["epochs"],
        pct_start=0.2)
    scaler = scaler_for(schedule["amp"], device)
    amp_dtype = torch.bfloat16 if schedule["amp"] == "bfloat16" else torch.float16
    checkpoint, last = recover(store, frozen, schedule)
    state = {"epoch": 1, "next_batch": 0, "global_step": 0, "history": [],
             "best_score": None, "best_ref": None, "best_epoch": None, "data": frozen,
             "schedule": schedule, "config": settings, "loss_sum": 0.0,
             "masked_sum": 0.0, "seen_pairs": 0, "order_hash": None}
    if checkpoint:
        model.load_state_dict(checkpoint["state_dict"])
        state = checkpoint["train_state"]
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        restore_rng(state["rng"], device)
        print(f"Resuming epoch {state['epoch']}, batch {state['next_batch']}, "
              f"optimizer step {state['global_step']}", flush=True)
    started = time.monotonic()
    for epoch in range(state["epoch"], settings["epochs"] + 1):
        progress["stage"] = "training"
        model.train()
        order = epoch_order(index, seed, epoch)
        order_sha = hashlib.sha256(order.astype("<i8", copy=False).tobytes()).hexdigest()
        cursor = state["next_batch"]
        expected_step = (epoch - 1) * schedule["steps_per_epoch"] + cursor
        if (state["order_hash"] not in (None, order_sha) or state["seen_pairs"] != cuts[cursor]
                or state["global_step"] != expected_step or scheduler.last_epoch != expected_step):
            raise ValueError("Recovery cursor, deterministic order and optimizer schedule disagree")
        state["order_hash"] = order_sha
        for step in range(cursor, len(cuts) - 1):
            batch = order[cuts[step]:cuts[step + 1]]
            members = index.complex_id[batch]
            progress["affected_ids"] = sorted(set(members))
            negative = false_negative_mask(members, index.sequence[batch], device)
            loss = train_batch(model, opt, scaler, to_device(index.batch(batch), device),
                               negative, device, amp_dtype)
            scheduler.step()
            size = len(batch)
            state["loss_sum"] += loss * size
            state["masked_sum"] += float(negative.sum()) / (size * (size - 1))
            state["next_batch"] = step + 1
            state["seen_pairs"] += size
            state["global_step"] += 1
            if state["global_step"] % RESUME_STEPS == 0 or step + 1 == len(cuts) - 1:
                last = save_recovery(model, index, opt, scheduler, scaler, state,
                                     store, work, frozen, device)
                status(f"Epoch {epoch} train pairs", state["seen_pairs"], len(index), started,
                       last["path"])
        if state["seen_pairs"] != len(index):
            raise ValueError("Incomplete training pair coverage")
        progress.update(stage="validation", affected_ids=sorted(set(val.complex_id)))
        metrics = evaluate(model, val, entries, store, work, device, frozen, f"val-{epoch:02d}")
        rec = {"epoch": epoch, "loss": state["loss_sum"] / len(index),
               "frac_negatives_masked": state["masked_sum"] / schedule["steps_per_epoch"],
               "lr": scheduler.get_last_lr()[0], "optimizer_steps": state["global_step"],
               "train_pairs": state["seen_pairs"], "train_complexes": len(set(index.complex_id)),
               "order_hash": order_sha, **metrics}
        score = metrics["recall@10"]
        if not math.isfinite(score):
            raise ValueError("Nonfinite validation selection score")
        if state["best_score"] is None or score > state["best_score"]:
            path = work / "selected.pt"
            save_checkpoint(str(path), model, index.mean, index.std,
                            extra={"epoch": epoch, "metrics": rec, "pair_config": asdict(PAIR)})
            state["best_ref"] = store.publish(path, "selected", verify=load_checkpoint)
            state["best_score"], state["best_epoch"] = score, epoch
            path.unlink()
        state["history"].append(rec)
        state.update(epoch=epoch + 1, next_batch=0, seen_pairs=0, loss_sum=0.0,
                     masked_sum=0.0, order_hash=None)
        last = save_recovery(model, index, opt, scheduler, scaler, state, store, work, frozen, device)
        print(json.dumps({k: v for k, v in rec.items() if k != "subgroups"}), flush=True)
        status("Validated epochs", epoch, settings["epochs"], started, last["path"])
    if len(state["history"]) != settings["epochs"] or state["best_ref"] is None or last is None:
        raise ValueError("Training did not produce a fully validated schedule")
    return model, state, last


def quality_flags(metrics):
    flags = []
    for side in ("binder", "target"):
        q = metrics[side]
        if q["mean_cosine"] >= 0.99 or q["effective_rank"] < 2:
            flags.append(f"{side}_collapse")
    if metrics["recall@10"] <= 1.25 * metrics["chance@10"]:
        flags.append("recall@10_near_chance")
    return flags
