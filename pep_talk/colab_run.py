## Run the Colab ingestion and training pipeline.

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(name, "1")

import numpy as np
import pyarrow
import pyarrow.parquet as pq
import scipy
import torch

from .colab_data import (CACHE_BYTES, CHUNK, PAIR, PHASE1, PairIndex, PatchCache,
                         chunks, cohort, coordinate_stage, extraction_stage, pair_stage, status)
from .colab_storage import DriveStore, digest, drive_lease, identity, read_json
from .colab_training import evaluate, load_checkpoint, quality_flags, train
from .model.dataset import COLUMNS
from .model.features import patch_input, standardise
from .model.train import available_ram_bytes
from .patchdata import patch_from_row
from .query_encoder import CheckpointQueryEncoder

ROOT = Path("/content/drive/MyDrive/Fall2026/BigData/Pep-Talk")
SCHEDULE = {"epochs": 30, "batch": 512, "lr": 0.0003, "seed": 0, "embed_dim": 128}
PROVENANCE = {
    "selection_source_reported": "Propedia v2.6 propedia26_v17.tsv (73,392 rows)",
    "filters_reported": {"peptide_sequence": "required", "peptide_length": [8, 30],
                         "receptor_min_length": 50, "method": "X-ray", "resolution_max_A": 3.5},
    "selection_exclusions_reported": {"peptide_length": 41829, "cryo_em": 6942,
                                      "resolution": 601, "nmr": 506, "neutron": 2},
    "historical_only": {"retrieved_complexes": 9423, "input_complexes": 9526,
                        "missing_by_subtraction": 103, "missing_reported": 104,
                        "complexes_with_patches": 8901, "training_complex_limit": 1200,
                        "immune_original_population": 5452, "nine_residue_original_population": 3854,
                        "reported_patch_exclusions": {"NO_INTERFACE": 449, "PEPTIDE_CHAIN_ABSENT": 33,
                                                       "RECEPTOR_CHAIN_ABSENT": 34,
                                                       "EXCESSIVE_CHAIN_BREAKS": 4,
                                                       "EXCESSIVE_MISSING_BACKBONE": 2}},
    "coordinates": "RCSB PDB or mmCIF, with the two named author chain IDs",
    "class_annotations": "Entry classification from PDB HEADER or mmCIF _struct_keywords.pdbx_keywords, unknown when absent",
    "interface_annotations": "Split provenance records missing interface labels. Per-complex labels are unavailable."
}


def resources(work, drive, device):
    ram = None
    peak = None
    try:
        import resource
        ram = available_ram_bytes()
        peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    except ImportError:
        pass
    return {"python": platform.python_version(), "platform": platform.platform(),
            "torch": str(torch.__version__), "cuda": torch.version.cuda,
            "numpy": np.__version__, "scipy": scipy.__version__, "pyarrow": pyarrow.__version__,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
            "ram_limit_bytes": ram, "process_peak_rss_bytes": peak,
            "scratch_free_bytes": shutil.disk_usage(work).free,
            "drive_mount_reported_free_bytes": shutil.disk_usage(drive).free}


def code_fingerprint(repo):
    sources = sorted((repo / "pep_talk").rglob("*.py")) + [repo / "requirements-colab.txt"]
    return identity({p.relative_to(repo).as_posix(): digest(p) for p in sources})


def print_result(completion):
    print(json.dumps(completion["summary"], indent=2), flush=True)


def complete_result(store, run_id, epochs):
    complete = store.referenced("COMPLETE.json")
    if not complete or complete["run_id"] != run_id or complete["epochs"] != epochs:
        return None
    manifest = read_json(store.path(complete["files"]["manifest"]))
    if (manifest["run_id"] != run_id or manifest["epochs"] != epochs
            or manifest["verification"]["status"] != "verified"
            or not all(store.valid(ref) for ref in manifest["outputs"].values())):
        return None
    return complete


def coverage_report(ledger, indexes, membership, entries, history, schedule):
    out = {}
    for split, members in membership.items():
        rows = {i: ledger[i] for i in members}
        index = indexes[split]
        visited = set(index.complex_id)
        eligible = {i for i, r in rows.items() if r["pairs"]}
        if (visited != eligible or sum(r["pairs"] for r in rows.values()) != len(index)
                or any(visited.intersection(out_split) for out_name, out_split in membership.items()
                       if out_name != split)):
            raise ValueError(f"Coverage failed to reconcile for {split}")
        for i in visited:
            ledger[i]["visited"] = True
        for i in set(members) - visited:
            ledger[i]["visited"] = False
        counts = Counter(r["code"] for r in rows.values() if not r["pairs"])
        out[split] = {
            "requested_ids": len(members), "requested_pdb_entries": len({entries[i].pdb_id for i in members}),
            "retrieved_ids": sum(bool(r["retrieved"]) for r in rows.values()),
            "retrieved_pdb_entries": len({entries[i].pdb_id for i, r in rows.items() if r["retrieved"]}),
            "mapped_ids": sum(bool(r["mapped"]) for r in rows.values()),
            "extracted_ids": sum(bool(r["extracted"]) for r in rows.values()),
            "paired_ids": len(eligible), "visited_ids": len(visited), "pairs": len(index),
            "excluded_ids": sum(counts.values()), "exclusion_counts": dict(counts),
            "exclusion_examples": {code: [i for i, r in rows.items() if not r["pairs"] and r["code"] == code][:8]
                                   for code in counts},
            "requested_classes": dict(Counter(entries[i].complex_class or "unknown" for i in members)),
            "eligible_classes": dict(Counter(entries[i].complex_class or "unknown" for i in eligible)),
            "requested_peptide_lengths": dict(Counter(str(entries[i].peptide_len) for i in members)),
            "eligible_peptide_lengths": dict(Counter(str(entries[i].peptide_len) for i in eligible)),
        }
    if (sum(x["requested_ids"] for x in out.values()) != len(ledger)
            or any(x["paired_ids"] + x["excluded_ids"] != x["requested_ids"] for x in out.values())
            or [r["epoch"] for r in history] != list(range(1, schedule["epochs"] + 1))
            or any(r["train_pairs"] != out["train"]["pairs"] or r["train_complexes"] != out["train"]["visited_ids"]
                   or r["n_queries"] != out["val"]["pairs"] or r["n_candidates"] != out["val"]["pairs"]
                   or r["optimizer_steps"] != r["epoch"] * schedule["steps_per_epoch"] for r in history)):
        raise ValueError("Final training and validation coverage disagrees with the cohort ledger")
    return out


def export_reference(model, index, work, device):
    ## Use actual eligible pairs as independent inference reload inputs.
    parts = index.parts
    _, ref, group, _, pairs, _ = parts[0]
    pf = pq.ParquetFile(index.cache.store.path(ref))
    rows = pf.read_row_group(group).to_pylist()
    side_rows = {side: [row for row in rows if row["side"] == side]
                 for side in ("binder", "target")}
    selected = {"binder": [], "target": []}
    expected = {}
    model.eval()
    with torch.inference_mode():
        for column, side in enumerate(selected):
            chosen = [side_rows[side][j] for j in pairs[:4, column]]
            ## Convert Arrow dates to JSON-compatible values.
            selected[side] = [{k: row[k] for k in set(COLUMNS) | {
                "schema_version", "chain_id", "is_interface", "frag_length",
                "center_residue_name", "center_normal", "frame", "point_geo"}} for row in chosen]
            patches = [patch_from_row(row) for row in chosen]
            mask = np.stack([p.point_mask for p in patches])
            x = patch_input(np.stack([p.point_xyz for p in patches]),
                            np.stack([p.point_normal for p in patches]),
                            np.stack([p.point_feat for p in patches]), mask,
                            np.stack([p.center_xyz for p in patches]), subtract_center=PAIR.center_points)
            x = standardise(x, mask, index.mean, index.std)
            tower = getattr(model, side)
            expected[side] = tower(torch.from_numpy(x).to(device),
                                   torch.from_numpy(mask).to(device)).cpu().numpy().tolist()
    path = work / "export_probe.json"
    path.write_text(json.dumps({"patches": selected, "expected": expected}, allow_nan=False),
                    encoding="utf-8")
    return path


def verify_export(checkpoint, probe):
    reference = read_json(probe)
    result = {}
    for side in ("binder", "target"):
        encoder = CheckpointQueryEncoder(checkpoint, side=side)
        output = encoder.embed_many([patch_from_row(row) for row in reference["patches"][side]])
        expected = np.asarray(reference["expected"][side], dtype=np.float32)
        if (encoder.version != "embed-v1" or output.shape != (len(expected), 128)
                or output.dtype != np.float32 or not np.isfinite(output).all()
                or not np.allclose(np.linalg.norm(output, axis=1), 1, atol=3e-5)
                or not np.allclose(output, expected, rtol=2e-4, atol=3e-5)):
            raise ValueError(f"Independent {side} encoder reload failed")
        result[side] = {"vectors": len(output), "dimensions": output.shape[1],
                        "max_abs_error": float(np.max(np.abs(output - expected)))}
    return {"status": "verified", "towers": result, "rtol": 2e-4, "atol": 3e-5}


def json_output(value):
    return json.dumps(value, indent=2, allow_nan=False) + "\n"


def curves(history, path):
    from PIL import Image, ImageDraw, ImageFont

    ## Use Pillow for charts to avoid another plotting dependency.
    image = Image.new("RGB", (1000, 560), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=17)
    for (label, field, color), top in zip(
            (("Training loss", "loss", "#2551a2"), ("Full validation recall@10", "recall@10", "#087c62")),
            (40, 295), strict=True):
        values = [r[field] for r in history]
        high, low = max(values), min(values)
        span = max(high - low, 1e-9)
        points = [(140 + 800 * i / max(len(values) - 1, 1),
                   top + 190 - 135 * (v - low) / span) for i, v in enumerate(values)]
        draw.text((140, top), label, fill="#151d2b", font=font)
        draw.line([(135, top + 48), (135, top + 195), (950, top + 195)], fill="#adbac7", width=2)
        if len(points) > 1:
            draw.line(points, fill=color, width=3)
        for x, y in points:
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)
        for value, y in ((high, top + 55), (low, top + 190)):
            draw.text((37, y - 9), f"{value:.4g}", fill="#334155", font=font)
        draw.text((140, top + 200), "Epoch 1", fill="#334155", font=font)
        draw.text((880, top + 200), f"Epoch {len(values)}", fill="#334155", font=font)
    image.save(path)


def finish(store, work, model, state, last, metrics, index, coverage, ledger, repo, device, inputs, timings):
    selected = load_checkpoint(store.path(state["best_ref"]))
    model.load_state_dict(selected["state_dict"])
    best = store.publish(store.path(state["best_ref"]), "final", verify=load_checkpoint,
                         name="encoder_best.pt")
    last_ref = store.publish(store.path(last), "final", verify=load_checkpoint,
                             name="encoder_last.pt")
    if len(load_checkpoint(store.path(last_ref))["train_state"]["history"]) != inputs["settings"]["epochs"]:
        raise ValueError("Exported last checkpoint is missing validated epochs")
    probe = export_reference(model, index, work, device)
    result = subprocess.run([sys.executable, "-m", "pep_talk.colab_run", "--verify-export",
                             str(store.path(best)), str(probe)], cwd=repo, text=True,
                            stdout=subprocess.PIPE, check=True)
    verified = json.loads(result.stdout)
    metrics["quality_flags"] = quality_flags(metrics)
    metrics["selected_epoch"] = state["best_epoch"]
    metrics["selected_checkpoint_sha256"] = best["sha256"]
    outputs = {"encoder_best.pt": best, "encoder_last.pt": last_ref}
    values = {"coverage.json": coverage, "history.json": {"history": state["history"],
              "selected_epoch": state["best_epoch"], "schedule": state["schedule"]},
              "test_metrics.json": metrics, "export_verification.json": verified}
    for name, value in values.items():
        path = work / name
        path.write_text(json_output(value), encoding="utf-8")
        outputs[name] = store.publish(path, "final", verify=read_json, name=name)
    path = work / "ledger.jsonl"
    with path.open("w", encoding="utf-8") as stream:
        for i, row in ledger.items():
            stream.write(json.dumps({"complex_id": i, **row}, allow_nan=False) + "\n")

    def verify_ledger(p):
        with p.open(encoding="utf-8") as stream:
            keys = [json.loads(line)["complex_id"] for line in stream]
        if len(keys) != len(ledger) or set(keys) != set(ledger):
            raise ValueError("Published ledger does not match the run cohort")

    outputs[path.name] = store.publish(path, "final", verify=verify_ledger, name=path.name)
    from PIL import Image
    path = work / "training_curves.png"
    curves(state["history"], path)
    outputs[path.name] = store.publish(path, "final", verify=lambda p: Image.open(p).verify(), name=path.name)
    timings["export"] = time.monotonic() - timings.pop("export_started")
    env = resources(work, store.root, device)
    epochs = len(state["history"])
    manifest = {"run_id": inputs["run_id"], "epochs": epochs, "resolved_inputs": inputs,
                "frozen_data_sha256": state["data"], "schedule": state["schedule"],
                "selected_epoch": state["best_epoch"], "selected_checkpoint": state["best_ref"],
                "environment": env, "timings_seconds": timings, "verification": verified, "outputs": outputs}
    path = work / "run_manifest.json"
    path.write_text(json_output(manifest), encoding="utf-8")
    ref = store.publish(path, "final", verify=read_json, name=path.name)
    summary = {"status": "fixture_complete" if inputs["fixture"] else "schedule_complete",
               "model": str(store.path(best)), "sha256": best["sha256"],
               "selected_epoch": state["best_epoch"], "validated_epochs": epochs,
               "coverage": coverage, "test": metrics, "independent_reload": verified,
               "peak_memory": {k: v for k, v in env.items() if "peak" in k}}
    complete = {"run_id": inputs["run_id"], "epochs": epochs, "summary": summary,
                "files": {"manifest": ref}}
    store.put("COMPLETE.json", complete)
    observed = complete_result(store, inputs["run_id"], epochs)
    if observed is None:
        raise OSError("Completion publication failed readback")
    return observed


def run(args):
    repo = Path(__file__).resolve().parents[1]
    drive, scratch = args.drive.resolve(), args.scratch.resolve()
    build_path = repo / "pep_talk" / "BUILD.json"
    build = read_json(build_path) if build_path.is_file() else {"commit_full": "working-tree"}
    if not args.fixture and (build.get("commit_full") != args.build or args.build is None
                             or len(args.archive_sha or "") != 64):
        raise RuntimeError("Production requires the notebook's pinned archive and BUILD.json commit")
    ## Use CUDA if available; CPU also works since extraction is CPU-bound.
    if args.fixture:
        device = torch.device("cpu")
    elif args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda was asked for but no GPU is "
                               "attached. Choose a GPU runtime, or pass "
                               "--device auto to run on CPU.")
        device = torch.device("cuda")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and torch.ones(1, device=device).item() != 1:
        raise RuntimeError("CUDA readback failed")
    print(f"device: {device.type}"
          + ("" if device.type == "cuda" else
             "  (extraction is CPU-only anyway; training this model on CPU "
             "costs minutes, not hours)"), flush=True)
    if not drive.is_dir():
        raise FileNotFoundError(f"Expected the mounted Pep-Talk Drive folder at {drive}")
    scratch.mkdir(parents=True, exist_ok=True)
    sources = args.fixture.resolve() if args.fixture else repo
    entries, membership, input_hashes = cohort(sources, fixture=bool(args.fixture))
    settings = dict(SCHEDULE)
    if args.fixture:
        settings.update(epochs=2, batch=16)
    inputs = {"fixture": bool(args.fixture), "build": build, "archive_sha256": args.archive_sha,
              "source_code_sha256": code_fingerprint(repo), "input_hashes": input_hashes,
              "phase1": [asdict(x) for x in PHASE1], "pair_config": asdict(PAIR),
              "settings": settings, "chunk_complexes": CHUNK, "cache_limit_bytes": CACHE_BYTES}
    run_id = identity(inputs)[:24]
    inputs["run_id"] = run_id
    inputs["provenance"] = {**PROVENANCE, "split_report": read_json(sources / "data/splits/split_report.json")}
    run_path = drive / "runs" / ("fixture-v1" if args.fixture else "subset-v1") / run_id
    run_path.mkdir(parents=True, exist_ok=True)
    with drive_lease(run_path) as fence:
        store = DriveStore(run_path, fence)
        completed = complete_result(store, run_id, settings["epochs"])
        if completed:
            print_result(completed)
            return
        for old in scratch.glob(f"peptalk-{run_id}-*"):
            if old.is_dir() and not old.is_symlink():
                shutil.rmtree(old)
        with tempfile.TemporaryDirectory(prefix=f"peptalk-{run_id}-", dir=scratch) as temp:
            work = Path(temp)
            progress = {"stage": "bootstrap", "affected_ids": []}
            timings = {}
            session = f"attempts/{time.time_ns()}"
            try:
                started = time.monotonic()
                store.put("resolved_inputs.json", inputs)
                environment = resources(work, drive, device)
                store.put(f"{session}/environment.json", environment)
                print(json.dumps(environment), flush=True)
                status("Bootstrap and inventory", len(entries), len(entries), started, "resolved_inputs.json")
                timings["bootstrap_inventory"] = time.monotonic() - started
                legacy = (sources if args.fixture else drive) / "structures"
                chunk_list = list(chunks(membership))
                stage_start = time.monotonic()
                progress["stage"] = "coordinates"
                coordinates = coordinate_stage(chunk_list, entries, store, legacy, work, progress)
                timings["coordinates"] = time.monotonic() - stage_start
                stage_start = time.monotonic()
                progress["stage"] = "extraction"
                shards = extraction_stage(chunk_list, entries, coordinates, store, legacy,
                                          work, progress, args.workers)
                timings["extraction"] = time.monotonic() - stage_start
                stage_start = time.monotonic()
                progress["stage"] = "pair index"
                parts, ledger, mu, sd, frozen = pair_stage(shards, store, work, progress)
                cache = PatchCache(store, work)
                indexes = {split: PairIndex(parts[split], cache, mu, sd) for split in membership}
                eligibility = {"data_sha256": frozen,
                               "splits": {s: {"eligible_pairs": len(indexes[s]),
                                              "requested_complexes": len(membership[s]),
                                              "paired_complexes": len(set(indexes[s].complex_id))}
                                          for s in membership}}
                print(json.dumps(eligibility), flush=True)
                store.put("eligible_coverage.json", eligibility)
                timings["pair_index"] = time.monotonic() - stage_start
                stage_start = time.monotonic()
                progress.update(stage="training", affected_ids=[])
                model, state, last = train(indexes["train"], indexes["val"], entries,
                                           store, work, device, settings, frozen, progress)
                timings["training_validation"] = time.monotonic() - stage_start
                stage_start = time.monotonic()
                progress.update(stage="test", affected_ids=membership["test"])
                selected_ref = state["best_ref"]
                selection_name = f"training/{frozen}/test_selection.json"
                selection = {"checkpoint_sha256": selected_ref["sha256"],
                             "epoch": state["best_epoch"], "data_sha256": frozen}
                previous_test = store.get(selection_name)
                if previous_test is not None and selection != previous_test:
                    raise ValueError("Winning checkpoint changed after held-out selection was frozen")
                store.put(selection_name, selection)
                model.load_state_dict(load_checkpoint(store.path(selected_ref))["state_dict"])
                metrics = evaluate(model, indexes["test"], entries, store, work, device,
                                   frozen, f"test-{selected_ref['sha256']}")
                timings["test"] = time.monotonic() - stage_start
                if metrics["n_queries"] != len(indexes["test"]) or metrics["n_candidates"] != len(indexes["test"]):
                    raise ValueError("Held-out retrieval coverage is incomplete")
                coverage = coverage_report(ledger, indexes, membership, entries, state["history"], state["schedule"])
                print(json.dumps(coverage), flush=True)
                progress.update(stage="export", affected_ids=[])
                timings["export_started"] = time.monotonic()
                complete = finish(store, work, model, state, last, metrics, indexes["test"],
                                  coverage, ledger, repo, device, inputs, timings)
                status("Export verification", 2, 2, started, "COMPLETE.json")
                print_result(complete)
            except BaseException as error:
                failure = {**progress, "error_type": type(error).__name__, "cause": str(error),
                           "affected_ids": [str(i) for i in getattr(error, "affected", progress["affected_ids"])],
                           "retry": getattr(error, "retry", "Resolve the reported issue and repeat Run All.")}
                print(json.dumps(failure), file=sys.stderr, flush=True)
                try:
                    store.put(f"{session}/failure.json", failure)
                except (OSError, RuntimeError) as write_error:
                    print(f"Drive could not persist the failure record: {write_error}", file=sys.stderr)
                raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=(
        'Entry point for the private Pep-Talk Colab Run All bundle.'
    ))
    parser.add_argument("--drive", type=Path, default=ROOT)
    parser.add_argument("--scratch", type=Path, default=Path("/content"))
    parser.add_argument("--build")
    parser.add_argument("--archive-sha")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"),
                        default="auto",
                        help="auto (default) uses a GPU when one is attached "
                             "and CPU otherwise")
    parser.add_argument("--fixture", type=Path, help="Isolated CPU test with fixture data and structures")
    parser.add_argument("--verify-export", type=Path, nargs=2, metavar=("CHECKPOINT", "PROBE"))
    args = parser.parse_args(argv)
    if args.verify_export:
        print(json.dumps(verify_export(*args.verify_export), allow_nan=False))
    else:
        run(args)


if __name__ == "__main__":
    main()
