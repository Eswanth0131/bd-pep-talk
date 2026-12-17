## Measure AFDB ingestion time across different Spark worker counts.

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from typing import Dict, List, Optional, Sequence

HERE = os.path.dirname(os.path.abspath(__file__))
INGEST = os.path.join(HERE, "spark_afdb_ingest.py")


def run_one(input_path: str, out_dir: str, workers: int, entries: int,
            partitions_per_worker: int, seed: int, extra: Sequence[str],
            report_path: str) -> Dict:
    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    cmd = [sys.executable, INGEST,
           "--input", input_path, "--out", out_dir,
           "--workers", str(workers),
           "--partitions", str(max(1, workers * partitions_per_worker)),
           "--sample", str(entries), "--seed", str(seed),
           "--report", report_path, *extra]
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    wall_including_jvm = time.time() - t0
    if proc.returncode != 0:
        return {"workers": workers, "error": proc.stderr[-2000:]}
    with open(report_path) as fh:
        rep = json.load(fh)
    rep["wall_including_jvm_start"] = round(wall_including_jvm, 2)
    rep["jvm_and_python_startup_seconds"] = round(
        wall_including_jvm - rep["wall_seconds"], 2)
    shutil.rmtree(out_dir, ignore_errors=True)
    return rep


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=(
        'Run the same ingestion workload at different worker counts and report scaling.'
    ),
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--entries", type=int, default=16,
                    help="entries per run; identical across runs")
    ap.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--partitions-per-worker", type=int, default=4)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out-root", default="/tmp/pep_talk_scaling")
    ap.add_argument("--report", required=True)
    ap.add_argument("--shuffle-run", action="store_true",
                    help="extra run at max workers with the dedupe shuffle stage")
    ap.add_argument("--fragment-stride", type=int, default=8)
    ap.add_argument("--center-spacing", type=float, default=3.0)
    args = ap.parse_args(argv)

    extra = ["--fragment-stride", str(args.fragment_stride),
             "--center-spacing", str(args.center_spacing)]
    os.makedirs(args.out_root, exist_ok=True)

    runs: List[Dict] = []
    for w in args.workers:
        print(f"--- {w} worker(s), {args.entries} entries", flush=True)
        rep = run_one(args.input, os.path.join(args.out_root, f"w{w}"), w,
                      args.entries, args.partitions_per_worker, args.seed,
                      extra, os.path.join(args.out_root, f"report_w{w}.json"))
        if "error" in rep:
            print(f"    FAILED: {rep['error'][-400:]}", flush=True)
        else:
            print(f"    wall {rep['wall_seconds']}s  patches {rep['n_patches']}  "
                  f"eff {rep['parallel_efficiency']}  straggler {rep['straggler_ratio']}",
                  flush=True)
        runs.append(rep)

    shuffle_run = None
    if args.shuffle_run:
        w = max(args.workers)
        print(f"--- shuffle stage, {w} workers", flush=True)
        shuffle_run = run_one(args.input, os.path.join(args.out_root, "shuffle"),
                              w, args.entries, args.partitions_per_worker,
                              args.seed, extra + ["--dedupe"],
                              os.path.join(args.out_root, "report_shuffle.json"))
        if "error" not in shuffle_run:
            print(f"    {shuffle_run.get('shuffle')}", flush=True)

    good = [r for r in runs if "error" not in r]
    base = next((r for r in good if r["workers"] == min(r2["workers"] for r2 in good)), None)
    table: List[Dict] = []
    for r in good:
        speedup = (base["wall_seconds"] / r["wall_seconds"]) if base and r["wall_seconds"] else 0
        table.append({
            "workers": r["workers"],
            "partitions": r["partitions"],
            "wall_seconds": r["wall_seconds"],
            "patches": r["n_patches"],
            "patches_per_wall_second": r["patches_per_wall_second"],
            "speedup_vs_1": round(speedup, 2),
            "ideal_speedup": round(r["workers"] / base["workers"], 2) if base else 0,
            "parallel_efficiency": r["parallel_efficiency"],
            "straggler_ratio": r["straggler_ratio"],
            "task_seconds_median": r["task_seconds_median"],
            "task_seconds_max": r["task_seconds_max"],
            "startup_seconds": r.get("jvm_and_python_startup_seconds"),
        })

    out = {
        "study": "afdb-extraction-scaling",
        "cores_available": os.cpu_count(),
        "entries_per_run": args.entries,
        "partitions_per_worker": args.partitions_per_worker,
        "seed": args.seed,
        "spark_version": good[0]["spark_version"] if good else None,
        "config": good[0]["config"] if good else None,
        "points": table,
        "shuffle": shuffle_run.get("shuffle") if shuffle_run and "error" not in shuffle_run else None,
        "failures": [{"workers": r["workers"], "error": r["error"][-500:]}
                     for r in runs if "error" in r],
    }
    with open(args.report, "w") as fh:
        json.dump(out, fh, indent=2)

    print(f"\n{'workers':>8} {'wall s':>9} {'patches/s':>11} {'speedup':>8} "
          f"{'ideal':>7} {'eff':>6} {'stragglr':>9}")
    for p in table:
        print(f"{p['workers']:>8} {p['wall_seconds']:>9.1f} "
              f"{p['patches_per_wall_second']:>11.1f} {p['speedup_vs_1']:>8.2f} "
              f"{p['ideal_speedup']:>7.2f} {p['parallel_efficiency']:>6.3f} "
              f"{p['straggler_ratio']:>9.2f}")
    if out["shuffle"]:
        print(f"\nshuffle: {out['shuffle']}")
    print(f"\nreport -> {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
