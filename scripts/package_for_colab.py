## Package the repository for Colab.

from __future__ import annotations

import argparse
import json
import subprocess
import tarfile
import tempfile
import time
import zipfile
from pathlib import Path

## Include source, scripts, training metadata and documentation.
INCLUDE = ("pep_talk", "scripts", "data", "docs", "requirements.txt")
TOP = "pep-talk"
RUN_ALL_FILES = {
    "requirements-colab.txt", "pep_talk/BUILD.json", "pep_talk/colab_run.py",
    "pep_talk/colab_data.py", "pep_talk/colab_storage.py", "pep_talk/colab_training.py",
    "pep_talk/ingestion/run_phase1.py", "pep_talk/model/dataset.py",
    "pep_talk/model/train.py", "pep_talk/query_encoder.py",
    "data/propedia_manifest_subset.tsv", "data/splits/train_subset.txt",
    "data/splits/train.txt", "data/splits/val.txt", "data/splits/test.txt",
    "data/splits/split_report.json", "requirements.txt",
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Package the code for Colab")
    ap.add_argument("--out", default="pep-talk-code.zip")
    ap.add_argument("--ref", default="HEAD")
    ap.add_argument("--run-all", action="store_true", help="Require the Run All release inputs")
    args = ap.parse_args(argv)

    root = Path(__file__).resolve().parent.parent
    out = Path(args.out).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        tar = Path(tmp) / "src.tar"
        include = (*INCLUDE, "requirements-colab.txt") if args.run_all else INCLUDE
        subprocess.run(["git", "archive", "-o", str(tar), args.ref, *include],
                       cwd=root, check=True)
        stage = Path(tmp) / TOP
        stage.mkdir()
        with tarfile.open(tar) as t:
            t.extractall(stage)
        ## Record the commit and build date to identify stale Colab bundles.
        rev_full = subprocess.run(["git", "rev-parse", args.ref], cwd=root,
                                  capture_output=True, text=True).stdout.strip()
        ref_name = subprocess.run(["git", "rev-parse", "--abbrev-ref", args.ref],
                                  cwd=root, capture_output=True,
                                  text=True).stdout.strip()
        now = int(subprocess.check_output(["git", "show", "-s", "--format=%ct", args.ref],
                                          cwd=root, text=True).strip())
        (stage / "pep_talk" / "BUILD.json").write_text(json.dumps({
            "commit": rev_full[:12],
            "commit_full": rev_full,
            "ref": rev_full if args.run_all else (ref_name or args.ref),
            "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
            "built_at_unix": now,
        }, indent=2) + "\n")

        n = 0
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for path in sorted(stage.rglob("*")):
                if path.is_dir() or "__pycache__" in path.parts:
                    continue
                member = (Path(TOP) / path.relative_to(stage)).as_posix()
                if args.run_all:
                    info = zipfile.ZipInfo(member, time.gmtime(now)[:6])
                    info.external_attr = 0o100644 << 16
                    z.writestr(info, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
                else:
                    z.write(path, member)
                n += 1
    if args.run_all:
        with zipfile.ZipFile(out) as z:
            missing = {f"{TOP}/{p}" for p in RUN_ALL_FILES} - set(z.namelist())
            if missing or z.testzip() is not None:
                raise ValueError(f"Invalid Run All archive. Missing: {sorted(missing)}")
    rev = subprocess.run(["git", "rev-parse", "--short", args.ref], cwd=root,
                         capture_output=True, text=True).stdout.strip()
    print(f"{out}  {out.stat().st_size/2**20:.1f} MB  {n} files  from {rev}")
    print(f"Put it in the Drive folder beside the notebook; it extracts to "
          f"/content/{TOP}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
