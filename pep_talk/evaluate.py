## Evaluate retrieval by ranking known binder patches from the same complex.
## The small sample is a baseline, not a validation of binding accuracy.

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .library import open_library

DEFAULT_KS = (1, 5, 10)


def evaluate(library_path: Path, ks: tuple[int, ...] = DEFAULT_KS) -> dict:
    library = open_library(library_path)
    rows = library.rows()
    library_sources = {library.patches[i].source_id for i in library.library_ids}

    per_query = []
    for query in library.query_patches:
        if query.source_id not in library_sources:
            continue  ## no cognate binder patch survived extraction; no ground truth
        hits = library.search(query, k=rows)
        rank = next(
            (i + 1 for i, hit in enumerate(hits) if hit.patch.source_id == query.source_id),
            None,
        )
        per_query.append({
            "query_patch_id": query.patch_id,
            "source_id": query.source_id,
            "cognate_rank": rank,
            "top_hit_source": hits[0].patch.source_id if hits else None,
        })

    ranks = [item["cognate_rank"] for item in per_query if item["cognate_rank"]]
    return {
        "library": str(library_path),
        "embedding_version": library.manifest["embedding_version"],
        "trained": False,
        "library_rows": rows,
        "queries_with_ground_truth": len(per_query),
        "mean_cognate_rank": round(sum(ranks) / len(ranks), 2) if ranks else None,
        "chance_mean_rank": round((rows + 1) / 2, 2),
        "recall_at": {str(k): round(sum(r <= k for r in ranks) / len(ranks), 4) if ranks else None
                      for k in ks},
        "per_query": per_query,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval on cognate pairs")
    parser.add_argument("library", type=Path)
    parser.add_argument("--json", type=Path, help="also write the report here")
    args = parser.parse_args()
    report = evaluate(args.library)
    text = json.dumps(report, indent=2)
    print(text)
    if args.json:
        args.json.write_text(text + "\n")
    n = report["queries_with_ground_truth"]
    print(
        f"\nmean cognate rank {report['mean_cognate_rank']} of {report['library_rows']} "
        f"(chance {report['chance_mean_rank']}), over {n} query "
        f"{'patch' if n == 1 else 'patches'} with ground truth.\n"
        "The encoder is an untrained descriptor; this is a harness, not a result."
    )


if __name__ == "__main__":
    main()
