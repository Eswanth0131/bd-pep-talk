## Shared query pipeline: retrieve candidates, rerank, then count votes.

from __future__ import annotations

from .library import Library
from .patchdata import RealPatch
from .rerank import pose, rerank_score, summarize_votes


def hit_record(query: RealPatch, hit, with_geometry: bool) -> dict:
    geometry = pose(query, hit.patch)
    record = {
        "id": hit.id,
        "patch_id": hit.patch.patch_id,
        "source_id": hit.patch.source_id,
        "chain_id": hit.patch.chain_id,
        "frag_sequence": hit.patch.frag_sequence,
        "frag_length": hit.patch.frag_length,
        "fragment_id": hit.patch.fragment_id,
        "label": hit.patch.label(),
        "_distance": round(hit.distance, 6),
        "clash_pairs": geometry["clash_pairs"],
        "clash_fraction": geometry["clash_fraction"],
        "contact_fraction": geometry["contact_fraction"],
        "min_distance": geometry["min_distance"],
        "score": round(rerank_score(hit.distance, geometry), 6),
    }
    if with_geometry:
        record["geometry"] = geometry
    return record


def rank_queries(library: Library, queries: list[RealPatch], k: int = 8,
                 rerank: bool = True, geometry_for_top: bool = True,
                 vectors=None, progress=None) -> dict:
    if not queries:
        raise KeyError("no query patches")

    ## Embed each patch once; batch searches to overlap S3 requests.
    query_vectors = ([library.vector_for(query) for query in queries]
                     if vectors is None else [vectors[i] for i in range(len(queries))])

    def searched(done: int, total: int) -> None:
        if progress and done % 10 == 0:
            progress(f"searching patch {min(done + 1, total)} of {total}",
                     done / max(1, total))

    hits_per_query = library.search_many(query_vectors, k, progress=searched)

    per_query = []
    best: dict | None = None
    best_pair: tuple[RealPatch, object] | None = None
    for index, query in enumerate(queries):
        hits = hits_per_query[index]
        records = [hit_record(query, hit, with_geometry=False) for hit in hits]
        for record, hit in zip(records, hits):
            if best is None or record["score"] < best["score"]:
                best, best_pair = record, (query, hit)
        if rerank:
            records.sort(key=lambda record: record["score"])
        per_query.append({
            "patch_id": query.patch_id,
            "chain_id": query.chain_id,
            "center_residue": query.center_residue_name,
            "hits": records,
        })

    votes, margin = summarize_votes([item["hits"] for item in per_query])

    top_geometry = None
    if best_pair is not None and geometry_for_top:
        query, hit = best_pair
        top_geometry = pose(query, hit.patch)
        top_geometry["query_patch_id"] = query.patch_id
        top_geometry["candidate_patch_id"] = hit.patch.patch_id
        top_geometry["candidate_label"] = hit.patch.label()

    return {
        "synthetic": False,
        "embedding_version": library.embedding_version,
        "embedding_source": library.embedding_source,
        "trained": library.trained,
        "dimension": library.dimension,
        "library_rows": library.rows(),
        "library_source": library.library_source,
        "library_location": library.location,
        "placeholder": library.placeholder,
        "index_type": library.manifest["index_type"] or "exact scan",
        "reranked": rerank,
        "queries": per_query,
        "best_candidate": best,
        "consistency_votes": votes,
        "specificity_margin": margin,
        ## Voting is useful only with multiple queries per target.
        ## The 100-row sample contains one patch per target, so vote margins are zero.
        "votes_informative": len(queries) > 1,
        "query_patch_count": len(queries),
        "geometry": top_geometry,
        "verification": {
            "mode": "Boltz-2 structural verification",
            "status": "not run",
            "reason": "no verification model is wired into this build",
        },
    }


def run_query(library: Library, source_id: str, k: int = 8,
              rerank: bool = True, geometry_for_top: bool = True) -> dict:
    queries = library.query_patches_for(source_id)
    if not queries:
        raise KeyError(source_id)
    result = rank_queries(library, queries, k=k, rerank=rerank,
                          geometry_for_top=geometry_for_top)
    result["target_id"] = source_id
    return result
