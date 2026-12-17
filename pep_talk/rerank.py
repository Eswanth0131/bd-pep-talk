## Align candidate patches and rerank using clashes, contacts and consistency votes.
## These scores measure geometric fit, not binding affinity.

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .patchdata import RealPatch

## Clash threshold is slightly below the typical ~1 A point spacing.
CLASH_DISTANCE = 0.8

## Two surface points within this are treated as being in contact.
CONTACT_DISTANCE = 4.0

## Leave a small van der Waals gap between the surfaces.
CONTACT_GAP = 1.4

## Rotate the binder 180 degrees around local x so the outward normals face each other.
FLIP = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float32)


def pose(query: RealPatch, candidate: RealPatch) -> dict:
    ## Place `candidate`'s surface against `query`'s, and score the contact.
    target_points = query.global_points()
    translation = query.center_xyz + CONTACT_GAP * query.center_normal
    rotation = (FLIP @ query.frame).astype(np.float32)
    posed_points = translation + candidate.point_xyz @ rotation

    real_target = target_points[query.point_mask]
    real_posed = posed_points[candidate.point_mask]
    distances = np.linalg.norm(real_target[:, None, :] - real_posed[None, :, :], axis=-1)

    pairs = max(distances.size, 1)
    clashes = int(np.count_nonzero(distances < CLASH_DISTANCE))
    contacts = int(np.count_nonzero(distances < CONTACT_DISTANCE))
    return {
        "clash_fraction": round(clashes / pairs, 5),
        "contact_fraction": round(contacts / pairs, 5),
        "point_pairs": int(pairs),
        "target_points": np.round(target_points, 3).tolist(),
        "posed_points": np.round(posed_points, 3).tolist(),
        "pose": {
            "mode": "canonical-frame alignment, normal-flipped",
            "translation": np.round(translation, 3).tolist(),
            "rotation": np.round(rotation.reshape(9), 4).tolist(),
            "contact_gap": CONTACT_GAP,
        },
        "clash_pairs": clashes,
        "clash_distance": CLASH_DISTANCE,
        "contact_pairs": contacts,
        "min_distance": round(float(distances.min()), 3) if distances.size else None,
    }


## Use geometry to break close embedding-score ties, not override strong matches.
CLASH_WEIGHT = 1.0
CONTACT_WEIGHT = 0.05


def rerank_score(distance: float, geometry: dict) -> float:
    ## Combine retrieval distance with the geometric penalty, lower is better.
    return float(
        distance
        + CLASH_WEIGHT * geometry["clash_fraction"]
        - CONTACT_WEIGHT * geometry["contact_fraction"]
    )


def summarize_votes(hit_lists: list[list[dict]], key: str = "source_id") -> tuple[list[dict], int | None]:
    ## Count, per candidate structure, how many query patches retrieved it.
    votes: defaultdict[str, int] = defaultdict(int)
    best: dict[str, float] = {}
    for hits in hit_lists:
        for group in {hit[key] for hit in hits}:
            votes[group] += 1
        for hit in hits:
            score = float(hit.get("score", hit.get("_distance", 0.0)))
            group = hit[key]
            best[group] = score if group not in best else min(best[group], score)
    ## Ties on votes break towards the group holding the single best-scoring hit.
    ranked = sorted(votes.items(), key=lambda item: (-item[1], best.get(item[0], 0.0), item[0]))
    margin = ranked[0][1] - ranked[1][1] if len(ranked) >= 2 else None
    return (
        [{"group": group, "votes": count, "best_score": round(best.get(group, 0.0), 4)}
         for group, count in ranked],
        margin,
    )
