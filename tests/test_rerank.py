import dataclasses

import numpy as np

from pep_talk.patchdata import read_patches
from pep_talk.rerank import (CLASH_DISTANCE, CONTACT_GAP, pose, rerank_score,
                             summarize_votes)


def test_pose_places_the_candidate_against_the_target_surface(sample_path):
    patches = read_patches(sample_path, limit=30)
    query = next(p for p in patches if p.side == "target")
    candidate = next(p for p in patches if p.side == "binder")
    result = pose(query, candidate)

    target = np.asarray(result["target_points"])
    posed = np.asarray(result["posed_points"])
    assert target.shape == (query.n_points, 3)
    assert posed.shape == (candidate.n_points, 3)
    ## The target cloud is the query patch mapped back into global coordinates.
    assert np.allclose(target[0], query.center_xyz, atol=1e-2)
    ## The candidate centre sits one contact gap off the target centre, along its normal.
    expected = query.center_xyz + CONTACT_GAP * query.center_normal
    assert np.allclose(posed[0], expected, atol=1e-2)
    assert np.isclose(np.linalg.norm(posed[0] - target[0]), CONTACT_GAP, atol=1e-2)


def test_pose_is_rigid(sample_path):
    ## Posing may rotate and translate the candidate but must not deform it.
    patches = read_patches(sample_path, limit=30)
    query = next(p for p in patches if p.side == "target")
    candidate = next(p for p in patches if p.side == "binder")
    posed = np.asarray(pose(query, candidate)["posed_points"])
    before = np.linalg.norm(candidate.point_xyz[1:11] - candidate.point_xyz[:10], axis=1)
    after = np.linalg.norm(posed[1:11] - posed[:10], axis=1)
    assert np.allclose(before, after, atol=1e-2)


def test_pose_faces_the_candidate_into_the_target(sample_path):
    ## Complementary surfaces face each other: the flipped normal opposes the target's.
    patches = read_patches(sample_path, limit=30)
    query = next(p for p in patches if p.side == "target")
    candidate = next(p for p in patches if p.side == "binder")
    rotation = np.asarray(pose(query, candidate)["pose"]["rotation"]).reshape(3, 3)
    candidate_normal_in_global = np.array([0.0, 0.0, 1.0]) @ rotation
    assert float(candidate_normal_in_global @ query.center_normal) < 0


def test_clash_counts_respond_to_separation(sample_path):
    patches = read_patches(sample_path, limit=30)
    query = next(p for p in patches if p.side == "target")
    candidate = next(p for p in patches if p.side == "binder")
    close = pose(query, candidate)
    far = pose(query, dataclasses.replace(
        candidate, point_xyz=candidate.point_xyz + np.array([0, 0, 40], dtype=np.float32)))
    assert close["min_distance"] < far["min_distance"]
    assert far["clash_pairs"] == 0 and far["contact_fraction"] == 0
    assert 0 <= close["clash_fraction"] <= 1
    assert close["min_distance"] >= 0


def test_clash_threshold_is_what_is_counted(sample_path):
    patches = read_patches(sample_path, limit=30)
    query = next(p for p in patches if p.side == "target")
    candidate = next(p for p in patches if p.side == "binder")
    result = pose(query, candidate)
    target = np.asarray(result["target_points"])[query.point_mask]
    posed = np.asarray(result["posed_points"])[candidate.point_mask]
    distances = np.linalg.norm(target[:, None] - posed[None], axis=-1)
    assert result["clash_pairs"] == int(np.count_nonzero(distances < CLASH_DISTANCE))


def test_rerank_score_penalises_clashes_and_rewards_contact():
    base = {"clash_fraction": 0.0, "contact_fraction": 0.0}
    clashing = {"clash_fraction": 0.2, "contact_fraction": 0.0}
    touching = {"clash_fraction": 0.0, "contact_fraction": 0.5}
    assert rerank_score(0.1, clashing) > rerank_score(0.1, base) > rerank_score(0.1, touching)


def test_votes_count_each_query_patch_once_per_structure():
    ranked, margin = summarize_votes([
        [{"source_id": "AAA", "score": 0.1}, {"source_id": "AAA", "score": 0.3},
         {"source_id": "BBB", "score": 0.2}],
        [{"source_id": "AAA", "score": 0.4}],
    ])
    assert ranked[0]["group"] == "AAA" and ranked[0]["votes"] == 2
    assert ranked[0]["best_score"] == 0.1
    assert ranked[1]["group"] == "BBB" and ranked[1]["votes"] == 1
    assert margin == 1


def test_votes_break_ties_on_the_best_score():
    ranked, margin = summarize_votes([
        [{"source_id": "AAA", "score": 0.9}, {"source_id": "BBB", "score": 0.05}],
    ])
    assert [item["group"] for item in ranked] == ["BBB", "AAA"]
    assert margin == 0


def test_votes_handle_no_hits():
    assert summarize_votes([]) == ([], None)
