## Test end-to-end retrieval and API responses.

import pytest
from fastapi.testclient import TestClient

from pep_talk import api
from pep_talk.benchmark import run
from pep_talk.encoder import DIMENSION, GeometricEncoder
from pep_talk.evaluate import evaluate
from pep_talk.library import LibraryError, build, open_library
from pep_talk.pipeline import run_query


@pytest.fixture
def client(library, monkeypatch):
    monkeypatch.setattr(api, "LIBRARY_PATH", library.path)
    with TestClient(api.app) as client:
        yield client


def test_library_indexes_only_binder_patches(library):
    assert library.rows() == 88
    assert library.manifest["library_rows"] == 88
    assert library.manifest["query_patches"] == 12
    assert library.manifest["embedding_version"] == GeometricEncoder().version
    assert library.manifest["dimension"] == DIMENSION
    assert library.manifest["normalised"] is True
    assert library.manifest["synthetic"] is False


def test_library_survives_reopening_without_re_embedding(library):
    reopened = open_library(library.path)
    assert reopened.rows() == library.rows()
    assert reopened.manifest == library.manifest
    query = reopened.query_patches[0]
    assert [hit.id for hit in reopened.search(query, 5)] == \
           [hit.id for hit in library.search(query, 5)]


def test_library_is_self_contained(library):
    names = {path.name for path in library.path.iterdir()}
    assert {"manifest.json", "patches.parquet", "lancedb"} <= names


def test_hits_resolve_to_real_patches_with_sequences(library):
    hits = library.search(library.query_patches[0], 5)
    assert len(hits) == 5
    assert all(hit.patch.side == "binder" for hit in hits)
    assert all(hit.patch.frag_sequence for hit in hits)
    ## Distances are real and ordered, not a constant.
    distances = [hit.distance for hit in hits]
    assert distances == sorted(distances)
    assert distances[0] < distances[-1]


def test_build_refuses_to_clobber_without_overwrite(library, sample_path):
    with pytest.raises(FileExistsError):
        build(sample_path, library.path)


def test_opening_a_missing_library_explains_how_to_build_one(tmp_path):
    with pytest.raises(LibraryError, match="pep_talk.library build"):
        open_library(tmp_path / "nope")


def test_embedding_version_mismatch_is_refused(library, monkeypatch):
    monkeypatch.setattr(GeometricEncoder, "version", "something-else-v9")
    with pytest.raises(LibraryError, match="Rebuild the library"):
        open_library(library.path)


def test_run_query_returns_ranked_real_candidates(library):
    result = run_query(library, "1UUG", k=6)
    assert result["synthetic"] is False
    assert result["library_rows"] == 88
    assert result["queries"] and all(len(q["hits"]) == 6 for q in result["queries"])
    scores = [hit["score"] for hit in result["queries"][0]["hits"]]
    assert scores == sorted(scores), "re-ranked hits must come back ordered by score"
    best = result["best_candidate"]
    assert best["frag_sequence"] and best["source_id"]
    assert best["geometry"] if "geometry" in best else True
    assert result["geometry"]["candidate_patch_id"] == best["patch_id"]
    assert len(result["geometry"]["target_points"]) == 128
    assert result["verification"]["status"] == "not run"


def test_rerank_can_reorder_the_retrieval_ranking(library):
    plain = run_query(library, "1UUG", k=20, rerank=False)
    reranked = run_query(library, "1UUG", k=20, rerank=True)
    order = [hit["id"] for hit in plain["queries"][0]["hits"]]
    assert order == sorted(order, key=lambda i: next(
        h["_distance"] for h in plain["queries"][0]["hits"] if h["id"] == i))
    assert {hit["id"] for hit in reranked["queries"][0]["hits"]} == set(order)


def test_unknown_target_raises(library):
    with pytest.raises(KeyError):
        run_query(library, "ZZZZ")


def test_single_patch_targets_declare_voting_uninformative(library):
    result = run_query(library, "1UUG", k=5)
    assert result["query_patch_count"] == 1
    assert result["votes_informative"] is False
    assert result["specificity_margin"] == 0


def test_health_reports_the_real_library(client):
    body = client.get("/health").json()
    assert body["status"] == "ready"
    assert body["synthetic"] is False
    assert body["rows"] == 88
    assert body["manifest"]["patch_schema_version"] == "patch-v1"


def test_targets_are_the_query_side_structures(client):
    body = client.get("/targets").json()
    ids = [target["id"] for target in body["targets"]]
    assert len(ids) == 12 and ids == sorted(ids)
    assert "1UUG" in ids
    assert all(target["query_patches"] >= 1 for target in body["targets"])


def test_demo_endpoint_serves_real_ranked_rows(client):
    response = client.get("/targets/1UUG/demo?k=5")
    assert response.status_code == 200
    body = response.json()
    assert body["embedding_version"] == GeometricEncoder().version
    hits = body["queries"][0]["hits"]
    assert len(hits) == 5
    assert all(hit["frag_sequence"] for hit in hits)
    assert all(hit["_distance"] > 0 for hit in hits)
    assert len({hit["_distance"] for hit in hits}) == 5, "distances must not be constant"


def test_demo_endpoint_validates_input(client):
    assert client.get("/targets/NOPE/demo").status_code == 404
    assert client.get("/targets/1UUG/demo?k=0").status_code == 422
    assert client.get("/targets/1UUG/demo?k=31").status_code == 422


def test_evaluation_reports_cognate_ranks_honestly(library):
    report = evaluate(library.path)
    assert report["trained"] is False
    assert report["library_rows"] == 88
    assert report["queries_with_ground_truth"] == 4
    assert 1 <= report["mean_cognate_rank"] <= 88
    assert report["chance_mean_rank"] == 44.5
    assert set(report["recall_at"]) == {"1", "5", "10"}
    assert all(item["cognate_rank"] for item in report["per_query"])


def test_benchmark_uses_exact_baseline(tmp_path):
    destination = tmp_path / "index"
    report = run(destination, 512, 128, 4, 4, 3, 5, 42)
    assert report["rows"] == 512
    assert report["mean_recall_at_k"] == pytest.approx(1)
    assert report["database_file_bytes"] > 0
    with pytest.raises(FileExistsError):
        run(destination, 512, 128, 4, 4, 3, 5, 42)
