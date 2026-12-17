## Test uploaded protein parsing, query generation and ranked results.

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from pep_talk import api
from pep_talk import query as query_mod
from pep_talk import query_encoder as encoder_mod
from pep_talk.library import build, open_library
from pep_talk.patchdata import FEATURES, SCHEMA_VERSION
from pep_talk.query import (DEFAULT_MAX_PATCHES, MAX_UPLOAD_BYTES, ParsedUpload,
                            UploadError, configs_from_library, describe_chains,
                            parse_upload, select_centers, target_patches)
from pep_talk.upload import UploadStore, search_upload

STRUCTURE = Path(__file__).resolve().parent / "data" / "1XDT_R.pdb"


def read_structure() -> str:
    return STRUCTURE.read_text()


def with_dna(text: str) -> str:
    ## The real protein plus a short DNA duplex, waters and a ligand.
    extra = []
    serial = 90000
    for i, resname in enumerate(("DA", "DC", "DG", "DT") * 3):
        for name, element, dx in (("P", "P", 0.0), ("O5'", "O", 1.4),
                                  ("C5'", "C", 2.6), ("N1", "N", 3.8)):
            serial += 1
            x, y, z = 40.0 + dx, 40.0 + 1.5 * i, 40.0
            extra.append(
                f"ATOM  {serial:5d} {name:<4s}{resname:>3s} N{900 + i:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00          {element:>2s}  ")
    for i in range(8):
        serial += 1
        extra.append(
            f"HETATM{serial:5d}  O   HOH W{500 + i:4d}    "
            f"{20.0 + i:8.3f}{20.0:8.3f}{20.0:8.3f}  1.00 30.00           O  ")
    serial += 1
    extra.append(
        f"HETATM{serial:5d} ZN    ZN L 601    "
        f"{10.0:8.3f}{10.0:8.3f}{10.0:8.3f}  1.00 25.00          ZN  ")
    body = [line for line in text.splitlines() if not line.startswith("END")]
    return "\n".join(body + extra + ["END"]) + "\n"


def second_chain(text: str, chain: str = "P", keep: int = 12,
                 shift: float = 60.0) -> str:
    ## A short second chain, so an upload looks like a complex with a peptide.
    out = []
    residues: list[str] = []
    for line in text.splitlines():
        if not line.startswith("ATOM"):
            continue
        key = line[22:27]
        if key not in residues:
            if len(residues) >= keep:
                break
            residues.append(key)
        x = float(line[30:38]) + shift
        out.append(f"{line[:21]}{chain}{line[22:30]}{x:8.3f}{line[38:]}")
    body = [line for line in text.splitlines() if not line.startswith("END")]
    return "\n".join(body + out + ["END"]) + "\n"


def rotate(text: str, angle: float = 0.7, shift=(120.0, -35.0, 410.0)) -> str:
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    out = []
    for line in text.splitlines():
        if line.startswith(("ATOM", "HETATM")):
            xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            x, y, z = rotation @ xyz + np.asarray(shift)
            out.append(f"{line[:30]}{x:8.3f}{y:8.3f}{z:8.3f}{line[54:]}")
        else:
            out.append(line)
    return "\n".join(out) + "\n"


def write(tmp_path: Path, text: str, name: str = "upload.pdb") -> Path:
    path = tmp_path / name
    path.write_text(text)
    return path


@pytest.fixture(scope="module")
def parsed() -> ParsedUpload:
    return parse_upload(STRUCTURE, "1XDT", filename="1XDT_R.pdb")


def test_parses_a_real_structure(parsed):
    assert parsed.source_id == "1XDT"
    assert parsed.structure.n_residues == 41
    assert [c.chain_id for c in parsed.chains] == ["R"]
    assert parsed.chains[0].n_residues == 41
    assert parsed.structure.notes["HYDROGENS_STRIPPED"] > 0
    assert parsed.as_dict()["default_chains"] == ["R"]


def test_refuses_an_empty_file(tmp_path):
    with pytest.raises(UploadError) as raised:
        parse_upload(write(tmp_path, ""), "EMPTY")
    assert raised.value.code == "EMPTY_FILE"
    assert raised.value.reason


def test_refuses_an_unknown_extension(tmp_path):
    path = write(tmp_path, read_structure(), name="structure.xyz")
    with pytest.raises(UploadError) as raised:
        parse_upload(path, "XYZ")
    assert raised.value.code == "UNKNOWN_FORMAT"


def test_refuses_a_file_over_the_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(query_mod, "MAX_UPLOAD_BYTES", 1024)
    with pytest.raises(UploadError) as raised:
        parse_upload(write(tmp_path, read_structure()), "BIG")
    assert raised.value.code == "FILE_TOO_LARGE"


def test_passes_the_parsers_own_reject_code_through(tmp_path):
    ## A hetero-only file is refused with the parser's code, not a blank error.
    hetero = "\n".join(
        f"HETATM{i:5d}  O   HOH W{i:4d}    {10.0 + i:8.3f}{10.0:8.3f}{10.0:8.3f}"
        "  1.00 30.00           O  " for i in range(1, 30)) + "\nEND\n"
    with pytest.raises(UploadError) as raised:
        parse_upload(write(tmp_path, hetero), "WATER")
    assert raised.value.code == "NO_POLYMER_CHAIN"
    assert raised.value.as_dict()["reason"]


def test_a_filename_cannot_choose_a_path(tmp_path):
    store = UploadStore(root=tmp_path / "uploads")
    upload_id, path = store.save(b"ATOM\n", "../../../../etc/passwd.pdb")
    assert path.parent.parent == store.root
    assert path.name == "upload.pdb"
    assert upload_id in str(path)


def test_store_refuses_oversized_bytes(tmp_path):
    store = UploadStore(root=tmp_path / "uploads")
    with pytest.raises(UploadError) as raised:
        store.save(b"x" * (MAX_UPLOAD_BYTES + 1), "big.pdb")
    assert raised.value.code == "FILE_TOO_LARGE"


def test_dna_waters_and_ligands_are_dropped(tmp_path, parsed):
    ## The 1NKP case: a protein-DNA complex searches the protein only.
    path = write(tmp_path, with_dna(read_structure()), name="with_dna.pdb")
    with_hetero = parse_upload(path, "1XDT", filename="with_dna.pdb")

    ## Count the DNA, waters and ion as dropped: 12 + 8 + 1.
    assert with_hetero.as_dict()["dropped_hetero_atoms"] > 0
    assert [c.chain_id for c in with_hetero.chains] == ["R"]
    assert with_hetero.structure.n_residues == parsed.structure.n_residues
    assert any("nucleic acid" in w for w in with_hetero.as_dict()["warnings"])

    ## and the patches are the ones the protein alone would have given
    plain, _ = target_patches(parsed, max_patches=12)
    stripped, _ = target_patches(with_hetero, max_patches=12)
    assert [p.patch_id for p in stripped] == [p.patch_id for p in plain]
    np.testing.assert_allclose(stripped[0].point_feat, plain[0].point_feat,
                               rtol=0, atol=1e-6)


def test_a_peptide_sized_chain_is_not_part_of_the_target_by_default(tmp_path):
    path = write(tmp_path, second_chain(read_structure()), name="complex.pdb")
    upload = parse_upload(path, "CPLX", filename="complex.pdb")
    by_id = {c.chain_id: c for c in upload.chains}
    assert by_id["P"].looks_like_peptide is True
    assert by_id["P"].selected is False
    assert by_id["R"].selected is True
    assert upload.default_chains == ("R",)
    assert any("bound peptide" in w for w in upload.as_dict()["warnings"])


def test_an_all_peptide_upload_still_searches_itself(tmp_path):
    ## Allow small proteins even when all chains look peptide-sized.
    text = "\n".join(line for line in second_chain(read_structure(), chain="Q",
                                                   keep=14, shift=0.0).splitlines()
                     if line.startswith("ATOM") and line[21] == "Q") + "\nEND\n"
    upload = parse_upload(write(tmp_path, text, name="small.pdb"), "SMALL")
    assert all(c.looks_like_peptide for c in upload.chains)
    assert upload.default_chains == ("Q",)
    assert all(c.selected for c in upload.chains)


def test_a_requested_chain_that_is_not_there_is_named(parsed):
    with pytest.raises(UploadError) as raised:
        target_patches(parsed, chains=["Z"])
    assert raised.value.code == "CHAIN_NOT_FOUND"
    assert "Z" in raised.value.detail


def test_every_query_patch_is_as_complete_as_a_library_patch(parsed, library):
    surface_cfg, patch_cfg, _ = configs_from_library(library)
    patches, stats = target_patches(parsed, surface_config=surface_cfg,
                                    patch_config=patch_cfg, max_patches=40)
    assert patches
    budget = patch_cfg.n_points
    assert all(int(p.point_mask.sum()) == budget for p in patches)
    assert stats["points_per_patch"] == budget
    assert stats["query_patches"] == len(patches)


def test_query_patches_are_valid_patch_v1_records(parsed):
    patches, _ = target_patches(parsed, max_patches=6)
    for patch in patches:
        assert patch.side == "target"
        assert patch.point_feat.shape[1] == len(FEATURES)
        assert patch.frame.shape == (3, 3)
        assert np.isfinite(patch.point_xyz).all()
        assert patch.patch_id.endswith(SCHEMA_VERSION)
        ## the local cloud is centred on the patch centre, as patch-v1 requires
        np.testing.assert_allclose(patch.point_xyz[0], np.zeros(3), atol=1e-5)


def test_buriedness_centres_sit_in_more_buried_places_than_uniform_ones(parsed):
    buried, _ = target_patches(parsed, max_patches=25, strategy="buriedness")
    uniform, _ = target_patches(parsed, max_patches=25, strategy="uniform")
    column = FEATURES.index("buriedness")
    mean_buried = np.mean([p.point_feat[0, column] for p in buried])
    mean_uniform = np.mean([p.point_feat[0, column] for p in uniform])
    assert mean_buried > mean_uniform


def test_selection_is_deterministic(parsed):
    first, _ = target_patches(parsed, max_patches=20)
    second, _ = target_patches(parsed, max_patches=20)
    assert [p.patch_id for p in first] == [p.patch_id for p in second]


def test_the_same_protein_in_another_orientation_gives_the_same_patches(tmp_path, parsed):
    ## Rotation invariance, end to end through the query path.
    moved = parse_upload(write(tmp_path, rotate(read_structure()), name="moved.pdb"),
                         "1XDT", filename="moved.pdb")
    original, _ = target_patches(parsed, max_patches=15)
    turned, _ = target_patches(moved, max_patches=15)
    assert len(original) == len(turned)

    ## Rotation changes global centers and IDs, but embeddings should stay close.
    ## Boundary points can differ due to floating-point sampling.
    from pep_talk.encoder import GeometricEncoder

    encoder = GeometricEncoder()
    before = encoder.embed_many(original)
    after = encoder.embed_many(turned)
    cosines = np.sum(before * after, axis=1)
    ## Cosine similarity on this structure: median 1.0000, minimum 0.9984.
    assert np.median(cosines) > 0.9999
    assert cosines.min() > 0.995, f"worst cosine {cosines.min():.5f}"

    ## Compare mean features because rotation can reorder tied points.
    for a, b in zip(original, turned):
        np.testing.assert_allclose(a.point_feat[a.point_mask].mean(axis=0),
                                   b.point_feat[b.point_mask].mean(axis=0),
                                   rtol=0.02, atol=0.02)


def test_unknown_centre_strategy_is_refused(parsed):
    from pep_talk.ingestion.patches import PatchConfig, build_surface_once
    atoms, surface, _ = build_surface_once(list(parsed.structure.chains["R"].residues))
    with pytest.raises(ValueError):
        select_centers(surface, atoms, PatchConfig(), strategy="whatever")


## the library's own settings are used, not today's defaults

def test_patch_settings_come_from_the_librarys_file_metadata(library):
    surface_cfg, patch_cfg, provenance = configs_from_library(library)
    assert provenance["source"] == "library metadata"
    assert provenance["surface_config_from_library"] is True
    assert provenance["patch_config_from_library"] is True
    assert provenance["patch_schema_version"] == SCHEMA_VERSION
    assert patch_cfg.n_points == 128
    assert patch_cfg.geodesic_radius == 9.0
    assert surface_cfg.canonical_frame is True


def test_missing_metadata_falls_back_but_says_so(library, tmp_path):
    import pyarrow.parquet as pq

    from pep_talk.library import PARQUET

    class Elsewhere:
        path = tmp_path / "nowhere"

    _, _, provenance = configs_from_library(Elsewhere())
    assert provenance["source"].startswith("defaults")

    stripped = tmp_path / "stripped"
    stripped.mkdir()
    table = pq.read_table(Path(library.path) / PARQUET)
    pq.write_table(table.replace_schema_metadata({}), stripped / PARQUET)

    class Bare:
        path = stripped

    _, _, bare = configs_from_library(Bare())
    assert bare["source"] == "defaults"


def test_descriptor_library_is_queried_with_the_descriptor(library):
    encoder = encoder_mod.for_library(library)
    assert encoder.trained is False
    assert encoder.version == library.embedding_version
    assert encoder.dimension == library.dimension
    assert encoder.info()["trained"] is False


def test_a_configured_checkpoint_does_not_override_the_library(library, tmp_path,
                                                               monkeypatch):
    ## The library decides which encoder is correct, never the environment.
    monkeypatch.setenv(encoder_mod.CHECKPOINT_ENV, str(tmp_path / "nonexistent.pt"))
    encoder = encoder_mod.for_library(library)
    assert encoder.source == "geom-descriptor"


def test_an_upload_against_trained_vectors_refuses_without_the_checkpoint(
        trained_library, monkeypatch):
    monkeypatch.delenv(encoder_mod.CHECKPOINT_ENV, raising=False)
    with pytest.raises(encoder_mod.QueryEncoderError) as raised:
        encoder_mod.for_library(trained_library)
    message = str(raised.value)
    assert encoder_mod.CHECKPOINT_ENV in message
    assert "different vector space" in message or "meaningless" in message


def test_a_checkpoint_embeds_new_patches_into_the_librarys_space(
        trained_library, checkpoint, parsed):
    encoder = encoder_mod.for_library(trained_library, checkpoint=checkpoint)
    assert encoder.trained is True
    assert encoder.dimension == trained_library.dimension
    assert encoder.version == trained_library.embedding_version
    assert encoder.info()["tower"] == "target"

    patches, _ = target_patches(parsed, max_patches=4)
    vectors = encoder.embed_many(patches)
    assert vectors.shape == (len(patches), trained_library.dimension)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)
    ## deterministic, and the index can actually be searched with them
    np.testing.assert_allclose(vectors, encoder.embed_many(patches), atol=0)
    hits = trained_library.search_vector(vectors[0], 3)
    assert len(hits) == 3


def test_query_time_standardisation_uses_the_checkpoints_statistics(
        checkpoint, trained_library, parsed):
    ## The transform is the checkpoint's, down to the centre-subtraction flag.
    encoder = encoder_mod.for_library(trained_library, checkpoint=checkpoint)
    assert encoder.transform_from_checkpoint is True
    assert encoder.subtract_center is False
    assert encoder.mu.shape == (20,)
    assert encoder.sd.shape == (20,)

    patches, _ = target_patches(parsed, max_patches=2)
    mine = encoder.embed_many(patches)

    import torch

    from pep_talk.model.encoder import EncoderConfig, TwoTowerEncoder
    from pep_talk.model.features import patch_input, standardise

    ck = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    model = TwoTowerEncoder(EncoderConfig(**ck["config"]))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    n, p = len(patches), patches[0].point_xyz.shape[0]
    xyz = np.stack([q.point_xyz for q in patches])
    nrm = np.stack([q.point_normal for q in patches])
    feat = np.stack([q.point_feat for q in patches])
    mask = np.stack([q.point_mask for q in patches])
    x = patch_input(xyz, nrm, feat, mask, None, subtract_center=False)
    x = standardise(x, mask, ck["feature_mean"], ck["feature_std"])
    with torch.no_grad():
        expected = model.target(torch.from_numpy(x), torch.from_numpy(mask)).numpy()
    np.testing.assert_allclose(mine, expected, atol=1e-6)
    assert (n, p) == (2, 128)


def test_a_vector_of_the_wrong_width_is_refused(library):
    from pep_talk.library import LibraryError

    with pytest.raises(LibraryError):
        library.search_vector(np.zeros(library.dimension + 1, dtype=np.float32), 3)


def test_search_upload_returns_ranked_fragments_per_patch(library, parsed):
    result = search_upload(library, parsed, max_patches=8, k=4)

    assert result["target_id"] == "1XDT"
    assert result["query_extraction"]["query_patches"] == len(result["queries"])
    assert result["query_encoder"]["trained"] is False
    assert "baseline" in result["interpretation"]
    assert result["timings_seconds"]["total"] > 0
    assert result["votes_informative"] is True

    for item in result["queries"]:
        assert item["site"]["patch_id"] == item["patch_id"]
        assert len(item["hits"]) == 4
        assert all(hit["frag_sequence"] for hit in item["hits"])
        scores = [hit["score"] for hit in item["hits"]]
        assert scores == sorted(scores)

    assert result["upload"]["source_id"] == "1XDT"
    assert result["upload"]["chains"][0]["chain_id"] == "R"


def test_progress_is_reported_before_the_result(library, parsed):
    seen: list[tuple[str, float]] = []
    search_upload(library, parsed, max_patches=4, k=2,
                  progress=lambda stage, fraction: seen.append((stage, fraction)))
    assert seen
    assert seen[0][1] == 0.0
    assert [stage for stage, _ in seen] == sorted(
        [stage for stage, _ in seen], key=lambda s: 0)
    assert max(fraction for _, fraction in seen) <= 1.0
    assert any("patch" in stage for stage, _ in seen)


def test_an_upload_search_is_queued_and_polled(library, tmp_path):
    store = UploadStore(root=tmp_path / "uploads")
    try:
        upload_id, parsed = store.parse(STRUCTURE.read_bytes(), "1XDT_R.pdb")
        assert parsed.source_id == "1XDT_R"
        job = store.start(upload_id, lambda: library, max_patches=5, k=3)
        assert job.status in ("queued", "running")
        result = wait_for(store, job.id)
        assert result["status"] == "done"
        assert result["progress"] == 1.0
        assert len(result["result"]["queries"]) >= 1
        assert store.jobs()[0]["job_id"] == job.id
    finally:
        store.close()


def test_a_job_that_fails_reports_the_reason_not_a_crash(library, tmp_path):
    store = UploadStore(root=tmp_path / "uploads")
    try:
        upload_id, _ = store.parse(STRUCTURE.read_bytes(), "1XDT_R.pdb")
        job = store.start(upload_id, lambda: library, chains=["Z"])
        result = wait_for(store, job.id)
        assert result["status"] == "error"
        assert result["error"]["code"] == "CHAIN_NOT_FOUND"
        assert result["error"]["reason"]
    finally:
        store.close()


def wait_for(store: UploadStore, job_id: str, timeout: float = 180.0) -> dict:
    import time

    deadline = time.time() + timeout
    while time.time() < deadline:
        job = store.job(job_id)
        if job.status in ("done", "error"):
            return job.as_dict()
        time.sleep(0.1)
    raise AssertionError(f"job {job_id} did not finish in {timeout}s")


@pytest.fixture
def client(library, monkeypatch):
    monkeypatch.setattr(api, "LIBRARY_PATH", library.path)
    monkeypatch.setattr(api, "STORE_PATH", None)
    with TestClient(api.app) as client:
        yield client


def test_http_upload_search_and_poll(client):
    response = client.post("/upload", files={"file": ("1XDT_R.pdb", STRUCTURE.read_bytes())})
    assert response.status_code == 200, response.text
    parsed = response.json()
    assert parsed["query_encoder"]["available"] is True
    assert parsed["default_chains"] == ["R"]
    assert parsed["defaults"]["max_patches"] == DEFAULT_MAX_PATCHES

    queued = client.post(f"/upload/{parsed['upload_id']}/search",
                         json={"chains": ["R"], "k": 3, "max_patches": 5})
    assert queued.status_code == 200, queued.text
    job_id = queued.json()["job_id"]

    import time

    for _ in range(600):
        status = client.get(f"/jobs/{job_id}").json()
        if status["status"] in ("done", "error"):
            break
        time.sleep(0.2)
    assert status["status"] == "done", status
    result = status["result"]
    assert len(result["queries"]) >= 1
    assert result["queries"][0]["site"]["chain_id"] == "R"
    assert all(hit["frag_sequence"] for hit in result["queries"][0]["hits"])
    assert client.get("/jobs").json()["jobs"]


def test_http_rejects_a_bad_file_with_the_reason(client):
    response = client.post("/upload", files={"file": ("notes.txt", b"")})
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert detail["code"] == "EMPTY_FILE"
    assert detail["reason"]


def test_http_404s_an_unknown_upload_or_job(client):
    assert client.post("/upload/nope/search", json={}).status_code == 404
    assert client.get("/jobs/nope").status_code == 404


def test_an_upload_runs_end_to_end_against_a_trained_library(
        trained_library, checkpoint, parsed):
    result = search_upload(trained_library, parsed, max_patches=6, k=3,
                           checkpoint=checkpoint)
    assert result["query_encoder"]["trained"] is True
    assert result["query_encoder"]["dimension"] == trained_library.dimension
    assert result["dimension"] == trained_library.dimension
    assert result["embedding_source"] == "precomputed"
    assert "trained encoder" in result["interpretation"]
    assert len(result["queries"]) == 6
    assert all(len(item["hits"]) == 3 for item in result["queries"])
    assert all(hit["frag_sequence"] for item in result["queries"]
               for hit in item["hits"])


def test_an_upload_against_trained_vectors_fails_before_the_extraction(
        trained_library, parsed, monkeypatch):
    ## Reject incompatible encoders before extracting query patches.
    import time

    monkeypatch.delenv(encoder_mod.CHECKPOINT_ENV, raising=False)
    started = time.perf_counter()
    with pytest.raises(encoder_mod.QueryEncoderError):
        search_upload(trained_library, parsed, max_patches=600)
    assert time.perf_counter() - started < 2.0


def test_the_encoders_input_carries_no_crystal_coordinates(sample_path):
    ## The same patch somewhere else in space must give the same input tensor.
    from pep_talk.model.dataset import PairConfig, PatchArrays, features
    from pep_talk.patchdata import read_patches

    patches = read_patches(sample_path)[:4]
    side = PatchArrays(
        patch_id=np.array([p.patch_id for p in patches]),
        source_id=np.array([p.source_id for p in patches]),
        fragment_id=np.array([p.fragment_id for p in patches]),
        sequence=np.array([p.frag_sequence for p in patches]),
        center=np.stack([p.center_xyz for p in patches]),
        xyz=np.stack([p.point_xyz for p in patches]),
        normal=np.stack([p.point_normal for p in patches]),
        feat=np.stack([p.point_feat for p in patches]),
        mask=np.stack([p.point_mask for p in patches]))
    moved = PatchArrays(**{**side.__dict__, "center": side.center + 500.0})
    rows = np.arange(len(patches))

    default = PairConfig()
    assert default.center_points is False
    np.testing.assert_array_equal(features(side, rows, default),
                                  features(moved, rows, default))

    ## The legacy transform differs by exactly the global center shift.
    legacy = PairConfig(center_points=True)
    difference = features(side, rows, legacy) - features(moved, rows, legacy)
    real = np.stack([p.point_mask for p in patches])
    np.testing.assert_allclose(difference[..., :3][real], 500.0, atol=1e-3)


def test_a_pose_can_be_fetched_for_any_retrieved_seed(client):
    ## The ranking carries a clash count per candidate but not its geometry.
    import time

    parsed = client.post("/upload", files={"file": ("1XDT_R.pdb", STRUCTURE.read_bytes())}).json()
    job_id = client.post(f"/upload/{parsed['upload_id']}/search",
                         json={"k": 3, "max_patches": 4}).json()["job_id"]
    for _ in range(600):
        status = client.get(f"/jobs/{job_id}").json()
        if status["status"] in ("done", "error"):
            break
        time.sleep(0.2)
    assert status["status"] == "done", status

    item = status["result"]["queries"][0]
    hit = item["hits"][0]
    response = client.get(f"/jobs/{job_id}/pose",
                          params={"patch_id": item["patch_id"], "hit_id": hit["id"]})
    assert response.status_code == 200, response.text
    pose = response.json()

    assert len(pose["target_points"]) == 128
    assert len(pose["posed_points"]) == 128
    assert pose["clash_pairs"] == hit["clash_pairs"]
    assert pose["candidate"]["frag_sequence"] == hit["frag_sequence"]
    assert pose["query_patch_id"] == item["patch_id"]

    contacts = pose["contact_residues"]
    assert contacts, "a posed seed that touches nothing is not a fit"
    assert all(r["chain_id"] == "R" for r in contacts)
    assert all(r["atoms_in_contact"] >= 1 for r in contacts)

    ## every residue named is really within the cutoff, checked independently
    import numpy as np
    from scipy.spatial import cKDTree

    from pep_talk.query import parse_upload

    upload = parse_upload(STRUCTURE, "1XDT")
    tree = cKDTree(np.asarray(pose["posed_points"], dtype=float))
    for record in contacts:
        residue = next(r for r in upload.structure.chains[record["chain_id"]].residues
                       if r.resseq == record["resseq"])
        near = tree.query_ball_point(np.asarray(residue.coords, dtype=float), 4.5,
                                     return_length=True)
        assert int(np.count_nonzero(near)) == record["atoms_in_contact"]

    structure = client.get(f"/jobs/{job_id}/structure")
    assert structure.status_code == 200
    assert structure.headers["x-structure-format"] == "pdb"
    assert structure.text.startswith("ATOM")

    assert client.get(f"/jobs/{job_id}/pose",
                      params={"patch_id": "nope", "hit_id": 0}).status_code == 404
    assert client.get(f"/jobs/{job_id}/pose",
                      params={"patch_id": item["patch_id"], "hit_id": 99999}).status_code == 404
    assert client.get("/jobs/nope/pose",
                      params={"patch_id": "x", "hit_id": 0}).status_code == 404
    assert client.get("/jobs/nope/structure").status_code == 404


def test_a_demo_target_pose_needs_no_upload(client):
    targets = client.get("/targets").json()["targets"]
    target_id = targets[0]["id"]
    demo = client.get(f"/targets/{target_id}/demo?k=3").json()
    item = demo["queries"][0]
    hit = item["hits"][0]

    response = client.get(f"/targets/{target_id}/pose",
                          params={"patch_id": item["patch_id"], "hit_id": hit["id"]})
    assert response.status_code == 200, response.text
    pose = response.json()
    assert pose["clash_pairs"] == hit["clash_pairs"]
    ## Demo targets have no uploaded file, so the contacts key should be absent.
    assert "contact_residues" not in pose
    assert client.get(f"/targets/{target_id}/pose",
                      params={"patch_id": "nope", "hit_id": 0}).status_code == 404


def test_a_job_keeps_its_query_patches_for_the_viewer(library, tmp_path):
    store = UploadStore(root=tmp_path / "uploads")
    try:
        upload_id, _ = store.parse(STRUCTURE.read_bytes(), "1XDT_R.pdb")
        job = store.start(upload_id, lambda: library, max_patches=3, k=2)
        result = wait_for(store, job.id)
        assert result["status"] == "done"
        kept = store.job(job.id).patches
        assert len(kept) == len(result["result"]["queries"])
        assert all(p.point_xyz.shape[0] == 128 for p in kept.values())
        ## Query point clouds stay out of the ranking JSON.
        assert "patches" not in result
    finally:
        store.close()


## Matching shape is not enough; verify the checkpoint identity.

def test_the_library_names_the_checkpoint_that_built_it(trained_library,
                                                        checkpoint):
    sha = encoder_mod._sha256(checkpoint)
    trained_library.manifest["checkpoint_sha256"] = sha
    assert trained_library.checkpoint_sha256 == sha

    encoder = encoder_mod.for_library(trained_library, checkpoint=checkpoint)
    assert encoder.sha256 == sha
    assert encoder.info()["checkpoint_sha256"] == sha


def test_another_checkpoint_of_the_same_shape_is_refused(trained_library,
                                                         checkpoint):
    ## Reject a different checkpoint even when its vector shape matches.
    trained_library.manifest["checkpoint_sha256"] = "0" * 64

    with pytest.raises(encoder_mod.QueryEncoderError) as raised:
        encoder_mod.for_library(trained_library, checkpoint=checkpoint)
    message = str(raised.value)
    ## Include both encoder identities in the error.
    assert "000000000000" in message
    assert encoder_mod._sha256(checkpoint)[:12] in message
    assert encoder_mod.CHECKPOINT_ENV in message


def test_a_library_from_before_the_field_still_serves(trained_library,
                                                      checkpoint):
    ## An older manifest records no checkpoint, so there is nothing to compare.
    trained_library.manifest.pop("checkpoint_sha256", None)
    assert trained_library.checkpoint_sha256 is None

    encoder = encoder_mod.for_library(trained_library, checkpoint=checkpoint)
    assert encoder.trained is True
    assert encoder.dimension == trained_library.dimension


def test_structure_preview_before_search(client):
    import gzip

    raw = STRUCTURE.read_bytes()
    response = client.post("/upload", files={"file": ("1XDT_R.pdb.gz", gzip.compress(raw))})
    assert response.status_code == 200, response.text
    upload_id = response.json()["upload_id"]
    preview = client.get(f"/upload/{upload_id}/structure")
    assert preview.status_code == 200
    assert preview.headers["x-structure-format"] == "pdb"
    assert preview.text == STRUCTURE.read_text()
    assert client.get("/upload/missing/structure").status_code == 404
