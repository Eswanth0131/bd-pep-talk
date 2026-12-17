## Test AFDB ingestion with real v6 AlphaFold DB E. coli fixtures (CC-BY-4.0).
## Includes confident chains and a low-confidence rejection case.

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from pep_talk.ingestion.afdb import (AfdbConfig, afdb_parse_config,
                                     afdb_source_id, confident_segments,
                                     parse_afdb_filename, process_afdb_entry,
                                     residue_plddt)
from pep_talk.ingestion.fragment import FragmentConfig
from pep_talk.ingestion.parse import Chain, ParseConfig, Residue, parse_structure
from pep_talk.ingestion.patches import PatchConfig

DATA = Path(__file__).resolve().parent / "data" / "afdb"
CONFIDENT = DATA / "AF-C1P610-F1-model_v6.pdb.gz"
CONFIDENT_BIGGER = DATA / "AF-A5A613-F1-model_v6.pdb.gz"
UNCONFIDENT = DATA / "AF-P0DSF2-F1-model_v6.pdb.gz"

## Use small windows for the short fixtures.
SMALL_FRAG = FragmentConfig(lengths=(12,), stride=6)
FEW_PATCHES = PatchConfig(center_spacing=9.0)


@pytest.fixture(scope="module")
def files():
    for p in (CONFIDENT, CONFIDENT_BIGGER, UNCONFIDENT):
        assert p.exists(), f"missing AFDB fixture {p}"
    return CONFIDENT, CONFIDENT_BIGGER, UNCONFIDENT


def test_filename_parses_accession_fragment_and_version():
    got = parse_afdb_filename("AF-P0A6F5-F1-model_v6.pdb.gz")
    assert got == {"accession": "P0A6F5", "fragment": "1", "version": "6"}
    assert afdb_source_id("/some/dir/AF-P0A6F5-F2-model_v4.cif") == "P0A6F5-F2"


def test_source_id_keeps_the_fragment_index():
    ## AFDB splits proteins over 2,700 residues into F1, F2, ...
    assert afdb_source_id("AF-Q8WZ42-F1-model_v6.pdb.gz") == "Q8WZ42-F1"
    assert afdb_source_id("AF-Q8WZ42-F2-model_v6.pdb.gz") == "Q8WZ42-F2"


def test_non_afdb_filename_is_rejected_not_guessed(tmp_path):
    p = tmp_path / "1abc.pdb"
    p.write_text("ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 50.00           N\n")
    rows, rejections, _ = process_afdb_entry(str(p))
    assert rows == []
    assert rejections[0]["code"] == "NOT_AFDB_FILENAME"


@pytest.mark.parametrize("name", ["AF-C1P610-F1-model_v6.pdb.gz",
                                  "AF-C1P610-F1-model_v6.cif.gz"])
def test_a_predicted_model_is_detected_in_both_formats(name):
    ## Detect predicted structures without experimental metadata.
    out = parse_structure(str(DATA / name), source_id="x", config=ParseConfig())
    assert getattr(out, "code", None) == "THEORETICAL_MODEL"
    assert "PREDICTED" in getattr(out, "detail", "").upper()


def test_an_experimental_entry_is_still_accepted():
    import gzip
    import tempfile

    pdb = ("HEADER    HYDROLASE                               01-JAN-00   1ABC\n"
           "TITLE     STRUCTURE PREDICTION VALIDATED BY CRYSTALLOGRAPHY\n"
           "EXPDTA    X-RAY DIFFRACTION\n")
    for i in range(6):
        pdb += (f"ATOM  {i+1:5d}  CA  ALA A{i+1:4d}    "
                f"{i*3.8:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00 20.00           C\n")
    with tempfile.NamedTemporaryFile("w", suffix=".pdb", delete=False) as fh:
        fh.write(pdb)
        path = fh.name
    out = parse_structure(path, source_id="x", config=ParseConfig())
    assert getattr(out, "code", None) != "THEORETICAL_MODEL"


def test_afdb_parse_config_accepts_it_and_keeps_the_other_checks(files):
    confident, _, _ = files
    cfg = afdb_parse_config()
    assert cfg.reject_theoretical is False
    assert cfg.max_resolution is None
    base = ParseConfig()
    assert cfg.max_missing_backbone_frac == base.max_missing_backbone_frac
    assert cfg.max_breaks_per_100 == base.max_breaks_per_100
    assert cfg.keep_elements == base.keep_elements
    s = parse_structure(str(confident), source_id="x", config=cfg)
    assert not hasattr(s, "code"), "a confident AFDB entry must parse"
    assert s.n_residues > 0


def test_plddt_is_read_from_the_bfactor_column_of_a_real_file(files):
    confident, _, unconfident = files
    cfg = afdb_parse_config()
    hi = parse_structure(str(confident), source_id="hi", config=cfg)
    lo = parse_structure(str(unconfident), source_id="lo", config=cfg)
    hi_p = residue_plddt(list(hi.chains.values())[0].residues)
    lo_p = residue_plddt(list(lo.chains.values())[0].residues)
    ## pLDDT is a 0-100 score, not a crystallographic B-factor
    assert hi_p.min() >= 0 and hi_p.max() <= 100
    assert hi_p.mean() > 85, hi_p.mean()
    assert lo_p.mean() < 70, lo_p.mean()


def test_residue_with_no_bfactors_counts_as_unconfident():
    ## Absent confidence must not read as confident.
    r = Residue(resname="ALA", orig_resname="ALA", resseq=1, icode=" ",
                chain_id="A", bfactors=[])
    assert residue_plddt([r])[0] == 0.0


def _chain_with_plddt(values):
    residues = []
    for i, v in enumerate(values):
        residues.append(Residue(resname="ALA", orig_resname="ALA", resseq=i + 1,
                                icode=" ", chain_id="A", bfactors=[v]))
    return Chain(chain_id="A", residues=residues, segments=[(0, len(residues))])


def test_confident_segments_keeps_only_runs_above_the_threshold():
    ## 0--4 high      5--7 low        8--19 high
    chain = _chain_with_plddt([95] * 5 + [30] * 3 + [95] * 12)
    narrowed, plddt = confident_segments(chain, AfdbConfig(min_plddt=70,
                                                           min_confident_run=4))
    assert narrowed.segments == [(0, 5), (8, 20)]
    assert plddt.shape == (20,)


def test_short_confident_runs_are_dropped():
    chain = _chain_with_plddt([95] * 3 + [20] * 10 + [95] * 9)
    narrowed, _ = confident_segments(chain, AfdbConfig(min_plddt=70,
                                                       min_confident_run=8))
    assert narrowed.segments == [(13, 22)]


def test_confident_segments_does_not_renumber_residues():
    ## Keep original residue indices so fragment IDs remain stable.
    chain = _chain_with_plddt([20] * 6 + [95] * 14)
    narrowed, _ = confident_segments(chain, AfdbConfig(min_plddt=70))
    assert narrowed.residues is chain.residues
    assert narrowed.segments == [(6, 20)]
    ## residue at the segment start is still the 7th residue of the chain
    assert narrowed.residues[6].resseq == 7


def test_threshold_zero_disables_the_filter():
    chain = _chain_with_plddt([10] * 20)
    narrowed, _ = confident_segments(chain, AfdbConfig(min_plddt=0))
    assert narrowed.segments == chain.segments


def test_confident_entry_yields_binder_patches(files):
    _, bigger, _ = files
    rows, rejections, stats = process_afdb_entry(
        str(bigger), frag_cfg=SMALL_FRAG, patch_cfg=FEW_PATCHES)
    assert rejections == []
    assert rows, "a confident 57-residue entry must produce patches"
    assert stats["n_fragments"] > 0
    assert stats["n_patches"] == len(rows)
    assert stats["mean_plddt"] > 85
    assert 0 < stats["n_confident_residues"] <= stats["n_residues"]


def test_every_afdb_patch_is_a_binder_patch(files):
    ## AFDB is the retrieval library, never training data.
    _, bigger, _ = files
    rows, _, _ = process_afdb_entry(str(bigger), frag_cfg=SMALL_FRAG,
                                    patch_cfg=FEW_PATCHES)
    assert {r["side"] for r in rows} == {"binder"}
    assert {r["source_kind"] for r in rows} == {"afdb"}
    assert all(r["fragment_id"] for r in rows)
    assert all(r["frag_sequence"] for r in rows), "the library must carry sequences"


def test_unconfident_entry_is_rejected_with_a_reason(files):
    _, _, unconfident = files
    rows, rejections, stats = process_afdb_entry(
        str(unconfident), frag_cfg=SMALL_FRAG, patch_cfg=FEW_PATCHES)
    assert rows == []
    assert rejections[0]["code"] in {"LOW_CONFIDENCE", "NO_FRAGMENTS"}
    assert rejections[0]["reason"]
    assert stats["mean_plddt"] < 70


def test_disabling_the_filter_lets_the_unconfident_entry_through(files):
    _, _, unconfident = files
    rows, rejections, _ = process_afdb_entry(
        str(unconfident), frag_cfg=SMALL_FRAG, patch_cfg=FEW_PATCHES,
        afdb_cfg=AfdbConfig(min_plddt=0.0))
    assert rejections == []
    assert rows


def test_min_confident_frac_rejects_a_mostly_disordered_entry(files):
    confident, _, _ = files
    rows, rejections, _ = process_afdb_entry(
        str(confident), frag_cfg=SMALL_FRAG, patch_cfg=FEW_PATCHES,
        afdb_cfg=AfdbConfig(min_plddt=99.9, min_confident_frac=0.9))
    assert rows == []
    assert rejections[0]["code"] == "LOW_CONFIDENCE"


def test_max_fragments_per_entry_caps_cost(files):
    _, bigger, _ = files
    _, _, uncapped = process_afdb_entry(str(bigger), frag_cfg=SMALL_FRAG,
                                        patch_cfg=FEW_PATCHES)
    rows, _, capped = process_afdb_entry(
        str(bigger), frag_cfg=SMALL_FRAG, patch_cfg=FEW_PATCHES,
        afdb_cfg=AfdbConfig(max_fragments_per_entry=1))
    assert uncapped["n_fragments"] > 1
    assert capped["n_fragments"] == 1
    assert len({r["fragment_id"] for r in rows}) == 1


def test_extraction_is_deterministic(files):
    ## The Spark contract: no randomness, so a retry produces the same rows.
    _, bigger, _ = files
    a, _, _ = process_afdb_entry(str(bigger), frag_cfg=SMALL_FRAG,
                                 patch_cfg=FEW_PATCHES)
    b, _, _ = process_afdb_entry(str(bigger), frag_cfg=SMALL_FRAG,
                                 patch_cfg=FEW_PATCHES)
    assert [r["patch_id"] for r in a] == [r["patch_id"] for r in b]
    assert np.allclose(np.asarray(a[0]["point_feat"], dtype=np.float64),
                       np.asarray(b[0]["point_feat"], dtype=np.float64))


def test_patch_ids_are_unique_within_an_entry(files):
    _, bigger, _ = files
    rows, _, _ = process_afdb_entry(str(bigger), frag_cfg=SMALL_FRAG,
                                    patch_cfg=FEW_PATCHES)
    ids = [r["patch_id"] for r in rows]
    assert len(ids) == len(set(ids))


def test_dense_centres_cost_little_more_than_sparse_ones(files):
    _, bigger, _ = files
    _, _, sparse = process_afdb_entry(str(bigger), frag_cfg=SMALL_FRAG,
                                      patch_cfg=PatchConfig(center_spacing=12.0))
    _, _, dense = process_afdb_entry(str(bigger), frag_cfg=SMALL_FRAG,
                                     patch_cfg=PatchConfig(center_spacing=3.0))
    assert dense["n_patches"] > 3 * sparse["n_patches"]
    assert dense["n_fragments"] == sparse["n_fragments"]
