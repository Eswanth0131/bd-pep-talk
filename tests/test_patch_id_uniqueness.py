## Test unique patch IDs for overlapping fragments and reordered atoms.

import numpy as np
import pytest

from pep_talk.ingestion.parse import ParseConfig, parse_structure
from pep_talk.ingestion.patches import (PatchConfig, SurfaceConfig,
                                        extract_patches)

from test_upload import STRUCTURE


@pytest.fixture(scope="module")
def residues():
    s = parse_structure(str(STRUCTURE), source_id="1XDT", config=ParseConfig())
    return list(s.chains["R"].residues)


def _ids(residues, **kw):
    return [p.patch_id for p in extract_patches(
        residues, source_id="1XDT", chain_id="R",
        surface_config=SurfaceConfig(), patch_config=PatchConfig(), **kw)]


def test_two_fragments_over_the_same_surface_never_share_an_id(residues):
    a = _ids(residues, side="binder", fragment_id="1XDT_R_4_16_aaaaaaaaaa")
    b = _ids(residues, side="binder", fragment_id="1XDT_R_12_8_bbbbbbbbbb")
    assert a and b
    assert not (set(a) & set(b)), "two fragments collided on a patch id"


def test_ids_are_unique_within_one_fragment(residues):
    a = _ids(residues, side="binder", fragment_id="1XDT_R_4_16_aaaaaaaaaa")
    assert len(a) == len(set(a))


def test_a_target_patch_id_is_unchanged_by_the_fix(residues):
    ## Target patch IDs must remain compatible with existing libraries and query code.
    ids = _ids(residues, side="target")
    assert ids
    for pid in ids:
        head, _, tail = pid.partition("_target_")
        assert head == "1XDT_R"
        ## what follows "target" is still just the centre and the version
        x, y, z, version = tail.rsplit("_", 3)[-4:]
        assert version.startswith("patch-v")
        for coord in (x, y, z):
            float(coord)


def test_the_id_still_does_not_depend_on_atom_order(tmp_path):
    lines = STRUCTURE.read_text().splitlines(True)
    coords = [ln for ln in lines if ln.startswith(("ATOM", "HETATM"))]
    other = [ln for ln in lines if not ln.startswith(("ATOM", "HETATM"))]
    rng = np.random.default_rng(0)
    shuffled = [coords[i] for i in rng.permutation(len(coords))]
    path = tmp_path / "shuffled.pdb"
    path.write_text("".join(other + shuffled))

    def ids_of(src):
        st = parse_structure(str(src), source_id="1XDT", config=ParseConfig())
        return _ids(list(st.chains["R"].residues), side="binder",
                    fragment_id="F")

    assert ids_of(STRUCTURE) == ids_of(path)
