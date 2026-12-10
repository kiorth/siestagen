"""Tests of `siestagen.structure`: reading and ordering a CIF."""

from pathlib import Path

import pytest

from siestagen import structure

DATA = Path(__file__).resolve().parent / "data"
AG2F = DATA / "Ag2F_agm003161174.cif"
PARTIAL = DATA / "Ag1.6666Sn0.3334_agm002076863.cif"


def test_ag2f():
    """
    Check that `read_cif` on the Ag2F CIF sorts F before Ag and keeps the
    fractional coordinates and the cell written in that CIF.
    """
    s = structure.read_cif(AG2F)
    assert s.species == (("F", 9), ("Ag", 47))
    assert [i for i, _ in s.atoms] == [1, 2, 2]
    assert s.atoms[0][1] == (0.0, 0.0, 0.0)
    assert s.atoms[1][1] == pytest.approx((1 / 3, 2 / 3, 0.692579), abs=1e-8)
    assert s.cell[2] == pytest.approx((0.0, 0.0, 5.79489943))
    assert len(s.cif_sha256) == 64


def test_partial_occupancy_rejected():
    """Check that `read_cif` refuses a CIF with Ag and Sn sharing a site."""
    with pytest.raises(structure.StructureError, match="is shared by"):
        structure.read_cif(PARTIAL)


def test_wrap():
    """Check that `_wrap` maps -0.25 to 0.75, and 1.0 and -1e-17 to 0."""
    assert structure._wrap(-0.25) == 0.75
    assert structure._wrap(1.0) == 0.0
    assert structure._wrap(-1e-17) == 0.0
