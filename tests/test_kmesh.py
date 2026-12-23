"""Tests of `siestagen.kmesh`: the mesh from a k-point spacing."""

import math

import pytest

from siestagen import kmesh, structure


def one_species(cell, positions=((0.0, 0.0, 0.0),)):
    """
    A structure of one species.

    Parameters
    ----------
    cell : tuple[tuple[float, float, float], ...]
        Lattice vectors as rows, in Angstrom; (3, 3).
    positions : tuple[tuple[float, float, float], ...]
        Fractional coordinates; (natoms, 3).

    Returns
    -------
    structure.Structure
        Sn atoms at `positions`.
    """
    return structure.Structure(
        cell=cell,
        species=(("Sn", 50),),
        atoms=tuple((1, position) for position in positions),
        cif_sha256="",
    )


def orthorhombic(a, b, c):
    """The lattice vectors of an orthorhombic cell with axes a, b, c in Angstrom."""
    return ((a, 0.0, 0.0), (0.0, b, 0.0), (0.0, 0.0, c))


@pytest.mark.parametrize("spacing, n", [(0.30, 6), (0.15, 11), (0.10, 16)])
def test_fcc_uses_reciprocal_lengths(spacing, n):
    """
    Check that `kgrid_from_spacing` gives the fcc primitive cell of B2C8Br the
    mesh of |b_i| = 1.553 1/Angstrom: |b_i|/λ of 5.18, 10.35 and 15.53 give 6,
    11 and 16. The length 2π/|a_i| = 1.268 1/Angstrom would give 5, 9 and 13.
    """
    a = 3.503321768606
    cell = ((0.0, a, a), (a, 0.0, a), (a, a, 0.0))
    assert kmesh.kgrid_from_spacing(one_species(cell), spacing) == (n, n, n)


def test_each_axis_rounded_up():
    """
    Check that `kgrid_from_spacing` rounds |b_i|/λ up on each axis of an
    orthorhombic cell: 10.47, 8.38 and 6.98 give 11, 9 and 7.
    """
    crystal = one_species(orthorhombic(4.0, 5.0, 6.0))
    assert kmesh.kgrid_from_spacing(crystal, 0.15) == (11, 9, 7)


def test_hexagonal_axes_share_n():
    """
    Check that `kgrid_from_spacing` gives a hexagonal cell the same n_1 and
    n_2: |b_i|/λ of 16.12, 16.12 and 8.38 give 17, 17 and 9.
    """
    cell = ((3.0, 0.0, 0.0), (-1.5, 1.5 * math.sqrt(3), 0.0), (0.0, 0.0, 5.0))
    assert kmesh.kgrid_from_spacing(one_species(cell), 0.15) == (17, 17, 9)


def test_mixed_axes_take_largest_n():
    """
    Check that `kgrid_from_spacing` gives all three axes of a body-centred
    tetragonal primitive cell the largest n_i: |b_i|/λ of 14.73, 14.73 and
    10.03 give 15, 15 and 15, as the four-fold axis mixes the three axes.
    """
    a, c = 5.908, 3.2456  # conventional cell, in Angstrom
    cell = (
        (-a / 2, a / 2, c / 2),
        (a / 2, -a / 2, c / 2),
        (a / 2, a / 2, -c / 2),
    )
    crystal = one_species(cell)
    b_12 = 2 * math.pi * math.hypot(1 / a, 1 / c)
    b_3 = 2 * math.pi * math.sqrt(2) / a
    n = math.ceil(max(b_12, b_3) / 0.15)
    assert math.ceil(b_12 / 0.15) != math.ceil(b_3 / 0.15)
    assert kmesh.kgrid_from_spacing(crystal, 0.15) == (n, n, n)


def test_vacuum_axis_gets_one():
    """
    Check that `kgrid_from_spacing` gives one k-point across the 28.5 Angstrom
    vacuum of a slab that crosses the cell boundary, and four k-points along a
    12 Angstrom axis with atomic planes 6 Angstrom apart.
    """
    slab = one_species(orthorhombic(4.0, 5.0, 30.0), ((0, 0, 0.98), (0.5, 0.5, 0.03)))
    assert kmesh.kgrid_from_spacing(slab, 0.15) == (11, 9, 1)
    bulk = one_species(orthorhombic(4.0, 5.0, 12.0), ((0, 0, 0), (0.5, 0.5, 0.5)))
    assert kmesh.kgrid_from_spacing(bulk, 0.15) == (11, 9, 4)


@pytest.mark.parametrize("c, n_3", [(7.9, 6), (8.1, 1)])
def test_vacuum_starts_above_vacuum_gap(c, n_3):
    """
    Check that `kgrid_from_spacing` samples an axis with atomic planes 7.9
    Angstrom apart, and gives one k-point to an axis with planes 8.1 Angstrom
    apart.
    """
    crystal = one_species(orthorhombic(4.0, 5.0, c))
    assert kmesh.kgrid_from_spacing(crystal, 0.15) == (11, 9, n_3)


def test_axes_mixed_through_third_axis():
    """
    Check that `kgrid_from_spacing` gives all three axes the largest n_i when
    axes 2 and 3 are mixed only through axis 1.
    """
    crystal = one_species(((5.0, 0.0, 0.0), (2.5, 3.0, 0.0), (2.5, 0.0, 6.0)))
    assert kmesh.kgrid_from_spacing(crystal, 0.15) == (14, 14, 14)


def test_long_axis_gets_at_least_one():
    """Check that `kgrid_from_spacing` gives one k-point when |b_i| is below λ."""
    crystal = one_species(orthorhombic(4.0, 5.0, 7.0))
    assert kmesh.kgrid_from_spacing(crystal, 5.0) == (1, 1, 1)


@pytest.mark.parametrize("spacing", [0.0, -0.1, math.inf, math.nan])
def test_rejects_spacing(spacing):
    """
    Check that `kgrid_from_spacing` refuses a spacing that is zero, negative,
    infinite or not a number.
    """
    with pytest.raises(kmesh.KmeshError, match="must be positive"):
        kmesh.kgrid_from_spacing(one_species(orthorhombic(4.0, 5.0, 6.0)), spacing)
