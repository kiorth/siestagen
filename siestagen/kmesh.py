"""
SIESTAGEN | siestagen.kmesh
===========================

The Monkhorst-Pack mesh of a structure from a k-point spacing.

Functions
---------
kgrid_from_spacing
    The Monkhorst-Pack mesh with k-points at most a given spacing apart.

Classes
-------
KmeshError
    A spacing or structure that gives no mesh.

Constants
---------
SYMPREC
    Distance tolerance of the symmetry search, in Angstrom.
VACUUM_GAP
    An axis with a larger distance between neighbouring atomic planes counts as
    vacuum and takes one k-point, in Angstrom.
"""

import math

import numpy as np
import spglib

from siestagen.structure import Structure

__all__ = ["SYMPREC", "VACUUM_GAP", "KmeshError", "kgrid_from_spacing"]

SYMPREC = 1e-3
VACUUM_GAP = 8.0


class KmeshError(ValueError):
    """A spacing or structure that gives no mesh."""


def kgrid_from_spacing(structure: Structure, spacing: float) -> tuple[int, int, int]:
    """
    The Monkhorst-Pack mesh with k-points at most a given spacing apart.

    Each reciprocal lattice vector b_i gets n_i = ceil(|b_i| / λ) k-points,
    with λ = `spacing` and a_i · b_j = 2π δ_ij. Axes that the point group mixes
    take the largest n_i among them. An axis with more than `VACUUM_GAP`
    between neighbouring atomic planes takes one k-point.

    Parameters
    ----------
    structure : Structure
    spacing : float
        Largest distance between neighbouring k-points, in 1/Angstrom.

    Returns
    -------
    kgrid : tuple[int, int, int]
        Number of k-points along b_1, b_2 and b_3.

    Raises
    ------
    KmeshError
        If `spacing` is not positive and finite, or spglib finds no symmetry
        for `structure`.
    """
    if not 0 < spacing < math.inf:
        raise KmeshError(f"spacing {spacing!r} must be positive and finite")

    cell = np.array(structure.cell)
    # |b_1|, |b_2|, |b_3| in 1/Angstrom; (3,)
    b_lengths = np.linalg.norm(2 * math.pi * np.linalg.inv(cell).T, axis=1)
    kgrid = [math.ceil(b_length / spacing) for b_length in b_lengths]

    # fractional coordinates of each atom; (natoms, 3)
    fractional = np.array([position for _, position in structure.atoms])
    species_indices = [species_index for species_index, _ in structure.atoms]
    symmetry = spglib.get_symmetry_dataset(
        (cell, fractional, species_indices), symprec=SYMPREC
    )
    if symmetry is None:
        raise KmeshError(f"spglib finds no symmetry at {SYMPREC} Angstrom")
    # mixed[i, j]: some rotation of the point group mixes axes i and j; (3, 3)
    mixed = (symmetry.rotations != 0).any(axis=0)
    mixed = mixed | mixed.T | np.eye(3, dtype=bool)
    # the second pass reaches axes that are mixed only through a third axis
    for _ in range(2):
        kgrid = [max(kgrid[j] for j in range(3) if mixed[i, j]) for i in range(3)]

    for i in range(3):
        planes = np.sort(fractional[:, i])
        # fractional gaps between neighbouring atomic planes, the last one to
        # the periodic image of the first plane; 2π / |b_i| converts to Angstrom
        gaps = np.diff(planes, append=planes[0] + 1.0)
        if gaps.max() * 2 * math.pi / b_lengths[i] > VACUUM_GAP:
            kgrid[i] = 1
    return tuple(kgrid)
