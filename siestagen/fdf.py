"""
SIESTAGEN | siestagen.fdf
=========================

Write the fdf of one SIESTA SCF run from a `Structure` and validated
`Params`. Every number is written with a fixed format. A `params` value
that would not read back as the same float is refused; the cell and the
fractional coordinates are rounded to 12 and 10 decimals. No time or machine
path enters the text.

Functions
---------
render
    The fdf text of one SCF run.

Classes
-------
FdfError
    A value that cannot be written without changing it.

Constants
---------
LABEL_PATTERN
    The characters allowed in a `SystemLabel`.

Private utilities
-----------------
_fixed
    A float with a fixed number of decimals and no negative zero.
_exact
    Formatted text, checked to read back as the same float.
_exponent
    A float as e.g. `1.0e-5`, checked to read back exactly.
_logical
    A bool as an fdf logical.
"""

import re

from siestagen.kmesh import kgrid_from_spacing
from siestagen.params import Params
from siestagen.structure import Structure

__all__ = ["LABEL_PATTERN", "FdfError", "render"]

LABEL_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+$")


class FdfError(ValueError):
    """A value that cannot be written without changing it."""


def render(
    structure: Structure,
    params: Params,
    label: str,
    kgrid: tuple[int, int, int] | None = None,
) -> str:
    """
    The fdf text of one SCF run.

    Keyword names are those of SIESTA 5.4.

    Parameters
    ----------
    structure : Structure
    params : Params
    label : str
        `SystemName` and `SystemLabel`; SIESTA names its output files
        `<label>.*`. Letters, digits, `_`, `.` and `-` only.
    kgrid : tuple[int, int, int] | None, default None
        Unshifted Monkhorst-Pack mesh along the three reciprocal lattice
        vectors; None computes the mesh from `k_spacing_inv_ang` of `params`.

    Returns
    -------
    str
        The fdf, ending in a newline.

    Raises
    ------
    FdfError
        If `label` does not match `LABEL_PATTERN`, `kgrid` is not three
        positive ints, or a value of `params` would be rounded when written.
    KmeshError
        If `kgrid` is None and spglib finds no symmetry for `structure`.
    """
    if not LABEL_PATTERN.match(label):
        raise FdfError(f"label {label!r} must match {LABEL_PATTERN.pattern}")
    settings = params.data
    if kgrid is None:
        kgrid = kgrid_from_spacing(structure, settings["k_spacing_inv_ang"])
    if len(kgrid) != 3 or any(type(n) is not int or n < 1 for n in kgrid):
        raise FdfError(f"kgrid {kgrid!r} must be three positive ints")

    mesh_cutoff = settings["mesh_cutoff_ry"]
    smearing = settings["smearing"]
    temperature = smearing["electronic_temperature_ev"]
    mixing_weight = settings["scf"]["mixing_weight"]

    lines = [
        f"SystemName   {label}",
        f"SystemLabel  {label}",
        "",
        f"NumberOfAtoms    {len(structure.atoms)}",
        f"NumberOfSpecies  {len(structure.species)}",
        "",
        "%block ChemicalSpeciesLabel",
    ]
    for index, (symbol, z) in enumerate(structure.species, start=1):
        lines.append(f"  {index}  {z}  {symbol}")
    lines += [
        "%endblock ChemicalSpeciesLabel",
        "",
        "LatticeConstant 1.0 Ang",
        "%block LatticeVectors",
    ]
    for vector in structure.cell:
        lines.append(" ".join(_fixed(x, 12) for x in vector))
    lines += [
        "%endblock LatticeVectors",
        "",
        "AtomicCoordinatesFormat Fractional",
        "%block AtomicCoordinatesAndAtomicSpecies",
    ]
    for species_index, fractional in structure.atoms:
        coordinates = " ".join(_fixed(x, 10) for x in fractional)
        lines.append(f"  {coordinates}  {species_index}")
    lines += [
        "%endblock AtomicCoordinatesAndAtomicSpecies",
        "",
        f"PAO.BasisSize {settings['basis']['size']}",
        f"XC.Functional {settings['xc']['functional']}",
        f"XC.Authors {settings['xc']['authors']}",
        f"MeshCutoff {_exact(mesh_cutoff, _fixed(mesh_cutoff, 1))} Ry",
        f"Spin {settings['spin']}",
        f"OccupationFunction {smearing['occupation_function']}",
    ]
    if smearing["occupation_function"] == "MP":
        lines.append(f"OccupationMPOrder {smearing['mp_order']}")
    lines += [
        f"ElectronicTemperature {_exact(temperature, _fixed(temperature, 4))} eV",
        "",
        "%block kgrid.MonkhorstPack",
        f"  {kgrid[0]} 0 0  0.0",
        f"  0 {kgrid[1]} 0  0.0",
        f"  0 0 {kgrid[2]}  0.0",
        "%endblock kgrid.MonkhorstPack",
        "",
        f"DM.MixingWeight {repr(mixing_weight)}",
        f"DM.NumberPulay {settings['scf']['pulay_history']}",
        f"SCF.DM.Tolerance {_exponent(settings['scf']['dm_tolerance'])}",
        f"MaxSCFIterations {settings['scf']['max_iterations']}",
        "",
        f"SaveHS {_logical(settings['output']['save_hs'])}",
        f"WriteEigenvalues {_logical(settings['output']['write_eigenvalues'])}",
    ]
    return "\n".join(lines) + "\n"


def _fixed(x: float, decimals: int) -> str:
    """
    A float with a fixed number of decimals and no negative zero.

    Parameters
    ----------
    x : float
    decimals : int

    Returns
    -------
    str
        `x` with `decimals` decimals; a value that prints as zero has no sign.
    """
    text = f"{x:.{decimals}f}"
    if float(text) == 0.0:
        text = text.lstrip("-")
    return text


def _exact(x: float, text: str) -> str:
    """
    Formatted text, checked to read back as the same float.

    Parameters
    ----------
    x : float
        Value to be written.
    text : str
        `x` as it will appear in the fdf.

    Returns
    -------
    str
        `text`.

    Raises
    ------
    FdfError
        If `float(text)` differs from `x`.
    """
    if float(text) != x:
        raise FdfError(f"{x!r} would be written as {text}")
    return text


def _exponent(x: float) -> str:
    """
    A float as e.g. `1.0e-5`, checked to read back exactly.

    Parameters
    ----------
    x : float

    Returns
    -------
    str
        One decimal in the mantissa, no padding in the exponent.

    Raises
    ------
    FdfError
        If `x` needs more than one decimal in the mantissa.
    """
    mantissa, exponent = f"{x:.1e}".split("e")
    return _exact(x, f"{mantissa}e{int(exponent)}")


def _logical(x: bool) -> str:
    """A bool as an fdf logical, `T` or `F`."""
    return "T" if x else "F"
