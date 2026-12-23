"""Tests of `siestagen.fdf`: the fdf text against the B2C8Br reference."""

import copy
import dataclasses
import os
import subprocess
import sys
from pathlib import Path

import pytest

from siestagen import fdf, params, structure

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "tests" / "data" / "b2_reference.fdf"
DEFAULT_V1 = ROOT / "params" / "default-v1.toml"
AG2F = ROOT / "tests" / "data" / "Ag2F_agm003161174.cif"
WANNIER_LINES = {
    "Siesta2Wannier90.WriteMmn T",
    "Siesta2Wannier90.WriteEig T",
    "CDF.Save F",
    "Siesta2Wannier90.NumberOfBands 50",
}

A = 3.503321768606
B2C8BR = structure.Structure(
    cell=((0.0, A, A), (A, 0.0, A), (A, A, 0.0)),
    species=(("B", 5), ("C", 6), ("Br", 35)),
    atoms=(
        (1, (0.25, 0.25, 0.25)),
        (1, (0.75, 0.75, 0.75)),
        (2, (0.8878275533, 0.8878275533, 0.8878275533)),
        (2, (0.1121724467, 0.1121724467, 0.1121724467)),
        (2, (0.8878275533, 0.3365173400, 0.8878275533)),
        (2, (0.1121724467, 0.6634826600, 0.1121724467)),
        (2, (0.8878275533, 0.8878275533, 0.3365173400)),
        (2, (0.1121724467, 0.1121724467, 0.6634826600)),
        (2, (0.3365173400, 0.8878275533, 0.8878275533)),
        (2, (0.6634826600, 0.1121724467, 0.1121724467)),
        (3, (0.5, 0.5, 0.5)),
    ),
    cif_sha256="",
)


@pytest.fixture
def default_params():
    """`params/default-v1.toml`, loaded."""
    return params.load(DEFAULT_V1)


def with_smearing(
    default_params: params.Params, **smearing: str | int | float
) -> params.Params:
    """
    `default_params` with other values in its `smearing` table.

    Parameters
    ----------
    default_params : params.Params
    **smearing : str | int | float
        Keys of the `smearing` table and their values.

    Returns
    -------
    params.Params
        A copy; `hash` is that of `default_params`.
    """
    data = copy.deepcopy(default_params.data)
    data["smearing"].update(smearing)
    return dataclasses.replace(default_params, data=data)


@pytest.fixture
def b2_text(default_params):
    """
    The fdf of B2C8Br from `render` with the settings of the reference fdf.

    These are `default_params` with Fermi-Dirac smearing at 0.025 eV, and a
    4x4x4 k-grid.
    """
    fermi_dirac = with_smearing(
        default_params, occupation_function="FD", electronic_temperature_ev=0.025
    )
    return fdf.render(B2C8BR, fermi_dirac, "b2", (4, 4, 4))


def test_matches_reference_up_to_kgrid(b2_text):
    """
    Check that `render` writes the B2C8Br reference fdf byte for byte up to
    the end of the `kgrid.MonkhorstPack` block, apart from the line
    `OccupationFunction FD`, which the reference does not have.
    """
    ref = REFERENCE.read_text()
    cut = "%endblock kgrid.MonkhorstPack\n"
    assert b2_text.count("OccupationFunction FD\n") == 1
    text = b2_text.replace("OccupationFunction FD\n", "")
    assert text.split(cut)[0] == ref.split(cut)[0]


def test_default_smearing(default_params):
    """
    Check that `render` writes first-order Methfessel-Paxton at 0.2 eV with
    `default-v1.toml`.
    """
    text = fdf.render(B2C8BR, default_params, "b2", (4, 4, 4))
    assert (
        "OccupationFunction MP\n"
        "OccupationMPOrder 1\n"
        "ElectronicTemperature 0.2000 eV\n"
    ) in text


def test_mp_order_from_params(default_params):
    """Check that `render` writes the `mp_order` of the parameter file."""
    second_order = with_smearing(default_params, mp_order=2)
    text = fdf.render(B2C8BR, second_order, "b2", (4, 4, 4))
    assert "OccupationMPOrder 2\n" in text


@pytest.mark.parametrize("occupation_function", ["FD", "Cold"])
def test_mp_order_only_with_mp(default_params, occupation_function):
    """
    Check that `render` leaves out `OccupationMPOrder` for Fermi-Dirac and for
    cold smearing.
    """
    smeared = with_smearing(default_params, occupation_function=occupation_function)
    text = fdf.render(B2C8BR, smeared, "b2", (4, 4, 4))
    assert f"OccupationFunction {occupation_function}\n" in text
    assert "OccupationMPOrder" not in text


def test_kgrid_from_params(default_params):
    """
    Check that `render` without `kgrid` writes the 11x11x11 mesh of B2C8Br at
    the `k_spacing_inv_ang` of 0.15 1/Angstrom in `default-v1.toml`.
    """
    expected = fdf.render(B2C8BR, default_params, "b2", (11, 11, 11))
    assert fdf.render(B2C8BR, default_params, "b2") == expected


def test_scf_settings_match_reference(b2_text):
    """
    Check that `render` writes the SCF and output lines of the B2C8Br
    reference fdf, apart from its Wannier90 and CDF lines.
    """
    cut = "%endblock kgrid.MonkhorstPack\n"
    ref_tail = set(REFERENCE.read_text().split(cut)[1].splitlines()) - WANNIER_LINES
    assert set(b2_text.split(cut)[1].splitlines()) == ref_tail


def test_same_text_under_any_hash_seed():
    """
    Check that `read_cif` and `render` give the same Ag2F fdf in two Python
    processes with different `PYTHONHASHSEED`, which reorders sets.
    """
    script = (
        "import sys; from siestagen import fdf, params, structure; "
        "sys.stdout.write(fdf.render(structure.read_cif(sys.argv[1]), "
        "params.load(sys.argv[2]), 'ag2f'))"
    )
    texts = [
        subprocess.run(
            [sys.executable, "-c", script, str(AG2F), str(DEFAULT_V1)],
            env={**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": str(ROOT)},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for seed in ("1", "2")
    ]
    assert texts[0] == texts[1]
    assert texts[0].startswith("SystemName   ag2f\n")


def test_no_negative_zero(default_params):
    """
    Check that `render` writes a lattice vector component of -1e-17 Angstrom
    without a minus sign.
    """
    s = dataclasses.replace(B2C8BR, cell=((-1e-17, A, A), (A, 0.0, A), (A, A, 0.0)))
    assert "-0.0" not in fdf.render(s, default_params, "b2", (4, 4, 4))


def test_rejects_lossy_value(default_params):
    """
    Check that `render` refuses an `ElectronicTemperature` of 0.02505 eV,
    which four decimals would round.
    """
    lossy = with_smearing(default_params, electronic_temperature_ev=0.02505)
    with pytest.raises(fdf.FdfError, match="would be written as"):
        fdf.render(B2C8BR, lossy, "b2", (4, 4, 4))


@pytest.mark.parametrize("label", ["", "a b", "x/y"])
def test_rejects_bad_label(default_params, label):
    """Check that `render` refuses an empty label, a space and a slash in a label."""
    with pytest.raises(fdf.FdfError, match="label"):
        fdf.render(B2C8BR, default_params, label, (4, 4, 4))


@pytest.mark.parametrize("kgrid", [(4, 4), (4, 4, 0), (4.0, 4, 4)])
def test_rejects_bad_kgrid(default_params, kgrid):
    """Check that `render` refuses a k-grid with two entries, a zero or a float."""
    with pytest.raises(fdf.FdfError, match="kgrid"):
        fdf.render(B2C8BR, default_params, "b2", kgrid)
