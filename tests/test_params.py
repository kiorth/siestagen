"""Tests of `siestagen.params`: loading, validation and the content hash."""

import copy
from pathlib import Path

import pytest

from siestagen import params

DEFAULT_V1 = Path(__file__).resolve().parents[1] / "params" / "default-v1.toml"


@pytest.fixture
def default_params():
    """`params/default-v1.toml`, loaded."""
    return params.load(DEFAULT_V1)


def test_default_v1_loads(default_params):
    """
    Check that `load` accepts `params/default-v1.toml` and returns its values
    and a 64-digit `hash`.
    """
    assert default_params.data["name"] == "default-v1"
    assert default_params.data["basis"]["size"] == "DZP"
    assert len(default_params.hash) == 64


def test_hash_ignores_comments_and_order(tmp_path, default_params):
    """
    Check that `load` gives the same `hash` when a comment is added and the
    keys `spin` and `version` swap places.
    """
    text = DEFAULT_V1.read_text()
    reordered = "# extra comment\n" + text.replace(
        'spin = "non-polarized"\n', ""
    ).replace("version = 1\n", 'version = 1\nspin = "non-polarized"\n')
    path = tmp_path / "p.toml"
    path.write_text(reordered)
    assert params.load(path).hash == default_params.hash


def test_hash_changes_with_value(default_params):
    """Check that `content_hash` changes when `mesh_cutoff_ry` changes by 1 Ry."""
    data = copy.deepcopy(default_params.data)
    data["mesh_cutoff_ry"] = 401.0
    assert params.content_hash(data) != default_params.hash


@pytest.mark.parametrize(
    "edit, message",
    [
        (lambda d: d.pop("spin"), "missing keys"),
        (lambda d: d.update(extra=1), "unknown keys"),
        (lambda d: d["scf"].pop("dm_tolerance"), "scf: missing keys"),
        (lambda d: d.update(mesh_cutoff_ry=400), "expected float"),
        (lambda d: d["scf"].update(pulay_history=True), "expected int"),
        (lambda d: d.update(basis="DZP"), "expected a table"),
        (lambda d: d["basis"].update(size="QZP"), "not in"),
        (lambda d: d.update(spin="collinear"), "not in"),
        (lambda d: d["smearing"].update(occupation_function="mv"), "not in"),
        (lambda d: d["smearing"].update(mp_order=0), "must be positive"),
        (
            lambda d: d["smearing"].update(electronic_temperature_ev=0.0),
            "must be positive",
        ),
        (lambda d: d.update(k_spacing_inv_ang=0.0), "must be positive"),
        (lambda d: d.update(k_spacing_inv_ang=float("inf")), "finite"),
        (lambda d: d.update(k_spacing_inv_ang=float("nan")), "finite"),
    ],
)
def test_invalid(default_params, edit, message):
    """
    Check that `validate` refuses a missing or unknown key, a value of the
    wrong type, a value outside its `CHOICES` and a value that is not positive
    and finite.
    """
    data = copy.deepcopy(default_params.data)
    edit(data)
    with pytest.raises(params.ParamsError, match=message):
        params.validate(data)
