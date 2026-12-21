"""Test reading the binary mixtures boxes."""

from __future__ import annotations

from pathlib import Path
from zipfile import ZipFile

from ase import Atoms
import numpy as np
import pytest

from ml_peg.calcs.molecular_dynamics.binary_mixtures import calc_binary_mixtures as calc


@pytest.fixture
def cache_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """
    Make a download cache holding a zip of two boxes.

    Parameters
    ----------
    tmp_path
        Temporary directory.
    monkeypatch
        Fixture to replace the cache directory.

    Returns
    -------
    Path
        Cache directory.
    """
    with ZipFile(tmp_path / calc.DATA_ZIP, "w") as data:
        data.writestr("binary_mixtures/boxes.csv", "box_id\nwater\nethanol\n")
        for name, side in (("water", 10.0), ("ethanol", 12.0)):
            atoms = Atoms("OH2", np.eye(3), cell=[side] * 3, pbc=True)
            atoms.info["exp_temperature"] = 298.15
            atoms.write(tmp_path / "box.xyz", format="extxyz")
            data.write(tmp_path / "box.xyz", f"binary_mixtures/boxes/{name}.xyz")
    (tmp_path / "box.xyz").unlink()
    monkeypatch.setattr(calc, "BENCHMARK_DATA_DIR", tmp_path)
    return tmp_path


def test_read_box(cache_dir: Path) -> None:
    """Boxes are indexed in sorted order, with their cell and temperature."""
    atoms, name = calc.read_box(0)
    assert name == "ethanol"
    assert atoms.get_chemical_formula() == "H2O"
    assert atoms.cell.lengths() == pytest.approx([12.0] * 3)
    assert atoms.info["exp_temperature"] == 298.15
    assert calc.read_box(1)[1] == "water"


def test_read_box_writes_nothing(cache_dir: Path) -> None:
    """Parallel jobs share the cache, so reading a box must not write to it."""
    calc.read_box(0)
    assert [path.name for path in cache_dir.iterdir()] == [calc.DATA_ZIP]


def test_read_box_out_of_range(cache_dir: Path) -> None:
    """A box index past the end is an error."""
    with pytest.raises(AssertionError, match="between 0 and 1"):
        calc.read_box(2)
