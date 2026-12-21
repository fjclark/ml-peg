"""Run one binary mixtures box with SO3LR's own NPT code, and convert the output."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import re
import subprocess
import sys

from ase import Atoms, units
from ase.io import Trajectory, read
import h5py
import numpy as np
import pandas as pd

from ml_peg.calcs.molecular_dynamics.binary_mixtures import calc_binary_mixtures as calc
from ml_peg.calcs.utils.utils import download_s3_data

DT_FS = calc.TIMESTEP / units.fs
ROW_PS = calc.LOG_INTERVAL * calc.TIMESTEP / calc.PS
FRAME_ROWS = calc.TRAJ_INTERVAL // calc.LOG_INTERVAL
SEGMENT_ROWS = 3000  # 300 ps
SEGMENTS = round((calc.EQUILIBRATION_PS + calc.PRODUCTION_PS) / ROW_PS / SEGMENT_ROWS)
OPTIONS = {
    "model": "so3lr-tauri-m-2606",
    "engine": "flash",
    "precision": "mixed",
    "pressure": 1.01325,  # bar
    "dt": DT_FS,
    "nhc-thermo": calc.TDAMP / units.fs / DT_FS,
    "nhc-baro": calc.PDAMP / units.fs / DT_FS,
    "nhc-chain": 3,
    "md-steps": calc.LOG_INTERVAL,
    "md-cycles": SEGMENT_ROWS,
    "save-buffer": 500,
    "seed": 52,
    "lr-cutoff": 10.0,
    "dispersion-damping": 2.0,
    "kspace-electrostatics": "p3m",
    "kspace-smearing": 2.0,
    "kspace-spacing": 1.55,
    "kspace-dispersion": "pme",
    "kspace-dispersion-smearing": 2.0,
    "kspace-dispersion-spacing": 1.55,
}
ENVIRONMENT = {
    "JAX_DEFAULT_MATMUL_PRECISION": "highest",
    "SO3LR_FLASH_PRECISION": "strict",
}
# Step, total, kinetic and potential energy, as SO3LR logs them
LOG_ROW = re.compile(r" - INFO - (\d+)\t([-\d.]+)\t([-\d.]+)\t([-\d.]+)\t")


def segment_command(atoms: Atoms, work: Path, segment: int) -> list[str]:
    """
    Build the ``so3lr npt`` command of one segment.

    Parameters
    ----------
    atoms
        Starting box.
    work
        Directory of the segments.
    segment
        Index of the segment. All but the first continue from the previous one.

    Returns
    -------
    list[str]
        Command.
    """
    stem = work / f"{segment:03d}"
    options = {
        "input": work / "start.xyz",
        "output": f"{stem}.hdf5",
        "log-file": f"{stem}.log",
        "restart-save": f"{stem}.npz",
        "total-charge": int(atoms.info.get("charge", 0)),
        # SO3LR takes unpaired electrons; ML-PEG's "spin" is the multiplicity
        "spin": int(atoms.info.get("spin", 1)) - 1,
        "temperature": float(atoms.info["exp_temperature"]),
        **OPTIONS,
    }
    if segment:
        options["restart-load"] = work / f"{segment - 1:03d}.npz"
    command = [str(Path(sys.executable).with_name("so3lr")), "npt", "--no-relax"]
    return command + [str(x) for k, v in options.items() for x in (f"--{k}", v)]


def convert(atoms: Atoms, work: Path, out_stem: Path) -> None:
    """
    Write the benchmark's CSV and trajectory from the segments.

    Parameters
    ----------
    atoms
        Starting box.
    work
        Directory of the segments.
    out_stem
        Path of the ``.csv`` and ``.traj``, without suffix.
    """
    masses = atoms.get_masses()[:, None]
    with (
        open(out_stem.with_suffix(".csv"), "w", newline="") as handle,
        Trajectory(out_stem.with_suffix(".traj"), "w") as traj,
    ):
        writer = csv.writer(handle)
        writer.writerow(calc.LogRow._fields)

        def write_row(frame: Atoms, index: int, epot: float, ekin: float) -> None:
            """
            Write one row of scalars.

            Parameters
            ----------
            frame
                Structure with the row's cell.
            index
                Index of the row.
            epot
                Potential energy in eV.
            ekin
                Kinetic energy in eV.
            """
            temperature = 2 * ekin / (3 * len(atoms) * units.kB)
            writer.writerow(
                calc.LogRow(
                    step=index * calc.LOG_INTERVAL,
                    time_ps=f"{index * ROW_PS:.4f}",
                    epot_eV=f"{epot:.6f}",
                    ekin_eV=f"{ekin:.6f}",
                    temperature_K=f"{temperature:.3f}",
                    volume_A3=f"{frame.get_volume():.4f}",
                    density_g_cm3=f"{calc.get_density_g_cm3(frame):.6f}",
                )
            )

        for segment in range(SEGMENTS):
            stem = work / f"{segment:03d}"
            log = np.array(LOG_ROW.findall(Path(f"{stem}.log").read_text()), float)
            with h5py.File(f"{stem}.hdf5") as data:
                boxes, positions, momenta = (
                    np.asarray(data[key], float)
                    for key in ("box", "positions", "momenta")
                )
            # The log also has the state that the segment starts from
            first = segment * SEGMENT_ROWS
            steps = calc.LOG_INTERVAL * np.arange(first, first + SEGMENT_ROWS + 1)
            if len(boxes) != SEGMENT_ROWS or not np.array_equal(log[:, 0], steps):
                raise ValueError(f"{stem} is incomplete")
            if segment == 0:
                # SO3LR does not save the starting velocities
                write_row(atoms, 0, epot=log[0, 3], ekin=log[0, 2])
                traj.write(atoms)
            for i in range(SEGMENT_ROWS):
                index = first + i + 1
                frame = atoms.copy()
                frame.set_cell(boxes[i])
                ekin = 0.5 * float((momenta[i] ** 2 / masses).sum())
                write_row(frame, index, epot=log[i + 1, 3], ekin=ekin)
                if index % FRAME_ROWS == 0:
                    frame.set_scaled_positions(positions[i])
                    frame.set_momenta(momenta[i])
                    traj.write(frame)


def main() -> None:
    """Run one box and convert its output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--box-id", type=int, required=True, help="0 to 48")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    data = download_s3_data(key=calc.DATA_KEY, filename=calc.DATA_ZIP)
    data /= "binary_mixtures"
    name = sorted(pd.read_csv(data / "boxes.csv").box_id)[args.box_id]
    atoms = read(data / "boxes" / f"{name}.xyz")
    out_dir = args.out_dir.resolve()
    work = out_dir / "segments" / name
    work.mkdir(parents=True)
    atoms.write(work / "start.xyz", format="extxyz")
    for segment in range(SEGMENTS):
        command = segment_command(atoms, work, segment)
        subprocess.run(command, check=True, env={**os.environ, **ENVIRONMENT})
    convert(atoms, work, out_dir / name)


if __name__ == "__main__":
    main()
