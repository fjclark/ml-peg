"""
Run one binary mixtures box with SO3LR's own NPT code, and convert the output.

This is an alternative to ``calc_binary_mixtures.py``, which drives the same model
through ASE and spends most of its time rebuilding neighbour lists on the CPU. The
ensemble, thermostat, barostat and sampling follow that script, but the integrator is
JAX-MD's, and the long-range interactions follow SO3LR's recommendations (see
``README.md``). The box is run in segments, so a killed job loses at most
one; rerun the same command to continue. The result is the ``<box>.csv`` and
``<box>.traj`` that the analysis reads.
"""

from __future__ import annotations

import argparse
import csv
from importlib.metadata import distribution, version
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from ase import Atoms, units
from ase.io import Trajectory
import h5py
import numpy as np

from ml_peg.calcs.molecular_dynamics.binary_mixtures import calc_binary_mixtures as calc

MODEL = "so3lr-tauri-m-2606"
PRESSURE_BAR = 1.01325  # 1 atm, as calc.PRESSURE_EV_PER_A3
DT_FS = calc.TIMESTEP / units.fs  # the benchmark's 1 fs; SO3LR defaults to 0.5 fs
# Time between scalar rows, and stored frames
ROW_FS = calc.LOG_INTERVAL * calc.TIMESTEP / units.fs
FRAME_ROWS = calc.TRAJ_INTERVAL // calc.LOG_INTERVAL  # rows per frame in the .traj
# SO3LR's defaults for a periodic box, but with the dispersion mesh of the paper's
# liquid simulations (the default is 3 A).
LONG_RANGE = {
    "lr-cutoff": 10.0,
    "dispersion-damping": 2.0,
    "kspace-electrostatics": "p3m",
    "kspace-smearing": 2.0,
    "kspace-spacing": 1.55,
    "kspace-dispersion": "pme",
    "kspace-dispersion-smearing": 2.0,
    "kspace-dispersion-spacing": 1.55,
}
# Step, E, KE, PE, conserved quantity, T, box and time/step, as SO3LR logs them
LOG_ROW = re.compile(
    r" - INFO - (\d+)\t([-\d.]+)\t([-\d.]+)\t([-\d.]+)\t([-\d.]+)\t([-\d.]+)\t"
    r"\(([\d.]+),([\d.]+),([\d.]+)\)\t([-+\d.e]+)\s*$"
)


def parse_args() -> argparse.Namespace:
    """
    Parse the command line.

    Returns
    -------
    argparse.Namespace
        Options.
    """
    total = calc.EQUILIBRATION_PS + calc.PRODUCTION_PS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--box-id", type=int, required=True, help="0 to 48")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--engine", choices=("flash", "standard", "cpu"), default="flash"
    )
    parser.add_argument(
        "--kernel-precision",
        choices=("strict", "fast"),
        default="strict",
        help="flash kernels; SO3LR itself defaults to fast (partly FP16) for NPT",
    )
    parser.add_argument("--run-ps", type=float, default=total)
    parser.add_argument("--segment-ps", type=float, default=300.0)
    parser.add_argument("--dt-fs", type=float, default=DT_FS)
    parser.add_argument("--seed", type=int, default=52)
    return parser.parse_args()


def whole(value: float, name: str) -> int:
    """
    Convert a ratio that must be a whole number.

    Parameters
    ----------
    value
        Ratio.
    name
        What it is, for the error message.

    Returns
    -------
    int
        The whole number.
    """
    result = round(value)
    if result < 1 or abs(value - result) > 1e-6:
        raise ValueError(f"{name} must be a positive whole number, not {value:g}")
    return result


def segment_command(
    args: argparse.Namespace,
    atoms: Atoms,
    start: Path,
    stem: Path,
    previous: Path | None,
    cycles: int,
) -> list[str]:
    """
    Build the ``so3lr npt`` command of one segment.

    Parameters
    ----------
    args
        Command-line options.
    atoms
        Starting box, with its temperature, charge and spin in ``info``.
    start
        File of the starting box.
    stem
        Output path of the segment, without suffix.
    previous
        Checkpoint of the previous segment, ``None`` for the first.
    cycles
        Number of cycles (logged rows) in the segment.

    Returns
    -------
    list[str]
        Command.
    """
    # SO3LR takes unpaired electrons; ML-PEG's "spin" is the multiplicity
    options = {
        "input": start,
        "output": f"{stem}.hdf5",
        "log-file": f"{stem}.log",
        "restart-save": f"{stem}.npz",
        "model": MODEL,
        "engine": args.engine,
        "precision": "mixed",
        "total-charge": int(atoms.info.get("charge", 0)),
        "spin": int(atoms.info.get("spin", 1)) - 1,
        "temperature": float(atoms.info["exp_temperature"]),
        "pressure": PRESSURE_BAR,
        "dt": args.dt_fs,
        "nhc-thermo": calc.TDAMP / units.fs / args.dt_fs,
        "nhc-baro": calc.PDAMP / units.fs / args.dt_fs,
        "nhc-chain": 3,
        "md-steps": whole(ROW_FS / args.dt_fs, "steps per row"),
        "md-cycles": cycles,
        "save-buffer": 500,
        "seed": args.seed,
        **LONG_RANGE,
    }
    if previous is not None:
        options["restart-load"] = previous
    command = [str(Path(sys.executable).with_name("so3lr")), "npt", "--no-relax"]
    for name, value in options.items():
        command += [f"--{name}", str(value)]
    return command


def read_rows(log_path: Path) -> np.ndarray:
    """
    Read the MD table of a SO3LR log.

    Parameters
    ----------
    log_path
        Log file.

    Returns
    -------
    np.ndarray
        Rows of step, E, KE, PE, conserved quantity, T, three box sides and the
        wall time per step. The first is the segment's starting state.
    """
    with open(log_path) as handle:
        rows = [match.groups() for line in handle if (match := LOG_ROW.search(line))]
    return np.array(rows, dtype=float).reshape(-1, 10)


def segment_done(stem: Path, first: int, cycles: int) -> bool:
    """
    Check whether a segment ran to its end.

    Parameters
    ----------
    stem
        Output path of the segment, without suffix.
    first
        Cycles run before the segment.
    cycles
        Cycles in the segment.

    Returns
    -------
    bool
        Whether its checkpoint, trajectory and log are all complete.
    """
    paths = [Path(f"{stem}{suffix}") for suffix in (".npz", ".hdf5", ".log")]
    if not all(path.exists() for path in paths):
        return False
    try:
        with np.load(paths[0]) as checkpoint, h5py.File(paths[1]) as trajectory:
            saved, frames = int(checkpoint["step"]), len(trajectory["positions"])
    except (OSError, ValueError, KeyError, EOFError):  # cut off by a kill
        return False
    return (
        saved == first + cycles
        and frames == cycles
        and len(read_rows(paths[2])) == cycles + 1
    )


def check_settings(work: Path, settings: dict) -> None:
    """
    Record the run's settings, or check a continued run has the same ones.

    Parameters
    ----------
    work
        Directory of the box's segments.
    settings
        Settings and package versions.
    """
    path = work / "settings.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if saved != settings:
            changed = [k for k in settings if saved.get(k) != settings[k]]
            raise ValueError(
                f"{work} was started with other settings ({', '.join(changed)}). "
                "Use another --out-dir."
            )
    else:
        path.write_text(json.dumps(settings, indent=1) + "\n")


def convert(
    atoms: Atoms, segments: list[Path], out_stem: Path, steps_per_row: int
) -> dict[str, float]:
    """
    Write the benchmark's CSV and trajectory from the segments.

    Energies come from the log (to 1 meV per box), as the trajectory does not hold
    them. Everything else comes from the trajectory, after checking that the two
    agree.

    Parameters
    ----------
    atoms
        Starting box.
    segments
        Output paths of the segments in order, without suffix.
    out_stem
        Path of the ``.csv`` and ``.traj``, without suffix.
    steps_per_row
        MD steps between logged rows.

    Returns
    -------
    dict[str, float]
        Speed, drift of the conserved quantity and smallest box side.
    """
    n_atoms = len(atoms)
    masses = atoms.get_masses()[:, None]
    tmp_csv = out_stem.with_name(f"{out_stem.name}.tmp.csv")
    tmp_traj = out_stem.with_name(f"{out_stem.name}.tmp.traj")
    conserved, sides, step_times = [], [], []
    index = 0

    def row(frame: Atoms, epot: float, ekin: float) -> calc.LogRow:
        """
        Format one row of scalars.

        Parameters
        ----------
        frame
            Structure with the row's cell.
        epot
            Potential energy in eV.
        ekin
            Kinetic energy in eV.

        Returns
        -------
        calc.LogRow
            Row of the CSV.
        """
        # 3N degrees of freedom, as ASE's get_temperature
        temperature = 2 * ekin / (3 * n_atoms * units.kB)
        return calc.LogRow(
            step=index * steps_per_row,
            time_ps=f"{index * ROW_FS / 1000:.4f}",
            epot_eV=f"{epot:.6f}",
            ekin_eV=f"{ekin:.6f}",
            temperature_K=f"{temperature:.3f}",
            volume_A3=f"{frame.get_volume():.4f}",
            density_g_cm3=f"{calc.get_density_g_cm3(frame):.6f}",
        )

    with open(tmp_csv, "w", newline="") as handle, Trajectory(tmp_traj, "w") as traj:
        writer = csv.writer(handle)
        writer.writerow(calc.LogRow._fields)
        for n_segment, stem in enumerate(segments):
            log = read_rows(Path(f"{stem}.log"))
            if n_segment == 0:
                # SO3LR does not store the starting frame. Its velocities are drawn
                # inside the run, so this frame has positions only
                writer.writerow(row(atoms, log[0, 3], log[0, 2]))
                traj.write(atoms)
            log = log[1:]
            conserved.append(log[:, 4])
            step_times.append(log[1:, 9])  # the first cycle includes compilation
            with h5py.File(f"{stem}.hdf5") as data:
                if not data.attrs["fractional_coordinates"]:
                    raise ValueError(f"{stem}.hdf5 is not in fractional coordinates")
                if not np.array_equal(data.attrs["atomic_numbers"], atoms.numbers):
                    raise ValueError(f"{stem}.hdf5 holds other atoms")
                boxes = np.asarray(data["box"], float)
                if not np.allclose(boxes, log[:, 6:9], atol=2e-3):
                    raise ValueError(f"{stem}: boxes differ between log and trajectory")
                sides.append(boxes.min())
                for i, line in enumerate(log):
                    index += 1
                    if line[0] != index * steps_per_row:
                        raise ValueError(f"{stem}.log: unexpected step {line[0]:.0f}")
                    frame = atoms.copy()
                    frame.set_cell(boxes[i])
                    momenta = np.asarray(data["momenta"][i], float)
                    ekin = 0.5 * float((momenta**2 / masses).sum())
                    if abs(ekin - line[2]) > 0.01:
                        raise ValueError(
                            f"{stem}, step {line[0]:.0f}: kinetic energy {ekin:.4f} eV "
                            f"in the trajectory but {line[2]:.4f} eV in the log"
                        )
                    writer.writerow(row(frame, line[3], ekin))
                    if index % FRAME_ROWS == 0:
                        frame.set_scaled_positions(np.asarray(data["positions"][i]))
                        frame.set_momenta(momenta)
                        traj.write(frame)
    tmp_traj.replace(out_stem.with_suffix(".traj"))
    tmp_csv.replace(out_stem.with_suffix(".csv"))

    conserved = np.concatenate(conserved)
    time_ps = np.arange(1, len(conserved) + 1) * ROW_FS / 1000
    late = time_ps > min(5.0, time_ps[-1] / 2)  # skip the start, as SO3LR's check does
    slope = np.polyfit(time_ps[late], conserved[late], 1)[0] if late.sum() > 2 else 0.0
    times = np.concatenate(step_times)
    ms_per_step = 1000 * float(np.median(times)) if len(times) else float("nan")
    return {
        "n_atoms": n_atoms,
        "ms_per_step": ms_per_step,
        "drift_meV_per_atom_per_ps": 1000 * slope / n_atoms,
        "min_side_A": float(min(sides)),
    }


def main() -> None:
    """Run the segments that are missing, then convert them."""
    args = parse_args()
    row_ps = ROW_FS / 1000
    steps_per_row = whole(ROW_FS / args.dt_fs, "steps per row")
    total = whole(args.run_ps / row_ps, "rows in --run-ps")
    per_segment = whole(args.segment_ps / row_ps, "rows in --segment-ps")

    atoms, name = calc.read_box(args.box_id)
    out_dir = args.out_dir.resolve()
    work = out_dir / "segments" / name
    work.mkdir(parents=True, exist_ok=True)
    start = work / "start.xyz"
    if not start.exists():
        atoms.write(start, format="extxyz")
    source = json.loads(distribution("so3lr").read_text("direct_url.json") or "{}")
    check_settings(
        work,
        {
            "box": name,
            "model": MODEL,
            "engine": args.engine,
            "kernel_precision": (
                args.kernel_precision if args.engine == "flash" else None
            ),
            "long_range": LONG_RANGE,
            "dt_fs": args.dt_fs,
            "segment_ps": args.segment_ps,
            "seed": args.seed,
            "so3lr": source.get("vcs_info", {}).get("commit_id", version("so3lr")),
            "jax": version("jax"),
        },
    )
    # For all of SO3LR's flash kernels; the other engines ignore it
    environment = {**os.environ, "SO3LR_FLASH_PRECISION": args.kernel_precision}
    for variable in ("SO3LR_CUDA_PRECISION", "SO3LR_PALLAS_PRECISION"):
        environment.pop(variable, None)

    segments, previous = [], None
    for n_segment, first in enumerate(range(0, total, per_segment)):
        cycles = min(per_segment, total - first)
        stem = work / f"{n_segment:03d}"
        if not segment_done(stem, first, cycles):
            for path in work.glob(f"{stem.name}.*"):
                path.unlink()
            command = segment_command(args, atoms, start, stem, previous, cycles)
            print(" ".join(command), flush=True)
            subprocess.run(command, check=True, env=environment)
            if not segment_done(stem, first, cycles):
                raise RuntimeError(f"{stem}: SO3LR finished, but its output is short")
        segments.append(stem)
        previous = Path(f"{stem}.npz")

    summary = convert(atoms, segments, out_dir / name, steps_per_row)
    shutil.copy(work / "settings.json", out_dir / f"{name}.settings.json")
    (out_dir / f"{name}.summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(name, json.dumps(summary))


if __name__ == "__main__":
    main()
