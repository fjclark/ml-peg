"""
Compare SO3LR's engines on single structures of the benchmark boxes.

``evaluate`` writes the energy, forces and diagonal virial of one backend, and
``compare`` checks them against a reference. Each backend needs its own process,
as JAX's precision and device are process-wide. ``cpu`` is SO3LR's separate CPU
engine in float64, and ``flash`` the engine and settings of the runs. ``flash-paper``
has the long-range settings of the SO3LR Tauri paper's liquid simulations. The
ML-PEG calculator cannot be the reference, as it has no k-space dispersion.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from ase import Atoms, units
from ase.io import read
import numpy as np

BACKENDS = ("cpu", "flash", "flash-paper")
PAPER_LONG_RANGE = {"lr-cutoff": 12.0, "kspace-electrostatics": "pme"}
# Ethanol, acetone, dichloroethane, methanol + water
BOX_IDS = (28, 26, 24, 13)
# Uniform scaling: the last is denser than any box should become. It takes the sides
# below 24 A, where flash-paper has to sum over periodic images
SCALES = (1.0, 0.955)
MAX_ENERGY = 0.02  # meV/atom; about 0.02 kJ/mol for a 10-atom molecule
MAX_FORCE = 0.5  # meV/A, root mean square
MAX_PRESSURE = 2.0  # bar, unless given; about 0.02% in density for an organic liquid


def get_structures(box_ids: list[int], frames: Path | None) -> dict[str, Atoms]:
    """
    Build the structures to evaluate.

    Parameters
    ----------
    box_ids
        Boxes to take the structures from.
    frames
        Trajectory to evaluate the last frame of as well.

    Returns
    -------
    dict[str, Atoms]
        Structures by name.
    """
    from ml_peg.calcs.molecular_dynamics.binary_mixtures import (
        calc_binary_mixtures as calc,
    )

    structures = {}
    for box_id in box_ids:
        atoms, name = calc.read_box(box_id)
        for scale in SCALES:
            scaled = atoms.copy()
            scaled.set_cell(atoms.cell * scale, scale_atoms=True)
            scaled.rattle(0.02, seed=1)
            structures[f"{name} x{scale:g}"] = scaled
    if frames is not None:
        structures[f"{frames.stem} last frame"] = read(frames, index=-1)
    for atoms in structures.values():
        atoms.info.setdefault("charge", 0)
        atoms.info.setdefault("spin", 1)
    return structures


def make_evaluator(backend: str):
    """
    Get a function evaluating structures with the engine that SO3LR's NPT uses.

    Parameters
    ----------
    backend
        One of ``BACKENDS``.

    Returns
    -------
    Callable[[Atoms], tuple[float, np.ndarray, np.ndarray]]
        Function returning energy, forces and diagonal virial.
    """
    import jax
    import jax.numpy as jnp
    from so3lr.cli.so3lr_md import run_dtypes, setup_run
    from so3lr.flash.check import cpu_problem, flash_problem
    from so3lr.flash.md import build_engine

    from .run_box import LONG_RANGE, MODEL

    engine = backend.split("-")[0]
    long_range = LONG_RANGE | (PAPER_LONG_RANGE if backend == "flash-paper" else {})
    settings = setup_run(
        {
            "model_path": MODEL,
            "engine": engine,
            "ensemble": "npt",
            "precision": "mixed" if engine == "flash" else "float64",
            **{name.replace("-", "_"): value for name, value in long_range.items()},
            "relax_before_run": False,
        }
    )

    def evaluate(atoms: Atoms) -> tuple[float, np.ndarray, np.ndarray]:
        """
        Evaluate one structure.

        Parameters
        ----------
        atoms
            Structure.

        Returns
        -------
        tuple[float, np.ndarray, np.ndarray]
            Energy, forces and diagonal virial.
        """
        run = {
            **settings,
            "total_charge": int(atoms.info["charge"]),
            "num_unpaired_electrons": int(atoms.info["spin"]) - 1,
        }
        problem = (flash_problem if engine == "flash" else cpu_problem)(
            run, atoms, task="md"
        )
        if problem:
            raise ValueError(problem)
        atoms = atoms.copy()
        atoms.wrap()
        built, staged = build_engine(atoms, run, run_dtypes(run)[0])
        call = (
            built.energy_forces_strain_staged if staged else built.energy_forces_strain
        )
        positions = jnp.asarray(atoms.positions, jnp.float64)
        energy, forces, virial = jax.device_get(call(positions, diag=True))
        return float(energy), np.asarray(forces, float), np.asarray(virial, float)

    return evaluate


def evaluate_all(args: argparse.Namespace) -> None:
    """
    Evaluate every structure with one backend.

    Parameters
    ----------
    args
        Command-line options.
    """
    # All before JAX starts
    os.environ["JAX_DEFAULT_MATMUL_PRECISION"] = "highest"
    if args.backend == "cpu":
        os.environ["JAX_PLATFORMS"] = "cpu"
    if args.backend.startswith("flash"):
        for variable in ("SO3LR_CUDA_PRECISION", "SO3LR_PALLAS_PRECISION"):
            os.environ.pop(variable, None)
        os.environ["SO3LR_FLASH_PRECISION"] = "strict"
    structures = get_structures(args.box_ids, args.frames)
    evaluate = make_evaluator(args.backend)

    results = {}
    for name, atoms in structures.items():
        energy, forces, virial = evaluate(atoms)
        print(f"{name}: {energy:.6f} eV", flush=True)
        results |= {
            f"{name}|energy": energy,
            f"{name}|forces": forces,
            f"{name}|virial": virial,
            f"{name}|volume": atoms.get_volume(),
            f"{name}|positions": atoms.positions,
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **results)


def compare(args: argparse.Namespace) -> None:
    """
    Compare saved results with a reference, exiting with 1 if any differ.

    Parameters
    ----------
    args
        Command-line options.
    """
    reference = np.load(args.reference)
    failed = False
    for path in args.others:
        other = np.load(path)
        names = [key.removesuffix("|energy") for key in other if "|energy" in key]
        print(f"\n{path.stem} against {args.reference.stem}")
        print(f"{'structure':42}{'dE meV/atom':>13}{'dF RMS':>9}{'dF max':>9}", end="")
        print(f"{'dP bar':>9}   (forces in meV/A)")
        if not names:
            raise ValueError(f"{path} holds no results")
        for name in names:
            if not np.allclose(
                reference[f"{name}|positions"], other[f"{name}|positions"]
            ):
                raise ValueError(f"{name}: the two files hold different structures")
            forces = reference[f"{name}|forces"]
            energy = reference[f"{name}|energy"] - other[f"{name}|energy"]
            energy = -1000 * float(energy) / len(forces)
            error = 1000 * (other[f"{name}|forces"] - forces)
            rms, largest = np.sqrt((error**2).mean()), np.abs(error).max()
            virial = (other[f"{name}|virial"] - reference[f"{name}|virial"]).mean()
            pressure = -virial / reference[f"{name}|volume"] / (1e5 * units.Pascal)
            # Written so that NaN fails
            passed = (
                abs(energy) <= args.max_energy
                and rms <= MAX_FORCE
                and abs(pressure) <= args.max_pressure
            )
            failed |= not passed
            print(
                f"{name:42}{energy:13.4f}{rms:9.3f}{largest:9.2f}{pressure:9.2f}"
                f"   {'ok' if passed else 'FAIL'}"
            )
    print(
        f"\nLimits: {args.max_energy} meV/atom, {MAX_FORCE} meV/A RMS, "
        f"{args.max_pressure} bar: "
        f"{'FAILED' if failed else 'passed'}"
    )
    raise SystemExit(int(failed))


def main() -> None:
    """Parse the command line and run the chosen command."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    one = commands.add_parser("evaluate")
    one.add_argument("--backend", choices=BACKENDS, required=True)
    one.add_argument("--out", type=Path, required=True)
    one.add_argument("--box-ids", type=int, nargs="+", default=BOX_IDS)
    one.add_argument("--frames", type=Path, help="also use this .traj's last frame")
    one.set_defaults(run=evaluate_all)
    two = commands.add_parser("compare")
    two.add_argument("reference", type=Path)
    two.add_argument("others", type=Path, nargs="+")
    two.add_argument("--max-energy", type=float, default=MAX_ENERGY)
    two.add_argument("--max-pressure", type=float, default=MAX_PRESSURE)
    two.set_defaults(run=compare)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
