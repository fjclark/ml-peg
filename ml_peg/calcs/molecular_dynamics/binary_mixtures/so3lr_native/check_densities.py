"""
Compare the density of running or finished boxes with the SO3LR Tauri paper.

Run this early in a set of runs: wrong long-range settings show within 300 ps. It
reads SO3LR's logs, so the boxes do not have to be finished.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ase.io import read
import numpy as np

from ml_peg.analysis.utils.timeseries import estimate_mean
from ml_peg.calcs.molecular_dynamics.binary_mixtures.calc_binary_mixtures import (
    AMU_PER_A3_TO_G_PER_CM3,
)

from .run_box import ROW_FS, read_rows

# Table S18 of arXiv:2611.06237, in g/cm3: four replicas of larger boxes at 300 K
PAPER = {
    "pure_water_298": 0.990,
    "pure_methanol_298": 0.871,
    "pure_acetone_298": 0.894,
    "pure_n_n_dimethylformamide_298": 1.027,
}
MAX_ERROR = 1.5  # %


def main() -> None:
    """Print the densities, exiting with 1 if any is missing or too far off."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path, help="--out-dir of the runs")
    parser.add_argument("--start-ps", type=float, default=100.0)
    args = parser.parse_args()
    failed = False
    for name, paper in PAPER.items():
        work = args.out_dir / "segments" / name
        # Each log starts with the state it continues from
        rows = [read_rows(path)[1:] for path in sorted(work.glob("[0-9]*.log"))]
        rows = np.concatenate(rows) if rows else np.empty((0, 10))
        time_ps = np.arange(1, len(rows) + 1) * ROW_FS / 1000
        used = time_ps > args.start_ps
        if used.sum() < 100:
            print(f"{name:32} only {len(rows) * ROW_FS / 1000:g} ps so far")
            failed = True
            continue
        mass = read(work / "start.xyz").get_masses().sum() * AMU_PER_A3_TO_G_PER_CM3
        volume = estimate_mean(rows[used, 6:9].prod(axis=1))
        density = mass / volume.mean
        error = 100 * (density / paper - 1)
        passed = abs(error) <= MAX_ERROR  # False for NaN
        failed |= not passed
        print(
            f"{name:32}{density:.4f} +- {density * volume.ci_95 / volume.mean:.4f}"
            f"   paper {paper:.3f}   {error:+.2f}%   T {rows[used, 5].mean():.1f} K"
            f"   to {time_ps[-1]:g} ps   {'ok' if passed else 'FAIL'}"
        )
    raise SystemExit(int(failed))


if __name__ == "__main__":
    main()
