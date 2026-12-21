# Binary mixtures with SO3LR's native NPT

Runs the binary mixtures boxes for `so3lr-tauri-m-2606` with SO3LR's own JAX-MD
code (`so3lr npt`) instead of ASE, and writes the same `<box>.csv` and `<box>.traj`
files. The ASE route rebuilds its neighbour list on the CPU at every step, which
makes it many times slower.

## What is the same, and what is not

| | `calc_binary_mixtures.py` | Here |
|---|---|---|
| Model | `so3lr-tauri-m-2606` | same |
| Boxes, temperature, 1 atm, 0.2 + 1 ns | yes | same |
| **Electrostatics** | **cut off at 12 Å** | **P3M, 10 Å real-space cutoff** |
| **Dispersion** | **cut off at 12 Å** | **PME, 10 Å real-space cutoff** |
| Timestep | 1 fs | same |
| Damping, chain length | 50 fs, 500 fs, 3 | same |
| Sampling | 100 fs scalars, 10 ps frames | same |
| Integrator | ASE `IsotropicMTKNPT` | JAX-MD Nosé-Hoover NPT |
| Precision | float32 | float32 model, float64 MD state |
| Starting velocities | ASE | SO3LR (a different random draw) |
| SO3LR version | pinned in `pyproject.toml` | newer commit, same weights |

- **Long range:** these are SO3LR's defaults for periodic boxes, with the dispersion
  mesh of the [SO3LR Tauri paper](https://arxiv.org/abs/2611.06237)'s liquid
  simulations.
- **Timestep:** the benchmark's 1 fs, not the 0.5 fs that SO3LR defaults to and the
  paper uses. All 49 boxes were run with both: the score is 0.806 with 1 fs and 0.804
  with 0.5 fs, and the ΔHmix and V^E errors agree within their uncertainty. Densities
  are about 0.15% higher with 1 fs, which is small next to the model's error of about
  0.055 g/cm³. For water, 1 fs also shifts the potential energy by 0.4 kJ/mol. Pass
  `--dt-fs 0.5` to `run_box.py`, with another `--out-dir`, for the smaller step.
- **Kernel precision:** flash defaults to `fast` kernels (partly FP16) for NPT. The
  scripts use `strict` unless told otherwise.
- **First frame:** it has no velocities, as SO3LR does not save them.

## Environment

Kept apart from the locked ML-PEG environment, because the pinned SO3LR cannot run
flash on these boxes, and JAX 0.10.2 (in the lock file) gives wrong SO3LR energies on
CPUs:

```bash
export UV_PROJECT_ENVIRONMENT=/path/to/ml-peg-so3lr-flash
uv sync --python 3.12 --frozen
uv pip install --python $UV_PROJECT_ENVIRONMENT/bin/python "jax[cuda12]==0.10.1" \
  "so3lr[cuda12,matscipy] @ git+https://github.com/general-molecular-simulations/so3lr.git@8d76ce112672c6f5b79b2b49213153dcc3508ace"
```

Flash's faster CUDA kernels also need `nvcc` on the path.

## Running

Submit from the repository root:

```bash
J=ml_peg/calcs/molecular_dynamics/binary_mixtures/so3lr_native/jobs
sbatch $J/1_validate.sh  # flash against the CPU engine, and against the paper's settings
sbatch $J/2_timing.sh    # optional: speed for three sizes of box
sbatch $J/3_boxes.sh     # all 49 boxes, once job 1 has passed
```

Validation cannot show that the settings suit liquids, so also compare the densities of
water, methanol, acetone and DMF with the paper's, once their first segments are done:

```bash
source $J/env.sh
$PY -m $NATIVE.check_densities $RUNS/production
```

Edit `jobs/env.sh`, or set `SO3LR_ENV` and `RUNS`, to change the environment or the
output directory. Boxes run in 300 ps segments; resubmitting continues from the last
finished one. `<box>.summary.json` holds the speed, the drift of the conserved
quantity and the smallest box side. Once a box is finished, its `segments/` directory
(up to about 0.7 GB) is only needed for checking.

To analyse finished runs, copy the `.csv` and `.traj` files to
`../outputs/so3lr-tauri-m-2606/`. Do not mix them with ASE runs there.
