# Binary mixtures with SO3LR's native NPT

Runs the binary mixtures boxes for `so3lr-tauri-m-2606` with SO3LR's own JAX-MD code
(`so3lr npt`), which is much faster than ASE, and writes the same `<box>.csv` and
`<box>.traj` files.

## Differences from `calc_binary_mixtures.py`

| | `calc_binary_mixtures.py` | Here |
|---|---|---|
| Electrostatics | 12 Å cutoff | P3M, 10 Å real-space cutoff |
| Dispersion | 12 Å cutoff | PME, 10 Å real-space cutoff |
| Integrator | ASE `IsotropicMTKNPT` | JAX-MD Nosé-Hoover NPT |
| Precision | float32 | float32 model, float64 MD state |
| SO3LR commit | `900a0f04` | `8d76ce11`, same weights |

The boxes, temperatures, pressure, run length, 1 fs timestep, thermostat and barostat
settings and sampling are the same. The long-range settings are SO3LR's defaults for
periodic boxes, with the dispersion mesh of the
[SO3LR Tauri paper](https://arxiv.org/abs/2611.06237)'s liquid simulations. Flash uses
its `strict` kernels, not its default `fast` ones (partly FP16). The first frame has no
velocities, as SO3LR does not save them.

SO3LR defaults to a 0.5 fs timestep. All 49 boxes were run with both: the score is 0.806
with 1 fs and 0.804 with 0.5 fs.

## Environment

The pre-computed SO3LR runs used Python 3.12.16, an NVIDIA H100 (CUDA 12) and:

| | |
|---|---|
| SO3LR | 0.2.0, commit `8d76ce112672c6f5b79b2b49213153dcc3508ace` |
| JAX, jaxlib | 0.10.1 |
| JAX-MD | `kabylda/jax-md` commit `d27c351ab0187cf9eadd7cf26f2b1cdaf5b059b6` |
| jax-pme | `fbruenig/jax-pme` commit `de9a3a9dfeb1f5b635a54a8f277c1ec3ecd2bf6d` |

`environment-freeze.txt` lists every package, and the code of the runs is tagged
`so3lr-binary-mixtures-runs-2026-12`. The environment is separate from ML-PEG's, as the
SO3LR pinned there cannot run flash on these boxes. To recreate it, from the repository
root:

```bash
export SO3LR_ENV=/path/to/ml-peg-so3lr-flash
N=ml_peg/calcs/molecular_dynamics/binary_mixtures/so3lr_native
uv venv --python 3.12.16 $SO3LR_ENV
uv pip install --python $SO3LR_ENV/bin/python --no-deps -r $N/environment-freeze.txt
uv pip install --python $SO3LR_ENV/bin/python --no-deps -e .
```

## Running

Add the Slurm options your cluster needs to `run_boxes.sh`, make `nvcc` available (for
flash's faster CUDA kernels), then submit all 49 boxes from the repository root (up to
1.5 hours each on an H100):

```bash
sbatch $N/run_boxes.sh $SO3LR_ENV /path/to/output
```

To analyse them, copy the `.csv` and `.traj` files to `../outputs/so3lr-tauri-m-2606/`.
