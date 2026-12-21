# Sourced by the job scripts, which are submitted from the ml-peg repository root.
# To run a command by hand, source it from there too: it sets PY, NATIVE and RUNS.
# Override any of these from the shell when submitting.
export SO3LR_ENV=${SO3LR_ENV:?Set to the environment directory}
export RUNS=${RUNS:?Set to the output directory}
export PY=$SO3LR_ENV/bin/python
export NATIVE=ml_peg.calcs.molecular_dynamics.binary_mixtures.so3lr_native
export JAX_DEFAULT_MATMUL_PRECISION=highest
# Only in a job: in an interactive shell, the first error would close it
if [ -n "$SLURM_JOB_ID" ] && [[ $- != *i* ]]; then set -eo pipefail; fi
# nvcc, for flash's CUDA kernels. Make it available before submitting. They are built on first use into ~/.cache/so3lr;
# without nvcc flash falls back to its slower Pallas kernels, and the log says so.
if [[ $- != *e* ]]; then return 0; fi
cd "$SLURM_SUBMIT_DIR"
test -d ml_peg || { echo "Submit from the ml-peg repository root" >&2; exit 1; }
nvidia-smi --query-gpu=name,driver_version --format=csv
