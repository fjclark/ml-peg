#!/bin/bash
#SBATCH -J so3lr-boxes
#SBATCH -t 12:00:00
#SBATCH --array=0-48
#SBATCH -o %x-%A_%a.out
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem=64G
# Usage, from the repository root: sbatch run_boxes.sh <environment> <output directory>
set -e
command -v nvcc || echo "No nvcc: flash will use slower kernels" >&2
"$1/bin/python" -m ml_peg.calcs.molecular_dynamics.binary_mixtures.so3lr_native.run_box \
  --box-id "$SLURM_ARRAY_TASK_ID" --out-dir "$2"
