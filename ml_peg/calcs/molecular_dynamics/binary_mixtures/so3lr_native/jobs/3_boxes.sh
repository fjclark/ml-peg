#!/bin/bash
#SBATCH -J so3lr-boxes
#SBATCH -t 12:00:00
#SBATCH --array=0-48
#SBATCH -o %x-%A_%a.out
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem=64G
# The full benchmark, one box per task. Submit only after job 1 passes.
# Resubmitting continues unfinished boxes and skips finished segments.
source ml_peg/calcs/molecular_dynamics/binary_mixtures/so3lr_native/jobs/env.sh
$PY -m $NATIVE.run_box --box-id $SLURM_ARRAY_TASK_ID --out-dir $RUNS/production
