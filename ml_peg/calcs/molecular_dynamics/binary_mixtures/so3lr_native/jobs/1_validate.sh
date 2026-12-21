#!/bin/bash
#SBATCH -J so3lr-validate
#SBATCH -t 01:00:00
#SBATCH -o %x-%j.out
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem=64G
# Single structures: flash against the float64 CPU engine, and our long-range settings
# against the paper's. Exits with an error if either fails its limits.
source ml_peg/calcs/molecular_dynamics/binary_mixtures/so3lr_native/jobs/env.sh
OUT=$RUNS/validate
for backend in cpu flash flash-paper; do
  echo "== $backend"
  $PY -m $NATIVE.validate evaluate --backend $backend --out $OUT/$backend.npz
done
$PY -m $NATIVE.validate compare $OUT/cpu.npz $OUT/flash.npz
# Different k-space methods and cutoffs, so looser limits. SO3LR puts the pressure error
# of its settings at about 5 bar; a constant energy offset does not affect the MD
$PY -m $NATIVE.validate compare $OUT/flash-paper.npz $OUT/flash.npz \
  --max-energy 0.5 --max-pressure 10
