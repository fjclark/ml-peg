#!/bin/bash
#SBATCH -J so3lr-timing
#SBATCH -t 01:00:00
#SBATCH -o %x-%j.out
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem=64G
# 10 ps of the smallest, a typical and the largest box. The last line of
# each run gives ms per step and the drift of the conserved quantity.
source ml_peg/calcs/molecular_dynamics/binary_mixtures/so3lr_native/jobs/env.sh
for box in 24 28 30; do
  echo "== box $box"
  $PY -m $NATIVE.run_box --box-id $box --run-ps 10 --segment-ps 10 \
    --out-dir $RUNS/timing
done
