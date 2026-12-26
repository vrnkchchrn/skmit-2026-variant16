#!/bin/bash
set -eu
source /polusfs/setenv/setup.SMPI
export OMP_NUM_THREADS=1
echo "LSB_HOSTS=${LSB_HOSTS:-unknown}"
for repeat in 1 2 3; do
  echo "REPEAT=$repeat"
  mpiexec /home_edu/edu-cmc-skmodel26-604/edu-cmc-skmodel26-604-09/stage2_mpi/repeat_stage2_6a87d63fc3f3/poisson_mpi 800 1200 1e-6
done
