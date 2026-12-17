#!/usr/bin/env bash
# lambda = 2^-8 NLO MC@NLO-Delta runs (ordinary, deltar_mode 0) in private
# copies of runs/{top,dy}_d4 deformed by deform_d8.py.
ROOT=${BR_ROOT:?Set BR_ROOT to the directory containing env.sh}
source "$ROOT/env.sh" || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
HERE=$ROOT/local_radiation/born_response/mg
for p in "$@"; do
  cd "$HERE/${p}_d8" || exit 1
  nice -n 18 python3 bin/aMCatNLO $HERE/${p}_d8_cmd.txt > $HERE/${p}_d8_run.log 2>&1
  echo "${p}_d8 $?" >> $HERE/status.txt
done
