#!/usr/bin/env bash
# Private LO (Born-only) runs in copies of runs/{top,dy}_d4 (fixed alpha_s=0.118/16
# export), driven by the copy's own bin/aMCatNLO (export-time interface).
ROOT=${BR_ROOT:?Set BR_ROOT to the directory containing env.sh}
source "$ROOT/env.sh" || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
HERE=$ROOT/local_radiation/born_response/mg
for p in "$@"; do
  cd "$HERE/${p}_born" || exit 1
  nice -n 18 python3 bin/aMCatNLO $HERE/${p}_born_cmd.txt > $HERE/${p}_born_run.log 2>&1
  echo "$p $?" >> $HERE/status.txt
done
