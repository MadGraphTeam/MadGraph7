#!/usr/bin/env bash
# usage: run.sh TAG LHE SEED ALPHA [ENV=VAL ...] -- [driver args]
# Runs the private born-response driver (build.py) with nice 18 and one
# thread. Writes $BR_OUT/TAG.* (default local_radiation/born_response/out).
# The recorder (BR_RECORD) and event log (BR_EVT) default to $BR_OUT/TAG.
ROOT=${BR_ROOT:-$(cd "$(dirname "$0")/../../../../../.." && pwd)}
source "$ROOT/env.sh" || exit 1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=${BR_OUT:-$ROOT/local_radiation/born_response/out}
mkdir -p "$OUT" || exit 1
tag=$1 lhe=$2 seed=$3 alpha=$4; shift 4
envs=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do
  case "$1" in BR_RECORD=1) envs+=("BR_RECORD=$OUT/$tag");; BR_EVT=1) envs+=("BR_EVT=$OUT/$tag");; *) envs+=("$1");; esac
  shift
done
[ "$1" = "--" ] && shift
env MG7_JOINT_ALPHA=$alpha "${envs[@]}" nice -n 18 "${BR_DRIVER:-$ROOT/local_radiation/born_response/build/born}" \
  --lhe "$lhe" --out "$OUT/$tag" --seed "$seed" "$@" > "$OUT/$tag.log" 2>&1
rc=$?
echo "$tag $rc" >> "$OUT/status.txt"
exit $rc
