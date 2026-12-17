#!/usr/bin/env bash
# Direct tests of the ISR regulator in the fixed-coupling recorder.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd)
export BR_ROOT="$PWD"
export BR_OUT="$PWD/local_radiation/response_pt0"
export BR_DRIVER="$BR_OUT/build/born"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$BR_OUT"
if [[ $1 == build ]]; then
    nice -n18 python3 -I "$D/build.py" --out "$BR_OUT/build"
    exit
fi
for p in "$@"; do
    case $p in
        dy) k=732 ;;
        higgs) k=752 ;;
        top) k=772 ;;
        *) echo 'expected dy, higgs, top or build' >&2; exit 1 ;;
    esac
    lhe="local_radiation/born_response/data/${p}_born.lhe"
    if [[ $p == higgs ]]; then lhe=local_radiation/heft_response/born.lhe; fi
    for i in 1 2 3; do
        bash "$D/run.sh" "$p-low$i" "$lhe" "$((k+i))" .118 BR_RECORD=1 BR_SCALE=max \
            BR_PSET=15 BR_FROZEN=1 BR_PT0=0.5 -- --pdf 15
    done
done
