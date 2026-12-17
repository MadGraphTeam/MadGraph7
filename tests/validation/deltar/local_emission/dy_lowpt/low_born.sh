#!/usr/bin/env bash
# Run at workspace root. Reuse the hard-response Born file and scale sample.
# Older hard-tail files have an 8 GeV output cut even when the event is kept.
set -eo pipefail
export BR_ROOT="$PWD" BR_OUT="$PWD/local_radiation/dy_deep/lowborn"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
D=MadGraph7/tests/validation/deltar/local_emission/born_response
B=local_radiation/born_response/data
mkdir -p "$BR_OUT"
export BR_DRIVER="$PWD/local_radiation/response_pt0/build/born"
record() {
    test ! -e "$BR_OUT/$1.rec.csv"
    echo "recording $1"
    bash "$D/run.sh" "$1" "$B/dy_$2.lhe" "$3" .118 BR_RECORD=1 BR_SCALE="$4" BR_PTKEEP=0 BR_TLOW=0 "${@:5}"
}
case "$1" in
    base)
        record dy_max_p13 born 25411 max BR_PSET=13
        record dy_max_p15 born 25412 max BR_PSET=15 -- --pdf 15
        record dy_max_p13fz born 25413 max BR_PSET=13 BR_FROZEN=1
        record dy_d8keep_p13 d8 25414 keep BR_PSET=13
        ;;
    matched)
        record dy_max_p15fz born 25420 max BR_PSET=15 BR_FROZEN=1 -- --pdf 15
        for i in 1 2 3; do
            record "dy-low$i" born "$((25420+i))" max BR_PSET=15 BR_FROZEN=1 BR_PT0=0.5 -- --pdf 15
        done
        ;;
    *) exit 2 ;;
esac
