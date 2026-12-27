#!/bin/bash
# WORK=<of build.sh> check.sh <directory of .ev files> <output directory>: the answers of every library for every recorded event,
# their accuracy, and the agreement of the masters that the symmetries identify
: ${WORK:?}; F=$(ls $1/*.ev); O=$2; mkdir -p $O; I=$WORK/replay_installed X=$WORK/replay_variant v="vninja --vlib $WORK/vninja/vninja/libvninja_avx2.so"
R() { local n=$1; shift; "$@" $F --out $O/$n.txt > $O/$n.log 2>&1 || echo "$n failed"; }
R ninja $I ninja & R ninjars $I ninjars &
NINJARS_REPLAY_CACHE=sym R ninjars_sym $X ninjars --clear pass & NINJARS_REPLAY_CACHE=sym R ninjars_sym_shared $X ninjars &
ENV_VFOLD_VNINJA_MICACHE=exact R vninja_exact $I $v & ENV_VFOLD_VNINJA_MICACHE=sym R vninja_sym $I $v &
ENV_VFOLD_VNINJA_MICACHE=sym R vninja_sym_shared $I $v --clear page & NINJARS_REPLAY_CACHE=check $X ninjars $F > $O/masters.log 2>&1 & wait
L=""; for n in ninja ninjars ninjars_sym ninjars_sym_shared vninja_exact vninja_sym vninja_sym_shared; do L="$L $n=$O/$n.txt"; done
python3 $(dirname $0)/accuracy.py $L; grep -h "^CHECK" $O/masters.log
