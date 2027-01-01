#!/bin/bash
# WORK=<of build.sh> time.sh <directory of .ev files> <output directory> <core> <events> <repetitions>: every library in turn on one
# core, each in its own process, 3 rounds; then once with the clocks around the masters (*.share). Then: table.py <output directory>
# In the note: 1500, 120 and 12 events and 5, 5 and 3 repetitions for tt~, tt~g and tt~gg.
: ${WORK:?}; F=$(ls $1/*.ev); O=$2; core=$3; ne=$4; rep=$5; mkdir -p $O; I=$WORK/replay_installed X=$WORK/replay_variant
widths=avx2; grep -q avx512dq /proc/cpuinfo && widths="avx2 512y 512z"
run() { local n=$1 x=$2; shift 2; taskset -c $core $x "$@" --no-hard --events $ne --repeat $rep > $O/$n.$r 2>&1 || echo "$n failed"; }
V() { ENV_VFOLD_VNINJA_MICACHE=$c run vninja_${w}_${c}_$1 $I vninja --vlib $WORK/vninja/vninja/libvninja_$w.so $F "${@:2}"; }
for r in 1 2 3; do
  run ninja $I ninja $F                       # as MadLoop and the C++ virtual call it
  run ninjars1 $I ninjars1 $F                 # one integral per call
  for g in 4 8; do                            # events per page: 4 with AVX2, 8 with AVX-512
    run ninjars_installed_page$g $I ninjars $F --page $g
    [ $g = 8 ] && NINJARS_REPLAY_CACHE=none run ninjars_none_page$g $X ninjars $F --page $g
    NINJARS_REPLAY_CACHE=exact run ninjars_exact_page$g $X ninjars $F --page $g
    NINJARS_REPLAY_CACHE=sym run ninjars_sym_shared_page$g $X ninjars $F --page $g
    NINJARS_REPLAY_CACHE=sym run ninjars_sym_page$g $X ninjars $F --page $g --clear pass
    NINJARS_REPLAY_CACHE=sym NINJARS_REPLAY_TOLERANCE=0 run ninjars_sym_tolerance0_page$g $X ninjars $F --page $g --clear pass
  done
  [ "$widths" != avx2 ] && NINJARS_REPLAY_SIMD=avx512 run ninjars_exact_512_page8 $X ninjars $F
  for w in $widths; do
    for c in scalar exact sym; do V page1 --page 1; V page8 --page 8; done   # page 1: one event, as MadVfold calls it
    V page4 --page 4; V page8_replan --page 8 --replan; V shared_page8 --page 8 --clear page
  done
done
r=share; run ninja_timers $I ninja $F --timers; run ninja_class $I ninja $F --class
for w in $widths; do for c in scalar exact sym; do for g in 1 8; do
  ENV_VFOLD_VNINJA_MICACHE=$c run vninja_${w}_${c}_page${g}_tm $I vninja --vlib $WORK/vninja_timed/vninja/libvninja_${w}_tm.so $F --page $g
done; done; done
