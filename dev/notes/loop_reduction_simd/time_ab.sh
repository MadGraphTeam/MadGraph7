#!/bin/bash
# time_p.sh <name> <process: tt ttg ttgg>: the lane modes on the recorded integrals; each page size alone on a physical core, the modes in turn on that core
source /globalscratch/ucl/cp3/omatt/vnr/src/env.sh; L=/globalscratch/ucl/cp3/omatt/looplanes; cd $L; export PYTHONPATH= LD_LIBRARY_PATH=$V/lib:$LD_LIBRARY_PATH OMP_NUM_THREADS=1
O=$L/res/$1; mkdir -p $O; p=$2; case $p in tt) ne=1504 rep=5;; ttg) ne=128 rep=5;; ttgg) ne=16 rep=2;; esac
c=($(python3 -c "
import os
s={}
for i in sorted(os.sched_getaffinity(0)): s.setdefault(open(\"/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list\"%i).read().strip(),i)
print(*s.values())")); echo "$(hostname) $(date) $(lscpu | grep "Model name") physical cores ${c[@]} load $(cut -d" " -f1 /proc/loadavg)"; [ ${#c[@]} -ge 5 ] || { echo "too few physical cores"; exit 1; }
modes="a:off A:off A:mass4 B:off B:mass4"; grep -q avx512dq /proc/cpuinfo && modes="$modes A:mass8 B:mass8"; F=$(ls $V/rec_t/$p/*.ev)
one() { local core=$1 g=$2; for r in 1 2 3; do for m in $modes; do R=replay_${m%%:*} w=4 k=off; case $m in *mass4) k=mass;; *mass8) k=mass w=8;; esac; X=; [ $r = 1 ] && X="--calls $O/$p.$m.$g.calls"
  NINJARS_LANES=$k NINJARS_WIDTH=$w taskset -c $core ./$R ninjars $F --no-hard --events $ne --repeat $rep --page $g --direction $X > $O/$p.$m.$g.$r 2>&1 || echo "$p $m $g $r failed"; done; done; }
i=0; for g in 1 2 4 8 16; do one ${c[i]} $g & i=$((i+1)); done; wait
for g in 1 2 4 8 16; do for m in $modes; do echo "$p page$g $m $(for r in 1 2 3; do sed -n "s/^TIME .* median \([0-9.]*\) min.*/\1/p" $O/$p.$m.$g.$r; done | sort -n | tr "\n" " ") $(cmp -s $O/$p.a:off.$g.calls $O/$p.$m.$g.calls && echo same-bits || echo OTHER-BITS) $(grep -h ^LANES $O/$p.$m.$g.1)"; done; done; date
