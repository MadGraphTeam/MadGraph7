#!/bin/bash
# perf.sh: where the reduction spends its time, today's code and the lanes, t t~ g and t t~ (pages of 8 events)
source /globalscratch/ucl/cp3/omatt/vnr/src/env.sh; L=/globalscratch/ucl/cp3/omatt/looplanes; cd $L; export PYTHONPATH= LD_LIBRARY_PATH=$V/lib:$LD_LIBRARY_PATH OMP_NUM_THREADS=1
c=($(python3 -c "
import os
s={}
for i in sorted(os.sched_getaffinity(0)): s.setdefault(open('/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list'%i).read().strip(),i)
print(*s.values())")); echo "$(hostname) $(lscpu | grep 'Model name') cores ${c[@]}"
O=$L/res/perf_$SLURM_JOB_ID; mkdir -p $O; i=0
R=${1:-replay_k}; for q in "tt 1504 20" "ttg 128 20"; do set -- $q; for m in off mass; do ( F=$(ls -S $V/rec_t/$1/*.ev | head -1); export NINJARS_LANES=$m NINJARS_WIDTH=4
  taskset -c ${c[i]} perf record -q -m 32 -e cycles:u -F 1500 -o $O/$1.$m.data ./$R ninjars $F --no-hard --events $2 --repeat $3 --page 8 --direction > $O/$1.$m.log 2>&1
  perf report -i $O/$1.$m.data --no-children --stdio --percent-limit 0.6 -F overhead,symbol 2>/dev/null | grep -v '^#' | grep . | cut -c1-190 > $O/$1.$m.txt; perf report -i $O/$1.$m.data --no-children --stdio -F overhead,symbol 2>/dev/null | grep % > $O/$1.$m.all ) & i=$((i+1)); done; done; wait
for f in $O/*.txt; do echo "== $(basename $f) $(grep -ho 'median [0-9.]*' ${f%.txt}.log | head -1)"; head -36 $f; done
