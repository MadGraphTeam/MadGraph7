#!/bin/bash
# hits.sh: the algebra apart from the scalar integrals. "hit": single events repeated with their masters in the cache, mean of 8 events; "miss": all masters computed
source /globalscratch/ucl/cp3/omatt/vnr/src/env.sh; L=/globalscratch/ucl/cp3/omatt/looplanes; cd $L; export PYTHONPATH= LD_LIBRARY_PATH=$V/lib:$LD_LIBRARY_PATH OMP_NUM_THREADS=1
c=($(python3 -c "
import os
s={}
for i in sorted(os.sched_getaffinity(0)): s.setdefault(open('/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list'%i).read().strip(),i)
print(*s.values())")); echo "$(hostname) $(lscpu | grep 'Model name') cores ${c[@]}"
O=$L/res/hits_$SLURM_JOB_ID; mkdir -p $O; us() { sed -n 's/^TIME .* median \([0-9.]*\) min.*/\1/p'; }
one() { local p=$1 core=$2 many=$3 r1=$4 rm=$5 F=$(ls -S $V/rec_t/$1/*.ev | head -1); for m in off mass; do export NINJARS_LANES=$m NINJARS_WIDTH=4
  miss=$(taskset -c $core ./replay_k ninjars $F --no-hard --events $many --repeat $rm --page 1 --direction | us)
  hit=$(for e in 0 1 2 3 4 5 6 7; do taskset -c $core ./replay_k ninjars $F --no-hard --first $e --events 1 --repeat $r1 --page 1 --direction --keep | us; done | python3 -c "import sys;v=[float(x) for x in sys.stdin];print('%.3f (%.3f to %.3f, %d events)'%(sum(v)/len(v),min(v),max(v),len(v)))")
  echo "$p $m computed $miss found $hit us/integral"; done > $O/$p.txt; }
one tt ${c[0]} 1504 3000 9 & one ttg ${c[1]} 128 200 9 & one ttgg ${c[2]} 16 12 3 & wait; cat $O/*.txt
