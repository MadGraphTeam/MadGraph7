#!/bin/bash
# standalone_lanes.sh <results>: times the outputs <process>.<T|A|B> of standalone_lanes.sbatch, one physical core per process, the variants in turn
# T: today's NinjaRS; A: with the lanes; B: the same with the whole bridge built for AVX2. off, m4, m8: no lanes, 4, 8 lanes
source /globalscratch/ucl/cp3/omatt/vnr/src/env.sh; J=$1; P=/globalscratch/ucl/cp3/omatt/loopsa/proto; mkdir -p $J; export OMP_NUM_THREADS=1 PYTHONPATH=
c=($(python3 -c "
import os
s={}
for i in sorted(os.sched_getaffinity(0)): s.setdefault(open('/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list'%i).read().strip(),i)
print(*s.values())")); echo "$(hostname) $(lscpu | grep 'Model name') physical cores ${c[@]} load $(cut -d' ' -f1 /proc/loadavg)"
one() { local core=$1 p=$2; for r in 1 2 3; do for m in T:off A:off A:m4 A:m8 B:off B:m4 B:m8; do v=${m%%:*}; k=off w=4; case $m in *m4) k=mass;; *m8) k=mass w=8;; esac
  cd $(ls -d $P/$p.$v/SubProcesses/P0*); export NINJARS_LANES=$k NINJARS_WIDTH=$w; f=$J/$p.$v.${m#*:}
  # (every variant makes its own helicity and loop filters, in its first call)
  [ $r = 1 ] && rm -f $P/$p.$v/lib/MadLoop5_resources/*Filter* && taskset -c $core ./check_sa.exe matrix --events $3 --energy-max 2000 --dump $f.bin > $f.txt 2>&1
  taskset -c $core ./check_sa.exe perf --energy-max 2000 --repeat 3 --events-per-call 1,2,4,8,32 > $f.$r 2>&1 || echo "$p $m $r failed"
done; done; for f in $J/$p.*.bin; do cmp -s $J/$p.T.off.bin $f && echo "$(basename $f) same bits" || echo "$(basename $f) OTHER BITS"; done; }
one ${c[0]} uu 20000 & one ${c[1]:-${c[0]}} ddg 10000 & one ${c[2]:-${c[0]}} ggttg 1000 & wait
