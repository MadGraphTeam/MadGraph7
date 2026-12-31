#!/bin/bash
# hard.sh <name>: the lane modes on the unstable events (stability test failed in the run), against today-s code: bits, statuses
source /globalscratch/ucl/cp3/omatt/vnr/src/env.sh; L=/globalscratch/ucl/cp3/omatt/looplanes; cd $L; export PYTHONPATH= LD_LIBRARY_PATH=$V/lib:$LD_LIBRARY_PATH OMP_NUM_THREADS=1
O=$L/res/$1; mkdir -p $O; hostname; date; lscpu | grep "Model name"
c=($(python3 -c "import os;print(*sorted(os.sched_getaffinity(0)))"))
modes="a:off A:off A:mass4 B:off B:mass4"; grep -q avx512dq /proc/cpuinfo && modes="$modes A:mass8 B:mass8"
one() { local p=$1 core=$2 g=$3 F=$(find $V/rec/$1 -name "*.ev" -size +0 | sort); for m in $modes; do
  R=replay_${m%%:*} w=4 k=off; case $m in *mass4) k=mass;; *mass8) k=mass w=8;; esac
  NINJARS_LANES=$k NINJARS_WIDTH=$w taskset -c $core ./$R ninjars $F --repeat 1 --page $g --direction --calls $O/$p.$m.$g.calls --out $O/$p.$m.$g.out > $O/$p.$m.$g.log 2>&1 || echo "$p $m $g failed"
done; }
i=0; for p in ttghard ttgghard; do for g in 1 4 16; do one $p ${c[i]} $g & i=$((i+1)); done; done; wait
for p in ttghard ttgghard; do for g in 1 4 16; do for m in $modes; do echo "$p page$g $m $(cmp -s $O/$p.a:off.$g.calls $O/$p.$m.$g.calls && echo same-bits || echo OTHER-BITS) $(cmp -s $O/$p.a:off.$g.out $O/$p.$m.$g.out && echo same-events || echo OTHER-EVENTS) $(wc -l < $O/$p.$m.$g.out) lines; $(grep -h ^LANES $O/$p.$m.$g.log)"; done; done; done
grep -hE "against the run|unstable|status" $O/tt*.a:off.1.log | head -20; date
