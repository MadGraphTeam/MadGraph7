#!/bin/bash
#SBATCH --job-name=lpoly --partition=cp3 --constraint=CascadeLake --nodes=1 --ntasks=1 --cpus-per-task=12 --mem=16G --time=00:15:00
#SBATCH --output=/globalscratch/ucl/cp3/omatt/looppoly/jobs/%x-%j.out
source /globalscratch/ucl/cp3/omatt/vnr/src/env.sh; G=/globalscratch/ucl/cp3/omatt/loopsa; J=/globalscratch/ucl/cp3/omatt/looppoly/res/$SLURM_JOB_ID; T=${LOCALSCRATCH:-/tmp}/lpoly-$SLURM_JOB_ID; mkdir -p $J $T; trap 'rm -rf $T' EXIT; export OMP_NUM_THREADS=1
hostname; c=($(python3 -c "
import os
s={}
for i in sorted(os.sched_getaffinity(0)): s.setdefault(open('/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list'%i).read().strip(),i)
print(*s.values())")); i=0
for p in ggttg ddg uu; do for h in one sum; do cp -a $G/proto/$p.F3 $T/$p.$h; ( cd $T/$p.$h/SubProcesses/P0*
 case $p.$h in ggttg.one) n=3000;; ggttg.sum) n=1000;; ddg.one) n=100000;; ddg.sum) n=50000;; uu.*) n=150000;; esac
 o=""; [ $h = one ] && case $p in ggttg) o="--helicity 17";; ddg) o="--helicity ${HD:-5}";; uu) o="--helicity 0";; esac
 ./check_sa.exe matrix --events 1 > /dev/null 2>&1
 taskset -c ${c[i % ${#c[@]}]} perf record -q -m 32 -e cycles:u -F 999 -o $T/$p.$h.data ./check_sa.exe matrix --events $n --energy-max 2000 $o --events-per-call 8 > $J/$p.$h.out 2> $J/$p.$h.err; echo "$p $h rc=$?"
 perf report -i $T/$p.$h.data --no-children --stdio -F overhead,sample,dso,symbol 2>/dev/null | grep % > $J/$p.$h.all ) & i=$((i+1)); done; done; wait; date
