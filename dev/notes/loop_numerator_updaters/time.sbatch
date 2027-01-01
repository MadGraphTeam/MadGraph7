#!/bin/bash
#SBATCH --job-name=lpt --partition=cp3 --constraint=CascadeLake --nodes=1 --ntasks=1 --cpus-per-task=10 --mem=16G --time=00:40:00
#SBATCH --output=/globalscratch/ucl/cp3/omatt/looppoly/jobs/%x-%j.out
# time.sbatch: the standalone C++ virtual before (F3) and after (N, N2); one physical core per process, the variants in turn
source /globalscratch/ucl/cp3/omatt/vnr/src/env.sh; G=/globalscratch/ucl/cp3/omatt/loopsa; L=/globalscratch/ucl/cp3/omatt/looppoly; J=$L/res/$SLURM_JOB_ID; mkdir -p $J; export OMP_NUM_THREADS=1 PYTHONPATH=
c=($(python3 -c "
import os
s={}
for i in sorted(os.sched_getaffinity(0)): s.setdefault(open('/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list'%i).read().strip(),i)
print(*s.values())")); echo "$(hostname) $(lscpu | grep 'Model name') cores ${c[@]} load $(cut -d' ' -f1 /proc/loadavg)"
one() { local core=$1 b=$2 p=$3; mkdir -p $J/$b; for r in 1 2 3; do for v in F3 N N2; do [ $v = F3 ] && R=$G || R=$L; cd $(ls -d $R/$b/$p.$v/SubProcesses/P0*); f=$J/$b/$p.$v.off
 [ $r = 1 ] && rm -f $R/$b/$p.$v/lib/MadLoop5_resources/*Filter* && taskset -c $core ./check_sa.exe matrix --events $4 --energy-max 2000 --dump $f.bin > $f.txt 2>&1
 taskset -c $core ./check_sa.exe perf --energy-max 2000 --repeat 3 --events-per-call 1,8,32 > $f.$r 2>&1 || echo "$b $p $v $r failed"
done; done; }
one ${c[0]} proto uu 20000 & one ${c[1]} proto ddg 10000 & one ${c[2]} proto ggttg 1000 & one ${c[3]} proto256 ggttg 1000 & wait
sed "s/^V=.*/V=['F3.off','N.off','N2.off']/; s/T\.off/F3.off/g; s/(1,2,4,8,32)/(1,8,32)/" $G/table.py > $J/table.py; for b in proto proto256; do echo "#### $b"; python3 $J/table.py $J/$b; done; ls -la $J/proto/*.bin; date
