#!/bin/bash
#SBATCH --job-name=lsw --partition=cp3 --constraint=CascadeLake --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=16G --time=00:25:00
#SBATCH --output=/globalscratch/ucl/cp3/omatt/loopsa/jobs/%x-%j.out
source /globalscratch/ucl/cp3/omatt/vnr/src/env.sh; G=/globalscratch/ucl/cp3/omatt/loopsa; L=/globalscratch/ucl/cp3/omatt/looplanes; J=$G/res/$SLURM_JOB_ID; T=${LOCALSCRATCH:-/tmp}/lsw-$SLURM_JOB_ID; mkdir -p $J $T; trap 'rm -rf $T' EXIT; export OMP_NUM_THREADS=1
hostname; c=($(python3 -c "
import os
s={}
for i in sorted(os.sched_getaffinity(0)): s.setdefault(open('/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list'%i).read().strip(),i)
print(*s.values())")); echo cores ${c[@]}
cp -a $G/proto/ggttg.B $T/s512; cp -a $G/proto/ggttg.B $T/s256; (cd $T/s256/SubProcesses; rm -rf ../lib/*.so P0*/build.* P0*/check_sa.exe PMM_V/build.* ../src/build.*; make -j8 BACKEND=simd_256 > $J/make256.log 2>&1; echo "make 256 rc=$?"; ls ../lib/*.so | grep -c 256)
for w in s512 s256; do cd $T/$w/SubProcesses/P0*; rm -f ../../lib/MadLoop5_resources/*Filter*; ./check_sa.exe matrix --events 1 > /dev/null 2>&1; done
E=cycles:u,instructions:u,ref-cycles:u,task-clock,L1-dcache-load-misses:u,l2_rqsts.miss:u,core_power.lvl0_turbo_license,core_power.lvl1_turbo_license,core_power.lvl2_turbo_license
F=$(ls /globalscratch/ucl/cp3/omatt/vnr/rec_t/ttg/*.ev 2>/dev/null || ls $V/rec_t/ttg/*.ev); export LD_LIBRARY_PATH=$V/lib:$LD_LIBRARY_PATH NINJARS_WIDTH=4
one() { for r in 1 2 3; do for m in off mass; do export NINJARS_LANES=$m; case $2 in
  s*) cd $T/$2/SubProcesses/P0*; taskset -c $1 perf stat -x, -e $E -o $J/$2.$m.$r.st ./check_sa.exe perf --energy-max 2000 --repeat 3 --events-per-call 1,8 --helicity 17 > $J/$2.$m.$r 2>&1;;
  *) cd $L; taskset -c $1 perf stat -x, -e $E -o $J/$2.$m.$r.st ./replay_B ninjars $F --no-hard --events 128 --repeat 20 --page 8 --direction > $J/$2.$m.$r 2>&1;; esac; done; done; }
one ${c[0]} s512 & one ${c[1]} s256 & one ${c[2]} replay & wait
for f in $J/s*.[123]; do echo "$(basename $f) $(grep -A8 '^Helicity' $f | grep '^ *[18] ' | awk '{printf "%s: total %s kernel %s reduction %s glue %s | ",$1,$3,$4,$5,$7}')"; done; grep -h -o "median [0-9.]* min" $J/replay.*.[123]; for f in $J/*.1.st; do echo "$(basename $f) $(grep , $f | awk -F, '{printf "%s=%s ",$3,$1}')"; done; date
