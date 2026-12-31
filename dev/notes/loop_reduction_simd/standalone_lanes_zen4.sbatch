#!/bin/bash
#SBATCH --job-name=lsz --ntasks=1 --cpus-per-task=5 --mem=12G --time=00:40:00
#SBATCH --output=/globalscratch/ucl/cp3/omatt/loopsa/%x-%j.out
# The outputs of standalone_lanes.sbatch (built on manneback) on Zen 4 (lemaitre4), one core per process, the variants in turn; ggttg also with an AVX2 C++ side
module load GCC/13.3.0; G=/globalscratch/ucl/cp3/omatt/loopsa; J=$G/res/$SLURM_JOB_ID; T=${LOCALSCRATCH:-/tmp}/lsz-$SLURM_JOB_ID; mkdir -p $J $T; trap 'rm -rf $T' EXIT; cp -a $G/ship $T/; export OMP_NUM_THREADS=1 LD_LIBRARY_PATH=$T/ship/so:$LD_LIBRARY_PATH
c=($(python3 -c "import os; print(*sorted(os.sched_getaffinity(0)))")); echo "$(hostname) $(lscpu | grep 'Model name') threads per core $(lscpu | awk '/^Thread/{print $4}') cores ${c[@]} load $(cut -d' ' -f1 /proc/loadavg)"
one() { local core=$1 b=$2 p=$3; for r in 1 2 3; do for m in T:off B:off B:m4 B:m8; do v=${m%%:*}; k=off w=4; case $m in *m4) k=mass;; *m8) k=mass w=8;; esac
 cd $(ls -d $T/ship/$b/$p.$v/SubProcesses/P0*); export NINJARS_LANES=$k NINJARS_WIDTH=$w; mkdir -p $J/$b; f=$J/$b/$p.$v.${m#*:}
 [ $r = 1 ] && rm -f $T/ship/$b/$p.$v/lib/MadLoop5_resources/*Filter* && taskset -c $core ./check_sa.exe matrix --events $4 --energy-max 2000 --dump $f.bin > $f.txt 2>&1
 taskset -c $core ./check_sa.exe perf --energy-max 2000 --repeat 3 --events-per-call 1,2,4,8,32 > $f.$r 2>&1 || { echo "$b $p $m $r failed"; tail -2 $f.$r; }
done; done; for f in $J/$b/$p.*.bin; do cmp -s $J/$b/$p.T.off.bin $f && echo "$b $(basename $f) same bits" || echo "$b $(basename $f) OTHER BITS"; done; }
one ${c[0]} proto uu 20000 & one ${c[1]} proto ddg 10000 & one ${c[2]} proto ggttg 1000 & one ${c[3]} proto256 ggttg 1000 & wait; date
