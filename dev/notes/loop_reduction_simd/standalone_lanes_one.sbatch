#!/bin/bash
#SBATCH --partition=cp3 --nodes=1 --ntasks=1 --cpus-per-task=1 --mem=5G --time=00:40:00
#SBATCH --output=/globalscratch/ucl/cp3/omatt/loopsa/jobs/%x-%j.out
# lanes_one.sbatch <process> <events> <outputs>: one process of standalone_lanes.sbatch on one core (its sibling thread may be busy)
source /globalscratch/ucl/cp3/omatt/vnr/src/env.sh; G=/globalscratch/ucl/cp3/omatt/loopsa; p=$1; J=$G/res/one_$SLURM_JOB_ID; T=${LOCALSCRATCH:-/tmp}/lso-$SLURM_JOB_ID; mkdir -p $J $T; trap 'rm -rf $T' EXIT; export OMP_NUM_THREADS=1
echo "$(hostname) $(lscpu | grep 'Model name') $p $3 load $(cut -d' ' -f1 /proc/loadavg)"
M="B:off B:m4 B:m8"; [ $3 = proto256 ] && M="B:off B:m4"; cp -a $G/$3/$p.B $T/ || exit 1; [ -d $G/$3/$p.T ] && cp -a $G/$3/$p.T $T/ && M="T:off $M"
for r in 1 2 3; do for m in $M; do v=${m%%:*}; k=off w=4; case $m in *m4) k=mass;; *m8) k=mass w=8;; esac
 cd $(ls -d $T/$p.$v/SubProcesses/P0*); export NINJARS_LANES=$k NINJARS_WIDTH=$w; f=$J/$p.$v.${m#*:}
 [ $r = 1 ] && rm -f $T/$p.$v/lib/MadLoop5_resources/*Filter* && ./check_sa.exe matrix --events $2 --energy-max 2000 --dump $f.bin > $f.txt 2>&1
 ./check_sa.exe perf --energy-max 2000 --repeat 3 --events-per-call 1,2,4,8,32 > $f.$r 2>&1 || echo "$m $r failed"
done; done
for f in $J/*.bin; do cmp -s $J/$p.B.off.bin $f && echo "$(basename $f) same bits" || echo "$(basename $f) OTHER BITS"; done; date
