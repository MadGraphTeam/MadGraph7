#!/bin/bash
#SBATCH --job-name=lpbench --partition=cp3 --constraint=CascadeLake --nodes=1 --ntasks=1 --cpus-per-task=6 --mem=12G --time=00:15:00
#SBATCH --output=/globalscratch/ucl/cp3/omatt/looppoly/jobs/%x-%j.out
source /globalscratch/ucl/cp3/omatt/vnr/src/env.sh; L=/globalscratch/ucl/cp3/omatt/looppoly; O=/globalscratch/ucl/cp3/omatt/loopsa/proto/ggttg.F3; T=${LOCALSCRATCH:-/tmp}/lpb-$SLURM_JOB_ID; mkdir -p $T; trap 'rm -rf $T' EXIT; export OMP_NUM_THREADS=1; cd $T; hostname; lscpu | grep "Model name"
H=$O/src/LoopHelAmps_loop_sm.h
# the generated routine and its updater, as they are
awk '/FFV1L2_1: |The coefficients of the loop line/{buf=""} {buf=buf $0 "\n"} /^  }$/{ if (buf ~ /\n  FFV1L2_1\(/ || buf ~ /\n  FFV1L2_1_UPDATE\(/) printf "%s", buf; buf=""}' $H > cur.inc; grep -c . cur.inc
I="-I$T -I$O/src -I$O/backend/simd -I$O/backend/common -I$O/SubProcesses/P0_gg_ttxg -I$O/SubProcesses"
D="-std=c++20 -O3 -ffast-math -DMADMATRIX_FPTYPE_DOUBLE -DMADMATRIX_FPTYPE2_DOUBLE"
g++ $D -march=skylake-avx512 -mprefer-vector-width=512 -DMADMATRIX_PVW512 $I $L/bench.cc -o b512 2> e512 & g++ $D -march=haswell $I $L/bench.cc -o b256 2> e256 & wait; head -20 e512 e256 | cut -c1-300
c=$(python3 -c "import os;print(min(os.sched_getaffinity(0)))"); for r in 1 2; do for b in b512 b256; do echo "- $b"; taskset -c $c ./$b; done; done
# d d~ > e+ e- g: the failure of the profiling job
for f in keep remove; do cp -a $O/../ddg.F3 ddg.$f; ls ddg.$f/lib/MadLoop5_resources | grep -i filter; [ $f = remove ] && rm -f ddg.$f/lib/MadLoop5_resources/*Filter*; ( cd ddg.$f/SubProcesses/P0*; for a in "--events 1" "--events 3" "--events 3 --helicity 5" "--events 200 --energy-max 2000 --events-per-call 8"; do echo "$f [$a]: $(./check_sa.exe matrix $a 2>&1 | grep -i -E 'error' | head -2) rc=${PIPESTATUS[0]}"; done ); done
