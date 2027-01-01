#!/bin/bash
#SBATCH --job-name=lpv --partition=cp3 --constraint=CascadeLake --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=12G --time=00:15:00
#SBATCH --output=/globalscratch/ucl/cp3/omatt/looppoly/jobs/%x-%j.out
source /globalscratch/ucl/cp3/omatt/vnr/src/env.sh; L=/globalscratch/ucl/cp3/omatt/looppoly; O=$L/gen/ggttg.new2; cd $L/gen/v; hostname; lscpu | grep "Model name"; export OMP_NUM_THREADS=1
I="-I. -I$O/src -I$O/backend/simd -I$O/backend/common"; D="-std=c++20 -O3 -ffast-math -DMADMATRIX_FPTYPE_DOUBLE -DMADMATRIX_FPTYPE2_DOUBLE"
g++ $D -march=skylake-avx512 -mprefer-vector-width=512 -DMADMATRIX_PVW512 $I vbench.cc -o v512 2> e512 & g++ $D -march=haswell $I vbench.cc -o v256 2> e256 & wait; grep error e512 e256 | head
c=$(python3 -c "import os;print(min(os.sched_getaffinity(0)))"); for b in v512 v256; do echo "- $b"; taskset -c $c ./$b; done; date
