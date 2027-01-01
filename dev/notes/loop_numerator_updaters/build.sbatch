#!/bin/bash
#SBATCH --job-name=lpb --partition=cp3 --constraint=CascadeLake --nodes=1 --ntasks=1 --cpus-per-task=12 --mem=32G --time=01:00:00
#SBATCH --output=/globalscratch/ucl/cp3/omatt/looppoly/jobs/%x-%j.out
# builds of the new kernels: <process>.F3 (the old one, as it is) with the sources of N (new) and N2 (new2), simd_512 and simd_256
source /globalscratch/ucl/cp3/omatt/vnr/src/env.sh; G=/globalscratch/ucl/cp3/omatt/loopsa; L=/globalscratch/ucl/cp3/omatt/looppoly; export OMP_NUM_THREADS=1 PYTHONPATH=; hostname; date
build() { local o=$1 p=$2 v=$3 s=$4 b=$5; local d=$L/$o/$p.$v n=$L/gen/$p.$s; rm -rf $d; mkdir -p $L/$o; cp -a $G/$o/$p.F3 $d
 for f in backend/common/LoopKernelPage.h backend/common/LoopPolynomial.h backend/common/LoopUmami.h src/LoopHelAmps_loop_sm.h; do cp $n/$f $d/$f; done; cp $n/SubProcesses/PMM_V/LoopRoutines*.cc $d/SubProcesses/PMM_V/; for x in LoopNumerator.h LoopUmami.cc; do cp $n/SubProcesses/P0*/$x $d/SubProcesses/P0*/; done
 cd $d/SubProcesses; find . .. -path '*build.*' -name '*Loop*.o' -delete; rm -f ../lib/*PMM_V*.so ../lib/*P0_*.so P0*/check_sa.exe; touch P0*/*.h P0*/*.cc PMM_V/*.cc ../backend/common/Loop*.h; make -j6 $b > $L/jobs/b.$o.$p.$v.log 2>&1; echo "$o $p $v rc=$? $(ls ../lib/*P0*.so | wc -l) $(date +%T)"; }
( for v in N:new N2:new2; do build proto ggttg ${v%:*} ${v#*:}; build proto uu ${v%:*} ${v#*:}; done ) & ( for v in N:new N2:new2; do build proto256 ggttg ${v%:*} ${v#*:} BACKEND=simd_256;  build proto ddg ${v%:*} ${v#*:}; done ) & wait; date
