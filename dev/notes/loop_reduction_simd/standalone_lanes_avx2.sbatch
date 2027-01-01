#!/bin/bash
#SBATCH --job-name=ls256 --partition=cp3 --constraint=CascadeLake --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=16G --time=00:20:00
#SBATCH --output=/globalscratch/ucl/cp3/omatt/loopsa/jobs/%x-%j.out
# The outputs of standalone_lanes.sbatch built with an AVX2 C++ side
source /globalscratch/ucl/cp3/omatt/vnr/src/env.sh; G=/globalscratch/ucl/cp3/omatt/loopsa; rm -rf $G/proto256; mkdir -p $G/proto256; hostname
T=${LOCALSCRATCH:-/tmp}/ls256-$SLURM_JOB_ID; mkdir -p $T; trap "rm -rf $T" EXIT; tar -xzf $G/mg2.tgz -C $T vendor/CutTools; (cd $T/vendor/CutTools; make > $G/proto256/ct.log 2>&1); cp $T/vendor/CutTools/includects/{libcts.a,mpmodule.mod} $G/proto256/; ls -la $G/proto256
for v in T B; do cp -a $G/proto/ggttg.$v $G/proto256/; rm $G/proto256/ggttg.$v/lib/{libcts.a,mpmodule.mod}; cp $G/proto256/{libcts.a,mpmodule.mod} $G/proto256/ggttg.$v/lib/; (cd $G/proto256/ggttg.$v/SubProcesses; make -j8 BACKEND=simd_256 > $G/proto256/ggttg.$v.log 2>&1; echo "$v rc=$? $(ls ../lib/*256*.so | wc -l)"; tail -2 $G/proto256/ggttg.$v.log | cut -c1-300; ldd P0*/check_sa.exe | grep -o "libmadmatrix.*so "); done
ls $G/proto256/ggttg.*/lib/libmadmatrix_loop_sm_P0*256_d.so && date
