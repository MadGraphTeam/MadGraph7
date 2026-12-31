#!/bin/bash
#SBATCH --job-name=ll-b2 --partition=cp3 --constraint=CascadeLake --nodes=1 --ntasks=1 --cpus-per-task=12 --mem=24G --time=01:00:00
#SBATCH --output=/globalscratch/ucl/cp3/omatt/looplanes/jobs/%x-%j.out
# build2.sbatch <A|B> <install|test>: A the sources as they are in ninjars2/, B the same with the whole bridge built for AVX2
source /globalscratch/ucl/cp3/omatt/vnr/src/env.sh; L=/globalscratch/ucl/cp3/omatt/looplanes; cd $L; hostname; date
export RUSTUP_HOME=$D/rust/rustup CARGO_HOME=$D/rust/cargo PATH=$D/rust/cargo/bin:$PATH CARGO_NET_OFFLINE=true PYTHONPATH= CARGO_BUILD_JOBS=12 OMP_NUM_THREADS=12
t=$1$2; S=/scratch/omatt-ll-$SLURM_JOB_ID; [ -w /scratch ] || S=/tmp/omatt-ll-$SLURM_JOB_ID; mkdir -p $S; trap "rm -rf $S" EXIT; cp -r $L/ninjars2 $S/ninjars; export CARGO_TARGET_DIR=$S/target; [ $1 = B ] && export RUSTFLAGS="-C target-feature=+avx2"
cd $S/ninjars
if [ $2 = test ]; then cargo test --release --lib > $L/test.$1.log 2>&1; echo "tests $1 rc=$?"; grep '^test result\|FAILED\|panicked\|^error' $L/test.$1.log; date; exit; fi
make install PREFIX=$L/nrs$1 PYTHON=python3 > $L/make.$1.log 2>&1; rc=$?; echo "bridge $1 rc=$rc"; [ $rc = 0 ] || { grep -A12 '^error' $L/make.$1.log | head -80; exit 1; }
cd $L; H=$(readlink -f $V/W/mg/HEPTools); N=$H/ninja/lib; n=$L/nrs$1; eval "set -- $(cat $n/lib/ninjars-link-before.txt) $1"; w=${@: -1}; set -- "${@:1:$#-1}"
g++ -std=gnu++17 -O2 -g -fno-rtti -fcx-fortran-rules -I$H/ninja/include replay.cc -o replay_$w -rdynamic "$@" -L$N -Wl,-rpath,$N -lninja -L$n/lib -lninjars $(cat $n/lib/ninjars-native-libs.txt) -lgfortran -lquadmath -ldl; echo "replay_$w rc=$?"; date
