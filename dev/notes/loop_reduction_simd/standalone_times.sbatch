#!/bin/bash
#SBATCH --job-name=lsa --partition=cp3 --constraint=CascadeLake --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=24G --time=02:00:00
#SBATCH --output=/globalscratch/ucl/cp3/omatt/loopsa/jobs/%x-%j.out
# The C++ virtual of output standalone: NinjaRS of this tree, three processes, the tests, the timing.
# One binary per process; the reduction library is chosen in Cards/MadLoopParams.dat.
source /globalscratch/ucl/cp3/omatt/vnr/src/env.sh
G=/globalscratch/ucl/cp3/omatt/loopsa; J=$G/res/$SLURM_JOB_ID; mkdir -p $J
T=${LOCALSCRATCH:-/tmp}/lsa-$SLURM_JOB_ID; mkdir -p $T/mg $T/home/.mg5 $T/runs $T/target; trap 'rm -rf $T' EXIT
REAL_HOME=$(getent passwd $USER | cut -d: -f6); SIX=$(dirname $(ls -d $REAL_HOME/.local/lib/python3.12/site-packages/six.py /opt/sw/arch/easybuild/2024a/software/*/lib/python3.12/site-packages/six.py 2>/dev/null | head -1)); echo six in $SIX
export HOME=$T/home TMPDIR=$T PYTHONPATH= OMP_NUM_THREADS=1 CARGO_TARGET_DIR=$T/target
export RUSTUP_HOME=$D/rust/rustup CARGO_HOME=$D/rust/cargo PATH=$D/rust/cargo/bin:$PATH CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS=8
echo "$(hostname) $(date) $(lscpu | grep 'Model name') $(gcc --version | head -1)"
tar -xzf $G/mg2.tgz -C $T/mg; cd $T/mg; echo "unpacked $(date +%T)"
if [ ! -f $G/HEPTools/ninjars/lib/libninjars.a ]; then
python3 -c "
from madgraph.various import ninjars_install
print(ninjars_install.install('$T/mg', '$G/HEPTools', jobs=8))" > $J/ninjars.log 2>&1; echo "ninjars rc=$? $(date +%T)"; fi
[ -f $G/HEPTools/ninjars/lib/libninjars.a ] || { tail -30 $J/ninjars.log; exit 1; }
printf '\nninja = %s/lib\ncollier = %s/lib\nninjars = %s/HEPTools/ninjars/lib\nautomatic_html_opening = False\nauto_update = 0\n' $H $H $G >> input/mg7_configuration.txt
gen() { printf 'import model loop_sm\ngenerate %s\noutput standalone %s/runs/%s -f\n' "$2" $T $1 > $J/$1.cmd; python3 bin/madgraph $J/$1.cmd > $J/$1.log 2>&1; }
gen uu "u u~ > t t~ [virt=QCD]"   # alone: it compiles CutTools
gen ddg "d d~ > e+ e- g [virt=QCD]" & gen ggttg "g g > t t~ g [virt=QCD]" & wait
for p in uu ddg ggttg; do (cd $T/runs/$p/SubProcesses && make -j8 > $J/${p}_make.log 2>&1; echo "$p make rc=$? backend $(cat P0*/.resolved-backend) card $(grep -A1 '^#MLReductionLib' ../Cards/MadLoopParams.dat | tail -1) $(date +%T)"); done
echo "== timing, one thread on one core"
CORE=$(python3 -c "import os; print(min(os.sched_getaffinity(0)))")
for p in uu ddg ggttg; do for lib in '6|7|1' '8|6|7|1'; do
  n=$(echo $lib | cut -c1); C=$T/runs/$p/Cards/MadLoopParams.dat
  python3 -c "
import re,sys
f,v=sys.argv[1:]; s=open(f).read(); s,n=re.subn(r'(#MLReductionLib\s*\n)[^\n]*',lambda m:m.group(1)+v,s); assert n==1; open(f,'w').write(s)" $C "$lib"
  rm -f $T/runs/$p/lib/MadLoop5_resources/*Filter*
  (cd $T/runs/$p/SubProcesses/P0*; echo "load $(cut -d' ' -f1 /proc/loadavg)"; taskset -c $CORE ./check_sa.exe perf --energy-max 2000 --repeat 5 > $J/time_${p}_lib$n.txt 2>&1; echo "$p lib $n rc=$? $(date +%T)"
   ./check_sa.exe matrix --events 200 --energy-max 2000 --dump $J/$p.$n.bin > $J/${p}_lib$n.txt 2>&1)
done; done
echo "== tests"; cd $T/mg; export PYTHONPATH=$SIX LD_LIBRARY_PATH=$H/lib:$LD_LIBRARY_PATH
python3 tests/test_manager.py tests.unit_tests.loop.test_loop_standalone_output -t0 > $J/unit.log 2>&1; grep -a '^Ran\|^OK\|^FAILED\|Error' $J/unit.log
timeout 2400 python3 tests/test_manager.py test_standalone_cpp_virtual -pA -t0 > $J/acc.log 2>&1; grep -a '^Ran\|^OK\|^FAILED\|Error' $J/acc.log
date
