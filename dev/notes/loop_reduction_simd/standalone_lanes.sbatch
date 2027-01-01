#!/bin/bash
#SBATCH --job-name=lsp --partition=cp3 --constraint=CascadeLake --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=24G --time=01:00:00
#SBATCH --output=/globalscratch/ucl/cp3/omatt/loopsa/jobs/%x-%j.out
# The SIMD prototype of NinjaRS (lanes.patch, built by build.sbatch as nrsA and nrsB) in the standalone C++ virtual:
# standalone_times.sbatch must have installed today's NinjaRS. Outputs and libraries go to $G/proto; then standalone_lanes.sh times them.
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
gen() { printf 'import model loop_sm\ngenerate %s\noutput standalone %s/proto/%s.T -f\n' "$2" $G $1 > $J/$1.cmd; python3 bin/madgraph $J/$1.cmd > $J/$1.log 2>&1; }
P=$G/proto; mkdir -p $P; L=/globalscratch/ucl/cp3/omatt/looplanes
gen uu "u u~ > t t~ [virt=QCD]"   # alone: it compiles CutTools
gen ddg "d d~ > e+ e- g [virt=QCD]" & gen ggttg "g g > t t~ g [virt=QCD]" & wait
for p in uu ddg ggttg; do (cd $P/$p.T/SubProcesses && make -j8 > $J/$p.T_make.log 2>&1; echo "$p.T make rc=$? $(date +%T)"
  # (NinjaRS is in the library of PMM_V alone)
  for v in A B; do cp -a $P/$p.T $P/$p.$v; cd $P/$p.$v/SubProcesses; sed -i "s#$G/HEPTools/\(ninjars/\)\?lib#$L/nrs$v/lib#g" PMM_V/LoopBuild.mk; rm -f ../lib/*PMM_V*.so; make -j8 > $J/$p.${v}_make.log 2>&1
  echo "$p.$v make rc=$? $(grep -c nrs$v/lib PMM_V/LoopBuild.mk) lanes: $(grep -c NINJARS_LANES ../lib/*PMM_V*_d.so) $(date +%T)"; done); done
bash $G/standalone_lanes.sh $J
date
