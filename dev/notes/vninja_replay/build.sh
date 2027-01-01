#!/bin/bash
# Build the libraries and the replay programs of the comparison (x86-64 Linux, GCC, and Rust for the variant of the bridge).
#
# MG7=<this repository at 1fc710ccda, which ninjars_variants.patch is for> HEPTOOLS=<HEPTools with ninja 1.2.1, its quadninja, and oneloop> NINJARS=<prefix of the installed
# vendor/ninjars> WORK=<new directory> build.sh
#
# HEPTOOLS and NINJARS are only read; what WORK already has of vNinja is kept.
# Result: $WORK/replay_installed (Ninja and NINJARS), $WORK/replay_variant (Ninja and the bridge with ninjars_variants.patch),
# $WORK/vninja/vninja/libvninja_{avx2,512y,512z}.so, $WORK/vninja_timed/vninja/..._tm.so.
set -e -o pipefail
here=$(cd "$(dirname "$0")"; pwd -P); : ${MG7:?} ${HEPTOOLS:?} ${NINJARS:?} ${WORK:?}; J=${J:-8}
mkdir -p $WORK; cd $WORK; WORK=$PWD

# vNinja, in its own directory; its script wants a directory that contains HEPTools
[ -d vninja ] || git clone -q --depth 1 -b valassi_vninja_for_ninja1.2.1_vfold7on20261208 https://github.com/valassi/ninja vninja
mkdir -p mg; ln -sfn $HEPTOOLS mg/HEPTools
if [ ! -f ninja_build/install/include/ninja/ninja_config.h ]; then
  # Ninja's Makefile misses a dependency of the quadninja module: a parallel make can stop there, a second one goes on
  MAKEFLAGS=-j$J vninja/vninja/buildNinja.sh $WORK/mg $WORK/ninja_build ||
    ( cd ninja_build/Ninja; make -j1 > ../make2.log 2>&1; make install > ../install.log 2>&1 )
fi
cmp $HEPTOOLS/ninja/include/ninja/ninja_config.h ninja_build/install/include/ninja/ninja_config.h
if [ ! -f vninja_timed/vninja/libvninja_512z_tm.so ]; then
# a copy with a clock around the master integrals (vninja_master_ticks)
rm -rf vninja_timed; cp -a vninja vninja_timed
python3 - vninja_timed/vninja/vninja_batch.cc <<'PY'
import sys
t = open(sys.argv[1]).read()
body = '      for( int i = 0; i < W; i++ )\n'
print('timed methods:', t.count('    {\n' + body))
t = t.replace('    {\n' + body, '    {\n      MasterTimer timer;\n' + body)
old = 'namespace\n{\n  using vninja::Complex;'
assert t.count(old) == 1
t = t.replace(old, '''#include <x86intrin.h>
static unsigned long long master_ticks = 0;
extern "C" unsigned long long vninja_master_ticks() { const auto t = master_ticks; master_ticks = 0; return t; }
namespace
{
  struct MasterTimer { unsigned long long t0 = __rdtsc(); ~MasterTimer() { master_ticks += __rdtsc() - t0; } };
  using vninja::Complex;''')
open(sys.argv[1], 'w').write(t)
PY
for b in avx2 512y 512z; do
  make -C vninja/vninja vninja NINJA_BUILD=$WORK/ninja_build VNINJA_BACKEND=$b > vninja_$b.log 2>&1
  make -C vninja_timed/vninja vninja NINJA_BUILD=$WORK/ninja_build VNINJA_BACKEND=$b VNINJA_TAG=${b}_tm > vninja_${b}_tm.log 2>&1
done
fi

# the variant of the bridge, from a copy of vendor/ninjars
rm -rf variant; mkdir -p variant/vendor; cp -a $MG7/vendor/ninjars variant/vendor/
( cd variant; patch -p1 < $here/ninjars_variants.patch; cd vendor/ninjars; make install PREFIX=$WORK/variant/install > $WORK/variant.log 2>&1 )

# the replay programs: Ninja shared, so that vNinja finds it, and NinjaRS as the C++ virtual links it
replay() {
  local n=$1 l=$HEPTOOLS/ninja/lib; eval "set -- $(cat $n/lib/ninjars-link-before.txt)"
  g++ -DNINJARS_ABI=$(sed -n 's/^#define NINJARS_ABI_VERSION //p' $n/include/ninjars.h) -std=gnu++17 -O2 -g -fno-rtti -fcx-fortran-rules -I$HEPTOOLS/ninja/include $here/replay.cc -o $out -rdynamic "$@" -L$l \
    -Wl,-rpath,$l -lninja -L$n/lib -lninjars $(cat $n/lib/ninjars-native-libs.txt) -lgfortran -lquadmath -ldl
}
out=replay_installed replay $NINJARS; out=replay_variant replay $WORK/variant/install
ls -la replay_* vninja*/vninja/libvninja_*.so
