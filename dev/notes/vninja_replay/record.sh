#!/bin/bash
# Record the loop integrals of real fixed-order runs of g g > t t~ + n jets.
#
# 1. An NLO output with --me_exporter=mg7, compiled and run once at fixed order (launch NLO), so that the channel directories
#    SubProcesses/P0_*/all_G*_* exist with their grids and input_app.txt.
# 2. Work on a copy of it. patch_output.py <copy>/backend/common; in SubProcesses/PMM_*_V of the wanted virtual (its name is
#    library_process_id in P0_*/nlo_virtual_manifest.json): make BACKEND=<as built> FPTYPE=d NLO_REAL_STRICT=1
# 3. In every MadLoopParams.dat of the copy, SubProcesses/ included: MLReductionLib 6|7|1 (Ninja first, not NinjaRS).
# 4. record.sh <copy>/SubProcesses/P0_gg_ttxg <directory for the .ev files>: runs each channel again, in a copy of its
#    directory, all at the same time.
#
# From the environment (vt_record.h): VT_EVERY, VT_MAX, VT_HARD, VT_HARDMAX, VT_REF. Used in the note:
#   tt~     VT_EVERY=2 VT_MAX=300 VT_HARD=1e-5     tt~g    VT_EVERY=8 VT_MAX=340 VT_HARD=1e-5
#   tt~gg   VT_EVERY=2 VT_MAX=15 VT_HARD=1e-4, set for a whole `launch NLO -f -x` instead of this script
#   only the least accurate events: VT_EVERY=1 VT_MAX=0 VT_HARD=1e-8 (tt~g), 1e-6 (tt~gg)
set -e
export VT_REF=${VT_REF:-1} OMP_NUM_THREADS=1; mkdir -p "$2"; export VT_DIR=$(cd "$2"; pwd -P); cd "$1"
for g in all_G*_*; do
  r=rec_$g; rm -rf $r; cp -a $g $r
  ( cd $r; rm -f log*.txt res*.dat results.dat; ../madevent_mintFO < input_app.txt > log.txt 2>&1; echo "$r rc=$?" ) &
done
wait; du -sh $VT_DIR
