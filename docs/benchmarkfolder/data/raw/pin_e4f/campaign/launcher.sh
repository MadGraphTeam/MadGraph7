#!/usr/bin/env bash
# The v16all campaign of the report on the TIRust pin e4f03f1 (the repository's
# HEPTools/tirust, installed 2026-12-08), onia_loop at 16d04046cc, 2027-01-01 (from 18:10 UTC
# on at e88930756f, docs only; the records of the first run, 2026-12-09 at ed74bfada9, are lost).
# Same cases, points and settings as docs/benchmarkfolder/data/raw/pin6ba/campaign/campaign.sh,
# plus the 2.5.5 points with b, t at 1e4 GeV and etab_ps_mt of data/raw/v16all.
# Differences in how it runs (no value depends on them): jobs go through limrun.py
# (make -j 2, run_points timeouts raised to >= 6 h) in a pool of MAXJ jobs; the
# validation timeout is 1800 s instead of 120 s; the validation runs 2 cases at a time.
# Records: $W/*.json and $W/results/*.json; logs: $W/logs/; summary: $W/summary.log
# (last line 'done'); comparison: $W/compare.txt (compare_v16.py).
W=/shared/external/madloop_onia/campaigns/pin_e4f03f1/v16pin
R=/shared/external/madloop_onia/madgraph7_madloop_onia
RS=$R/docs/benchmarkfolder/research
PY=/nix/store/ipk4g8bf14qp43rp28q8qxsx1shsyqz4-python3-3.13.18-env/bin/python3
# psi_chic.py and qp_floor.py import psi_chic_ref.py, which needs mpmath (not in PY)
PYM=/nix/store/l1i54q5603s5sqwzp876cs7iwdav9ba8-python3-3.13.15-env/bin/python3
cd $R && source tools/tirust_env.sh > /dev/null 2>&1
export MAKEFLAGS="SHELL=$(command -v bash)"
export ML_MAKE_JOBS=${ML_MAKE_JOBS:-2} ML_MIN_TIMEOUT=${ML_MIN_TIMEOUT:-21600}
LIB=$R/HEPTools/tirust/lib
LBL='e4f03f1 (onia_loop pin)'
MAXJ=${MAXJ:-5}
L="$PY $W/limrun.py"
LM="$PYM $W/limrun.py"
SUM=${SUM:-$W/summary.log}
ONLY=${ONLY:-}   # e.g. ONLY='pw_aa_chic0' for a smoke test: run only the jobs named here
cd $W && mkdir -p pw psi qpf ee bc pol logs results mg255
log() { echo "$(date -u +%FT%TZ) $*" >> $SUM; }
run() {
  local name=$1; shift
  if [ -n "$ONLY" ] && [[ " $ONLY " != *" $name "* ]]; then return; fi
  while [ "$(jobs -rp | wc -l)" -ge "$MAXJ" ]; do wait -n; done
  log "start $name"
  ( cd $W; "$@" > $W/logs/$name.log 2>&1 < /dev/null; s=$?; echo "exit $s" >> $W/logs/$name.log
    log "end $name exit $s" ) &
}

j_ee_t2() {  # two P-wave states: appendix B table 2 on its own output
  $L $W/gen_out.py $LIB loop_sm_onia-c_mass 'e+ e- > chic0(1|3P01) hc(1|1P11) [virt=QCD]' $W/ee/out_t2 && \
  $L $RS/two_pwave/appendix_b.py table2 $W/ee/out_t2 $W/appb_table2_dp.json 1 \
    1.5:6.5:2 1.5:10.58:2 1.5:30.0:2 1.5:100.0:2 1.5:1000.0:2 1.55:10.6:2 && \
  $L $RS/two_pwave/appendix_b.py table2 $W/ee/out_t2 $W/appb_table2_qp.json 4 \
    1.5:100.0:2 1.5:1000.0:2 1.5:10.58:1
}
j_ee() {  # e+ e- > chic0 hc: qp_check
  $L $W/gen_out.py $LIB loop_sm_onia-c_mass 'e+ e- > chic0(1|3P01) hc(1|1P11) [virt=QCD]' $W/ee/out && \
  $L $RS/two_pwave/qp_check.py $W/ee/out $W/ee_dp.json 7:1 10.58:2 30:1 --modes 1,2 && \
  $L $RS/two_pwave/qp_check.py $W/ee/out $W/ee_qp.json 10.58:1 --modes 4
}
j_psi() {  # J/psi chi_cJ, then the exact-momenta points on the same output
  local J=$1
  $LM $RS/pwave_fd/psi_chic.py --work $W/psi/J$J --json $W/psi_chic_$J.json --J $J --tirust $LIB \
    --tirust-label "$LBL" && \
  $LM $RS/pwave_fd/psi_chic.py --work $W/psi/J$J --json $W/psi_chic_exact_$J.json --J $J --exact \
    --modes=-1,4,5 --tirust-label "$LBL"
}
j_val() {  # validation and reducer cases (TIRust only), 10 points
  $L $R/tools/onia_loop_validate.py --work $W/val --libs 9 --npoints 10 --timeout 1800 --jobs 2 \
    --tirust $LIB --tirust-label "$LBL" --json $W/validate_v16.json
}
j_mg() { $L $W/mg255_v16.py $LIB $W $1 $2 --label "$LBL"; }  # 2.5.5 points: case, excl|1e4
j_pol() { ML_SIDE_SP=$W $L $RS/mg255_swave/pol_jpsi.py $W/pol/out $LIB -1,4 $W/pol_v16.json; }
j_qpf() {  # QP floor (b, t in the loops): tag, process, case
  $L $W/gen_out.py $LIB loop_sm_onia-c_mass "$2" $W/qpf/$1 '{"4": 1.5}' && \
  $LM $RS/pwave_fd/qp_floor.py $W/qpf/$1 $W/qp_floor_$1.json $3
}
j_bc() {  # unequal constituent masses (B_c P waves): tag, state
  $L $W/gen_out.py $LIB loop_sm_onia-c_mass "e+ e- > $2 b c~ / z t t~ QED=2 [virt=QCD]" $W/bc/$1 && \
  $L $RS/pwave_fd/unequal_mass.py $W/bc/$1 $W/appb_unequal_$1.json 20:2 30:2 --modes 1,2
}
j_pw() { (cd $W/pw && RUNS=$W/pw TIRUST_LIB=$LIB REGEN=1 ENERGY=$2 $L $RS/pwave_fd/pw_check.py $1); }

{
  echo "start $(date -u +%FT%TZ) MAXJ $MAXJ make -j $ML_MAKE_JOBS ONLY '${ONLY}'"
  echo "repo $(git -C $R rev-parse --short=10 HEAD) ($(git -C $R rev-parse --abbrev-ref HEAD)); modified tracked files: $(git -C $R status --porcelain --untracked-files=no | wc -l)"
  echo "TIRust $LIB: $(grep -m1 -o 'rev = "[0-9a-f]*"' $R/HEPTools/tirust/Cargo.toml) libmadloop_tirust.so sha256 $(sha256sum $LIB/libmadloop_tirust.so | cut -c1-16)"
  echo "label '$LBL'"
} >> $SUM
$PY $W/mg255_v16.py --points-only $W > $W/logs/points.log 2>&1 || log "points FAILED (see logs/points.log)"

# the longest jobs first
run ee_t2 j_ee_t2
run ee j_ee
for J in 0 1 2; do run psi$J j_psi $J; done
run val j_val
for c in gg_jpsig gg_upsg gg_etabg gg_etacg uux_etacg uux_etabg gu_etacu ug_etacu gu_etabu ug_etabu; do
  run mg_$c j_mg $c excl
done
run pol j_pol
run qpf_chic2 j_qpf chic2 'e+ e- > Jpsi(1|3S11) chic2(1|3P21) / z QED=2 [virt=QCD]' 2
run qpf_etac j_qpf etac 'e+ e- > Jpsi(1|3S11) etac(1|1S01) / z QED=2 [virt=QCD]' etac
for spec in 'bc1p1|Bc1L+(1|1P11)' 'bc3p1|Bc1H+(1|3P11)' 'bc1p8|Bc+(1|1P18)'; do
  run bc_${spec%%|*} j_bc ${spec%%|*} "${spec#*|}"
done
for c in gg_chic0g uu_chic0g gu_chic0u ee_1p18g ee_3p08g ee_3p18g ee_3p28g \
         aa_chic0 aa_chic2 ag_3p08 ag_3p28 gg_1p18 gg_3p08 gg_3p28 gg_chic0 gg_chic2; do
  case $c in ee_*) E=10;; gg_chic0g|gu_chic0u|uu_chic0g) E=20;; *) E=1000;; esac
  run pw_$c j_pw $c $E
done
for c in gg_jpsig gg_upsg gg_etabg gg_etacg uux_etacg uux_etabg gu_etacu ug_etacu gu_etabu ug_etabu; do
  run mg1e4_$c j_mg $c 1e4
done
wait
cp -p $W/pw/pw_check_*.json $W/results/ 2>/dev/null
$PY $W/compare_v16.py > $W/compare.txt 2>&1
log "failed jobs: $(grep -l '^exit [1-9]' $W/logs/*.log 2>/dev/null | xargs -r -n1 basename | tr '\n' ' ')"
log "done"
