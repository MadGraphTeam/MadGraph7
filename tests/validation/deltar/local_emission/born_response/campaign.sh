#!/usr/bin/env bash
# Recorder campaign on the true Born samples (and the d2-d4 S samples for the
# lambda -> 0 check). usage: campaign.sh E|F|A|B|C|D  (each stream is serial; run
# at most two streams at once). Data: local_radiation/born_response/data
# (Born LO files, see README) and local_radiation/ref_limit/data (S files).
D=$(cd "$(dirname "$0")" && pwd)
export BR_ROOT=${BR_ROOT:-$(cd "$D/../../../../../.." && pwd)}
R=$BR_ROOT/local_radiation
cd "$R/born_response" || exit 1
T=data/top_born.lhe; Y=data/dy_born.lhe; S=$R/ref_limit/data
run() { grep -q "^$1 0$" out/status.txt 2>/dev/null && return; "$D/run.sh" "$@" || exit 1; }
case $1 in
E)  # production pSet 13 on the true Born samples and the d4 / d8 S samples (run first)
run top_max_p13     $T 311 0.118 BR_RECORD=1 BR_SCALE=max
run top_nat_p13     $T 312 0.118 BR_RECORD=1 BR_SCALE=native BR_USEED=1
run top_d4keep_p13  $S/top_d4.lhe 313 0.118 BR_RECORD=1 BR_SCALE=keep
run dy_max_p13      $Y 411 0.118 BR_RECORD=1 BR_SCALE=max
run dy_nat_p13      $Y 412 0.118 BR_RECORD=1 BR_SCALE=native BR_USEED=1
run dy_d4keep_p13   $S/dy_d4.lhe 413 0.118 BR_RECORD=1 BR_SCALE=keep
;;
F)  # lambda = 2^-8 S samples (private d8 clones, see README)
run dy_d8keep_p13   data/dy_d8.lhe 441 0.118 BR_RECORD=1 BR_SCALE=keep
run top_d8keep_p13  data/top_d8.lhe 341 0.118 BR_RECORD=1 BR_SCALE=keep
;;
A)
run top_max_p15     $T 321 0.118 BR_RECORD=1 BR_SCALE=max -- --pdf 15
run top_max_p13fz   $T 322 0.118 BR_RECORD=1 BR_SCALE=max BR_PSET=13 BR_FROZEN=1 -- --pdf 13
run top_max_p15fz   $T 323 0.118 BR_RECORD=1 BR_SCALE=max BR_PSET=15 BR_FROZEN=1 -- --pdf 15
run top_nat_p15fz   $T 324 0.118 BR_RECORD=1 BR_SCALE=native BR_USEED=2 BR_PSET=15 BR_FROZEN=1 -- --pdf 15
run top_max_p15fz11 $T 325 0.118 BR_RECORD=1 BR_SCALE=max BR_PSET=15 BR_FROZEN=1 BR_FROZEN_MULT=1.1 -- --pdf 15
run top_max_p15fz_nomec $T 326 0.118 BR_RECORD=1 BR_SCALE=max BR_PSET=15 BR_FROZEN=1 -- --pdf 15 --decay-mec off
run top_max_p15fz_nobal $T 327 0.118 BR_RECORD=1 BR_SCALE=max BR_PSET=15 BR_FROZEN=1 BR_NOBALANCE=1 -- --pdf 15
run top_max_p15fz_nocap $T 328 0.118 BR_RECORD=1 BR_SCALE=max BR_PSET=15 BR_FROZEN=1 BR_NOCAP=1 -- --pdf 15
run top_max_p15w    $T 329 0.118 BR_RECORD=1 BR_SCALE=max BR_PSET=15 -- --pdf 15
;;
B)
run dy_max_p15      $Y 421 0.118 BR_RECORD=1 BR_SCALE=max -- --pdf 15
run dy_max_p13fz    $Y 422 0.118 BR_RECORD=1 BR_SCALE=max BR_PSET=13 BR_FROZEN=1 -- --pdf 13
run dy_max_p15fz    $Y 423 0.118 BR_RECORD=1 BR_SCALE=max BR_PSET=15 BR_FROZEN=1 -- --pdf 15
run dy_nat_p15fz    $Y 424 0.118 BR_RECORD=1 BR_SCALE=native BR_USEED=2 BR_PSET=15 BR_FROZEN=1 -- --pdf 15
run dy_max_p15fz11  $Y 425 0.118 BR_RECORD=1 BR_SCALE=max BR_PSET=15 BR_FROZEN=1 BR_FROZEN_MULT=1.1 -- --pdf 15
run dy_max_p15w     $Y 429 0.118 BR_RECORD=1 BR_SCALE=max BR_PSET=15 -- --pdf 15
run top_d3keep_p13  $S/top_d3.lhe 331 0.118 BR_RECORD=1 BR_SCALE=keep
run top_d2keep_p13  $S/top_d2.lhe 332 0.118 BR_RECORD=1 BR_SCALE=keep
run dy_d3keep_p13   $S/dy_d3.lhe 431 0.118 BR_RECORD=1 BR_SCALE=keep
run dy_d2keep_p13   $S/dy_d2.lhe 432 0.118 BR_RECORD=1 BR_SCALE=keep
;;
esac
# Plain (non-vetoed) weak showers with the native start-scale law: direct
# check of the veto-all recorder (production pSet 13, running PDF).
case $1 in
C)
for k in 8 16 32 64; do for s in 1 2; do
  a=$(python3 -c "print(0.118/$k)")
  run top_plain${k}_s$s $T $((500+10*k+s)) $a BR_SCALE=native BR_USEED=$((50+s)) BR_EVT=1
done; done
;;
D)
for k in 8 16 32 64; do for s in 1 2; do
  a=$(python3 -c "print(0.118/$k)")
  run dy_plain${k}_s$s $Y $((600+10*k+s)) $a BR_SCALE=native BR_USEED=$((50+s)) BR_EVT=1
done; done
;;
esac
