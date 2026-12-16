#!/usr/bin/env bash
# Pointwise Eq. (49) evidence from a PRIVATE copy of a deltar_mode=3 export.
#
#   setup:  run_pointwise.sh setup <export> <private copy> [P dir names...]
#   grids:  run_pointwise.sh grids <private P dir> <trained GF dir> <name>
#   seed:   run_pointwise.sh seed  <private P dir> [GF dir with imode-0 grids]
#   run:    run_pointwise.sh run   <private P dir> <nevents> <outdir>
#   xy:     run_pointwise.sh xy    <private P dir> <npoints> <json>
#   pack:   run_pointwise.sh pack  <private P dir> <outdir> <evidence dir> <ids> <mirror ids>
#
# setup copies the export without Events/, HTML/, split job dirs (GF*_*)
# and, if P dir names are given, without the other P dirs. The source is
# never touched. It keeps each compiled madevent_mintMC as
# madevent_mintMC.pristine, instruments the copy of deltar_local.f with
# instrument.py (v6 only for the exact 09e7045f0d hashes) and rebuilds.
# The source export, its sha256 of deltar_local.f/deltar_first.f90 and
# the instrumented version go to <private copy>/POINTWISE_SOURCE.
#
# Seed directories (selected by SEED=<name>, default GF2.0) hold mint_grids
# and an imode-2 input_app.txt:
#   grids  copies a TRAINED production GF dir (imode-1 mint_grids, i.e. the
#          envelope used for the production events) into P/<name> with
#          symlinks dereferenced, and writes the imode-2 input.
#   seed   integrates privately with the pristine binary into P/$SEED
#          (default GF_seed), starting from a copy of the given GF dir of
#          the copy (production imode-0 grids, kept as mint0) or, without
#          one, from GF1.0 with a private imode 0 (800x4); then imode 1
#          (800x2, folding 2 2 1) and the imode-2 input.
# run starts four imode=2 jobs from the same grids and randinit:
#   ref    pristine binary
#   off    instrumented, observation off
#   on     instrumented, DELTAR_POINTWISE=pointwise.dat
#   mirror instrumented, Poisson sites replaced by the X points (analysis
#          only; never compared)
# and requires events.lhe, first_audit.dat and mint_audit.dat of ref, off
# and on to be byte-identical. xy runs one observed imode=1 iteration (no
# grid update in imode 1) from the imode-0 grids mint0 of the seed (imode 1
# cannot read trained imode-1 grids, which carry envelope rows) and streams
# the dump through a FIFO into `pointwise.py --xy` (X folds against Poisson
# lists on integration-measure points). Source
# env.sh first. At most $JOBS (default 3) nice 18 processes at a time.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
JOBS=${JOBS:-3}
export OPENBLAS_NUM_THREADS=1

setup() {
  local src dst p keep=() excl=(--exclude=/Events --exclude=/HTML --exclude='GF*_*' --exclude='GF_pw_*')
  src=$(realpath "$1"); dst=$(realpath -m "$2"); shift 2
  [[ -e $dst ]] && { echo "exists: $dst" >&2; exit 1; }
  if (($#)); then
    for p in "$src"/SubProcesses/P*/; do
      p=$(basename "$p")
      [[ " $* " == *" $p "* ]] || excl+=(--exclude="/SubProcesses/$p")
    done
  fi
  mkdir -p "$dst"
  rsync -a "${excl[@]}" "$src/" "$dst/"
  {
    echo "source export: $src"
    echo "copied: $(date -u +%FT%TZ)"
    (cd "$src/SubProcesses" && sha256sum deltar_local.f deltar_first.f90)
  } > "$dst/POINTWISE_SOURCE"
  python3 "$HERE/instrument.py" "$dst/SubProcesses/deltar_local.f" | tee -a "$dst/POINTWISE_SOURCE"
  for p in "$dst"/SubProcesses/P*/; do
    [[ -x $p/madevent_mintMC ]] || { echo "no compiled madevent_mintMC in $p" >&2; exit 1; }
    cp -a "$p/madevent_mintMC" "$p/madevent_mintMC.pristine"
    (cd "$p" && nice -n 18 make -j"$JOBS" madevent_mintMC > build_observe.log 2>&1) \
      || { echo "build failed in $p" >&2; tail -20 "$p/build_observe.log"; exit 1; }
  done
}

imode2_input() {  # rewrite lines 12- of input_app.txt for an imode-2 job
  head -11 input_app.txt > in && mv in input_app.txt
  sed -i '8c 2' input_app.txt
  local tot
  tot=$(awk '/\[ABS\]/{print $4; exit}' res_1 2>/dev/null); tot=${tot:-1.0}
  printf '%s\n' '0 100 ! number of events requested' "100 $tot 1.0 $tot 1.0" 1 "0 $tot 1.0 $tot 1.0" \
    >> input_app.txt
}

grids() {
  P=$(realpath "$1"); local src d f; src=$(realpath "$2"); d=$P/$3
  [[ -e $d ]] && { echo "exists: $d" >&2; exit 1; }
  [[ -f $src/mint_grids && -f $src/res_1 ]] || { echo "$src has no trained (imode-1) grids" >&2; exit 1; }
  mkdir "$d"
  for f in "$src"/*; do cp -L "$f" "$d/"; done
  cd "$d"
  rm -f log*.txt events.lhe first_audit.dat mint_audit.dat moffset.dat
  imode2_input
  { echo "trained grids: $src"; sha256sum mint_grids grid.MC_integer; } > SOURCE
  cat SOURCE
}

job() {  # name binary [env assignments...]
  local name=$1 bin=$2 d=$P/GF_pw_$1; shift 2
  rm -rf "$d"; cp -a "$P/${SEED:-GF2.0}" "$d"
  cd "$d"
  rm -f events.lhe first_audit.dat mint_audit.dat log2 pointwise.dat
  # line 12: "0 N ! number of events requested", line 13: "N <bounds>"
  sed -i "12s/^0 [0-9]*/0 $N/; 13s/^[0-9]*/$N/" input_app.txt
  env MG7_MINT_AUDIT=1 "$@" nice -n 18 "$P/$bin" < input_app.txt > log2 2>&1 \
    || { echo "job $name failed"; tail -20 log2; return 1; }
}

run() {
  P=$(realpath "$1"); N=$2; OUT=$(realpath -m "$3")
  mkdir -p "$OUT"
  [[ $(sed -n 8p "$P/${SEED:-GF2.0}/input_app.txt") == 2* ]] || { echo "seed is not an imode 2 input" >&2; exit 1; }
  local pids=() v f s
  job ref madevent_mintMC.pristine & pids+=($!)
  job off madevent_mintMC & pids+=($!)
  ((JOBS < 3)) && { wait "${pids[@]}"; pids=(); }
  job on madevent_mintMC DELTAR_POINTWISE=pointwise.dat & pids+=($!)
  ((JOBS < 4)) && { for v in "${pids[@]}"; do wait "$v"; done; pids=(); }
  job mirror madevent_mintMC DELTAR_POINTWISE=pointwise.dat DELTAR_POINTWISE_MIRROR=1 & pids+=($!)
  for v in "${pids[@]}"; do wait "$v"; done
  {
    echo "P dir: $P  seed: ${SEED:-GF2.0}  nevents: $N"
    [[ -f $P/${SEED:-GF2.0}/SOURCE ]] && cat "$P/${SEED:-GF2.0}/SOURCE"
    for f in events.lhe first_audit.dat mint_audit.dat; do
      for v in off on; do
        if cmp -s "$P/GF_pw_ref/$f" "$P/GF_pw_$v/$f"; then s=identical; else s=DIFFERENT; fi
        printf '%-16s ref vs %-3s %s (%s lines, sha256 %s)\n' "$f" "$v" "$s" \
          "$(wc -l < "$P/GF_pw_$v/$f")" "$(sha256sum < "$P/GF_pw_$v/$f" | cut -c1-16)"
      done
    done
  } | tee "$OUT/identity.txt"
  gzip -c "$P/GF_pw_on/pointwise.dat" > "$OUT/pointwise.dat.gz"
  gzip -c "$P/GF_pw_mirror/pointwise.dat" > "$OUT/mirror.dat.gz"
  rm -f "$P/GF_pw_on/pointwise.dat" "$P/GF_pw_mirror/pointwise.dat"
  cp "$P/GF_pw_on/first_audit.dat" "$OUT/first_audit.dat"
  cp "$P/GF_pw_on/events.lhe" "$OUT/events.lhe"
  ! grep -q DIFFERENT "$OUT/identity.txt"
}

xy() {
  P=$(realpath "$1"); local n=$2 out d a src; out=$(realpath -m "$3"); d=$P/GF_pw_int
  rm -rf "$d"; cp -a "$P/${SEED:-GF2.0}" "$d"; cd "$d"
  rm -f events.lhe first_audit.dat mint_audit.dat log1 pointwise.dat pointwise.fifo
  # imode 1 reads the grid file without the envelope (ymax) rows that an
  # imode-1 run appends (mint_module read_grids_from_file), so it needs mint0
  [[ -f mint0 ]] || { echo "no imode-0 grids (mint0) in ${SEED:-GF2.0}: imode 1 cannot read trained imode-1 grids" >&2; exit 1; }
  cp mint0 mint_grids; src="imode-0 grids (mint0, $(sha256sum < mint0 | cut -c1-16))"
  sed -i "1c $n 1" input_app.txt; sed -i '8c 1' input_app.txt
  head -11 input_app.txt > in && mv in input_app.txt
  mkfifo pointwise.fifo
  nice -n 18 python3 "$HERE/pointwise.py" pointwise.fifo --xy > "$out" & a=$!
  env DELTAR_POINTWISE=pointwise.fifo nice -n 18 "$P/madevent_mintMC" \
    < input_app.txt > log1 2>&1 || { echo "imode 1 failed"; tail -20 log1; exit 1; }
  wait $a; rm -f pointwise.fifo
  echo "xy: $n imode-1 points from $src of ${SEED:-GF2.0}"
  grep 'Final result' log1 | tail -2; cat "$out"
}

seed() {
  P=$(realpath "$1"); local d=$P/${SEED:-GF_seed} f g0=${2:-}
  [[ -e $d ]] && { echo "exists: $d" >&2; exit 1; }
  # template (and channel number) = the GF dir that holds the imode-0 grids
  cp -a "$P/${g0:-GF1.0}" "$d"; cd "$d"
  rm -f log* events.lhe first_audit.dat mint_audit.dat res_1 res_1.dat results.dat res.dat
  for f in configs_and_props_info.dat FKS_params.dat initial_states_map.dat leshouche_info.dat \
           param_card.dat randinit symfact.dat; do [[ -e $f ]] || ln -s "../$f" "$f"; done
  export MG7_MINT_AUDIT=1
  head -11 input_app.txt > in && mv in input_app.txt
  if [[ -n $g0 ]]; then
    { echo "imode-0 grids: production $(cat ../../../POINTWISE_SOURCE | head -1 | cut -d' ' -f3)/SubProcesses/$(basename "$P")/$g0"
      sha256sum mint_grids grid.MC_integer; } > SOURCE
  else
    sed -i '1c 800 4' input_app.txt; sed -i '8c 0' input_app.txt; sed -i '9c 1 1 1' input_app.txt
    nice -n 18 ../madevent_mintMC.pristine < input_app.txt > log0 2>&1
    echo "imode-0 grids: private 800x4" > SOURCE
  fi
  cp mint_grids mint0
  sed -i '1c 800 2' input_app.txt; sed -i '8c 1' input_app.txt; sed -i '9c 2 2 1' input_app.txt
  nice -n 18 ../madevent_mintMC.pristine < input_app.txt > log1 2>&1
  grep 'Final result' log1 | tail -2 > res_1
  echo "imode-1 envelope: private 800x2" >> SOURCE
  imode2_input
  grep 'Final result' log1 | tail -2; cat SOURCE
}

pack() {  # pack <private P dir> <outdir> <evidence dir> <head ids> <mirror head ids>
  P=$(realpath "$1"); local out ev root; out=$(realpath "$2"); ev=$(realpath -m "$3"); root=$(realpath "$P/../..")
  mkdir -p "$ev"
  cp "$out/identity.txt" "$out/summary.json" "$ev/"
  [[ -f $out/xy_imode1.json ]] && cp "$out/xy_imode1.json" "$ev/"
  python3 "$HERE/pointwise.py" "$out/pointwise.dat.gz" --extract "$4" --out "$ev/head.dat.gz"
  python3 "$HERE/pointwise.py" "$out/mirror.dat.gz" --extract "$5" --out "$ev/mirror_head.dat.gz"
  python3 "$HERE/pointwise.py" --audit "$out/first_audit.dat" > "$ev/audit_classes.json"
  python3 "$HERE/pointwise.py" --tables "$ev/summary.json" \
    "$( [[ -f $ev/xy_imode1.json ]] && echo "$ev/xy_imode1.json" || echo -)" "$ev/audit_classes.json" > "$ev/tables.md"
  {
    echo "code: MadGraph7 09e7045f0d; deltar_local.f and deltar_first.f90 are byte-identical at 431ce106f9"
    echo "      and 9ff0daef56 (HEAD 2026-12-16 22:30 UTC), not in later uncommitted Template edits;"
    echo "      instrument.py accepts only these hashes (KNOWN_V6), instrumented copy rebuilt in place"
    sed -n '1,4p' "$root/POINTWISE_SOURCE"
    echo "P dir: $(basename "$P")"
    echo "imode-2 seed: $(head -1 "$out/identity.txt" | sed 's/.*seed: //')"
    sed -n '2,$p' "$out/identity.txt" | grep -v ' ref vs '
    [[ -f $out/xy.log ]] && grep -m1 '^xy:' "$out/xy.log"
    echo "head points: $4   mirror head points: $5"
    echo "run_card (export):"
    grep -E '= *(deltar_|mcatnlo_delta|folding|parton_shower|ickkw|born_spreading|iseed|nevents|pdlabel|ebeam)' \
      "$root/Cards/run_card.dat" | sed 's/^/  /'
  } > "$ev/PROVENANCE.txt"
  du -sh "$ev"
}

case ${1:-} in
  setup) shift; setup "$@" ;;
  grids) grids "$2" "$3" "$4" ;;
  run) run "$2" "$3" "$4" ;;
  xy) xy "$2" "$3" "$4" ;;
  seed) seed "$2" "${3:-}" ;;
  pack) pack "$2" "$3" "$4" "$5" "$6" ;;
  *) sed -n 2,40p "$0"; exit 2 ;;
esac
