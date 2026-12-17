#!/usr/bin/env bash
# Pointwise Eq. (49) evidence for the v9 live Template (22:46 UTC snapshot)
# with the optional controls deltar_shared, deltar_ordered, deltar_fsr_ptmin.
#
#   port:   run_pointwise9.sh port  <export> <private copy> <P dir> <snapshot dir>
#   build:  run_pointwise9.sh build <private copy> <P dir> <cfg>...
#   int:    run_pointwise9.sh int   <private P dir> <cfg> <mint0> <points> <outdir> [mirror]
#   identity: run_pointwise9.sh identity <private P dir> <cfg> <outdir>  (redo the comparison)
#   pack:   run_pointwise9.sh pack  <private copy> <outdir> <evidence dir>
#
# port copies a v6 export (runs/jet_anchor, runs/top_anchor) without Events,
# HTML, job dirs and other P dirs, overwrites the eight Template files that
# changed since v6 by the snapshot copies (deltar_local.f, deltar_first.f90,
# fks_singular.f, mint_module.f90, driver_mintMC.f, write_event.f, run.inc,
# setrun.f; all must match the sha256 in <snapshot>/SHA256SUMS) and rebuilds
# Source (objects including run.inc, libgeneric, libmodel) and the P dir from
# scratch. The source export is never touched.
# build makes, per configuration, madevent_mintMC.<cfg>.pristine (snapshot
# code) and madevent_mintMC.<cfg>.obs (instrument9.py copy). A configuration
# only changes run_card.inc lines appended after the export's own:
#   c0 defaults (shared 0, ordered F, fsr_ptmin 0, ordering 0)
#   c1 ordered T          c2 shared 1          c3 ordered T, shared 1
#   t1 ordering 1         t2 ordering 1, fsr_ptmin 0.5
#   t3 ordering 1, fsr_ptmin 0.5, ordered T, shared 1
# int runs one imode-1 iteration from the given imode-0 grids (step 0; IDE-18
# schema-4 grids are written by this run, older trained grids are refused by
# the code) three times on identical input: pristine, instrumented with the
# dump off, instrumented with the dump on; it requires res, mint_grids,
# grid.MC_integer, res_1, results.dat and res.dat (without its wall-time column)
# to be byte-identical. With 'mirror' a
# fourth run puts the Poisson sites on the X points (analysis only).
# Source env.sh first. nice 18, at most $JOBS (default 2) processes.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
JOBS=${JOBS:-2}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
FILES="SubProcesses/deltar_local.f SubProcesses/deltar_first.f90 SubProcesses/fks_singular.f
SubProcesses/mint_module.f90 SubProcesses/driver_mintMC.f SubProcesses/write_event.f
Source/run.inc Source/setrun.f"

cfg_lines() {
  case $1 in
    c0) echo "0 0d0 .FALSE. 0d0" ;;
    c1) echo "0 0d0 .TRUE. 0d0" ;;
    c2) echo "0 1d0 .FALSE. 0d0" ;;
    c3) echo "0 1d0 .TRUE. 0d0" ;;
    t1) echo "1 0d0 .FALSE. 0d0" ;;
    t2) echo "1 0d0 .FALSE. 0.5d0" ;;
    t3) echo "1 1d0 .TRUE. 0.5d0" ;;
    *) echo "unknown configuration $1" >&2; exit 2 ;;
  esac
}

port() {
  local src dst p snap f excl=(--exclude=/Events --exclude=/HTML --exclude='GF*_*' --exclude='GF_pw*')
  src=$(realpath "$1"); dst=$(realpath -m "$2"); p=$3; snap=$(realpath "$4")
  [[ -e $dst ]] && { echo "exists: $dst" >&2; exit 1; }
  (cd "$snap" && sha256sum -c --quiet SHA256SUMS)
  for q in "$src"/SubProcesses/P*/; do q=$(basename "$q"); [[ $q == "$p" ]] || excl+=(--exclude="/SubProcesses/$q"); done
  mkdir -p "$dst"; rsync -a "${excl[@]}" "$src/" "$dst/"
  for f in $FILES; do cp "$snap/$(basename "$f")" "$dst/$f"; done
  cp "$dst/Source/run_card.inc" "$dst/Source/run_card.inc.export"
  {
    echo "source export: $src"; echo "copied: $(date -u +%FT%TZ)"
    echo "ported from snapshot $snap (live Template 2026-12-16 22:46 UTC, HEAD $(cat "$snap/HEAD"))"
    (cd "$dst" && sha256sum $FILES)
  } > "$dst/POINTWISE_SOURCE"
  cd "$dst/Source"
  rm -f setrun.o kin_functions.o run_printout.o MODEL/*.o ../lib/libgeneric.a ../lib/libmodel.a
  nice -n 18 make -j"$JOBS" > build_port.log 2>&1 || { tail -30 build_port.log; exit 1; }
  cd "$dst/SubProcesses/$p"
  rm -f ./*.o ./*.mod madevent_mintMC
  nice -n 18 make -j"$JOBS" madevent_mintMC > build_port.log 2>&1 || { tail -30 build_port.log; exit 1; }
  echo "ported $dst"
}

set_cfg() {  # <copy> <cfg>: export run_card.inc + explicit v9 lines
  local inc=$1/Source/run_card.inc o s d f
  read -r o s d f <<< "$(cfg_lines "$2")"
  cp "$inc.export" "$inc"
  printf '      DELTAR_ORDERING = %s\n      DELTAR_SHARED = %s\n      DELTAR_ORDERED = %s\n      DELTAR_FSR_PTMIN = %s\n' \
    "$o" "$s" "$d" "$f" >> "$inc"
  touch "$inc"
  (cd "$1/Source" && nice -n 18 make "../lib/libgeneric.a" > build_cfg.log 2>&1) || { tail "$1/Source/build_cfg.log"; exit 1; }
}

build() {
  local dst p c; dst=$(realpath "$1"); p=$2; shift 2
  local P=$dst/SubProcesses/$p
  for c in "$@"; do
    set_cfg "$dst" "$c"
    (cd "$P" && rm -f madevent_mintMC && nice -n 18 make madevent_mintMC > build_$c.log 2>&1)
    cp -a "$P/madevent_mintMC" "$P/madevent_mintMC.$c.pristine"
  done
  if ! grep -q 'POINTWISE (validation only)' "$dst/SubProcesses/deltar_local.f"; then
    python3 "$HERE/instrument9.py" "$dst/SubProcesses/deltar_local.f" | tee -a "$dst/POINTWISE_SOURCE"
  fi
  for c in "$@"; do
    set_cfg "$dst" "$c"
    (cd "$P" && rm -f madevent_mintMC && nice -n 18 make madevent_mintMC > build_${c}_obs.log 2>&1)
    cp -a "$P/madevent_mintMC" "$P/madevent_mintMC.$c.obs"
  done
  # restore the pristine deltar_local.f is not needed: pristine binaries are kept
  sha256sum "$P"/madevent_mintMC.*.{pristine,obs} | tee "$P/BINARIES.sha256"
}

job() {  # job <dir> <binary> [env...]
  local d=$1 bin=$2; shift 2
  env MG7_MINT_AUDIT=1 "$@" nice -n 18 "$bin" < "$d/input_app.txt" > "$d/log1" 2>&1 \
    || { echo "job $d failed"; tail -20 "$d/log1"; return 1; }
}

int() {
  local P c mint0 n out mir v d pids=() f s
  P=$(realpath "$1"); c=$2; mint0=$(realpath "$3"); n=$4; out=$(realpath -m "$5"); mir=${6:-}
  mkdir -p "$out"
  local tmpl; tmpl=$(dirname "$mint0")
  for v in ref off on ${mir:+mirror}; do
    d=$P/GF_pw9_${c}_$v; rm -rf "$d"; cp -a "$tmpl" "$d"
    (cd "$d" && rm -f log* events.lhe first_audit.dat mint_audit.dat res_1 res_1.dat results.dat res.dat pointwise.dat \
       && cp "$mint0" mint_grids && head -11 input_app.txt > in && mv in input_app.txt \
       && sed -i "1c $n 1" input_app.txt && sed -i '8c 1' input_app.txt && sed -i '9c 2 2 1' input_app.txt)
  done
  ( cd "$P/GF_pw9_${c}_ref"; job . "$P/madevent_mintMC.$c.pristine" ) & pids+=($!)
  ( cd "$P/GF_pw9_${c}_off"; job . "$P/madevent_mintMC.$c.obs" ) & pids+=($!)
  for v in "${pids[@]}"; do wait "$v"; done; pids=()
  ( cd "$P/GF_pw9_${c}_on"; job . "$P/madevent_mintMC.$c.obs" DELTAR_POINTWISE=pointwise.dat ) & pids+=($!)
  if [[ -n $mir ]]; then
    ( cd "$P/GF_pw9_${c}_mirror"; job . "$P/madevent_mintMC.$c.obs" DELTAR_POINTWISE=pointwise.dat DELTAR_POINTWISE_MIRROR=1 ) & pids+=($!)
  fi
  for v in "${pids[@]}"; do wait "$v"; done
  {
    echo "P dir: $P  cfg: $c  imode-1 points: $n  imode-0 grids: $mint0 ($(sha256sum < "$mint0" | cut -c1-16))"
    for f in mint_grids grid.MC_integer res_1 res.dat results.dat; do
      [[ -f $P/GF_pw9_${c}_ref/$f ]] || { echo "$f missing"; continue; }
      for v in off on; do
        if [[ $f == res.dat ]]; then  # last column is the wall time
          if cmp -s <(awk '{NF--; print}' "$P/GF_pw9_${c}_ref/$f") <(awk '{NF--; print}' "$P/GF_pw9_${c}_$v/$f"); then s=identical; else s=DIFFERENT; fi
        elif cmp -s "$P/GF_pw9_${c}_ref/$f" "$P/GF_pw9_${c}_$v/$f"; then s=identical; else s=DIFFERENT; fi
        printf '%-16s ref vs %-3s %s (%s lines)\n' "$f" "$v" "$s" "$(wc -l < "$P/GF_pw9_${c}_$v/$f")"
      done
    done
    grep -m4 'MG7_DR3' "$P/GF_pw9_${c}_on/log1" || true
    grep 'Final result' "$P/GF_pw9_${c}_on/log1" | tail -2 || true
  } | tee "$out/identity.txt"
  gzip -c "$P/GF_pw9_${c}_on/pointwise.dat" > "$out/pointwise.dat.gz"
  rm -f "$P/GF_pw9_${c}_on/pointwise.dat"
  if [[ -n $mir ]]; then
    gzip -c "$P/GF_pw9_${c}_mirror/pointwise.dat" > "$out/mirror.dat.gz"; rm -f "$P/GF_pw9_${c}_mirror/pointwise.dat"
  fi
  ! grep -q DIFFERENT "$out/identity.txt"
}

pack() {  # pack <private copy> <outdir with summary.json> <evidence dir>
  local root out ev id; root=$(realpath "$1"); out=$(realpath "$2"); ev=$(realpath -m "$3")
  mkdir -p "$ev"
  for f in identity.txt summary.json mirror.json; do [[ -f $out/$f ]] && cp "$out/$f" "$ev/"; done
  if [[ -f $out/summary.json ]]; then
    id=$(python3 "$HERE/pointwise9.py" "$out/pointwise.dat.gz" --select)
    python3 "$HERE/pointwise.py" "$out/pointwise.dat.gz" --extract "$id" --out "$ev/head.dat.gz"
  else
    id=-
  fi
  {
    echo "code: MadGraph7 HEAD $(cat "$root/../snap/HEAD" 2>/dev/null || true) plus the live uncommitted Template of"
    echo "      2026-12-16 22:46 UTC (snapshot local_radiation/pointwise9/snap, SHA256SUMS there);"
    echo "      instrument9.py accepts only deltar_local.f/deltar_first.f90 with KNOWN_V9"
    sed -n '1,$p' "$root/POINTWISE_SOURCE"
    head -1 "$out/identity.txt"
    echo "head point: $id"
    echo "settings printed by the binary (run_card.inc of the export plus the v9 lines of cfg_lines):"
    grep MG7_DR3 "$out/identity.txt" | sed 's/^/  /'
  } > "$ev/PROVENANCE.txt"
  sed -i 's/[[:space:]]*$//' "$ev/PROVENANCE.txt" "$ev/identity.txt"
  du -sh "$ev"
}

identity() {  # identity <P dir> <cfg> <outdir>: redo the comparison of an int run
  local P c out f v s; P=$(realpath "$1"); c=$2; out=$(realpath "$3")
  {
    head -1 "$out/identity.txt"
    for f in mint_grids grid.MC_integer res_1 res.dat results.dat; do
      for v in off on; do
        if [[ $f == res.dat ]]; then
          if cmp -s <(awk '{NF--; print}' "$P/GF_pw9_${c}_ref/$f") <(awk '{NF--; print}' "$P/GF_pw9_${c}_$v/$f"); then s=identical; else s=DIFFERENT; fi
        elif cmp -s "$P/GF_pw9_${c}_ref/$f" "$P/GF_pw9_${c}_$v/$f"; then s=identical; else s=DIFFERENT; fi
        printf '%-16s ref vs %-3s %s (%s lines)\n' "$f" "$v" "$s" "$(wc -l < "$P/GF_pw9_${c}_$v/$f")"
      done
    done
    grep -m4 'MG7_DR3' "$P/GF_pw9_${c}_on/log1" || true
    grep 'Final result' "$P/GF_pw9_${c}_on/log1" | tail -2 || true
  } > "$out/identity.new" && mv "$out/identity.new" "$out/identity.txt"
  cat "$out/identity.txt"; ! grep -q DIFFERENT "$out/identity.txt"
}

case ${1:-} in
  identity) identity "$2" "$3" "$4" ;;
  pack) pack "$2" "$3" "$4" ;;
  port) port "$2" "$3" "$4" "$5" ;;
  build) shift; build "$@" ;;
  int) shift; int "$@" ;;
  *) sed -n 2,30p "$0"; exit 2 ;;
esac
