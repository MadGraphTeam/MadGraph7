#!/usr/bin/env bash
# Shower complete MG7 runs with run.py: WORK/runs/TAG/Events/*/events.lhe.gz
# -> OUT/TAG.{csv,ceiling.csv,summary.txt,report.md,...}, the layout read by
# local_emission/spectra.py (OUT defaults to WORK/observables).
#
#   source env.sh     # from the workspace root
#   MadGraph7/tests/validation/deltar/local_emission/continuation/run_all.sh \
#       [-o OUT] [-j JOBS] WORK TAG [TAG ...] [-- run.py options]
#
# deltar_mode 3 files get --ceiling clamp --h-global-recoil off, others the
# production configuration with --ceiling audit (run.py's auto choices).
# Each input gets its own reproducible seed (from its sha256). Jobs run at
# nice 18, at most JOBS (default 2) at a time; the driver is compiled once
# into OUT/build. Inputs are only read. Exit 0 if every run passed all checks.
set -u
here=$(cd "$(dirname "$0")" && pwd)
out= jobs=2
while getopts "o:j:" opt; do
  case $opt in o) out=$OPTARG ;; j) jobs=$OPTARG ;; *) exit 1 ;; esac
done
shift $((OPTIND - 1))
[ $# -ge 2 ] || { sed -n '2,16p' "$0"; exit 1; }
work=$1; shift
tags=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do tags+=("$1"); shift; done
[ "${1:-}" = "--" ] && shift
extra=("$@")
out=${out:-$work/observables}
mkdir -p "$out"
: "${PYTHIA8:?source env.sh first}"
nice -n 18 python3 -I -c "import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); \
import run; run.build(Path(sys.argv[2]))" "$here" "$out/build" || exit 1
inputs=()
for tag in "${tags[@]}"; do
  files=("$work"/runs/"$tag"/Events/*/events.lhe.gz)
  if [ ${#files[@]} -ne 1 ] || [ ! -f "${files[0]}" ]; then
    echo "error: need exactly one $work/runs/$tag/Events/*/events.lhe.gz" >&2; exit 1
  fi
  inputs+=("${files[0]}")
done
for i in "${!tags[@]}"; do
  while [ "$(jobs -rp | wc -l)" -ge "$jobs" ]; do wait -n; done
  echo "start ${tags[$i]}: ${inputs[$i]}"
  nice -n 18 python3 -I "$here/run.py" "${inputs[$i]}" --out "$out/${tags[$i]}" \
    --build-dir "$out/build" "${extra[@]}" > "$out/${tags[$i]}.run.out" 2>&1 &
done
wait
status=0
for tag in "${tags[@]}"; do
  line=$(grep -h '^CONTINUATION_RUN' "$out/$tag.run.out")
  echo "$tag: ${line:-ERROR, see $out/$tag.run.out}"
  case $line in *" failed=0 "*) ;; *) status=1 ;; esac
done
exit $status
