#!/usr/bin/env bash
# campaign.sh EXPORT TAG SEED0 NPOINTS NITER MODE [NPAR]
# Runs run_hl.sh for every P*/channel of the private EXPORT (one job each,
# NPAR in parallel, default 2). Writes EXPORT/HL_TAG.files with KEY=path
# lines for hl_analyse.py.
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd)
E=$(cd "$1" && pwd); TAG=$2; S0=$3; NP=$4; NIT=$5; MODE=$6; NPAR=${7:-2}
jobs=(); i=0; : > "$E/HL_$TAG.files"
for P in "$E"/SubProcesses/P*_*; do
  for ch in $(cat "$P/channels.txt"); do
    c=${ch%.0}; i=$((i+1))
    jobs+=("$P $c $TAG $((S0+i)) $NP $NIT $MODE")
    echo "$(basename "$P")_$c=$P/HL_$TAG/../HL_${TAG}_c$c/hl_iter.dat" | sed "s#/HL_$TAG/../#/#" >> "$E/HL_$TAG.files"
  done
done
printf '%s\n' "${jobs[@]}" | awk '{print $1, $2, $3"_c"$2, $4, $5, $6, $7}' | \
  xargs -P "$NPAR" -L 1 "$H/run_hl.sh"
