#!/usr/bin/env bash
# Everything, one process at a time (make with 2 jobs). Outputs in $BCW (scratch).
H="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"; source "$H/env.sh"; mkdir -p "$BCW" "$H/logs"
N="nice -n 10 $PY"
[ -d "$BCW/models" ] || $N "$H/make_model.py" "$TIRUST_MG_ROOT" "$BCW/models"
$N "$H/run_checks.py" poles 1p18_wg_dec 1p18_evg_dec 1p18_udg_dec 1p18_wuu_dec 3p08_wg_dec 3p18_wg_dec 3p28_wg_dec 3p18_udg_dec 3p28_udg_dec 3p11_udg_dec > "$H/logs/poles.log" 2>&1
$N "$H/run_checks.py" equal 1p18_wuu_dec 1p18_wg_dec > "$H/logs/equal.log" 2>&1
$N "$H/run_checks.py" reverse 1p18_wg 3p08_wg 3p18_wg 3p28_wg > "$H/logs/reverse.log" 2>&1
$N "$H/run_checks.py" keepw 3p18_udg_dec 3p28_udg_dec 3p11_udg_dec 1p18_udg_dec > "$H/logs/keepw.log" 2>&1
$N "$H/summary.py"
