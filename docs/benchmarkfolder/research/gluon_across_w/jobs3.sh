#!/usr/bin/env bash
# the remaining runs, one at a time: the widths in the loop, the complex-mass scheme, 'all' on c s~
H="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"; source "$H/env.sh"
N="nice -n 10 $PY"
$N "$H/extras.py" width 3p11_prod def keep keepC > "$H/logs/width.log" 2>&1
$N "$H/compare.py" 3s11_csg all >> "$H/logs/cmp_3s11_csg.log" 2>&1
$N "$H/compare.py" tch_bc def keep >> "$H/logs/cmp_tch_bc.log" 2>&1
echo JOBS3 DONE
