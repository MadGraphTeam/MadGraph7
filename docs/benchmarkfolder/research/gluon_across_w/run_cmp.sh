#!/usr/bin/env bash
# compare.py for the cases given on stdin ("NAME VARIANT ..." per line), $1 at a time, make with 2 jobs each.
export H; H="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"; source "$H/env.sh"
xargs -P "${1:-2}" -L 1 nice -n 10 "$(command -v bash)" -c 'n=$1; "$PY" "$H/compare.py" "$@" >> "$H/logs/cmp_$n.log" 2>&1 && echo "DONE $*" || echo "FAIL $*"' _
