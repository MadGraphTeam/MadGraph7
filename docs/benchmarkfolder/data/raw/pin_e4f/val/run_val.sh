#!/usr/bin/env bash
# Validation (TIRust, the 100 saved points of data/raw) and reducers (10 points) on the pin e4f03f1
C=/shared/external/madloop_onia/campaigns/pin_e4f03f1/val; WK=WORK/val
PY=/nix/store/ipk4g8bf14qp43rp28q8qxsx1shsyqz4-python3-3.13.18-env/bin/python3
cd /shared/external/madloop_onia/madgraph7_madloop_onia; R=$PWD/docs/benchmarkfolder/data/raw
source tools/tirust_env.sh >/dev/null 2>&1
export MAKEFLAGS="SHELL=$(command -v bash)" PYTHONDONTWRITEBYTECODE=1
echo "start $(date -u +%FT%TZ) HEAD $(git rev-parse --short=10 HEAD) tirust $(grep -m1 -o 'rev = "[0-9a-f]*"' HEPTools/tirust/Cargo.toml)" >> $C/summary.log
run() { name=$1; shift; $PY tools/onia_loop_validate.py "$@" --json $C/$name.json < /dev/null > $C/$name.log 2>&1; echo "$name exit $? $(date -u +%FT%TZ)" >> $C/summary.log; }
run validate --work $WK/w_val --cases swave --libs 9 --npoints 100 --jobs 3 --momenta $R/validate.json
run validate_pwave21 --work $WK/w_pw --cases pwave --libs 9 --npoints 100 --jobs 3 --momenta $R/pwave/validate_pwave21.json
run reducers --work $WK/w_red --cases swave --libs 9 3 8 6 7 1 --npoints 10 --timeout 240 --jobs 4 --momenta $R/reducers.json
rm -rf $WK/w_val $WK/w_pw $WK/w_red
echo "done $(date -u +%FT%TZ)" >> $C/summary.log
