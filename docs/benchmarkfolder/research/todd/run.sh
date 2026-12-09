#!/usr/bin/env bash
cd /shared/external/madloop_onia/madgraph7_madloop_onia
source tools/tirust_env.sh >/dev/null 2>&1
export TIRUST_LIB=/shared/external/madloop_onia/madgraph7_madloop_onia/HEPTools/tirust/lib
export MAKEFLAGS="SHELL=$(command -v bash)"
D=/tmp/claude-1134/-shared-external-madloop-onia/08f1958f-d7c5-43a5-add8-94d4dd9594a6/scratchpad/todd
PY=/nix/store/ipk4g8bf14qp43rp28q8qxsx1shsyqz4-python3-3.13.18-env/bin/python3
echo "HEAD $(git rev-parse --short HEAD) $(date -u +%T)" > $D/head.txt
for s in P CP G S; do
  $PY $D/todd_check.py $s > $D/log_$s.txt 2>&1 &
done
wait
echo "all done $(date -u +%T)" >> $D/head.txt
