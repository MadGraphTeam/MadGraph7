#!/usr/bin/env bash
cd /shared/external/madloop_onia/madgraph7_madloop_onia
source tools/tirust_env.sh >/dev/null 2>&1
export TIRUST_LIB=/shared/external/madloop_onia/madgraph7_madloop_onia/HEPTools/tirust/lib
D=/tmp/claude-1134/-shared-external-madloop-onia/08f1958f-d7c5-43a5-add8-94d4dd9594a6/scratchpad/todd
/nix/store/ipk4g8bf14qp43rp28q8qxsx1shsyqz4-python3-3.13.18-env/bin/python3 $D/${SCRIPT:-fd3.py} "$@"
echo "exit $? $(date -u +%T)"
