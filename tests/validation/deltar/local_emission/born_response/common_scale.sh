#!/usr/bin/env bash
# Work from the workspace root. Use copies of the compiled v2 integrand probes.
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
ROOT="$PWD/local_radiation"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MG7_MINT_AUDIT=0
export HL_GSOFT="-1 -0.1"
for proc in "$@"; do
    case "$proc" in
        dy)    seed=61200 ;;
        top)   seed=62200 ;;
        higgs) seed=63200 ;;
        *) echo 'expected a list of dy, higgs and top' >&2; exit 1 ;;
    esac
    src="$ROOT/hard_limit/$proc"
    if [[ $proc == higgs ]]; then src="$ROOT/heft_response/hard"; fi
    dest="$ROOT/common_scale/$proc"
    python3 -I - "$src" "$dest" <<'PY'
from pathlib import Path
import shutil, sys
src, dst = map(Path, sys.argv[1:])
if "mu_B" not in (src/"SubProcesses/hl_probe.f90").read_text():
    raise ValueError("v2 hard probe needed")
shutil.copytree(src, dst, symlinks=True, ignore=shutil.ignore_patterns("HL_*", "Events", "HTML"))
PY
    for i in 1 2 3; do
        nice -n18 bash "$D/../hard_limit/campaign.sh" "$dest" "ng$i" "$((seed+20*i))" 60000 8 one 2
        echo "$proc $i complete"
    done
done
