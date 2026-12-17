#!/usr/bin/env bash
# An independent extension of the top control, preserving the sampling design.
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
dest="$PWD/local_radiation/common_scale/top"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MG7_MINT_AUDIT=0
export HL_GSOFT="-1 -0.1"
for i in {4..12}; do
    test ! -e "$dest/HL_ng$i.files"
    nice -n18 bash "$D/../hard_limit/campaign.sh" "$dest" "ng$i" "$((62200+20*i))" 60000 8 one 1
    echo "top $i complete"
done
