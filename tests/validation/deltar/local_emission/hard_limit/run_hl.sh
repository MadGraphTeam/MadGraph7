#!/usr/bin/env bash
# run_hl.sh PDIR CHANNEL TAG SEED NPOINTS NITER MODE [TYPES]
# One MINT imode-0 job of the instrumented PRIVATE export in PDIR/HL_TAG.
# MODE = native|one|ind (HL_PROBNE). TYPES = selected contribution types
# HL_GSOFT overrides the G_soft/G_coll parameters (alpha<0 disables the G replacement).
# (default: the H lines 1 8 9 10 13; S lines need the soft-singular Born
# records and are not measured here). HL_NOVIRT=1 by default.
set -euo pipefail
P=$(cd "$1" && pwd); CH=$2; TAG=$3; SEED=$4; NP=$5; NIT=$6; MODE=$7
case "$P" in */local_radiation/runs/*|*/MadGraph7/*) echo "refusing shared export"; exit 1;; esac
if [[ $# -ge 8 ]]; then TYPES=$8; else TYPES="1 8 9 10 13"; fi
D=$P/HL_$TAG; [[ -e $D ]] && { echo "exists: $D"; exit 1; }
mkdir -p "$D"; cd "$D"
for f in configs_and_props_info.dat leshouche_info.dat param_card.dat initial_states_map.dat symfact.dat; do
  if [[ -e ../$f ]]; then ln -s ../$f .; else ln -s ../../$f .; fi; done
[[ -e ../OLE_order.olc ]] && ln -s ../OLE_order.olc . || true
NT=$(wc -w <<<"$TYPES")
python3 -I - "$P/FKS_params.dat" FKS_params.dat "$NT" "$TYPES" <<'PY'
import sys
src, dst, n, types = sys.argv[1:5]
L = open(src).read().split('\n')
i = L.index('#SelectedContributionTypes')
assert L[i+1].strip() == '0' and L[i+2].strip() == '-1'
L[i+1] = n; L[i+2] = types
# Type selection is refused together with the virtual-only options; they act
# on the n-body virtual (never an H line), which HL_NOVIRT skips anyway.
for key in ('#MCVirtualInS', '#MCSumVirtualHelicities'):
    j = L.index(key)
    assert L[j+1].strip() in ('.true.', '.false.')
    L[j+1] = '.false.'
open(dst, 'w').write('\n'.join(L))
PY
printf 'r=%d 0\n' "$SEED" > randinit
cat > input_app.txt <<IN
$NP $NIT      ! points, iterations
0.000001       ! desired fractional accuracy
${HL_GSOFT:-1 -0.1}     ! alpha, beta for Gsoft (HL_GSOFT='-1 -0.1' sets G_soft=G_coll=1)
-1 -0.1    ! alpha, beta for Gazi
1          ! Suppress amplitude (0 no, 1 yes)?
1          ! Exact helicity sum (0 yes, n = number/event)?
$CH          ! Enter Configuration Number:
0          ! MINT imode: 0 to set-up grids, 1 to perform integral, 2 generate events
1 1 1      ! no folding in imode 0
all        ! all, born, real, virt
1        ! vector size
IN
export HL_PROBNE=$MODE HL_NOVIRT=${HL_NOVIRT:-1} OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MG7_MINT_AUDIT=${MG7_MINT_AUDIT:-0}
T0=$(date +%s)
nice -n 18 ../madevent_mintMC < input_app.txt > log.txt 2>&1 || { echo "FAILED $D"; tail -20 log.txt; exit 1; }
echo "Time in seconds: $(( $(date +%s)-T0 ))" >> log.txt
