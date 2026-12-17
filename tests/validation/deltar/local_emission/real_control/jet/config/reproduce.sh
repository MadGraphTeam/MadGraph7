#!/usr/bin/env bash
# Full stock MG5 two-parton check on a fresh, private output path.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
J=$(cd "$(dirname "$0")/.." && pwd)
MG7=$(realpath "$1")
MG5=$(realpath "$2")
W=$(realpath -m "$3")
test -f "$MG5/bin/mg5_aMC"
test -f "$MG7/Template/NLO/lib/Pdfdata/NNPDF23nlo_as_0119_qed_mem0.grid"
if [[ -e "$W" || "$W" == "$MG5"/* || "$W" =~ [[:space:]] ]]; then
  echo "Choose an unused path outside the stock copy, without spaces." >&2
  exit 2
fi
mkdir -p "$W"/{cards,logs,xcheck/results}
cd "$W"
cp -a "$MG5" mg5
sed -i -E 's/^[# ]*auto_update *=.*/auto_update = 0/' mg5/input/mg5_configuration.txt
for card in export_me.mg5 export_s5.mg5 export_st7.mg7; do
  python3 -c 'import sys; print(open(sys.argv[1]).read().replace("@WORK@", sys.argv[2]))' \
    "$J/config/$card" "$W" > "cards/$card"
done
(cd mg5 && python3 bin/mg5_aMC ../cards/export_me.mg5 && python3 bin/mg5_aMC ../cards/export_s5.mg5)
(cd me_eejj && patch -p1 < "$J/config/alfas_fixed_0118.patch")
ln -s ../s5_eejj xcheck/s5_eejj
cp "$MG7/Template/NLO/lib/Pdfdata/NNPDF23nlo_as_0119_qed_mem0.grid" xcheck/
python3 -I "$J/jr_build.py" "$W/xcheck" --mg5 "$W/mg5" --mg7 "$MG7" \
    --card "$J/config/param_card.dat" --me "$W/me_eejj"

run_sample() {
  bash "$J/config/make_launch.sh" "$@"
  (cd mg5 && python3 bin/mg5_aMC "../cards/run_$1.mg5") > "logs/$1.log" 2>&1
  test -s "me_eejj/Events/$1/unweighted_events.lhe.gz"
}
cuts=(30 50 75 100 150 200)
for s in 1 2 3 4; do
  for c in "${cuts[@]}"; do
    run_sample "c${c}_s${s}" "$c" 20000 "$((7000 + 10*c + s))" 1
  done
done
run_sample c30_hi 30 200000 7391 1
run_sample c30_sde2 30 50000 7392 2
run_sample c50_sde2 50 50000 7552 2
run_sample c100_sde2 100 100000 7101 2
run_sample c200_sde2 200 50000 7201 2
i=0
for c in "${cuts[@]}"; do
  python3 -I "$J/jr_lhe.py" "$W/xcheck" me_eejj/Events/c${c}_* --cut "$c" --json "logs/audit_$c.json"
  i=$((i+1))
  python3 -I "$J/jr_vegas.py" "$W/xcheck" "$c" --adapt-iters 10 --adapt-points 50000 \
    --points 100000 --batches 12 --seed "$((200+i))" --tag prod
  if [[ $c == 30 || $c == 50 ]]; then
    python3 -I "$J/jr_vegas.py" "$W/xcheck" "$c" --adapt-iters 10 --adapt-points 50000 \
      --points 100000 --batches 12 --seed "$((300+c))" --tag prod2
  fi
done
python3 - <<'PY'
import json
from pathlib import Path
audit = {}
for item in Path('logs').glob('audit_*.json'):
    audit.update(json.loads(item.read_text()))
if len(audit) != 29 or any(any(row['bad'].values()) for row in audit.values()):
    raise ValueError("incomplete audit or failed event check")
Path('lhe_audit.json').write_text(json.dumps(audit, indent=1)+'\n')
PY
for c in 30 100; do
  python3 -I "$J/jr_check_ps.py" "$W/xcheck" "$c" --points 400000 --batches 8 --seed "$((500+c))"
done
python3 -I "$J/jr_summary.py" "$W" --out-csv results_prod.csv --out-md summary.md --out-json summary.json
