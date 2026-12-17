#!/usr/bin/env bash
# Run from the directory containing the MG and Pythia repositories.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd)
export BR_ROOT="$PWD"
W=$(cd "$1" && pwd)
export BR_OUT="$W/out"
export BR_DRIVER="$W/cmd/born"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MG7_MINT_AUDIT=0
mkdir -p "$BR_OUT"
case "$2" in
    hard)
        for i in 2 3; do
            nice -n18 "$W/hard_tools/campaign.sh" "$W/hard" "c$i" "$((52466+i))" 145000 9 one 1
        done
        ;;
    born)
        file="$W/born.lhe"
        gzip -dc "$W/born/Events/born/events.lhe.gz" > "$file"
        run_heft_response() {
            local tag=$1 seed=$2
            shift 2
            bash "$D/../run.sh" "$tag" "$file" "$seed" 0.118 BR_RECORD=1 "$@"
        }
        run_heft_response max_p13 651 BR_SCALE=max
        run_heft_response max_p15 652 BR_SCALE=max -- --pdf 15
        run_heft_response max_p15fz 653 BR_SCALE=max BR_PSET=15 BR_FROZEN=1 -- --pdf 15
        run_heft_response max_p13fz 654 BR_SCALE=max BR_PSET=13 BR_FROZEN=1 -- --pdf 13
        run_heft_response nat_p13 655 BR_SCALE=native BR_USEED=1
        ;;
    delta8)
        file="$W/delta8.lhe"
        gzip -dc "$W/delta8/Events/delta8/events.lhe.gz" > "$file"
        python3 -I "$D/../ulaw.py" "$W/ulaw.json" higgs d8="$file"
        bash "$D/../run.sh" d8keep_p13 "$file" 691 0.118 BR_RECORD=1 BR_SCALE=keep BR_REF=mhat
        ;;
    *)
        echo "Use WORK followed by hard, born or delta8" >&2
        exit 1
        ;;
esac
