#!/usr/bin/env bash
# Full weak-response pipeline for one completed sample. Writes only under OUT.
# Usage: run.sh EXPORT RUNS PROC TAG OUT
#   EXPORT  completed scalar export (trace_signs.py requirements), e.g. RUNS/top_symminspect
#   RUNS    directory with observables/PROC_TAG.{lhe,csv,summary.txt} and PROC_TAG/Events/TAG
# Environment (defaults reproduce the recorded top study):
#   JOBS=3 NICE=17 R=32 NFIXED=9 EXTRA_R=64 EXTRA_BLOCKS="1 2" VMIN=4 GUARD_R=1024
#   REPLICAS=dir REPLICA_SOURCE=lhe REPLICA_SEED=int   (optional 12-replica cross-check)
#   PYTHIA8 must point to the Pythia build with Pythia8Plugins/DeltaRShower.h.
# Every stage is skipped when its output exists; delete outputs to redo a stage.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export_dir=$1 runs=$2 proc=$3 tag=$4 out=$5
JOBS=${JOBS:-3} NICE=${NICE:-17} R=${R:-32} NFIXED=${NFIXED:-9}
EXTRA_R=${EXTRA_R:-64} EXTRA_BLOCKS=${EXTRA_BLOCKS-1 2} VMIN=${VMIN:-4} GUARD_R=${GUARD_R:-1024}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$out/bin" "$out/marks" "$out/logs"
py() { nice -n "$NICE" python3 "$here/weak_response.py" "$@"; }

[[ -x $out/bin/weak_marks ]] || nice -n "$NICE" c++ -std=c++17 -O2 -I"$PYTHIA8/include" \
    "$here/weak_marks.cc" -L"$PYTHIA8/lib" -Wl,-rpath,"$PYTHIA8/lib" -lpythia8 -ldl \
    -o "$out/bin/weak_marks"

# 1. Private instrumented stage-2 replay (LHE events byte-identical).
[[ -f $out/trace/weak_pairs.npz ]] || nice -n "$NICE" python3 "$here/weak_trace.py" \
    "$export_dir" "$out/trace" --jobs "$JOBS" > "$out/logs/trace.log" 2>&1
# 2. Transfer closure on every eligible event; probes.
[[ -f $out/probes.dat ]] || py prepare "$out/trace" "$out" | tee "$out/logs/prepare.log"

# 3. Marks: JOBS shards per block. args: R nfixed block vmin outdir probes
marks() {
  local r=$1 nf=$2 b=$3 vmin=$4 dir=$5 probes=$6 pids=() s
  for ((s=0; s<JOBS; s++)); do
    [[ -f $dir/marks_b${b}_$s.csv ]] && continue
    ( nice -n "$NICE" "$out/bin/weak_marks" "$probes" "$dir/marks_b${b}_$s.csv.part" \
        "$r" "$nf" $s "$JOBS" "$b" "$vmin" && mv "$dir/marks_b${b}_$s.csv.part" "$dir/marks_b${b}_$s.csv" ) &
    pids+=($!)
  done
  for pid in "${pids[@]}"; do wait "$pid"; done
}
marks "$R" "$NFIXED" 0 0 "$out/marks" "$out/probes.dat"
for b in $EXTRA_BLOCKS; do marks "$EXTRA_R" "$NFIXED" "$b" "$VMIN" "$out/marks" "$out/probes.dat"; done

# 4. Shifts on the actual showered output (+ replicas), seed-block test.
rep=()
[[ -n ${REPLICAS:-} ]] && rep=(--replicas "$REPLICAS" --replica-source "$REPLICA_SOURCE" --replica-seed "$REPLICA_SEED")
py analyse "$out" "$out/marks" "$runs" "$proc" "$tag" --trace "$out/trace" "${rep[@]}" | tee "$out/logs/analyse.log"
py seeds "$out" "$out/marks" | tee "$out/logs/seeds.log"

# 5. Guard control on the events with a forced heavy-quark branching.
py guard-probes "$out" "$out/marks"
for mode in guard noguard; do
  mkdir -p "$out/guard/$mode"
  ( export WEAK_NOGUARD=$([[ $mode == noguard ]] && echo 1 || echo 0)
    marks "$GUARD_R" "$NFIXED" 0 0 "$out/guard/$mode" "$out/guard/probes.dat" )
done
py guard "$out" | tee "$out/logs/guard.log"
