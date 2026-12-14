#!/bin/bash
# usage: build.sh <procdir> <fptype> <logname> [extra make args...]
# builds every P* of <procdir>/SubProcesses for CUDA sm_90 in parallel, logging per TU
set -u
PROC=$1; FP=$2; NAME=$3; shift 3
module purge >/dev/null 2>&1
module load releases/2024a GCC/13.3.0 CUDA/12.8.0 >/dev/null 2>&1
export NVCC_REAL=$(which nvcc)
export MG5J_LOG=$HOME/mg5j/logs/$NAME
mkdir -p $MG5J_LOG
{ hostname; nvcc --version | tail -2; g++ --version | head -1; nvidia-smi -L; nproc; free -g | head -2; } > $MG5J_LOG/env.txt 2>&1
# memory/process monitor (every 10 s)
( while true; do echo "== $(date +%s)"; ps -u $USER -o rss=,etimes=,comm= | awk '$1>100000' | sort -nr | head -12; sleep 10; done ) > $MG5J_LOG/monitor.log 2>&1 &
MON=$!
cd $PROC/SubProcesses
T0=$(date +%s)
# common lib first
first=$(ls -d P*/ | head -1)
( cd $first && /usr/bin/time -v -o $MG5J_LOG/commonlib.time make BACKEND=cuda FPTYPE=$FP USEBUILDDIR=1 MADGRAPH_CUDA_ARCHITECTURE=90 GPUCC=$HOME/mg5j/nvcc_timed "$@" commonlib > $MG5J_LOG/commonlib.make.log 2>&1 )
echo "commonlib $(( $(date +%s) - T0 )) s" >> $MG5J_LOG/summary.txt
PIDS=""
for P in P*/; do
  P=${P%/}
  ( cd $P; t0=$(date +%s); /usr/bin/time -v -o $MG5J_LOG/$P.make.time make -j4 BACKEND=cuda FPTYPE=$FP USEBUILDDIR=1 MADGRAPH_CUDA_ARCHITECTURE=90 GPUCC=$HOME/mg5j/nvcc_timed MADMATRIX_COMMONLIB_EXTERNAL=1 "$@" > $MG5J_LOG/$P.make.log 2>&1; rc=$?; echo "$P rc=$rc wall=$(( $(date +%s) - t0 )) s" >> $MG5J_LOG/summary.txt ) &
  PIDS="$PIDS $!"
done
wait $PIDS
echo "ALL $(( $(date +%s) - T0 )) s" >> $MG5J_LOG/summary.txt
kill $MON
