#!/bin/bash
#SBATCH --job-name=ll-vs --partition=cp3 --constraint=CascadeLake --nodes=1 --ntasks=1 --cpus-per-task=12 --mem=30G --time=01:30:00
#SBATCH --output=/globalscratch/ucl/cp3/omatt/looplanes/jobs/%x-%j.out
# vs1.sbatch <vector_size>: virtuals per library call and CPU time; the same compiled p p > t t~ j MC@NLO output, seed 42, on the local disk of the node
source /globalscratch/ucl/cp3/omatt/ttji/kit/env.sh; L=/globalscratch/ucl/cp3/omatt/looplanes; v=$1; hostname; date; export OMP_NUM_THREADS=1
W=/tmp/omatt-vs-$SLURM_JOB_ID; mkdir -p $W; trap "rm -rf $W" EXIT; cd $W; for t in $L/vstar/*.tar; do tar xf $t; done; D=$W/TTJ.J.new; cd $D; mkdir -p Events HTML tmp; export TMPDIR=$D/tmp
python3 $K/card.py Cards/run_card.dat iseed=42 nevents=2000 vector_size=$v > /dev/null; grep "= vector_size" Cards/run_card.dat
printf "set run_mode 2\nset nb_core 12\nset automatic_html_opening False\nlaunch aMC@NLO -n r -p -f -x\n" > r.cmd; date
python3 bin/aMCatNLO r.cmd > r.log 2>&1 < /dev/null; echo "v$v rc $? $(grep "Total cross" r.log | tail -1)"; date; python3 $L/pf.py $D; cp r.log $L/res/vs$v.log; tail -5 r.log
