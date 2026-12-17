#!/usr/bin/env bash
# make_launch.sh NAME PTJ NEVENTS SEED  -> cards/run_NAME.mg5
set -eu
name=$1; ptj=$2; nev=$3; seed=$4; strategy=${5:-1}
cat > cards/run_${name}.mg5 <<EOC
set run_mode 0
set nb_core 1
launch $PWD/me_eejj -n ${name}
done
set run_card sde_strategy ${strategy}
set run_card nevents ${nev}
set run_card iseed ${seed}
set run_card ebeam1 6500
set run_card ebeam2 6500
set run_card lpp1 1
set run_card lpp2 1
set run_card pdlabel nn23nlo
set run_card fixed_ren_scale False
set run_card fixed_fac_scale False
set run_card dynamical_scale_choice 3
set run_card scalefact 1.0
set run_card ickkw 0
set run_card xqcut 0
set run_card maxjetflavor 5
set run_card ptj ${ptj}
set run_card etaj 5
set run_card drjj 0.4
set run_card ptl 0
set run_card etal -1
set run_card drll 0
set run_card drjl 0
set run_card mmll 60
set run_card use_syst False
set run_card auto_ptj_mjj False
set run_card cut_decays False
done
EOC
