#!/usr/bin/env python3
"""Build four mode-3 benchmarks or their independent MC@NLO and Delta controls.

Run from the MadGraph7 root. The optional weak-coupling experiments change
only fresh private exports, and are unsuitable for physics samples.
"""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import campaign
from sources import Case, edit_fks
from local_emission.ir_profile import configure as configure_ir
from joint_scan.generate import private_edit


def execute(command, card):
    with card.with_suffix('.log').open('w') as log:
        subprocess.run([sys.executable, command, card], check=True,
                       stdout=log, stderr=subprocess.STDOUT)


def fix_coupling(export, level):
    # The MC@NLO-Delta control still needs a Delta that goes to one in
    # the weak limit on its support. This power is NOT a retabulation.
    lam = 2.**-level
    private_edit(export, 'Source/alfas_functions.f', '      ALPHAS=ALPHAS_FROM_GRIDS(Q)',
                 f'      ALPHAS={.118*lam:.16f}d0 ! fixed coupling test')
    private_edit(export, 'SubProcesses/montecarlocounter.f', '      probne = wgt_sudakov',
                 f'''      probne = wgt_sudakov
      if (probne.gt.0d0.and.probne.lt.1d0)
     $   probne=probne**{lam:.9f}d0''')


def cards(args):
    local = args.mode == 3
    case = Case('first' if local else 'delta', args.seed, args.mode,
                n=args.events, fold=args.folds > 1, xi_folds=args.folds,
                in_s=not args.separate_loop, hel_sum=not args.separate_loop,
                guard=True, damping=True, kl=args.kl,
                ordinary_factor=args.envelope, start_factor=args.start,
                generation_pt=args.ptj)
    commands = dict(campaign.commands(args.process, args.export, args.jobs, args.events))
    lines = commands['export']
    if args.model:
        lines = ['import model ' + str(args.model.resolve()) if line.startswith('import model ')
                 else line for line in lines]
    run = case.commands(commands['full'], args.events)
    settings = {'nevt_job': args.split}
    if args.standard:
        settings['mcatnlo_delta'] = False
    if local:
        settings.update(deltar_qcut=args.cut, deltar_ratio=args.ratio,
                        deltar_density=args.density, deltar_kernel=args.kernel,
                        deltar_sudakov_remnant=args.sudakov_remnant,
                        deltar_run_hard=not args.fixed_hard, deltar_screen=args.screen,
                        deltar_pt0=args.pt0, deltar_project=args.project,
                        deltar_dipoles=not args.common_ceiling, deltar_pdf=not args.no_pdf,
                        deltar_ordering=args.ordering, deltar_shared=args.shared,
                        deltar_ordered=args.ordered, deltar_fsr_ptmin=args.fsr_ptmin,
                        deltar_isr_cover=args.isr_cover, deltar_isr_restore=args.isr_restore,
                        deltar_hf_guard=args.hf_guard, deltar_born_scales=args.born_scales,
                        deltar_evolution=args.evolution, deltar_isr_shape=args.isr_shape,
                        deltar_running=not args.fixed_scales and args.level is None)
    for key, value in settings.items():
        item = f'set run_card {key} '
        run = [line for line in run if not line.startswith(item)]
        run.insert(-1, item + str(value))
    return case, lines, run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("export", type=Path, help="new directory for this one process and seed")
    p.add_argument("process", choices=('top', 'dy', 'higgs', 'jet'))
    p.add_argument("--mode", choices=(0, 3), default=3, type=int)
    p.add_argument("--separate-loop", action="store_true",
                   help="sample the virtual residual as a separate stream in a mode-0 control")
    p.add_argument("--standard", action="store_true",
                   help="ordinary MC@NLO with mcatnlo_delta off (mode 0 only)")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--events", type=int, required=True)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--split", type=int, default=2500, help="maximum events per generation job")
    p.add_argument("--folds", type=int, choices=(1, 2, 4, 8, 16, 32), default=1,
                   help="1 disables folding (1 1 1). Values N > 1 use N 2 1. The folded Delta benchmark uses 2.")
    p.add_argument("--envelope", type=int, default=2)
    p.add_argument("--start", type=float, default=1.)
    p.add_argument("--ptj", type=float, default=30.)
    p.add_argument("--cut", type=float, default=1.)
    p.add_argument("--ratio", type=float, default=1.5)
    p.add_argument("--density", type=float, default=1.)
    p.add_argument("--kernel", type=int, choices=(0, 1, 2), default=1,
                   help="0 guided, 1 bounded native, 2 no upper bound on the native counterterm")
    p.add_argument("--sudakov-remnant", action=argparse.BooleanOptionalAction, default=True,
                   help="dress F with first-step survival")
    p.add_argument("--fixed-hard", action=argparse.BooleanOptionalAction, default=True,
                   help="apply running factors only to the hazard")
    p.add_argument("--fixed-scales", action="store_true", help="turn off the first-step scale change")
    p.add_argument("--screen", type=int, choices=(0, 1, 2), default=1,
                   help="1 positive, 2 bounded signed thinning, 0 unbounded diagnostic")
    p.add_argument("--ir-profile", type=Path, help="read ISR pT0 and FSR pTmin from a Pythia profile")
    p.add_argument("--pt0", type=float, help="ISR infrared scale in GeV (default 0)")
    p.add_argument("--project", action="store_true", help="project the regulated tail onto its Born")
    p.add_argument("--common-ceiling", action="store_true", help="start each active dipole at the event ceiling")
    p.add_argument("--no-pdf", action="store_true", help="keep factorization scales in the first step")
    p.add_argument("--ordering", type=int, choices=(0, 1, 2), default=0,
                   help="0 beam/Durham, 1 evolution pT, 2 also cap the ISR complement at beam pT")
    p.add_argument("--shared", type=float, default=0., help="density for shared integration (0 disables)")
    p.add_argument("--ordered", action="store_true", help="debit F only from softer or empty outcomes")
    p.add_argument("--isr-cover", action="store_true", help="cover resolved angles in the asymmetric ISR map")
    p.add_argument("--isr-restore", action="store_true", help="restore the ISR tail with two survival factors")
    p.add_argument("--isr-shape", type=int, choices=(0, 1, 2), default=0,
                   help="profile the ISR restoration below pt0 (0 off, 1 gap, 2 gap with Born scale)")
    p.add_argument("--hf-guard", action="store_true", help="restrict ordinary histories at heavy thresholds")
    p.add_argument("--evolution", type=int, choices=(0, 1, 2, 3), default=0,
                   help="0 hard, 1 shower coupling, 2 shower ISR PDF evolution, 3 both")
    p.add_argument("--born-scales", action="store_true", help="transport Born coupling powers and spectator PDFs")
    p.add_argument("--fsr-ptmin", type=float, help="massive Q to Qg gluon threshold in GeV (default 0)")
    p.add_argument("--kl", action="store_true", help="history sum for a separate mode 0 control")
    p.add_argument("--model", type=Path, help="local path to the Higgs EFT model")
    p.add_argument("--level", type=int, choices=range(9),
                   help="test only, fixed alpha_s = 0.118 times 2**(-level)")
    p.add_argument("--prepare-only", action="store_true")
    args = p.parse_args()
    out = args.export = args.export.resolve()
    if not Path('bin/madgraph').is_file():
        p.error('work in the MadGraph7 root')
    if out.exists() or min(args.seed, args.events, args.jobs, args.split, args.envelope) <= 0:
        p.error('use a new export directory and positive counts')
    if args.separate_loop and args.mode != 0:
        p.error('--separate-loop requires mode 0')
    if args.standard and args.mode != 0:
        p.error('--standard requires mode 0')
    if args.kl and args.mode != 0:
        p.error('mode 3 implements its own sum over radiation maps')
    if args.model and args.process != 'higgs':
        p.error('--model applies to the Higgs EFT benchmark')
    if args.ptj != 30. and args.process != 'jet':
        p.error('--ptj applies to the jet benchmark')
    try:
        configure_ir(args)
    except (OSError, ValueError) as error:
        p.error(str(error))
    if not all(math.isfinite(v) and v >= 0 for v in (args.shared, args.fsr_ptmin, args.pt0)):
        p.error('shared, pt0 and fsr-ptmin must be finite and nonnegative')
    if args.ordered and not args.sudakov_remnant:
        p.error('ordered debit requires a Sudakov remnant')
    if args.isr_shape and not args.isr_restore:
        p.error('isr-shape requires isr-restore')
    if args.isr_restore and (args.pt0 <= 0 or args.project or not args.sudakov_remnant):
        p.error('isr-restore needs positive pt0, no projection and a Sudakov remnant')
    if args.fsr_ptmin and not args.ordering:
        p.error('fsr-ptmin requires evolution ordering')
    if args.evolution and (not args.ordering or args.fixed_scales or args.level is not None
                           or args.evolution & 2 and args.no_pdf):
        p.error('evolution needs shower ordering, running scales and the selected inputs')
    if args.mode == 0 and (args.cut, args.ratio, args.density, args.fixed_scales, args.kernel,
                           args.sudakov_remnant, args.fixed_hard, args.screen, args.pt0, args.project,
                           args.common_ceiling, args.no_pdf, args.ordering, args.shared,
                           args.ordered, args.fsr_ptmin, args.isr_cover, args.isr_restore,
                           args.hf_guard, args.born_scales, args.evolution, args.isr_shape) != (
             1., 1.5, 1., False, 1, True, True, 1, 0., False, False, False, 0, 0., False, 0., False,
             False, False, False, 0, 0):
        p.error('first-emission settings only apply to mode 3')
    os.environ.update(MG7_MINT_AUDIT='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    out.parent.mkdir(parents=True, exist_ok=True)
    case, build, run = cards(args)
    args.folding = [int(x) for x in case.folding.split()]
    path = out.parent / (out.name + '_export.mg7')
    path.write_text('\n'.join(build) + '\n')
    execute('bin/madgraph', path)
    fks = out/'Cards/FKS_params.dat'
    private_edit(out, 'Cards/FKS_params.dat', fks.read_text(), edit_fks(fks.read_text(), case.fks()))
    if args.level is not None:
        fix_coupling(out, args.level)
    card = out.parent / (out.name + '_run.mg7')
    card.write_text('\n'.join(run) + '\n')
    card.with_suffix('.json').write_text(json.dumps(vars(args), default=str, indent=2) + '\n')
    if not args.prepare_only:
        execute('bin/madgraph', card)
        if not (out/'Events'/case.name/'events.lhe.gz').is_file():
            raise RuntimeError(f'no event file, see {card.with_suffix(".log")}')


if __name__ == '__main__':
    main()
